// SPDX-License-Identifier: MIT OR Apache-2.0
//! Run one emitted elementwise SPIR-V kernel on a live device: `n` inputs bound at `0..n`, the
//! output at binding `n`, every buffer sized to whole workgroups (the kernel has no bounds
//! check). Opens the device through the safe wrapper and the shared `tests/common`, so a missing
//! device follows `VULKANE_REQUIRE_DEVICE` like every other live test.
//!
//! The same shape as the helpers in `int_shift_live.rs`, generalised to any input count.

use vulkane::safe::ComputePipelineOptions;
use vulkane::safe::{
    AccessFlags, ApiVersion, Buffer, BufferCreateInfo, BufferUsage, CommandPool, ComputePipeline,
    DescriptorPool, DescriptorPoolSize, DescriptorSet, DescriptorSetLayout,
    DescriptorSetLayoutBinding, DescriptorType, DeviceFeatures, DeviceMemory, Fence,
    MemoryPropertyFlags, PipelineLayout, PipelineStage, ShaderModule, ShaderStageFlags,
    SpecializationConstants,
};
use vulkane_spirv_emit::WORKGROUP_SIZE;

use crate::common;

/// The value every output cell holds before the dispatch; a survivor is a never-wrote bug.
pub const SENTINEL: u32 = 0xAAAA_AAAA;

fn host_buffer(
    device: &vulkane::safe::Device,
    physical: &vulkane::safe::PhysicalDevice,
    size: u64,
    usage: BufferUsage,
) -> (Buffer, DeviceMemory) {
    let buffer = Buffer::new(device, BufferCreateInfo { size, usage }).unwrap();
    let req = buffer.memory_requirements();
    let mt = physical
        .find_memory_type(
            req.memory_type_bits,
            MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
    let memory = DeviceMemory::allocate(device, req.size, mt).unwrap();
    buffer.bind_memory(&memory, 0).unwrap();
    (buffer, memory)
}

fn write_bytes(mem: &mut DeviceMemory, bytes: &[u8]) {
    let mut m = mem.map().unwrap();
    m.as_slice_mut()[..bytes.len()].copy_from_slice(bytes);
}

fn write_words(mem: &mut DeviceMemory, words: &[u32]) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut m = mem.map().unwrap();
    m.as_slice_mut()[..bytes.len()].copy_from_slice(&bytes);
}

/// A device ready to run kernels.
pub struct Gpu {
    _instance: vulkane::safe::Instance,
    physical: vulkane::safe::PhysicalDevice,
    device: vulkane::safe::Device,
    queue: vulkane::safe::Queue,
    qf: u32,
}

impl Gpu {
    /// Instance, first compute device and queue; `None` once the skip is declared.
    pub fn open(tag: &str) -> Option<Gpu> {
        Self::open_with(tag, None)
    }

    /// [`Gpu::open`] on a device created with `features` (and the label a refusal reports).
    pub fn open_with(tag: &str, features: Option<(&DeviceFeatures, &str)>) -> Option<Gpu> {
        Self::open_with_extensions(tag, features, None)
    }

    /// [`Gpu::open_with`] that also enables device `extensions`; a refusal is the same declared skip.
    pub fn open_with_extensions(
        tag: &str,
        features: Option<(&DeviceFeatures, &str)>,
        extensions: Option<&vulkane::safe::DeviceExtensions>,
    ) -> Option<Gpu> {
        let (inst, devices) = match common::instance_and_devices(tag, ApiVersion::V1_1) {
            Ok(x) => x,
            Err(cause) => {
                common::skip(cause);
                return None;
            }
        };
        let (physical, qf) = match common::first_compute(devices) {
            Ok(x) => x,
            Err(cause) => {
                common::skip(cause);
                return None;
            }
        };
        let device = match common::create_device_with(&physical, qf, features, extensions) {
            Ok(d) => d,
            Err(cause) => {
                common::skip(cause);
                return None;
            }
        };
        let queue = device.get_queue(qf, 0);
        Some(Gpu {
            _instance: inst,
            physical,
            device,
            queue,
            qf,
        })
    }

    /// The device's float-controls properties (`None` when it cannot say), for a skip line.
    pub fn float_controls(&self) -> Option<vulkane::safe::FloatControlsProperties> {
        self.physical.float_controls_properties()
    }

    /// Which device this is, for a log line a reader can attribute a run to: the name and the driver's own report.
    pub fn identity(&self) -> String {
        let name = self.physical.properties().device_name();
        let driver = self.physical.driver_properties().map_or_else(
            || "driver properties unavailable".to_owned(),
            |d| format!("{d:?}"),
        );
        format!("{name} ({driver})")
    }

    /// The device's `shaderInt64` readout (`VkPhysicalDeviceFeatures`), for a skip line.
    pub fn shader_int64(&self) -> bool {
        self.physical.supported_features().shaderInt64 != 0
    }

    /// Whether the device lists the 16 x 16 x 16 subgroup cooperative-matrix shape with half `A` and `B` and `f32` `C`
    /// and result (`VK_KHR_cooperative_matrix`).
    pub fn lists_half_f32_coopmat_16(&self) -> bool {
        self.physical
            .cooperative_matrix_properties()
            .is_ok_and(|shapes| {
                shapes.iter().any(|s| {
                    (s.m_size(), s.n_size(), s.k_size()) == (16, 16, 16)
                        && s.a_type_raw() == 0
                        && s.b_type_raw() == 0
                        && s.c_type_raw() == 1
                        && s.result_type_raw() == 1
                        && s.scope_raw() == 3
                })
            })
    }

    /// The subgroup size the device runs compute at (`VkPhysicalDeviceSubgroupProperties`).
    pub fn subgroup_size(&self) -> u32 {
        self.physical
            .subgroup_properties()
            .expect("a Vulkan 1.1 device reports its subgroup properties")
            .subgroup_size
    }

    /// One storage-buffer binding per buffer, in order, each covering `bytes`.
    /// With `uniform` (a buffer and its size), one more binding after them, a uniform buffer.
    fn bind(
        &self,
        bufs: &[&Buffer],
        bytes: u64,
        uniform: Option<(&Buffer, u64)>,
    ) -> (DescriptorSetLayout, DescriptorPool, DescriptorSet) {
        let device = &self.device;
        let count = bufs.len() as u32;
        let binding = |binding, descriptor_type| DescriptorSetLayoutBinding {
            binding,
            descriptor_type,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        };
        let mut bindings: Vec<_> = (0..count)
            .map(|b| binding(b, DescriptorType::STORAGE_BUFFER))
            .collect();
        let mut sizes = vec![DescriptorPoolSize {
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: count,
        }];
        if uniform.is_some() {
            bindings.push(binding(count, DescriptorType::UNIFORM_BUFFER));
            sizes.push(DescriptorPoolSize {
                descriptor_type: DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
            });
        }
        let set_layout = DescriptorSetLayout::new(device, &bindings).unwrap();
        let pool = DescriptorPool::new(device, 1, &sizes).unwrap();
        let dset = pool.allocate(&set_layout).unwrap();
        for (i, buf) in bufs.iter().enumerate() {
            dset.write_buffer(i as u32, DescriptorType::STORAGE_BUFFER, buf, 0, bytes);
        }
        if let Some((buf, size)) = uniform {
            dset.write_buffer(count, DescriptorType::UNIFORM_BUFFER, buf, 0, size);
        }
        (set_layout, pool, dset)
    }

    /// Record one dispatch of `groups` workgroups, submit it and wait.
    fn dispatch(
        &self,
        pipeline: &ComputePipeline,
        layout: &PipelineLayout,
        dset: &DescriptorSet,
        groups: [u32; 3],
    ) {
        let cmd_pool = CommandPool::new(&self.device, self.qf).unwrap();
        let mut cmd = cmd_pool.allocate_primary().unwrap();
        {
            let mut rec = cmd.begin().unwrap();
            rec.compute().bind_compute_pipeline(pipeline);
            rec.compute()
                .bind_compute_descriptor_sets(layout, 0, &[dset]);
            rec.compute().dispatch(groups[0], groups[1], groups[2]);
            rec.sync().memory_barrier(
                PipelineStage::COMPUTE_SHADER,
                PipelineStage::HOST,
                AccessFlags::SHADER_WRITE,
                AccessFlags::HOST_READ,
            );
            rec.end().unwrap();
        }
        let fence = Fence::new(&self.device).unwrap();
        self.queue.submit(&[&cmd], Some(&fence)).unwrap();
        fence.wait(u64::MAX).unwrap();
    }

    /// Run `words` (entry point `name`) over `inputs` (equal length, 32-bit cells) and return the
    /// output cells, one per input element.
    pub fn run(&self, name: &str, words: &[u32], inputs: &[&[u32]]) -> Vec<u32> {
        self.run_spec(name, words, inputs, None)
    }

    /// [`Gpu::run`] with specialization constants baked into the pipeline.
    pub fn run_spec(
        &self,
        name: &str,
        words: &[u32],
        inputs: &[&[u32]],
        spec: Option<&SpecializationConstants>,
    ) -> Vec<u32> {
        self.run_full(name, words, inputs, spec, None, None)
    }

    /// [`Gpu::run`] with the compute stage pinned to subgroups of `subgroup_size`
    /// (`VK_EXT_subgroup_size_control`; the device must have been opened with that feature).
    pub fn run_pinned(
        &self,
        name: &str,
        words: &[u32],
        inputs: &[&[u32]],
        subgroup_size: u32,
    ) -> Vec<u32> {
        self.run_full(name, words, inputs, None, None, Some(subgroup_size))
    }

    /// The subgroup sizes a pipeline may pin on this device, when it exposes subgroup size control and accepts a
    /// pinned size on the compute stage: `(min, max)`.
    pub fn pinnable_subgroup_sizes(&self) -> Option<(u32, u32)> {
        let c = self.physical.subgroup_properties()?.size_control?;
        c.required_subgroup_size_stages
            .contains(ShaderStageFlags::COMPUTE)
            .then_some((c.min_subgroup_size, c.max_subgroup_size))
    }

    /// Whether `size` may be pinned on a compute pipeline of this device.
    pub fn can_pin_subgroup_size(&self, size: u32) -> bool {
        self.physical
            .subgroup_properties()
            .and_then(|p| p.size_control)
            .is_some_and(|c| c.permits_in_compute(size))
    }

    /// [`Gpu::run`] with a uniform buffer holding `params` bound after the output (the Slang and
    /// HLSL kernel path's params block: strides and bases of the buffer views).
    pub fn run_params(
        &self,
        name: &str,
        words: &[u32],
        inputs: &[&[u32]],
        params: &[u8],
    ) -> Vec<u32> {
        self.run_full(name, words, inputs, None, Some(params), None)
    }

    fn run_full(
        &self,
        name: &str,
        words: &[u32],
        inputs: &[&[u32]],
        spec: Option<&SpecializationConstants>,
        params: Option<&[u8]>,
        pin: Option<u32>,
    ) -> Vec<u32> {
        let n = inputs[0].len();
        assert!(inputs.iter().all(|i| i.len() == n), "ragged inputs");
        let groups = n.div_ceil(WORKGROUP_SIZE as usize);
        let padded = groups * WORKGROUP_SIZE as usize;
        let bytes = (padded * 4) as u64;
        let device = &self.device;

        let mut held = Vec::new();
        for data in inputs {
            let (buf, mut mem) =
                host_buffer(device, &self.physical, bytes, BufferUsage::STORAGE_BUFFER);
            write_words(&mut mem, data);
            held.push((buf, mem));
        }
        let (o_buf, mut o_mem) =
            host_buffer(device, &self.physical, bytes, BufferUsage::STORAGE_BUFFER);
        write_words(&mut o_mem, &vec![SENTINEL; padded]);

        let mut bufs: Vec<&Buffer> = held.iter().map(|(b, _)| b).collect();
        bufs.push(&o_buf);
        let pbuf = params.map(|p| {
            let (buf, mut mem) = host_buffer(
                device,
                &self.physical,
                p.len() as u64,
                BufferUsage::UNIFORM_BUFFER,
            );
            let mut m = mem.map().unwrap();
            m.as_slice_mut()[..p.len()].copy_from_slice(p);
            drop(m);
            (buf, mem, p.len() as u64)
        });
        let uniform = pbuf.as_ref().map(|(b, _, n)| (b, *n));
        let (set_layout, _pool, dset) = self.bind(&bufs, bytes, uniform);

        let layout = PipelineLayout::new(device, &[&set_layout]).unwrap();
        let shader = ShaderModule::from_spirv(device, words).unwrap();
        let pipeline = match (spec, pin) {
            (_, Some(size)) => ComputePipeline::with_options(
                device,
                &layout,
                &shader,
                name,
                ComputePipelineOptions {
                    specialization: spec,
                    required_subgroup_size: Some(size),
                    ..Default::default()
                },
            ),
            (Some(s), None) => {
                ComputePipeline::with_specialization(device, &layout, &shader, name, s)
            }
            (None, None) => ComputePipeline::new(device, &layout, &shader, name),
        }
        .unwrap();
        self.dispatch(&pipeline, &layout, &dset, [groups as u32, 1, 1]);

        let m = o_mem.map().unwrap();
        let raw = m.as_slice();
        (0..n)
            .map(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect()
    }

    /// Run `words` (entry point `name`) as a `groups`-shaped dispatch over one output buffer of
    /// `cells` 32-bit cells (binding 0, pre-filled with [`SENTINEL`]) and return the cells.
    pub fn run_grid(&self, name: &str, words: &[u32], cells: usize, groups: [u32; 3]) -> Vec<u32> {
        self.run_grid_params(name, words, cells, groups, None)
    }

    /// [`Gpu::run_grid`] with a uniform buffer holding `params` bound after the output.
    pub fn run_grid_params(
        &self,
        name: &str,
        words: &[u32],
        cells: usize,
        groups: [u32; 3],
        params: Option<&[u8]>,
    ) -> Vec<u32> {
        let device = &self.device;
        let bytes = (cells * 4) as u64;
        let (o_buf, mut o_mem) =
            host_buffer(device, &self.physical, bytes, BufferUsage::STORAGE_BUFFER);
        write_words(&mut o_mem, &vec![SENTINEL; cells]);
        let pbuf = params.map(|p| {
            let (buf, mut mem) = host_buffer(
                device,
                &self.physical,
                p.len() as u64,
                BufferUsage::UNIFORM_BUFFER,
            );
            write_bytes(&mut mem, p);
            (buf, mem, p.len() as u64)
        });
        let uniform = pbuf.as_ref().map(|(b, _, n)| (b, *n));
        let (set_layout, _pool, dset) = self.bind(&[&o_buf], bytes, uniform);
        let layout = PipelineLayout::new(device, &[&set_layout]).unwrap();
        let shader = ShaderModule::from_spirv(device, words).unwrap();
        let pipeline = ComputePipeline::new(device, &layout, &shader, name).unwrap();
        self.dispatch(&pipeline, &layout, &dset, groups);
        let m = o_mem.map().unwrap();
        let raw = m.as_slice();
        (0..cells)
            .map(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
            .collect()
    }

    /// One workgroup over `base` (one word, `far`), a byte buffer of `far + cells` bytes and `cells` output words,
    /// bindings 0 to 2. The byte buffer holds `near(t)` at `t` and `high(t)` at `far + t`; the rest is not written.
    /// `None` when the device's limits or memory cannot hold it.
    pub fn run_far(
        &self,
        name: &str,
        words: &[u32],
        far: u32,
        cells: u32,
        near: impl Fn(u32) -> u8,
        high: impl Fn(u32) -> u8,
    ) -> Option<Vec<u32>> {
        let device = &self.device;
        let size = u64::from(far) + u64::from(cells);
        let range = u64::from(self.physical.properties().max_storage_buffer_range());
        if size > range {
            return None;
        }
        let usage = BufferUsage::STORAGE_BUFFER;
        let data = Buffer::new(device, BufferCreateInfo { size, usage }).ok()?;
        let req = data.memory_requirements();
        let mt = self.physical.find_memory_type(
            req.memory_type_bits,
            MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let mut data_mem = DeviceMemory::allocate(device, req.size, mt).ok()?;
        data.bind_memory(&data_mem, 0).unwrap();
        {
            let mut m = data_mem.map().unwrap();
            let bytes = m.as_slice_mut();
            for t in 0..cells {
                bytes[t as usize] = near(t);
                bytes[far as usize + t as usize] = high(t);
            }
        }
        let out_bytes = u64::from(cells) * 4;
        let (base, mut base_mem) = host_buffer(device, &self.physical, 4, usage);
        write_words(&mut base_mem, &[far]);
        let (out, mut out_mem) = host_buffer(device, &self.physical, out_bytes, usage);
        write_words(&mut out_mem, &vec![SENTINEL; cells as usize]);

        let binding = |binding| DescriptorSetLayoutBinding {
            binding,
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        };
        let set_layout =
            DescriptorSetLayout::new(device, &[binding(0), binding(1), binding(2)]).unwrap();
        let sizes = [DescriptorPoolSize {
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 3,
        }];
        let pool = DescriptorPool::new(device, 1, &sizes).unwrap();
        let dset = pool.allocate(&set_layout).unwrap();
        for (i, (buf, len)) in [(&base, 4), (&data, size), (&out, out_bytes)]
            .into_iter()
            .enumerate()
        {
            dset.write_buffer(i as u32, DescriptorType::STORAGE_BUFFER, buf, 0, len);
        }
        let layout = PipelineLayout::new(device, &[&set_layout]).unwrap();
        let shader = ShaderModule::from_spirv(device, words).unwrap();
        let pipeline = ComputePipeline::new(device, &layout, &shader, name).unwrap();
        self.dispatch(&pipeline, &layout, &dset, [1, 1, 1]);

        let m = out_mem.map().unwrap();
        Some(
            m.as_slice()[..cells as usize * 4]
                .chunks_exact(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect(),
        )
    }

    /// A dispatch over several 32-bit buffers (bindings `0..n`) of any lengths, with the params block after them.
    /// Every buffer is allocated at the longest length, the tail filled with [`SENTINEL`]; the whole
    /// allocations are returned, so a write past a buffer's own data is visible to the caller.
    pub fn run_buffers(
        &self,
        name: &str,
        words: &[u32],
        buffers: &[Vec<u32>],
        groups: [u32; 3],
        params: &[u8],
    ) -> Vec<Vec<u32>> {
        let device = &self.device;
        // One spare cell at least, so even the longest buffer has a guard word.
        let cells = buffers.iter().map(Vec::len).max().expect("a buffer") + 1;
        let bytes = (cells * 4) as u64;
        let mut held: Vec<_> = buffers
            .iter()
            .map(|data| {
                let (buf, mut mem) =
                    host_buffer(device, &self.physical, bytes, BufferUsage::STORAGE_BUFFER);
                let mut all = data.clone();
                all.resize(cells, SENTINEL);
                write_words(&mut mem, &all);
                (buf, mem)
            })
            .collect();
        let (pbuf, mut pmem) = host_buffer(
            device,
            &self.physical,
            params.len() as u64,
            BufferUsage::UNIFORM_BUFFER,
        );
        write_bytes(&mut pmem, params);
        {
            let bufs: Vec<&Buffer> = held.iter().map(|(b, _)| b).collect();
            let (set_layout, _pool, dset) =
                self.bind(&bufs, bytes, Some((&pbuf, params.len() as u64)));
            let layout = PipelineLayout::new(device, &[&set_layout]).unwrap();
            let shader = ShaderModule::from_spirv(device, words).unwrap();
            let pipeline = ComputePipeline::new(device, &layout, &shader, name).unwrap();
            self.dispatch(&pipeline, &layout, &dset, groups);
        }
        held.iter_mut()
            .map(|(_, mem)| {
                let m = mem.map().unwrap();
                m.as_slice()[..cells * 4]
                    .chunks_exact(4)
                    .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                    .collect()
            })
            .collect()
    }
}
