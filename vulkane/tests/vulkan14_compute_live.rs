// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 4 (#101): the Vulkan 1.4 compute commands `vkCmdBindDescriptorSets2` and `vkCmdPushConstants2`, through the
//! generated typed wrappers (`CommandBufferRecordingSafeExt`), on a device created with `maintenance6`.
//!
//! The shader writes `i + add` over 64 cells. The dispatch pushes `add` with the 1.4 command; the control run pushes a
//! different value, so the output shows that the pushed bytes are what the shader read.

use std::process::Command;

use vulkane::raw::bindings::{VkBindDescriptorSetsInfo, VkPushConstantsInfo, VkStructureType};
use vulkane::safe::{
    AccessFlags, ApiVersion, Buffer, BufferCreateInfo, BufferUsage, CommandBufferRecordingSafeExt,
    ComputePipeline, DescriptorPool, DescriptorPoolSize, DescriptorSetLayout,
    DescriptorSetLayoutBinding, DescriptorType, DeviceFeatures, DeviceMemory, MemoryPropertyFlags,
    PipelineLayout, PipelineStage, PushConstantRange, ShaderModule, ShaderStageFlags,
};
use vulkane_test_support::common;

const SHADER: &str = "#version 450
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) buffer Out { uint v[]; };
layout(push_constant) uniform P { uint add; };
void main() { v[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x + add; }
";

const BYTES: u64 = 64 * 4;

/// `None` when `glslangValidator` is absent (a failure under `VULKANE_REQUIRE_GLSLANG`).
fn spirv() -> Option<Vec<u8>> {
    let dir = tempfile::tempdir().unwrap();
    let (src, spv) = (dir.path().join("k.comp"), dir.path().join("k.spv"));
    std::fs::write(&src, SHADER).unwrap();
    let out = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.1", "-o"])
        .arg(&spv)
        .arg(&src)
        .output();
    let out = match out {
        Ok(o) => o,
        Err(e) => {
            assert!(
                std::env::var_os("VULKANE_REQUIRE_GLSLANG").is_none(),
                "VULKANE_REQUIRE_GLSLANG is set but `glslangValidator` could not be run: {e}"
            );
            return None;
        }
    };
    assert!(out.status.success(), "glslangValidator: {out:?}");
    Some(std::fs::read(&spv).unwrap())
}

#[test]
fn bind_descriptor_sets2_and_push_constants2_reach_the_shader() {
    let (_instance, devices) =
        match common::instance_and_devices("vulkane-vulkan14", ApiVersion::V1_4) {
            Ok(v) => v,
            Err(cause) => return common::skip(cause),
        };
    let (physical, qf) = match common::first_compute(devices) {
        Ok(v) => v,
        Err(cause) => return common::skip(cause),
    };
    let api = physical.properties().api_version();
    if (api.major(), api.minor()) < (1, 4) {
        return common::skipped_unsupported(&format!(
            "a Vulkan 1.4 device (this one reports {}.{})",
            api.major(),
            api.minor()
        ));
    }
    let features = DeviceFeatures::new().with_maintenance6();
    let device =
        match common::create_device_with(&physical, qf, Some((&features, "maintenance6")), None) {
            Ok(d) => d,
            Err(cause) => return common::skip(cause),
        };
    let Some(spv) = spirv() else {
        return common::skipped_unsupported("glslangValidator on PATH");
    };
    let queue = device.get_queue(qf, 0);

    let buffer = Buffer::new(
        &device,
        BufferCreateInfo {
            size: BYTES,
            usage: BufferUsage::STORAGE_BUFFER,
        },
    )
    .unwrap();
    let req = buffer.memory_requirements();
    let memory_type = physical
        .find_memory_type(
            req.memory_type_bits,
            MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
    let mut memory = DeviceMemory::allocate(&device, req.size, memory_type).unwrap();
    buffer.bind_memory(&memory, 0).unwrap();

    let set_layout = DescriptorSetLayout::new(
        &device,
        &[DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        }],
    )
    .unwrap();
    let pool = DescriptorPool::new(
        &device,
        1,
        &[DescriptorPoolSize {
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
        }],
    )
    .unwrap();
    let set = pool.allocate(&set_layout).unwrap();
    set.write_buffer(0, DescriptorType::STORAGE_BUFFER, &buffer, 0, BYTES);
    let layout = PipelineLayout::with_push_constants(
        &device,
        &[&set_layout],
        &[PushConstantRange {
            stage_flags: ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 4,
        }],
    )
    .unwrap();
    let shader = ShaderModule::from_spirv_bytes(&device, &spv).unwrap();
    let pipeline = ComputePipeline::new(&device, &layout, &shader, "main").unwrap();

    for add in [1000u32, 7] {
        let sets = [set.raw()];
        queue
            .one_shot(&device, qf, |rec| {
                rec.bind_compute_pipeline(&pipeline);
                rec.cmd_bind_descriptor_sets2(&VkBindDescriptorSetsInfo {
                    sType: VkStructureType::STRUCTURE_TYPE_BIND_DESCRIPTOR_SETS_INFO,
                    stageFlags: ShaderStageFlags::COMPUTE.0,
                    layout: layout.raw(),
                    descriptorSetCount: 1,
                    pDescriptorSets: sets.as_ptr(),
                    ..Default::default()
                });
                rec.cmd_push_constants2(&VkPushConstantsInfo {
                    sType: VkStructureType::STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
                    layout: layout.raw(),
                    stageFlags: ShaderStageFlags::COMPUTE.0,
                    size: 4,
                    pValues: (&raw const add).cast(),
                    ..Default::default()
                });
                rec.dispatch(1, 1, 1);
                rec.memory_barrier(
                    PipelineStage::COMPUTE_SHADER,
                    PipelineStage::HOST,
                    AccessFlags::SHADER_WRITE,
                    AccessFlags::HOST_READ,
                );
                Ok(())
            })
            .unwrap();
        let mapped = memory.map().unwrap();
        let got: Vec<u32> = mapped.as_slice()[..BYTES as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        let want: Vec<u32> = (0..64).map(|i| i + add).collect();
        assert_eq!(got, want, "add = {add}");
    }
    eprintln!(
        "RAN: vulkan14 compute commands on {}",
        physical.properties().device_name()
    );
}
