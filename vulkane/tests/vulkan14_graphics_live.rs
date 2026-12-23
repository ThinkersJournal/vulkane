// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 4 (#101): the Vulkan 1.4 graphics commands, through the generated typed wrappers
//! (`CommandBufferRecordingSafeExt`). Each test draws into 64x64 images with dynamic rendering and reads the pixels back.

use std::ffi::c_void;
use std::process::Command;

use vulkane::raw::bindings::*;
use vulkane::safe::{
    AccessFlags, ApiVersion, AttachmentLoadOp, AttachmentStoreOp, Buffer, BufferCreateInfo,
    BufferImageCopy, BufferUsage, ClearValue, CommandBufferRecording,
    CommandBufferRecordingSafeExt, DescriptorPool, DescriptorPoolSize, DescriptorSet,
    DescriptorSetLayout, DescriptorSetLayoutBinding, DescriptorType, Device, DeviceFeatures,
    DeviceMemory, Format, Image, Image2dCreateInfo, ImageBarrier, ImageLayout, ImageUsage,
    ImageView, MemoryPropertyFlags, PhysicalDevice, PipelineLayout, PipelineStage, QueueFlags,
    RenderingAttachment, RenderingInfo, ShaderModule, ShaderStageFlags,
};
use vulkane_test_support::common;

const SIDE: u32 = 64;
const FORMAT: VkFormat = VkFormat::FORMAT_R8G8B8A8_UNORM;
const BLACK: [u8; 4] = [0, 0, 0, 255];
const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];

/// Vertices 0..3 are a triangle in the left half, 3..6 the same triangle in the right half.
const TRIANGLES: &str = "#version 450
void main() {
    vec2 p[3] = vec2[](vec2(-0.9, -0.9), vec2(-0.1, -0.9), vec2(-0.5, 0.9));
    vec2 v = p[gl_VertexIndex % 3];
    if (gl_VertexIndex >= 3) v.x += 1.0;
    gl_Position = vec4(v, 0.0, 1.0);
}
";

/// A horizontal line through the centres of pixel row 32, from the left edge to the right edge.
const LINE: &str = "#version 450
void main() {
    float x = gl_VertexIndex == 0 ? -1.0 : 1.0;
    gl_Position = vec4(x, 32.5 / 32.0 - 1.0, 0.0, 1.0);
}
";

const RED_AT_0: &str = "#version 450
layout(location = 0) out vec4 first;
void main() { first = vec4(1, 0, 0, 1); }
";

const RED_AT_0_GREEN_AT_1: &str = "#version 450
layout(location = 0) out vec4 first;
layout(location = 1) out vec4 second;
void main() { first = vec4(1, 0, 0, 1); second = vec4(0, 1, 0, 1); }
";

const COPY_INPUT_0: &str = "#version 450
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput source;
layout(location = 0) out vec4 first;
void main() { first = subpassLoad(source); }
";

/// `None` when `glslangValidator` is absent (a failure under `VULKANE_REQUIRE_GLSLANG`).
fn spirv(stage: &str, source: &str) -> Option<Vec<u8>> {
    let dir = tempfile::tempdir().unwrap();
    let (src, spv) = (dir.path().join("k.glsl"), dir.path().join("k.spv"));
    std::fs::write(&src, source).unwrap();
    let out = Command::new("glslangValidator")
        .args(["-V", "--target-env", "vulkan1.1", "-S", stage, "-o"])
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

struct Gpu {
    // Dropped in this order: the device before the instance.
    device: Device,
    physical: PhysicalDevice,
    qf: u32,
    _instance: vulkane::safe::Instance,
}

/// A 1.4 device with a graphics queue and the given features, or `None` after reporting why the test did not run.
fn gpu(features: &DeviceFeatures, label: &str) -> Option<Gpu> {
    let (instance, devices) =
        match common::instance_and_devices("vulkane-vulkan14-graphics", ApiVersion::V1_4) {
            Ok(v) => v,
            Err(cause) => {
                common::skip(cause);
                return None;
            }
        };
    let (physical, qf) = match common::first_compute(devices) {
        Ok(v) => v,
        Err(cause) => {
            common::skip(cause);
            return None;
        }
    };
    let api = physical.properties().api_version();
    if (api.major(), api.minor()) < (1, 4) {
        common::skipped_unsupported("a Vulkan 1.4 device");
        return None;
    }
    if !physical.queue_family_properties()[qf as usize]
        .queue_flags()
        .contains(QueueFlags::GRAPHICS)
    {
        common::skipped_unsupported("a queue family with graphics and compute");
        return None;
    }
    match common::create_device_with(&physical, qf, Some((features, label)), None) {
        Ok(device) => Some(Gpu {
            device,
            physical,
            qf,
            _instance: instance,
        }),
        Err(cause) => {
            common::skip(cause);
            None
        }
    }
}

/// A dynamic-rendering pipeline, destroyed on drop.
struct Pipeline<'a> {
    device: &'a Device,
    handle: VkPipeline,
}

impl Drop for Pipeline<'_> {
    fn drop(&mut self) {
        let destroy = self.device.dispatch().vkDestroyPipeline.unwrap();
        // SAFETY: every submission that used the pipeline has completed.
        unsafe { destroy(self.device.raw(), self.handle, std::ptr::null()) };
    }
}

struct PipelineSpec<'a> {
    vertex: &'a ShaderModule,
    fragment: &'a ShaderModule,
    lines: bool,
    /// Bresenham lines with the stipple pattern left to `vkCmdSetLineStipple`.
    stippled: bool,
    attachments: u32,
    /// `pColorAttachmentLocations`, one per attachment.
    locations: Option<&'a [u32]>,
    /// `pColorAttachmentInputIndices`, one per attachment.
    input_indices: Option<&'a [u32]>,
}

fn pipeline<'a>(device: &'a Device, layout: &PipelineLayout, spec: &PipelineSpec) -> Pipeline<'a> {
    let stage = |bit, module: &ShaderModule| VkPipelineShaderStageCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        stage: bit,
        module: module.raw(),
        pName: c"main".as_ptr(),
        ..Default::default()
    };
    let stages = [
        stage(SHADER_STAGE_VERTEX_BIT, spec.vertex),
        stage(SHADER_STAGE_FRAGMENT_BIT, spec.fragment),
    ];
    let vertex_input = VkPipelineVertexInputStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        ..Default::default()
    };
    let input_assembly = VkPipelineInputAssemblyStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        topology: if spec.lines {
            VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_LINE_LIST
        } else {
            VkPrimitiveTopology::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
        },
        ..Default::default()
    };
    let viewport = VkViewport {
        x: 0.0,
        y: 0.0,
        width: SIDE as f32,
        height: SIDE as f32,
        minDepth: 0.0,
        maxDepth: 1.0,
    };
    let scissor = whole_area();
    let viewport_state = VkPipelineViewportStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        viewportCount: 1,
        pViewports: &viewport,
        scissorCount: 1,
        pScissors: &scissor,
        ..Default::default()
    };
    let line_state = VkPipelineRasterizationLineStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO,
        pNext: std::ptr::null(),
        lineRasterizationMode: VkLineRasterizationMode::LINE_RASTERIZATION_MODE_BRESENHAM,
        stippledLineEnable: 1,
        lineStippleFactor: 1,
        lineStipplePattern: 0xFFFF,
    };
    let raster = VkPipelineRasterizationStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        pNext: if spec.stippled {
            (&raw const line_state).cast()
        } else {
            std::ptr::null()
        },
        polygonMode: VkPolygonMode::POLYGON_MODE_FILL,
        lineWidth: 1.0,
        ..Default::default()
    };
    let multisample = VkPipelineMultisampleStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        rasterizationSamples: SAMPLE_COUNT_1_BIT,
        ..Default::default()
    };
    let blend_attachments = vec![
        VkPipelineColorBlendAttachmentState {
            colorWriteMask: 0xF,
            ..Default::default()
        };
        spec.attachments as usize
    ];
    let blend = VkPipelineColorBlendStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        attachmentCount: spec.attachments,
        pAttachments: blend_attachments.as_ptr(),
        ..Default::default()
    };
    let dynamic = [VkDynamicState::DYNAMIC_STATE_LINE_STIPPLE];
    let dynamic_state = VkPipelineDynamicStateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        dynamicStateCount: u32::from(spec.stippled),
        pDynamicStates: dynamic.as_ptr(),
        ..Default::default()
    };
    let input_info = spec.input_indices.map(input_index_info);
    let mut location_info = spec.locations.map(location_info);
    if let (Some(l), Some(i)) = (location_info.as_mut(), input_info.as_ref()) {
        l.pNext = std::ptr::from_ref(i).cast();
    }
    let formats = vec![FORMAT; spec.attachments as usize];
    let rendering = VkPipelineRenderingCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        pNext: location_info
            .as_ref()
            .map_or(std::ptr::null(), |l| std::ptr::from_ref(l).cast()),
        viewMask: 0,
        colorAttachmentCount: spec.attachments,
        pColorAttachmentFormats: formats.as_ptr(),
        depthAttachmentFormat: VkFormat::FORMAT_UNDEFINED,
        stencilAttachmentFormat: VkFormat::FORMAT_UNDEFINED,
    };
    let info = VkGraphicsPipelineCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        pNext: (&raw const rendering).cast::<c_void>(),
        stageCount: 2,
        pStages: stages.as_ptr(),
        pVertexInputState: &vertex_input,
        pInputAssemblyState: &input_assembly,
        pViewportState: &viewport_state,
        pRasterizationState: &raster,
        pMultisampleState: &multisample,
        pColorBlendState: &blend,
        pDynamicState: &dynamic_state,
        layout: layout.raw(),
        basePipelineIndex: -1,
        ..Default::default()
    };
    let create = device.dispatch().vkCreateGraphicsPipelines.unwrap();
    let mut handle: VkPipeline = 0;
    // SAFETY: every pointer in `info` is to a local that outlives the call.
    let result = unsafe { create(device.raw(), 0, 1, &info, std::ptr::null(), &mut handle) };
    assert_eq!(result, VkResult::SUCCESS);
    Pipeline { device, handle }
}

fn whole_area() -> VkRect2D {
    VkRect2D {
        offset: VkOffset2D { x: 0, y: 0 },
        extent: VkExtent2D {
            width: SIDE,
            height: SIDE,
        },
    }
}

fn location_info(locations: &[u32]) -> VkRenderingAttachmentLocationInfo {
    VkRenderingAttachmentLocationInfo {
        sType: VkStructureType::STRUCTURE_TYPE_RENDERING_ATTACHMENT_LOCATION_INFO,
        pNext: std::ptr::null(),
        colorAttachmentCount: locations.len() as u32,
        pColorAttachmentLocations: locations.as_ptr(),
    }
}

fn input_index_info(indices: &[u32]) -> VkRenderingInputAttachmentIndexInfo {
    VkRenderingInputAttachmentIndexInfo {
        sType: VkStructureType::STRUCTURE_TYPE_RENDERING_INPUT_ATTACHMENT_INDEX_INFO,
        colorAttachmentCount: indices.len() as u32,
        pColorAttachmentInputIndices: indices.as_ptr(),
        ..Default::default()
    }
}

fn bind(rec: &mut CommandBufferRecording<'_>, pipeline: &Pipeline) {
    rec.cmd_bind_pipeline(
        VkPipelineBindPoint::PIPELINE_BIND_POINT_GRAPHICS,
        pipeline.handle,
    );
}

fn host_buffer(gpu: &Gpu, size: u64, usage: BufferUsage) -> (Buffer, DeviceMemory) {
    let buffer = Buffer::new(&gpu.device, BufferCreateInfo { size, usage }).unwrap();
    let req = buffer.memory_requirements();
    let memory_type = gpu
        .physical
        .find_memory_type(
            req.memory_type_bits,
            MemoryPropertyFlags::HOST_VISIBLE | MemoryPropertyFlags::HOST_COHERENT,
        )
        .unwrap();
    let memory = DeviceMemory::allocate(&gpu.device, req.size, memory_type).unwrap();
    buffer.bind_memory(&memory, 0).unwrap();
    (buffer, memory)
}

/// Clears `attachments` images to black, records `draw` inside a rendering scope over them, and returns each image's
/// texels.
fn render(
    gpu: &Gpu,
    attachments: usize,
    draw: impl FnOnce(&mut CommandBufferRecording<'_>),
) -> Vec<Vec<[u8; 4]>> {
    render_with(gpu, attachments, 0, |rec, _| draw(rec))
}

/// [`render`] with extra image usage, and the attachments' views handed to `draw`.
fn render_with(
    gpu: &Gpu,
    attachments: usize,
    extra_usage: u32,
    draw: impl FnOnce(&mut CommandBufferRecording<'_>, &[&ImageView]),
) -> Vec<Vec<[u8; 4]>> {
    const BYTES: u64 = (SIDE * SIDE * 4) as u64;
    let images: Vec<(Image, DeviceMemory, ImageView)> = (0..attachments)
        .map(|_| {
            Image::new_2d_bound(
                &gpu.device,
                &gpu.physical,
                Image2dCreateInfo {
                    format: Format(FORMAT),
                    width: SIDE,
                    height: SIDE,
                    usage: ImageUsage(
                        IMAGE_USAGE_COLOR_ATTACHMENT_BIT
                            | IMAGE_USAGE_TRANSFER_SRC_BIT
                            | extra_usage,
                    ),
                },
                MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .unwrap()
        })
        .collect();
    let mut buffers: Vec<(Buffer, DeviceMemory)> = (0..attachments)
        .map(|_| host_buffer(gpu, BYTES, BufferUsage::TRANSFER_DST))
        .collect();
    let targets: Vec<RenderingAttachment> = images
        .iter()
        .map(|(_, _, view)| RenderingAttachment {
            view,
            layout: ImageLayout::GENERAL,
            load_op: AttachmentLoadOp::CLEAR,
            store_op: AttachmentStoreOp::STORE,
            clear_value: Some(ClearValue::Color([0.0, 0.0, 0.0, 1.0])),
        })
        .collect();
    gpu.device
        .get_queue(gpu.qf, 0)
        .one_shot(&gpu.device, gpu.qf, |rec| {
            for (image, _, _) in &images {
                rec.sync().image_barrier(
                    PipelineStage::TOP_OF_PIPE,
                    PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                    ImageBarrier::color(
                        image,
                        ImageLayout::UNDEFINED,
                        ImageLayout::GENERAL,
                        AccessFlags::NONE,
                        AccessFlags::COLOR_ATTACHMENT_WRITE,
                    ),
                );
            }
            rec.render().begin_rendering(RenderingInfo {
                render_area: whole_area(),
                layer_count: 1,
                view_mask: 0,
                color_attachments: &targets,
                depth_attachment: None,
                stencil_attachment: None,
            })?;
            let views: Vec<&ImageView> = images.iter().map(|(_, _, view)| view).collect();
            draw(rec, &views);
            rec.render().end_rendering()?;
            for ((image, _, _), (buffer, _)) in images.iter().zip(&buffers) {
                rec.sync().image_barrier(
                    PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                    PipelineStage::TRANSFER,
                    ImageBarrier::color(
                        image,
                        ImageLayout::GENERAL,
                        ImageLayout::GENERAL,
                        AccessFlags::COLOR_ATTACHMENT_WRITE,
                        AccessFlags::TRANSFER_READ,
                    ),
                );
                rec.transfer().copy_image_to_buffer(
                    image,
                    ImageLayout::GENERAL,
                    buffer,
                    &[BufferImageCopy::full_2d(SIDE, SIDE)],
                );
            }
            rec.sync().memory_barrier(
                PipelineStage::TRANSFER,
                PipelineStage::HOST,
                AccessFlags::TRANSFER_WRITE,
                AccessFlags::HOST_READ,
            );
            Ok(())
        })
        .unwrap();
    buffers
        .iter_mut()
        .map(|(_, memory)| {
            memory.map().unwrap().as_slice()[..BYTES as usize]
                .as_chunks::<4>()
                .0
                .to_vec()
        })
        .collect()
}

fn texel(image: &[[u8; 4]], x: u32, y: u32) -> [u8; 4] {
    image[(y * SIDE + x) as usize]
}

#[test]
fn bind_index_buffer2_draws_the_indices_at_its_offset() {
    let features = DeviceFeatures::new()
        .with_dynamic_rendering()
        .with_maintenance5();
    let Some(gpu) = gpu(&features, "maintenance5") else {
        return;
    };
    let (Some(vs), Some(fs)) = (spirv("vert", TRIANGLES), spirv("frag", RED_AT_0)) else {
        return common::skipped_unsupported("glslangValidator on PATH");
    };
    let vs = ShaderModule::from_spirv_bytes(&gpu.device, &vs).unwrap();
    let fs = ShaderModule::from_spirv_bytes(&gpu.device, &fs).unwrap();
    let layout = PipelineLayout::new(&gpu.device, &[]).unwrap();
    let pipeline = pipeline(
        &gpu.device,
        &layout,
        &PipelineSpec {
            vertex: &vs,
            fragment: &fs,
            lines: false,
            stippled: false,
            attachments: 1,
            locations: None,
            input_indices: None,
        },
    );
    let (indices, mut memory) = host_buffer(&gpu, 12, BufferUsage::INDEX_BUFFER);
    {
        let mut mapped = memory.map().unwrap();
        for (i, two) in mapped.as_slice_mut()[..12]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            *two = (i as u16).to_le_bytes();
        }
    }
    // The first three indices are the left triangle and the last three the right one.
    for (offset, left, right) in [(0, RED, BLACK), (6, BLACK, RED)] {
        let images = render(&gpu, 1, |rec| {
            bind(rec, &pipeline);
            rec.cmd_bind_index_buffer2(indices.raw(), offset, 6, VkIndexType::INDEX_TYPE_UINT16);
            rec.graphics().draw_indexed(3, 1, 0, 0, 0);
        });
        assert_eq!(texel(&images[0], 16, 32), left, "offset {offset}");
        assert_eq!(texel(&images[0], 48, 32), right, "offset {offset}");
    }
    eprintln!(
        "RAN: vkCmdBindIndexBuffer2 on {}",
        gpu.physical.properties().device_name()
    );
}

#[test]
fn set_line_stipple_leaves_gaps_in_a_line() {
    let features = DeviceFeatures::new()
        .with_dynamic_rendering()
        .with_bresenham_lines()
        .with_stippled_bresenham_lines();
    let Some(gpu) = gpu(&features, "stippledBresenhamLines") else {
        return;
    };
    let (Some(vs), Some(fs)) = (spirv("vert", LINE), spirv("frag", RED_AT_0)) else {
        return common::skipped_unsupported("glslangValidator on PATH");
    };
    let vs = ShaderModule::from_spirv_bytes(&gpu.device, &vs).unwrap();
    let fs = ShaderModule::from_spirv_bytes(&gpu.device, &fs).unwrap();
    let layout = PipelineLayout::new(&gpu.device, &[]).unwrap();
    let pipeline = pipeline(
        &gpu.device,
        &layout,
        &PipelineSpec {
            vertex: &vs,
            fragment: &fs,
            lines: true,
            stippled: true,
            attachments: 1,
            locations: None,
            input_indices: None,
        },
    );
    let row = |pattern: u16| {
        let images = render(&gpu, 1, |rec| {
            bind(rec, &pipeline);
            rec.cmd_set_line_stipple(1, pattern);
            rec.graphics().draw(2, 1, 0, 0);
        });
        (0..SIDE)
            .map(|x| texel(&images[0], x, 32) == RED)
            .collect::<Vec<bool>>()
    };
    // The end pixels are left out: which of them a line covers is the rasterizer's choice.
    let solid = row(0xFFFF);
    assert!(solid[1..63].iter().all(|&on| on), "{solid:?}");
    // Eight pixels on, eight off. The middle of each run, so the pattern's phase may be off by a pixel.
    let stippled = row(0x00FF);
    for (x, &on) in stippled.iter().enumerate().take(62).skip(2) {
        if (2..6).contains(&(x % 8)) {
            assert_eq!(on, (x / 8) % 2 == 0, "pixel {x}: {stippled:?}");
        }
    }
    eprintln!(
        "RAN: vkCmdSetLineStipple on {}",
        gpu.physical.properties().device_name()
    );
}

#[test]
fn rendering_attachment_locations_move_a_shader_output_to_another_attachment() {
    let features = DeviceFeatures::new()
        .with_dynamic_rendering()
        .with_dynamic_rendering_local_read();
    let Some(gpu) = gpu(&features, "dynamicRenderingLocalRead") else {
        return;
    };
    let (Some(vs), Some(fs)) = (spirv("vert", TRIANGLES), spirv("frag", RED_AT_0_GREEN_AT_1))
    else {
        return common::skipped_unsupported("glslangValidator on PATH");
    };
    let vs = ShaderModule::from_spirv_bytes(&gpu.device, &vs).unwrap();
    let fs = ShaderModule::from_spirv_bytes(&gpu.device, &fs).unwrap();
    let layout = PipelineLayout::new(&gpu.device, &[]).unwrap();
    for (locations, first, second) in [([0u32, 1], RED, GREEN), ([1, 0], GREEN, RED)] {
        let pipeline = pipeline(
            &gpu.device,
            &layout,
            &PipelineSpec {
                vertex: &vs,
                fragment: &fs,
                lines: false,
                stippled: false,
                attachments: 2,
                locations: Some(&locations),
                input_indices: None,
            },
        );
        let images = render(&gpu, 2, |rec| {
            bind(rec, &pipeline);
            rec.cmd_set_rendering_attachment_locations(&location_info(&locations));
            rec.graphics().draw(3, 1, 0, 0);
        });
        assert_eq!(texel(&images[0], 16, 32), first, "{locations:?}");
        assert_eq!(texel(&images[1], 16, 32), second, "{locations:?}");
    }
    eprintln!(
        "RAN: rendering attachment locations on {}",
        gpu.physical.properties().device_name()
    );
}

/// `vkUpdateDescriptorSets` for an input attachment, which `DescriptorSet` has no method for.
fn write_input_attachment(device: &Device, set: &DescriptorSet, view: &ImageView) {
    let image = VkDescriptorImageInfo {
        sampler: 0,
        imageView: view.raw(),
        imageLayout: ImageLayout::GENERAL.0,
    };
    let write = VkWriteDescriptorSet {
        sType: VkStructureType::STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        dstSet: set.raw(),
        dstBinding: 0,
        descriptorCount: 1,
        descriptorType: VkDescriptorType::DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
        pImageInfo: &image,
        ..Default::default()
    };
    let update = device.dispatch().vkUpdateDescriptorSets.unwrap();
    // SAFETY: the set and view are live, and no command buffer that binds the set has been submitted.
    unsafe { update(device.raw(), 1, &write, 0, std::ptr::null()) };
}

/// Attachments 0 and 1 are drawn red and green, then a shader reads input attachment 0 into attachment 2, once under
/// the identity mapping and once with the two swapped. The descriptor changes with the mapping, as Vulkan requires.
///
/// This does not show that the driver acts on the mapping: on an NVIDIA RTX 4070 Laptop GPU a descriptor left on the
/// old image was still what the shader read, and the 1.4.350 validation layer did not report it (2026-12-09).
#[test]
fn a_shader_reads_an_input_attachment_under_identity_and_swapped_mappings() {
    let features = DeviceFeatures::new()
        .with_dynamic_rendering()
        .with_dynamic_rendering_local_read()
        .with_synchronization2();
    let Some(gpu) = gpu(&features, "dynamicRenderingLocalRead") else {
        return;
    };
    let (Some(vs), Some(write_fs), Some(read_fs)) = (
        spirv("vert", TRIANGLES),
        spirv("frag", RED_AT_0_GREEN_AT_1),
        spirv("frag", COPY_INPUT_0),
    ) else {
        return common::skipped_unsupported("glslangValidator on PATH");
    };
    let vs = ShaderModule::from_spirv_bytes(&gpu.device, &vs).unwrap();
    let write_fs = ShaderModule::from_spirv_bytes(&gpu.device, &write_fs).unwrap();
    let read_fs = ShaderModule::from_spirv_bytes(&gpu.device, &read_fs).unwrap();
    let kind = DescriptorType(VkDescriptorType::DESCRIPTOR_TYPE_INPUT_ATTACHMENT);
    let set_layout = DescriptorSetLayout::new(
        &gpu.device,
        &[DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: kind,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::FRAGMENT,
        }],
    )
    .unwrap();
    let layout = PipelineLayout::new(&gpu.device, &[&set_layout]).unwrap();
    const UNUSED: u32 = u32::MAX;
    for (indices, read, expected) in [([0, 1, UNUSED], 0, RED), ([1, 0, UNUSED], 1, GREEN)] {
        let (write_locations, read_locations) = ([0, 1, UNUSED], [UNUSED, UNUSED, 0]);
        let make = |fragment, locations| {
            pipeline(
                &gpu.device,
                &layout,
                &PipelineSpec {
                    vertex: &vs,
                    fragment,
                    lines: false,
                    stippled: false,
                    attachments: 3,
                    locations: Some(locations),
                    input_indices: Some(&indices),
                },
            )
        };
        let writer = make(&write_fs, &write_locations);
        let reader = make(&read_fs, &read_locations);
        let pool = DescriptorPool::new(
            &gpu.device,
            1,
            &[DescriptorPoolSize {
                descriptor_type: kind,
                descriptor_count: 1,
            }],
        )
        .unwrap();
        let set = pool.allocate(&set_layout).unwrap();
        let images = render_with(&gpu, 3, IMAGE_USAGE_INPUT_ATTACHMENT_BIT, |rec, views| {
            write_input_attachment(&gpu.device, &set, views[read]);
            rec.cmd_set_rendering_input_attachment_indices(&input_index_info(&indices));
            bind(rec, &writer);
            rec.cmd_set_rendering_attachment_locations(&location_info(&write_locations));
            rec.graphics().draw(3, 1, 0, 0);
            let barrier = VkMemoryBarrier2 {
                sType: VkStructureType::STRUCTURE_TYPE_MEMORY_BARRIER_2,
                srcStageMask: PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                srcAccessMask: ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                dstStageMask: PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                dstAccessMask: ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
                ..Default::default()
            };
            rec.cmd_pipeline_barrier2(&VkDependencyInfo {
                sType: VkStructureType::STRUCTURE_TYPE_DEPENDENCY_INFO,
                dependencyFlags: DEPENDENCY_BY_REGION_BIT,
                memoryBarrierCount: 1,
                pMemoryBarriers: &barrier,
                ..Default::default()
            });
            bind(rec, &reader);
            rec.cmd_set_rendering_attachment_locations(&location_info(&read_locations));
            rec.graphics()
                .bind_graphics_descriptor_sets(&layout, 0, &[&set]);
            rec.graphics().draw(3, 1, 0, 0);
        });
        assert_eq!(texel(&images[0], 16, 32), RED, "{indices:?}");
        assert_eq!(texel(&images[1], 16, 32), GREEN, "{indices:?}");
        assert_eq!(texel(&images[2], 16, 32), expected, "{indices:?}");
    }
    eprintln!(
        "RAN: vkCmdSetRenderingInputAttachmentIndices on {}",
        gpu.physical.properties().device_name()
    );
}
