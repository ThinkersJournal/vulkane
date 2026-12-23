// SPDX-License-Identifier: MIT OR Apache-2.0
//! ROADMAP row 4 (#101): the Vulkan 1.4 compute commands `vkCmdBindDescriptorSets2` and `vkCmdPushConstants2`, through the
//! generated typed wrappers (`CommandBufferRecordingSafeExt`), on a device created with `maintenance6`.
//!
//! The shader writes `i + add` over 64 cells. The dispatch pushes `add` with the 1.4 command; the control run pushes a
//! different value, so the output shows that the pushed bytes are what the shader read.

use std::process::Command;

use vulkane::raw::PNextChainable;
use vulkane::raw::bindings::*;
use vulkane::safe::{
    AccessFlags, ApiVersion, Buffer, BufferCreateInfo, BufferUsage, CommandBufferRecordingSafeExt,
    ComputePipeline, DescriptorPool, DescriptorPoolSize, DescriptorSetLayout,
    DescriptorSetLayoutBinding, DescriptorType, Device, DeviceCreateInfo, DeviceExt,
    DeviceFeatures, DeviceMemory, DeviceSafeExt, Error, Format, Image, Image2dCreateInfo,
    ImageUsage, MemoryPropertyFlags, PNextChain, PipelineLayout, PipelineStage, PushConstantRange,
    QueueCreateInfo, ShaderModule, ShaderStageFlags,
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
                rec.compute().bind_compute_pipeline(&pipeline);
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
                rec.compute().dispatch(1, 1, 1);
                rec.sync().memory_barrier(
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

/// A 1.4 device with the given features, or `None` after reporting why the test did not run.
fn device14(
    features: &DeviceFeatures,
    label: &str,
) -> Option<(
    vulkane::safe::Instance,
    vulkane::safe::PhysicalDevice,
    u32,
    vulkane::safe::Device,
)> {
    let (instance, devices) =
        match common::instance_and_devices("vulkane-vulkan14", ApiVersion::V1_4) {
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
    match common::create_device_with(&physical, qf, Some((features, label)), None) {
        Ok(device) => Some((instance, physical, qf, device)),
        Err(cause) => {
            common::skip(cause);
            None
        }
    }
}

#[test]
fn push_descriptor_set2_reaches_the_shader() {
    let features = DeviceFeatures::new()
        .with_maintenance6()
        .with_push_descriptor();
    let Some((_instance, physical, qf, device)) = device14(&features, "pushDescriptor") else {
        return;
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

    let set_layout = DescriptorSetLayout::new_push_descriptor(
        &device,
        &[DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        }],
    )
    .unwrap();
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

    let add = 31u32;
    let info = VkDescriptorBufferInfo {
        buffer: buffer.raw(),
        offset: 0,
        range: BYTES,
    };
    let write = VkWriteDescriptorSet {
        sType: VkStructureType::STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        descriptorCount: 1,
        descriptorType: DescriptorType::STORAGE_BUFFER.0,
        pBufferInfo: &info,
        ..Default::default()
    };
    queue
        .one_shot(&device, qf, |rec| {
            rec.compute().bind_compute_pipeline(&pipeline);
            rec.cmd_push_descriptor_set2(&VkPushDescriptorSetInfo {
                sType: VkStructureType::STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_INFO,
                stageFlags: ShaderStageFlags::COMPUTE.0,
                layout: layout.raw(),
                descriptorWriteCount: 1,
                pDescriptorWrites: &write,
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
            rec.compute().dispatch(1, 1, 1);
            rec.sync().memory_barrier(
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
    assert_eq!(got, (0..64).map(|i| i + add).collect::<Vec<u32>>());
    eprintln!(
        "RAN: vkCmdPushDescriptorSet2 on {}",
        physical.properties().device_name()
    );
}

#[test]
fn maintenance5_device_reports_an_image_layout_without_an_image() {
    let features = DeviceFeatures::new().with_maintenance5();
    let Some((_instance, physical, _qf, device)) = device14(&features, "maintenance5") else {
        return;
    };
    let image = VkImageCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        imageType: VkImageType::IMAGE_TYPE_2D,
        format: VkFormat::FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: 64,
            height: 32,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: SAMPLE_COUNT_1_BIT,
        tiling: VkImageTiling::IMAGE_TILING_LINEAR,
        usage: IMAGE_USAGE_TRANSFER_SRC_BIT,
        ..Default::default()
    };
    let subresource = VkImageSubresource2 {
        sType: VkStructureType::STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2,
        pNext: std::ptr::null_mut(),
        imageSubresource: VkImageSubresource {
            aspectMask: IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            arrayLayer: 0,
        },
    };
    let out = device.get_device_image_subresource_layout(&VkDeviceImageSubresourceInfo {
        sType: VkStructureType::STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO,
        pCreateInfo: &image,
        pSubresource: &subresource,
        ..Default::default()
    });
    // The wrapper hands the driver a structure that already names itself.
    assert_eq!(
        out.sType,
        VkStructureType::STRUCTURE_TYPE_SUBRESOURCE_LAYOUT_2
    );
    let layout = out.subresourceLayout;
    assert!(layout.rowPitch >= 64 * 4, "rowPitch {}", layout.rowPitch);
    assert!(
        layout.size >= layout.rowPitch * 31 + 64 * 4,
        "size {}",
        layout.size
    );
    eprintln!(
        "RAN: maintenance5 image layout on {}",
        physical.properties().device_name()
    );
}

#[test]
fn map_range_sees_the_bytes_at_its_offset() {
    let Some((_instance, physical, _qf, device)) = device14(&DeviceFeatures::new(), "a 1.4 device")
    else {
        return;
    };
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
    let end = memory.size();
    for (offset, size) in [(0, 0), (end, 1), (1, end), (u64::MAX, 2)] {
        assert!(
            matches!(
                memory.map_range(offset, size),
                Err(Error::InvalidArgument(_))
            ),
            "{offset}+{size}"
        );
    }
    {
        let mut all = memory.map().unwrap();
        for (i, b) in all.as_slice_mut()[..256].iter_mut().enumerate() {
            *b = i as u8;
        }
    }
    {
        let mut part = memory.map_range(100, 8).unwrap();
        assert_eq!(part.as_slice(), [100, 101, 102, 103, 104, 105, 106, 107]);
        part.as_slice_mut()[0] = 200;
    }
    assert_eq!(memory.map().unwrap().as_slice()[99..102], [99, 200, 101]);
    eprintln!(
        "RAN: vkMapMemory2 on {}",
        physical.properties().device_name()
    );
}

#[test]
fn host_image_copy_round_trips_through_two_images() {
    let features = DeviceFeatures::new().with_host_image_copy();
    let Some((_instance, physical, _qf, device)) = device14(&features, "hostImageCopy") else {
        return;
    };
    const W: u32 = 64;
    const H: u32 = 32;
    let layout = VkImageLayout::IMAGE_LAYOUT_GENERAL;
    let extent = VkExtent3D {
        width: W,
        height: H,
        depth: 1,
    };
    let origin = VkOffset3D { x: 0, y: 0, z: 0 };
    let layers = VkImageSubresourceLayers {
        aspectMask: IMAGE_ASPECT_COLOR_BIT,
        mipLevel: 0,
        baseArrayLayer: 0,
        layerCount: 1,
    };

    // The memory is bound to its image and has to live as long as it does.
    let make = || {
        let image = Image::new_2d(
            &device,
            Image2dCreateInfo {
                format: Format(VkFormat::FORMAT_R8G8B8A8_UNORM),
                width: W,
                height: H,
                usage: ImageUsage(IMAGE_USAGE_HOST_TRANSFER_BIT),
            },
        )
        .unwrap();
        let req = image.memory_requirements();
        let memory_type = physical
            .find_memory_type(req.memory_type_bits, MemoryPropertyFlags::DEVICE_LOCAL)
            .unwrap();
        let memory = DeviceMemory::allocate(&device, req.size, memory_type).unwrap();
        image.bind_memory(&memory, 0).unwrap();
        (image, memory)
    };
    let (first, _first_memory) = make();
    let (second, _second_memory) = make();

    let transitions = [first.raw(), second.raw()].map(|image| VkHostImageLayoutTransitionInfo {
        sType: VkStructureType::STRUCTURE_TYPE_HOST_IMAGE_LAYOUT_TRANSITION_INFO,
        image,
        oldLayout: VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
        newLayout: layout,
        subresourceRange: VkImageSubresourceRange {
            aspectMask: IMAGE_ASPECT_COLOR_BIT,
            baseMipLevel: 0,
            levelCount: 1,
            baseArrayLayer: 0,
            layerCount: 1,
        },
        ..Default::default()
    });
    device.transition_image_layout(&transitions).unwrap();

    let upload = |image: VkImage, texels: &[u8]| {
        let region = VkMemoryToImageCopy {
            sType: VkStructureType::STRUCTURE_TYPE_MEMORY_TO_IMAGE_COPY,
            pHostPointer: texels.as_ptr().cast(),
            imageSubresource: layers,
            imageOffset: origin,
            imageExtent: extent,
            ..Default::default()
        };
        device
            .copy_memory_to_image(&VkCopyMemoryToImageInfo {
                sType: VkStructureType::STRUCTURE_TYPE_COPY_MEMORY_TO_IMAGE_INFO,
                dstImage: image,
                dstImageLayout: layout,
                regionCount: 1,
                pRegions: &region,
                ..Default::default()
            })
            .unwrap();
    };
    let download = |image: VkImage| {
        let mut texels = vec![0u8; (W * H * 4) as usize];
        let region = VkImageToMemoryCopy {
            sType: VkStructureType::STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
            pHostPointer: texels.as_mut_ptr().cast(),
            imageSubresource: layers,
            imageOffset: origin,
            imageExtent: extent,
            ..Default::default()
        };
        device
            .copy_image_to_memory(&VkCopyImageToMemoryInfo {
                sType: VkStructureType::STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
                srcImage: image,
                srcImageLayout: layout,
                regionCount: 1,
                pRegions: &region,
                ..Default::default()
            })
            .unwrap();
        texels
    };

    // 251 is prime, so no two rows of the pattern line up.
    let wanted: Vec<u8> = (0..W * H * 4).map(|i| (i % 251) as u8).collect();
    let other = vec![0xEEu8; wanted.len()];
    upload(first.raw(), &wanted);
    upload(second.raw(), &other);
    assert_eq!(download(first.raw()), wanted);
    // Control: the second image holds something else until the copy.
    assert_eq!(download(second.raw()), other);

    let region = VkImageCopy2 {
        sType: VkStructureType::STRUCTURE_TYPE_IMAGE_COPY_2,
        srcSubresource: layers,
        srcOffset: origin,
        dstSubresource: layers,
        dstOffset: origin,
        extent,
        ..Default::default()
    };
    device
        .copy_image_to_image(&VkCopyImageToImageInfo {
            sType: VkStructureType::STRUCTURE_TYPE_COPY_IMAGE_TO_IMAGE_INFO,
            srcImage: first.raw(),
            srcImageLayout: layout,
            dstImage: second.raw(),
            dstImageLayout: layout,
            regionCount: 1,
            pRegions: &region,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(download(second.raw()), wanted);
    eprintln!(
        "RAN: host image copy on {}",
        physical.properties().device_name()
    );
}

#[test]
fn push_descriptor_templates_reach_the_shader() {
    let features = DeviceFeatures::new()
        .with_maintenance6()
        .with_push_descriptor();
    let Some((_instance, physical, qf, device)) = device14(&features, "pushDescriptor") else {
        return;
    };
    let Some(spv) = spirv() else {
        return common::skipped_unsupported("glslangValidator on PATH");
    };
    let queue = device.get_queue(qf, 0);

    // One buffer per command, so each output is written by one of the two.
    let make = || {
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
        let memory = DeviceMemory::allocate(&device, req.size, memory_type).unwrap();
        buffer.bind_memory(&memory, 0).unwrap();
        (buffer, memory)
    };
    let (first, mut first_memory) = make();
    let (second, mut second_memory) = make();

    let set_layout = DescriptorSetLayout::new_push_descriptor(
        &device,
        &[DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: ShaderStageFlags::COMPUTE,
        }],
    )
    .unwrap();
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

    let entry = VkDescriptorUpdateTemplateEntry {
        dstBinding: 0,
        dstArrayElement: 0,
        descriptorCount: 1,
        descriptorType: DescriptorType::STORAGE_BUFFER.0,
        offset: 0,
        stride: size_of::<VkDescriptorBufferInfo>(),
    };
    let create_info = VkDescriptorUpdateTemplateCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_DESCRIPTOR_UPDATE_TEMPLATE_CREATE_INFO,
        descriptorUpdateEntryCount: 1,
        pDescriptorUpdateEntries: &entry,
        templateType:
            VkDescriptorUpdateTemplateType::DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS,
        pipelineBindPoint: VkPipelineBindPoint::PIPELINE_BIND_POINT_COMPUTE,
        pipelineLayout: layout.raw(),
        set: 0,
        ..Default::default()
    };
    let create = device.dispatch().vkCreateDescriptorUpdateTemplate.unwrap();
    let destroy = device.dispatch().vkDestroyDescriptorUpdateTemplate.unwrap();
    let mut template: VkDescriptorUpdateTemplate = 0;
    // SAFETY: the device is live and every pointer in `create_info` outlives the call.
    let result = unsafe { create(device.raw(), &create_info, std::ptr::null(), &mut template) };
    assert_eq!(result, VkResult::SUCCESS);

    let whole = |buffer: &Buffer| VkDescriptorBufferInfo {
        buffer: buffer.raw(),
        offset: 0,
        range: BYTES,
    };
    let (first_info, second_info) = (whole(&first), whole(&second));
    let (add_first, add_second) = (11u32, 5000u32);
    let push = |add: &u32| VkPushConstantsInfo {
        sType: VkStructureType::STRUCTURE_TYPE_PUSH_CONSTANTS_INFO,
        layout: layout.raw(),
        stageFlags: ShaderStageFlags::COMPUTE.0,
        size: 4,
        pValues: std::ptr::from_ref(add).cast(),
        ..Default::default()
    };
    queue
        .one_shot(&device, qf, |rec| {
            rec.compute().bind_compute_pipeline(&pipeline);
            // SAFETY: the template reads one `VkDescriptorBufferInfo` at offset 0.
            let data = unsafe { &*(&raw const first_info).cast::<std::ffi::c_void>() };
            rec.cmd_push_descriptor_set_with_template(template, layout.raw(), 0, data);
            rec.cmd_push_constants2(&push(&add_first));
            rec.compute().dispatch(1, 1, 1);
            rec.cmd_push_descriptor_set_with_template2(&VkPushDescriptorSetWithTemplateInfo {
                sType: VkStructureType::STRUCTURE_TYPE_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE_INFO,
                descriptorUpdateTemplate: template,
                layout: layout.raw(),
                set: 0,
                pData: (&raw const second_info).cast(),
                ..Default::default()
            });
            rec.cmd_push_constants2(&push(&add_second));
            rec.compute().dispatch(1, 1, 1);
            rec.sync().memory_barrier(
                PipelineStage::COMPUTE_SHADER,
                PipelineStage::HOST,
                AccessFlags::SHADER_WRITE,
                AccessFlags::HOST_READ,
            );
            Ok(())
        })
        .unwrap();
    // SAFETY: the one command buffer that used the template has completed.
    unsafe { destroy(device.raw(), template, std::ptr::null()) };

    for (memory, add) in [
        (&mut first_memory, add_first),
        (&mut second_memory, add_second),
    ] {
        let mapped = memory.map().unwrap();
        let got: Vec<u32> = mapped.as_slice()[..BYTES as usize]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert_eq!(got, (0..64).map(|i| i + add).collect::<Vec<u32>>());
    }
    eprintln!(
        "RAN: push descriptor templates on {}",
        physical.properties().device_name()
    );
}

#[test]
fn unmap_memory2_ends_a_mapping_made_by_map_memory2() {
    let Some((_instance, physical, _qf, device)) = device14(&DeviceFeatures::new(), "a 1.4 device")
    else {
        return;
    };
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
    let info = VkMemoryMapInfo {
        sType: VkStructureType::STRUCTURE_TYPE_MEMORY_MAP_INFO,
        memory: memory.raw(),
        offset: 0,
        size: BYTES,
        ..Default::default()
    };
    let mut data = std::ptr::null_mut();
    device.vk_map_memory2(&info, &mut data).unwrap();
    let data = std::ptr::NonNull::new(data.cast::<u8>()).expect("vkMapMemory2 returned null");
    // SAFETY: the mapping is `BYTES` long and nothing else refers to it.
    unsafe { data.write_bytes(0x5A, BYTES as usize) };
    device
        .unmap_memory2(&VkMemoryUnmapInfo {
            sType: VkStructureType::STRUCTURE_TYPE_MEMORY_UNMAP_INFO,
            memory: memory.raw(),
            ..Default::default()
        })
        .unwrap();
    // Mapping memory that is still mapped is invalid, so this second mapping relies on the unmap.
    assert_eq!(
        memory.map().unwrap().as_slice()[..BYTES as usize],
        [0x5A; BYTES as usize]
    );
    eprintln!(
        "RAN: vkUnmapMemory2 on {}",
        physical.properties().device_name()
    );
}

#[test]
fn an_image_reports_its_layout_and_a_rendering_area_its_granularity() {
    let features = DeviceFeatures::new().with_maintenance5();
    let Some((_instance, physical, _qf, device)) = device14(&features, "maintenance5") else {
        return;
    };
    let create_info = VkImageCreateInfo {
        sType: VkStructureType::STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        imageType: VkImageType::IMAGE_TYPE_2D,
        format: VkFormat::FORMAT_R8G8B8A8_UNORM,
        extent: VkExtent3D {
            width: 64,
            height: 32,
            depth: 1,
        },
        mipLevels: 1,
        arrayLayers: 1,
        samples: SAMPLE_COUNT_1_BIT,
        tiling: VkImageTiling::IMAGE_TILING_LINEAR,
        usage: IMAGE_USAGE_TRANSFER_SRC_BIT,
        ..Default::default()
    };
    let subresource = VkImageSubresource2 {
        sType: VkStructureType::STRUCTURE_TYPE_IMAGE_SUBRESOURCE_2,
        pNext: std::ptr::null_mut(),
        imageSubresource: VkImageSubresource {
            aspectMask: IMAGE_ASPECT_COLOR_BIT,
            mipLevel: 0,
            arrayLayer: 0,
        },
    };
    let create = device.dispatch().vkCreateImage.unwrap();
    let destroy = device.dispatch().vkDestroyImage.unwrap();
    let mut image: VkImage = 0;
    // SAFETY: the device is live and `create_info` outlives the call.
    let result = unsafe { create(device.raw(), &create_info, std::ptr::null(), &mut image) };
    assert_eq!(result, VkResult::SUCCESS);
    let of_image = device.get_image_subresource_layout2(image, &subresource);
    let without_image = device.get_device_image_subresource_layout(&VkDeviceImageSubresourceInfo {
        sType: VkStructureType::STRUCTURE_TYPE_DEVICE_IMAGE_SUBRESOURCE_INFO,
        pCreateInfo: &create_info,
        pSubresource: &subresource,
        ..Default::default()
    });
    // SAFETY: nothing was submitted that uses the image.
    unsafe { destroy(device.raw(), image, std::ptr::null()) };
    let (a, b) = (of_image.subresourceLayout, without_image.subresourceLayout);
    assert!(a.rowPitch >= 64 * 4, "rowPitch {}", a.rowPitch);
    // The same create info, asked with and without an image.
    assert_eq!(
        (a.offset, a.size, a.rowPitch),
        (b.offset, b.size, b.rowPitch)
    );

    let format = VkFormat::FORMAT_R8G8B8A8_UNORM;
    let granularity = device.get_rendering_area_granularity(&VkRenderingAreaInfo {
        sType: VkStructureType::STRUCTURE_TYPE_RENDERING_AREA_INFO,
        colorAttachmentCount: 1,
        pColorAttachmentFormats: &format,
        ..Default::default()
    });
    assert!(
        granularity.width >= 1 && granularity.height >= 1,
        "{}x{}",
        granularity.width,
        granularity.height
    );
    eprintln!(
        "RAN: image layout2 and rendering area granularity on {}",
        physical.properties().device_name()
    );
}

/// Each Vulkan 1.4 feature bit, alone: a device that reports it creates with it, and one that does not report it
/// refuses with `VK_ERROR_FEATURE_NOT_PRESENT`. Then one device with every reported bit.
#[test]
fn every_reported_vulkan14_feature_bit_can_be_enabled() {
    let Some((instance, physical, qf, _device)) = device14(&DeviceFeatures::new(), "Vulkan 1.4")
    else {
        return;
    };
    let mut chain = PNextChain::new();
    chain.push(VkPhysicalDeviceVulkan14Features::new_pnext());
    let mut features2 = VkPhysicalDeviceFeatures2 {
        sType: VkStructureType::STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        pNext: chain.head_mut().cast(),
        ..Default::default()
    };
    let get = instance.dispatch().vkGetPhysicalDeviceFeatures2.unwrap();
    // SAFETY: the handle is live, and `features2` and its chain outlive the call.
    unsafe { get(physical.raw(), &mut features2) };
    let v = chain.get::<VkPhysicalDeviceVulkan14Features>().unwrap();

    type Setter = fn(DeviceFeatures) -> DeviceFeatures;
    let bits: [(&str, VkBool32, Setter); 21] = [
        (
            "globalPriorityQuery",
            v.globalPriorityQuery,
            DeviceFeatures::with_global_priority_query,
        ),
        (
            "shaderSubgroupRotate",
            v.shaderSubgroupRotate,
            DeviceFeatures::with_shader_subgroup_rotate,
        ),
        (
            "shaderSubgroupRotateClustered",
            v.shaderSubgroupRotateClustered,
            DeviceFeatures::with_shader_subgroup_rotate_clustered,
        ),
        (
            "shaderFloatControls2",
            v.shaderFloatControls2,
            DeviceFeatures::with_shader_float_controls2,
        ),
        (
            "shaderExpectAssume",
            v.shaderExpectAssume,
            DeviceFeatures::with_shader_expect_assume,
        ),
        (
            "rectangularLines",
            v.rectangularLines,
            DeviceFeatures::with_rectangular_lines,
        ),
        (
            "bresenhamLines",
            v.bresenhamLines,
            DeviceFeatures::with_bresenham_lines,
        ),
        (
            "smoothLines",
            v.smoothLines,
            DeviceFeatures::with_smooth_lines,
        ),
        (
            "stippledRectangularLines",
            v.stippledRectangularLines,
            DeviceFeatures::with_stippled_rectangular_lines,
        ),
        (
            "stippledBresenhamLines",
            v.stippledBresenhamLines,
            DeviceFeatures::with_stippled_bresenham_lines,
        ),
        (
            "stippledSmoothLines",
            v.stippledSmoothLines,
            DeviceFeatures::with_stippled_smooth_lines,
        ),
        (
            "vertexAttributeInstanceRateDivisor",
            v.vertexAttributeInstanceRateDivisor,
            DeviceFeatures::with_vertex_attribute_instance_rate_divisor,
        ),
        (
            "vertexAttributeInstanceRateZeroDivisor",
            v.vertexAttributeInstanceRateZeroDivisor,
            DeviceFeatures::with_vertex_attribute_instance_rate_zero_divisor,
        ),
        (
            "indexTypeUint8",
            v.indexTypeUint8,
            DeviceFeatures::with_index_type_uint8,
        ),
        (
            "dynamicRenderingLocalRead",
            v.dynamicRenderingLocalRead,
            DeviceFeatures::with_dynamic_rendering_local_read,
        ),
        (
            "maintenance5",
            v.maintenance5,
            DeviceFeatures::with_maintenance5,
        ),
        (
            "maintenance6",
            v.maintenance6,
            DeviceFeatures::with_maintenance6,
        ),
        (
            "pipelineProtectedAccess",
            v.pipelineProtectedAccess,
            DeviceFeatures::with_pipeline_protected_access,
        ),
        (
            "pipelineRobustness",
            v.pipelineRobustness,
            DeviceFeatures::with_pipeline_robustness,
        ),
        (
            "hostImageCopy",
            v.hostImageCopy,
            DeviceFeatures::with_host_image_copy,
        ),
        (
            "pushDescriptor",
            v.pushDescriptor,
            DeviceFeatures::with_push_descriptor,
        ),
    ];
    let create = |features: &DeviceFeatures| {
        Device::new(
            &physical,
            DeviceCreateInfo {
                queue_create_infos: &[QueueCreateInfo::single(qf)],
                enabled_features: Some(features),
                ..Default::default()
            },
        )
        .map(drop)
    };
    let mut all = DeviceFeatures::new();
    let mut absent = Vec::new();
    for (name, reported, set) in bits {
        let result = create(&set(DeviceFeatures::new()));
        if reported != 0 {
            assert!(result.is_ok(), "{name} is reported: {result:?}");
            all = set(all);
        } else {
            assert!(
                matches!(result, Err(Error::Vk(VkResult::ERROR_FEATURE_NOT_PRESENT))),
                "{name} is not reported: {result:?}"
            );
            absent.push(name);
        }
    }
    create(&all).unwrap();
    eprintln!(
        "RAN: Vulkan 1.4 feature bits on {}; not reported: {absent:?}",
        physical.properties().device_name()
    );
}
