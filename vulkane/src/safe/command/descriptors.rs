// SPDX-License-Identifier: MIT OR Apache-2.0
//! Push descriptors and descriptor buffers on [`CommandBufferRecording`], through [`DescriptorRecorder`].

use super::*;
use crate::safe::PipelineLayout;

/// Push descriptors and descriptor buffers; obtained from [`CommandBufferRecording::descriptors`].
///
/// Borrows the recording mutably, so no command can outlive it.
pub struct DescriptorRecorder<'r, 'a>(pub(super) &'r mut CommandBufferRecording<'a>);

impl<'r, 'a> DescriptorRecorder<'r, 'a> {
    /// Record `vkCmdPushDescriptorSetKHR` — `VK_KHR_push_descriptor`.
    ///
    /// Push descriptors bypass the descriptor-pool + `VkDescriptorSet`
    /// lifecycle entirely: the writes are embedded directly in the
    /// command buffer and consumed by the driver at execution time.
    /// There is nothing to allocate, free, or reset.
    ///
    /// Typical use cases:
    ///
    /// - Per-dispatch descriptor updates that would otherwise need a
    ///   fresh `DescriptorSet` per frame (dynamic per-object resources).
    /// - Small ML graphs where allocating and retiring a
    ///   `DescriptorPool` per dispatch would dominate the workload.
    ///
    /// Requirements:
    ///
    /// - `VK_KHR_push_descriptor` enabled on the device.
    /// - The `PipelineLayout` was created with a descriptor-set layout
    ///   whose `flags` include `PUSH_DESCRIPTOR_BIT_KHR` at the
    ///   corresponding set index.
    ///
    /// Returns `MissingFunction("vkCmdPushDescriptorSetKHR")` if the
    /// extension wasn't enabled.
    pub fn push_descriptor_set(
        &mut self,
        bind_point: PipelineBindPoint,
        layout: &PipelineLayout,
        set: u32,
        writes: &[PushDescriptorWrite<'_>],
    ) -> Result<()> {
        let rec = &mut *self.0;
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdPushDescriptorSet
            .ok_or(Error::MissingFunction("vkCmdPushDescriptorSetKHR"))?;

        // Owning backing storage for per-write `VkDescriptor{Buffer,Image}Info`
        // values — we need stable pointers into these for the duration of
        // the call, which is why they are allocated here rather than inside
        // the match arm.
        let mut buffer_infos: Vec<VkDescriptorBufferInfo> = Vec::with_capacity(writes.len());
        let mut image_infos: Vec<VkDescriptorImageInfo> = Vec::with_capacity(writes.len());
        let mut raw_writes: Vec<VkWriteDescriptorSet> = Vec::with_capacity(writes.len());

        // First pass: populate the owning Vecs. Capacity is pre-reserved
        // above so addresses of pushed elements are stable through the
        // loop.
        for w in writes {
            match w {
                PushDescriptorWrite::StorageBuffer {
                    buffer,
                    offset,
                    range,
                    ..
                }
                | PushDescriptorWrite::UniformBuffer {
                    buffer,
                    offset,
                    range,
                    ..
                } => {
                    buffer_infos.push(VkDescriptorBufferInfo {
                        buffer: buffer.handle,
                        offset: *offset,
                        range: *range,
                    });
                }
                PushDescriptorWrite::StorageImage { view, layout, .. }
                | PushDescriptorWrite::SampledImage { view, layout, .. } => {
                    image_infos.push(VkDescriptorImageInfo {
                        sampler: 0,
                        imageView: view.handle,
                        imageLayout: layout.0,
                    });
                }
                PushDescriptorWrite::CombinedImageSampler {
                    sampler,
                    view,
                    layout,
                    ..
                } => {
                    image_infos.push(VkDescriptorImageInfo {
                        sampler: sampler.handle,
                        imageView: view.handle,
                        imageLayout: layout.0,
                    });
                }
                PushDescriptorWrite::Sampler { sampler, .. } => {
                    image_infos.push(VkDescriptorImageInfo {
                        sampler: sampler.handle,
                        imageView: 0,
                        imageLayout: VkImageLayout::IMAGE_LAYOUT_UNDEFINED,
                    });
                }
            }
        }

        // Second pass: build the `VkWriteDescriptorSet` array, pointing
        // each entry at the matching slot in the owning Vecs by the
        // consumption counters below.
        let mut buf_i = 0usize;
        let mut img_i = 0usize;
        for w in writes {
            let (descriptor_type, p_buf, p_img) = match w {
                PushDescriptorWrite::StorageBuffer { .. } => {
                    let p = &buffer_infos[buf_i] as *const _;
                    buf_i += 1;
                    (
                        VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p,
                        std::ptr::null(),
                    )
                }
                PushDescriptorWrite::UniformBuffer { .. } => {
                    let p = &buffer_infos[buf_i] as *const _;
                    buf_i += 1;
                    (
                        VkDescriptorType::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                        p,
                        std::ptr::null(),
                    )
                }
                PushDescriptorWrite::StorageImage { .. } => {
                    let p = &image_infos[img_i] as *const _;
                    img_i += 1;
                    (
                        VkDescriptorType::DESCRIPTOR_TYPE_STORAGE_IMAGE,
                        std::ptr::null(),
                        p,
                    )
                }
                PushDescriptorWrite::SampledImage { .. } => {
                    let p = &image_infos[img_i] as *const _;
                    img_i += 1;
                    (
                        VkDescriptorType::DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                        std::ptr::null(),
                        p,
                    )
                }
                PushDescriptorWrite::CombinedImageSampler { .. } => {
                    let p = &image_infos[img_i] as *const _;
                    img_i += 1;
                    (
                        VkDescriptorType::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        std::ptr::null(),
                        p,
                    )
                }
                PushDescriptorWrite::Sampler { .. } => {
                    let p = &image_infos[img_i] as *const _;
                    img_i += 1;
                    (
                        VkDescriptorType::DESCRIPTOR_TYPE_SAMPLER,
                        std::ptr::null(),
                        p,
                    )
                }
            };
            let binding = match w {
                PushDescriptorWrite::StorageBuffer { binding, .. }
                | PushDescriptorWrite::UniformBuffer { binding, .. }
                | PushDescriptorWrite::StorageImage { binding, .. }
                | PushDescriptorWrite::SampledImage { binding, .. }
                | PushDescriptorWrite::CombinedImageSampler { binding, .. }
                | PushDescriptorWrite::Sampler { binding, .. } => *binding,
            };
            raw_writes.push(VkWriteDescriptorSet {
                sType: VkStructureType::STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet: 0, // Unused for push descriptors — the set is pushed by index.
                dstBinding: binding,
                dstArrayElement: 0,
                descriptorCount: 1,
                descriptorType: descriptor_type,
                pImageInfo: p_img,
                pBufferInfo: p_buf,
                ..Default::default()
            });
        }

        // Safety: command buffer is recording; layout handle is valid;
        // the owning `buffer_infos` / `image_infos` / `raw_writes` Vecs
        // live until end of this function and their addresses were
        // frozen before any raw_writes entry captured them (capacity
        // was reserved so no reallocation occurs during fill).
        unsafe {
            cmd(
                rec.buffer.handle,
                bind_point.to_raw(),
                layout.handle,
                set,
                raw_writes.len() as u32,
                raw_writes.as_ptr(),
            )
        };
        Ok(())
    }

    /// Record `vkCmdBindDescriptorBuffersEXT` —
    /// `VK_EXT_descriptor_buffer`.
    ///
    /// Establishes which `VkBuffer`(s) hold descriptor data for the
    /// subsequent dispatches / draws. The actual set-to-offset mapping
    /// is chosen per-dispatch with
    /// [`set_descriptor_buffer_offsets`](Self::set_descriptor_buffer_offsets).
    ///
    /// The number of bindings cannot exceed
    /// `VkPhysicalDeviceDescriptorBufferPropertiesEXT.maxDescriptorBufferBindings`.
    pub fn bind_descriptor_buffers(&mut self, bindings: &[DescriptorBufferBinding]) -> Result<()> {
        let rec = &mut *self.0;
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdBindDescriptorBuffersEXT
            .ok_or(Error::MissingFunction("vkCmdBindDescriptorBuffersEXT"))?;

        let raw: Vec<VkDescriptorBufferBindingInfoEXT> = bindings
            .iter()
            .map(|b| VkDescriptorBufferBindingInfoEXT {
                sType: VkStructureType::STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
                pNext: std::ptr::null(),
                address: b.address,
                usage: b.usage,
            })
            .collect();

        // Safety: command buffer is recording; raw lives for the
        // duration of the call.
        unsafe { cmd(rec.buffer.handle, raw.len() as u32, raw.as_ptr()) };
        Ok(())
    }

    /// Record `vkCmdSetDescriptorBufferOffsetsEXT` —
    /// `VK_EXT_descriptor_buffer`.
    ///
    /// For each set index in `[first_set, first_set + buffer_indices.len())`,
    /// selects which previously-bound descriptor buffer (by index into
    /// the last [`bind_descriptor_buffers`](Self::bind_descriptor_buffers)
    /// call) and what byte offset within it to read the set's
    /// descriptors from.
    ///
    /// `buffer_indices` and `offsets` must be parallel slices of the
    /// same length.
    pub fn set_descriptor_buffer_offsets(
        &mut self,
        bind_point: PipelineBindPoint,
        layout: &PipelineLayout,
        first_set: u32,
        buffer_indices: &[u32],
        offsets: &[u64],
    ) -> Result<()> {
        let rec = &mut *self.0;
        if buffer_indices.len() != offsets.len() {
            return Err(Error::InvalidArgument(
                "buffer_indices and offsets must have equal length",
            ));
        }
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdSetDescriptorBufferOffsetsEXT
            .ok_or(Error::MissingFunction("vkCmdSetDescriptorBufferOffsetsEXT"))?;
        // Safety: command buffer recording; layout valid; slices live
        // for the call; length parity checked above.
        unsafe {
            cmd(
                rec.buffer.handle,
                bind_point.to_raw(),
                layout.handle,
                first_set,
                buffer_indices.len() as u32,
                buffer_indices.as_ptr(),
                offsets.as_ptr(),
            )
        };
        Ok(())
    }
}
