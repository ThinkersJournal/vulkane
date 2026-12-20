// SPDX-License-Identifier: MIT OR Apache-2.0
//! Safe wrapper for `VkCommandPool` and `VkCommandBuffer`.
//!
//! All GPU work in Vulkan is recorded into command buffers before
//! being submitted to a queue. The typical pattern is:
//!
//! 1. Create a [`CommandPool`] from a queue family index.
//! 2. Allocate a [`CommandBuffer`] from the pool.
//! 3. Call [`cmd.begin()`](CommandBuffer::begin) to get a
//!    [`CommandBufferRecording`] handle.
//! 4. Record commands: barriers, copies, dispatches, draws.
//! 5. Call [`rec.end()`](CommandBufferRecording::end).
//! 6. Submit with [`Queue::submit`](super::Queue::submit).
//!
//! For fire-and-forget work (uploads, transitions),
//! [`Queue::one_shot`](super::Queue::one_shot) wraps steps 1–6 into a
//! single closure call.
//!
//! ## Key recording methods
//!
//! - **Barriers:** [`memory_barrier`](CommandBufferRecording::memory_barrier),
//!   [`image_barrier`](CommandBufferRecording::image_barrier) (typed
//!   [`PipelineStage`](super::PipelineStage) / [`AccessFlags`](super::AccessFlags))
//! - **Copies:** [`copy_buffer`](TransferRecorder::copy_buffer),
//!   [`copy_buffer_to_image`](TransferRecorder::copy_buffer_to_image),
//!   [`copy_image_to_buffer`](TransferRecorder::copy_image_to_buffer),
//!   [`fill_buffer`](TransferRecorder::fill_buffer)
//! - **Compute:** [`bind_compute_pipeline`](ComputeRecorder::bind_compute_pipeline),
//!   [`dispatch`](ComputeRecorder::dispatch)
//! - **Graphics:** [`begin_render_pass`](RenderRecorder::begin_render_pass),
//!   [`bind_graphics_pipeline`](GraphicsRecorder::bind_graphics_pipeline),
//!   [`draw`](GraphicsRecorder::draw),
//!   [`draw_indexed`](GraphicsRecorder::draw_indexed)

use super::acceleration_structure::{
    AccelerationStructure, AccelerationStructureBuildFlags, AccelerationStructureBuildMode,
    AccelerationStructureGeometry, AccelerationStructureType, BuildRange,
};
use super::descriptor::{DescriptorSet, ShaderStageFlags};
use super::device_inner::DeviceInner;
use super::flags::{AccessFlags, AccessFlags2, PipelineStage, PipelineStage2};
use super::graphics_pipeline::GraphicsPipeline;
use super::image::{BufferImageCopy, Image, ImageBarrier, ImageLayout, ImageView, Sampler};
use super::pipeline::{ComputePipeline, PipelineLayout};
use super::query::QueryPool;
use super::ray_tracing_pipeline::{RayTracingPipeline, ShaderBindingRegion};
use super::render_pass::{Framebuffer, RenderPass};
use super::{Buffer, Device, Error, Result, check};
use crate::raw::bindings::*;
use std::sync::Arc;

mod compute;
mod descriptors;
mod graphics;
mod query;
mod ray_tracing;
mod render;
mod sync;

pub use descriptors::DescriptorRecorder;
pub use query::QueryRecorder;
pub use ray_tracing::RayTracingRecorder;
pub use sync::SyncRecorder;
mod transfer;

pub use compute::ComputeRecorder;
pub use graphics::GraphicsRecorder;
pub use render::RenderRecorder;
pub use transfer::TransferRecorder;

/// Which pipeline type a command applies to. Mirrors the subset of
/// `VkPipelineBindPoint` that the safe wrapper actually supports
/// (compute and graphics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineBindPoint {
    Graphics,
    Compute,
}

impl PipelineBindPoint {
    #[inline]
    fn to_raw(self) -> VkPipelineBindPoint {
        match self {
            Self::Graphics => VkPipelineBindPoint::PIPELINE_BIND_POINT_GRAPHICS,
            Self::Compute => VkPipelineBindPoint::PIPELINE_BIND_POINT_COMPUTE,
        }
    }
}

/// A single descriptor write recorded by
/// [`CommandBufferRecording::push_descriptor_set`].
///
/// Each variant corresponds to one of the descriptor types currently
/// supported by the safe wrapper (the same set covered by
/// [`DescriptorSet::write_buffer`](super::DescriptorSet::write_buffer)
/// and friends). The enum is borrow-only — buffers, image views, and
/// samplers are referenced by `&`, so the push-descriptor call must
/// complete before any of the referenced resources is dropped.
#[derive(Clone, Copy)]
pub enum PushDescriptorWrite<'a> {
    /// `STORAGE_BUFFER` — storage-readwrite in compute shaders.
    StorageBuffer {
        binding: u32,
        buffer: &'a Buffer,
        offset: u64,
        range: u64,
    },
    /// `UNIFORM_BUFFER` — read-only UBO.
    UniformBuffer {
        binding: u32,
        buffer: &'a Buffer,
        offset: u64,
        range: u64,
    },
    /// `STORAGE_IMAGE` — shader-storage image (image load/store).
    StorageImage {
        binding: u32,
        view: &'a ImageView,
        layout: ImageLayout,
    },
    /// `SAMPLED_IMAGE` — textures in the separated-sampler style
    /// (paired with a separate `SAMPLER` binding).
    SampledImage {
        binding: u32,
        view: &'a ImageView,
        layout: ImageLayout,
    },
    /// `COMBINED_IMAGE_SAMPLER` — one binding holds both the view and
    /// its sampler (OpenGL-style `texture2D`).
    CombinedImageSampler {
        binding: u32,
        sampler: &'a Sampler,
        view: &'a ImageView,
        layout: ImageLayout,
    },
    /// `SAMPLER` — standalone sampler (paired with
    /// [`SampledImage`](Self::SampledImage) at a different binding).
    Sampler { binding: u32, sampler: &'a Sampler },
}

/// A clear value for [`begin_render_pass_ext`](RenderRecorder::begin_render_pass_ext).
///
/// Use [`Color`](Self::Color) for color attachments and
/// [`DepthStencil`](Self::DepthStencil) for depth/stencil attachments.
#[derive(Debug, Clone, Copy)]
pub enum ClearValue {
    /// RGBA float clear color (e.g. `[0.0, 0.0, 0.0, 1.0]` for black).
    Color([f32; 4]),
    /// Depth + stencil clear (e.g. `depth: 1.0, stencil: 0`).
    DepthStencil { depth: f32, stencil: u32 },
}

/// Description of a single attachment for
/// [`RenderRecorder::begin_rendering`] — the dynamic-rendering
/// replacement for per-subpass `VkRenderPass` attachment references.
///
/// Unlike the classic render-pass model, dynamic rendering has no
/// "attachment description" object: each draw-time attachment carries
/// its load/store ops and clear value directly. One
/// [`RenderingAttachment`] maps to one `VkRenderingAttachmentInfo`.
#[derive(Clone, Copy)]
pub struct RenderingAttachment<'a> {
    /// The image view to render into.
    pub view: &'a ImageView,
    /// The image's layout during rendering — typically
    /// [`ImageLayout::COLOR_ATTACHMENT_OPTIMAL`](super::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
    /// for color and
    /// [`ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL`](super::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
    /// for depth/stencil.
    pub layout: ImageLayout,
    /// What to do with existing contents of the attachment at
    /// render-begin.
    pub load_op: super::AttachmentLoadOp,
    /// What to do with the attachment's contents at render-end.
    pub store_op: super::AttachmentStoreOp,
    /// Value to clear to when `load_op == CLEAR`. Ignored otherwise.
    pub clear_value: Option<ClearValue>,
}

/// Parameters for [`RenderRecorder::begin_rendering`] — the
/// `VK_KHR_dynamic_rendering` (core in 1.3) replacement for
/// `VkRenderPassBeginInfo`.
///
/// Dynamic rendering eliminates `VkRenderPass` and `VkFramebuffer`
/// objects entirely: the attachments and their load/store ops are
/// supplied at `begin_rendering` time, which matches how modern
/// graphics APIs (Metal, DX12, WebGPU) express render targets.
#[derive(Clone, Copy)]
pub struct RenderingInfo<'a> {
    /// Render area, in pixels. Typically
    /// `{ offset: (0,0), extent: (width, height) }` of the smallest
    /// attachment.
    pub render_area: VkRect2D,
    /// Number of layers to render to. `1` for non-layered rendering.
    pub layer_count: u32,
    /// Bitmask of view indices to render in a single pass when
    /// multiview is enabled; `0` disables multiview.
    pub view_mask: u32,
    /// Color attachments. Empty slice means depth-only rendering.
    pub color_attachments: &'a [RenderingAttachment<'a>],
    /// Optional depth attachment.
    pub depth_attachment: Option<RenderingAttachment<'a>>,
    /// Optional stencil attachment.
    pub stencil_attachment: Option<RenderingAttachment<'a>>,
}

/// One bound descriptor buffer for
/// [`CommandBufferRecording::bind_descriptor_buffers`] —
/// `VK_EXT_descriptor_buffer`.
///
/// A descriptor buffer is any `VkBuffer` allocated with the
/// `RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT` or
/// `SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT` usage flag, containing descriptor
/// bytes written via `vkGetDescriptorEXT`. At record time the caller
/// passes up to `maxDescriptorBufferBindings` of them in a single
/// command, then addresses individual sets with
/// [`CommandBufferRecording::set_descriptor_buffer_offsets`].
#[derive(Debug, Clone, Copy)]
pub struct DescriptorBufferBinding {
    /// GPU virtual address of the buffer — typically
    /// [`Buffer::device_address`](super::Buffer::device_address). The
    /// buffer must have been created with
    /// `BufferUsage::SHADER_DEVICE_ADDRESS` and one of the descriptor
    /// buffer usage bits.
    pub address: u64,
    /// Usage flags the driver should treat the buffer as carrying.
    /// Pass the raw `VkBufferUsageFlags` value —
    /// `RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT` (0x0020_0000),
    /// `SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT` (0x0040_0000), or their
    /// bitwise-OR.
    pub usage: u32,
}

/// One source -> destination region for [`TransferRecorder::copy_buffer`].
#[derive(Debug, Clone, Copy)]
pub struct BufferCopy {
    /// Byte offset in the source buffer.
    pub src_offset: u64,
    /// Byte offset in the destination buffer.
    pub dst_offset: u64,
    /// Number of bytes to copy.
    pub size: u64,
}

impl BufferCopy {
    /// Copy `size` bytes from offset 0 in both source and destination.
    pub const fn full(size: u64) -> Self {
        Self {
            src_offset: 0,
            dst_offset: 0,
            size,
        }
    }
}

/// A safe wrapper around `VkCommandPool`.
///
/// Command pools are destroyed automatically on drop. The handle keeps the
/// parent device alive via an `Arc`.
pub struct CommandPool {
    pub(crate) handle: VkCommandPool,
    pub(crate) device: Arc<DeviceInner>,
}

impl CommandPool {
    /// Create a new command pool that allocates command buffers for the
    /// given queue family.
    pub fn new(device: &Device, queue_family_index: u32) -> Result<Self> {
        let create = device
            .inner
            .dispatch
            .vkCreateCommandPool
            .ok_or(Error::MissingFunction("vkCreateCommandPool"))?;

        let info = VkCommandPoolCreateInfo {
            sType: VkStructureType::STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex: queue_family_index,
            ..Default::default()
        };

        let mut handle: VkCommandPool = 0;
        // Safety: info is valid for the call, device is valid.
        check(unsafe { create(device.inner.handle, &info, std::ptr::null(), &mut handle) })?;

        Ok(Self {
            handle,
            device: Arc::clone(&device.inner),
        })
    }

    /// Returns the raw `VkCommandPool` handle.
    pub fn raw(&self) -> VkCommandPool {
        self.handle
    }

    /// Allocate a single primary command buffer from this pool.
    pub fn allocate_primary(&self) -> Result<CommandBuffer> {
        let allocate = self
            .device
            .dispatch
            .vkAllocateCommandBuffers
            .ok_or(Error::MissingFunction("vkAllocateCommandBuffers"))?;

        let info = VkCommandBufferAllocateInfo {
            sType: VkStructureType::STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool: self.handle,
            level: VkCommandBufferLevel::COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount: 1,
            ..Default::default()
        };

        let mut handle: VkCommandBuffer = std::ptr::null_mut();
        // Safety: info is valid for the call, output handle slot is valid.
        check(unsafe { allocate(self.device.handle, &info, &mut handle) })?;

        Ok(CommandBuffer {
            handle,
            device: Arc::clone(&self.device),
            // Keep the pool alive so the command buffer can be freed on drop.
            pool: self.handle,
        })
    }
}

impl Drop for CommandPool {
    fn drop(&mut self) {
        if let Some(destroy) = self.device.dispatch.vkDestroyCommandPool {
            // Safety: handle is valid; we are the sole owner.
            unsafe { destroy(self.device.handle, self.handle, std::ptr::null()) };
        }
    }
}

/// A safe wrapper around `VkCommandBuffer`.
///
/// Command buffers are freed back to their parent pool on drop.
///
/// To record commands, call [`begin`](Self::begin), which returns a
/// [`CommandBufferRecording`] guard. Recording is finished automatically
/// when the guard is dropped (or you can call [`end`](CommandBufferRecording::end)
/// explicitly to detect errors).
///
/// # Thread safety
///
/// `CommandBuffer` is `Send + Sync`. Recording APIs ([`begin`](Self::begin)
/// and the resulting [`CommandBufferRecording`]) take `&mut self`, so the
/// Rust borrow checker already prevents concurrent recording on the same
/// buffer. Sharing `&CommandBuffer` across threads (e.g. recording on one
/// thread and submitting on another) is sound.
///
/// The Vulkan spec also requires external synchronization per parent pool
/// for `vkFreeCommandBuffers`/`vkResetCommandPool`; this wrapper's `Drop`
/// calls `vkFreeCommandBuffers`, so do not drop a `CommandBuffer` while
/// another thread is resetting its pool.
pub struct CommandBuffer {
    pub(crate) handle: VkCommandBuffer,
    pub(crate) device: Arc<DeviceInner>,
    /// We need the pool handle to call `vkFreeCommandBuffers`. The pool itself
    /// is kept alive by the user holding a [`CommandPool`] — but the
    /// `Arc<DeviceInner>` keeps the device alive long enough for our `Drop`
    /// impl to run.
    #[allow(dead_code)]
    pool: VkCommandPool,
}

// SAFETY: `VkCommandBuffer` is a dispatchable handle (an opaque pointer),
// so the auto-derived `Send`/`Sync` would be missing. The handle has no
// thread affinity. Recording entry points on this wrapper take `&mut self`,
// so the Rust type system enforces single-threaded recording without us
// needing to forbid `Sync`. Callers remain responsible for the per-pool
// external-sync contract documented on `CommandBuffer`.
unsafe impl Send for CommandBuffer {}
unsafe impl Sync for CommandBuffer {}

impl CommandBuffer {
    /// Returns the raw `VkCommandBuffer` handle.
    pub fn raw(&self) -> VkCommandBuffer {
        self.handle
    }

    /// Begin recording commands. Returns a guard that finishes recording
    /// when dropped.
    pub fn begin(&mut self) -> Result<CommandBufferRecording<'_>> {
        let begin = self
            .device
            .dispatch
            .vkBeginCommandBuffer
            .ok_or(Error::MissingFunction("vkBeginCommandBuffer"))?;

        let info = VkCommandBufferBeginInfo {
            sType: VkStructureType::STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            ..Default::default()
        };

        // Safety: handle is valid, info is valid for the call.
        check(unsafe { begin(self.handle, &info) })?;

        Ok(CommandBufferRecording { buffer: self })
    }
}

impl Drop for CommandBuffer {
    fn drop(&mut self) {
        if let Some(free) = self.device.dispatch.vkFreeCommandBuffers {
            // Safety: handles are valid; we are the sole owner of this command buffer.
            unsafe { free(self.device.handle, self.pool, 1, &self.handle) };
        }
    }
}

/// RAII guard returned by [`CommandBuffer::begin`].
///
/// Recording commands while this guard is alive. Drop calls
/// `vkEndCommandBuffer`. Use [`end`](Self::end) explicitly if you need to
/// detect errors from `vkEndCommandBuffer`.
pub struct CommandBufferRecording<'a> {
    buffer: &'a mut CommandBuffer,
}

impl<'a> CommandBufferRecording<'a> {
    /// Raw `VkCommandBuffer` currently being recorded. Used by the
    /// auto-generated `CommandBufferRecordingExt` impl; the `pub(crate)`
    /// visibility keeps it off the public API surface while letting
    /// generated code inside `vulkane::safe::auto` reach it.
    #[inline]
    pub(crate) fn raw_cmd(&self) -> VkCommandBuffer {
        self.buffer.handle
    }

    /// Raw `VkDeviceDispatchTable` for the device this command buffer
    /// belongs to.
    #[inline]
    pub(crate) fn device_dispatch(&self) -> &VkDeviceDispatchTable {
        &self.buffer.device.dispatch
    }

    /// Finish recording explicitly. This is what `Drop` does — call this
    /// only if you want to inspect errors from `vkEndCommandBuffer`.
    pub fn end(self) -> Result<()> {
        let end = self
            .buffer
            .device
            .dispatch
            .vkEndCommandBuffer
            .ok_or(Error::MissingFunction("vkEndCommandBuffer"))?;
        // Safety: command buffer is in recording state.
        let result = unsafe { end(self.buffer.handle) };
        // Suppress the Drop impl's call.
        std::mem::forget(self);
        check(result)
    }

    /// Compute-pipeline binding, dispatch and push constants. See [`ComputeRecorder`].
    pub fn compute(&mut self) -> ComputeRecorder<'_, 'a> {
        ComputeRecorder(self)
    }

    /// Graphics-pipeline binding, draws and dynamic state. See [`GraphicsRecorder`].
    pub fn graphics(&mut self) -> GraphicsRecorder<'_, 'a> {
        GraphicsRecorder(self)
    }

    /// Render-pass and dynamic-rendering recording. See [`RenderRecorder`].
    pub fn render(&mut self) -> RenderRecorder<'_, 'a> {
        RenderRecorder(self)
    }

    /// Buffer and image copies and fills. See [`TransferRecorder`].
    pub fn transfer(&mut self) -> TransferRecorder<'_, 'a> {
        TransferRecorder(self)
    }

    /// Memory, buffer and image barriers. See [`SyncRecorder`].
    pub fn sync(&mut self) -> SyncRecorder<'_, 'a> {
        SyncRecorder(self)
    }

    /// Query-pool resets and timestamps. See [`QueryRecorder`].
    pub fn query(&mut self) -> QueryRecorder<'_, 'a> {
        QueryRecorder(self)
    }

    /// Push descriptors and descriptor buffers. See [`DescriptorRecorder`].
    pub fn descriptors(&mut self) -> DescriptorRecorder<'_, 'a> {
        DescriptorRecorder(self)
    }

    /// Acceleration-structure builds, ray-tracing pipeline binding and trace calls. See [`RayTracingRecorder`].
    pub fn ray_tracing(&mut self) -> RayTracingRecorder<'_, 'a> {
        RayTracingRecorder(self)
    }
}

impl<'a> Drop for CommandBufferRecording<'a> {
    fn drop(&mut self) {
        if let Some(end) = self.buffer.device.dispatch.vkEndCommandBuffer {
            // Safety: command buffer is in recording state.
            // We ignore errors here; users who care should call end() explicitly.
            unsafe { end(self.buffer.handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compile-time lock-in: `CommandBuffer` must stay `Send + Sync`.
    /// Downstreams (Fuel) build command buffers on worker threads and
    /// submit them from a scheduler thread. If a future field addition
    /// reintroduces a non-`Send`/`Sync` type, this assertion will fail
    /// to compile.
    #[test]
    fn command_buffer_is_send_sync() {
        fn _assert<T: Send + Sync>() {}
        _assert::<CommandBuffer>();
    }
}
