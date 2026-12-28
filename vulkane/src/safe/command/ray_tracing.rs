// SPDX-License-Identifier: MIT OR Apache-2.0
//! Acceleration-structure builds, ray-tracing pipeline binding and trace calls on [`CommandBufferRecording`], through [`RayTracingRecorder`].

use super::*;
use crate::safe::{
    AccelerationStructure, AccelerationStructureBuildFlags, AccelerationStructureBuildMode,
    AccelerationStructureGeometry, AccelerationStructureType, BuildRange,
};
use crate::safe::{RayTracingPipeline, ShaderBindingRegion};

/// Acceleration-structure builds, ray-tracing pipeline binding and trace calls; obtained from [`CommandBufferRecording::ray_tracing`].
///
/// Borrows the recording mutably, so no command can outlive it.
pub struct RayTracingRecorder<'r, 'a>(pub(super) &'r mut CommandBufferRecording<'a>);

impl<'r, 'a> RayTracingRecorder<'r, 'a> {
    /// Record `vkCmdBuildAccelerationStructuresKHR` —
    /// `VK_KHR_acceleration_structure`.
    ///
    /// Builds (or updates, if `mode == Update`) a single acceleration
    /// structure from `geometries` + `ranges`. Both slices must have
    /// the same length — each `BuildRange` describes how many
    /// primitives to consume from the matching geometry.
    ///
    /// `scratch_address` is the GPU virtual address of a scratch buffer
    /// of ≥ [`BuildSizes::build_scratch_size`](crate::safe::BuildSizes::build_scratch_size)
    /// bytes (or `update_scratch_size` when `mode == Update`). The
    /// scratch buffer must have been created with
    /// `STORAGE_BUFFER | SHADER_DEVICE_ADDRESS` usage and bound to
    /// device memory before this call.
    ///
    /// `src` is only used when `mode == Update` — it's the
    /// previously-built structure whose layout the update reads.
    ///
    /// For multi-AS builds in a single command, drop to the raw
    /// [`CommandBufferRecordingExt::vk_cmd_build_acceleration_structures_khr`](crate::safe::auto::CommandBufferRecordingExt::vk_cmd_build_acceleration_structures_khr)
    /// entry point.
    #[allow(clippy::too_many_arguments)]
    pub fn build_acceleration_structure(
        &mut self,
        type_: AccelerationStructureType,
        mode: AccelerationStructureBuildMode,
        flags: AccelerationStructureBuildFlags,
        dst: &AccelerationStructure,
        src: Option<&AccelerationStructure>,
        geometries: &[AccelerationStructureGeometry],
        ranges: &[BuildRange],
        scratch_address: u64,
    ) -> Result<()> {
        let rec = &mut *self.0;
        if geometries.len() != ranges.len() {
            return Err(Error::InvalidArgument(
                "geometries and ranges must have equal length",
            ));
        }
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdBuildAccelerationStructuresKHR
            .ok_or(Error::MissingFunction(
                "vkCmdBuildAccelerationStructuresKHR",
            ))?;

        let raw_geoms: Vec<VkAccelerationStructureGeometryKHR> =
            geometries.iter().map(|g| g.to_raw()).collect();
        let raw_ranges: Vec<VkAccelerationStructureBuildRangeInfoKHR> =
            ranges.iter().map(|r| r.to_raw()).collect();

        let info = VkAccelerationStructureBuildGeometryInfoKHR {
            sType: VkStructureType::STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            pNext: std::ptr::null(),
            r#type: type_.to_raw(),
            flags: flags.0,
            mode: mode.to_raw(),
            srcAccelerationStructure: src.map_or(0, |s| s.raw()),
            dstAccelerationStructure: dst.raw(),
            geometryCount: raw_geoms.len() as u32,
            pGeometries: if raw_geoms.is_empty() {
                std::ptr::null()
            } else {
                raw_geoms.as_ptr()
            },
            ppGeometries: std::ptr::null(),
            scratchData: VkDeviceOrHostAddressKHR {
                deviceAddress: scratch_address,
            },
        };

        // vkCmdBuildAccelerationStructuresKHR takes
        // `ppBuildRangeInfos: *mut *const VkAccelerationStructureBuildRangeInfoKHR`
        // — an array of pointers, one per `pInfos` entry, each pointing
        // at a range array of length equal to that info's geometryCount.
        // We're driving a single info here.
        let ranges_ptr: *const VkAccelerationStructureBuildRangeInfoKHR = raw_ranges.as_ptr();
        let range_ptrs: [*const VkAccelerationStructureBuildRangeInfoKHR; 1] = [ranges_ptr];

        // Safety: command buffer is recording; info, raw_geoms, raw_ranges,
        // and range_ptrs all live until end of function. `ppGeometries`
        // is null so the driver uses pGeometries directly.
        unsafe { cmd(rec.buffer.handle, 1, &info, range_ptrs.as_ptr() as *mut _) };
        Ok(())
    }

    /// Bind a [`RayTracingPipeline`] for subsequent
    /// [`trace_rays`](Self::trace_rays) dispatches.
    ///
    /// Requires `VK_KHR_ray_tracing_pipeline` enabled on the device.
    pub fn bind_ray_tracing_pipeline(&mut self, pipeline: &RayTracingPipeline) -> Result<()> {
        let rec = &mut *self.0;
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdBindPipeline
            .ok_or(Error::MissingFunction("vkCmdBindPipeline"))?;
        // Safety: command buffer is recording, pipeline handle is valid.
        // VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR = 1000165000
        unsafe {
            cmd(
                rec.buffer.handle,
                VkPipelineBindPoint::PIPELINE_BIND_POINT_RAY_TRACING_KHR,
                pipeline.raw(),
            )
        };
        Ok(())
    }

    /// Record `vkCmdTraceRaysKHR` — `VK_KHR_ray_tracing_pipeline`.
    ///
    /// Launches a `width × height × depth` grid of ray-generation
    /// shader invocations, each one driving BVH traversal through the
    /// currently-bound acceleration structure(s).
    ///
    /// The four [`ShaderBindingRegion`](crate::safe::ShaderBindingRegion)s
    /// describe the rgen / miss / hit / callable sub-regions of the
    /// SBT buffer. Unused regions pass `Default::default()` (a
    /// zero-address, zero-stride, zero-size region is legal per spec
    /// for miss / hit / callable). The rgen region is mandatory and
    /// must contain exactly one handle.
    ///
    /// Requires `VK_KHR_ray_tracing_pipeline` enabled on the device.
    #[allow(clippy::too_many_arguments)]
    pub fn trace_rays(
        &mut self,
        raygen: ShaderBindingRegion,
        miss: ShaderBindingRegion,
        hit: ShaderBindingRegion,
        callable: ShaderBindingRegion,
        width: u32,
        height: u32,
        depth: u32,
    ) -> Result<()> {
        let rec = &mut *self.0;
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdTraceRaysKHR
            .ok_or(Error::MissingFunction("vkCmdTraceRaysKHR"))?;
        let rgen = raygen.to_raw();
        let rmiss = miss.to_raw();
        let rhit = hit.to_raw();
        let rcall = callable.to_raw();
        // Safety: command buffer recording; the four region structs
        // all live until end of function.
        unsafe {
            cmd(
                rec.buffer.handle,
                &rgen,
                &rmiss,
                &rhit,
                &rcall,
                width,
                height,
                depth,
            )
        };
        Ok(())
    }
}
