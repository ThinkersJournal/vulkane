// SPDX-License-Identifier: MIT OR Apache-2.0
//! Query-pool resets and timestamps on [`CommandBufferRecording`], through [`QueryRecorder`].

use super::*;
use crate::safe::PipelineStage;
use crate::safe::QueryPool;

/// Query-pool resets and timestamps; obtained from [`CommandBufferRecording::query`].
///
/// Borrows the recording mutably, so no command can outlive it.
pub struct QueryRecorder<'r, 'a>(pub(super) &'r mut CommandBufferRecording<'a>);

impl<'r, 'a> QueryRecorder<'r, 'a> {
    /// Record `vkCmdResetQueryPool`: reset all queries in `pool` in the
    /// given range to the unavailable state. Must be called before any
    /// query in the range is used in this submission.
    pub fn reset_query_pool(&mut self, pool: &QueryPool, first_query: u32, query_count: u32) {
        let rec = &mut *self.0;
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdResetQueryPool
            .expect("vkCmdResetQueryPool is required by Vulkan 1.0");
        // Safety: command buffer is in recording state, pool handle is valid.
        unsafe { cmd(rec.buffer.handle, pool.handle, first_query, query_count) };
    }

    /// Record `vkCmdWriteTimestamp`: write the current pipeline-stage
    /// timestamp into the given query slot.
    ///
    /// `pipeline_stage` should be a single [`PipelineStage`] bit (e.g.
    /// `PipelineStage::TOP_OF_PIPE`, `PipelineStage::BOTTOM_OF_PIPE`,
    /// `PipelineStage::COMPUTE_SHADER`).
    pub fn write_timestamp(&mut self, pipeline_stage: PipelineStage, pool: &QueryPool, query: u32) {
        let rec = &mut *self.0;
        let cmd = rec
            .buffer
            .device
            .dispatch
            .vkCmdWriteTimestamp
            .expect("vkCmdWriteTimestamp is required by Vulkan 1.0");
        // Safety: command buffer is in recording state, pool is valid,
        // query slot must be in bounds (caller's responsibility).
        unsafe { cmd(rec.buffer.handle, pipeline_stage.0, pool.handle, query) };
    }
}
