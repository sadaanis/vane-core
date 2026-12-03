//! Bounded zero-copy GPU staging ring (`8–16 MiB/frame`) preventing streaming frame-time spikes.

use std::collections::VecDeque;

use vane_protocol::{AssetHash, StreamingPriority};

/// Minimum recommended per-frame GPU upload budget (`8 MiB/frame`).
pub const MIN_FRAME_UPLOAD_BUDGET_BYTES: usize = 8 * 1024 * 1024;
/// Default per-frame GPU upload budget (`12 MiB/frame`).
pub const DEFAULT_FRAME_UPLOAD_BUDGET_BYTES: usize = 12 * 1024 * 1024;
/// Maximum recommended per-frame GPU upload budget (`16 MiB/frame`).
pub const MAX_FRAME_UPLOAD_BUDGET_BYTES: usize = 16 * 1024 * 1024;

/// Target GPU resource kind for a staged upload slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuUploadKind {
    /// Vertex or index geometry buffer upload.
    MeshBuffer,
    /// Transcoded GPU texture mip level (`BC7`, `ASTC`, `BC4`, `BC6H`).
    TextureMip {
        /// Mip level index.
        level: u32,
        /// Mip width in pixels.
        width: u32,
        /// Mip height in pixels.
        height: u32,
    },
}

/// Pending upload packet queued inside [`GpuStagingRing`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedGpuUpload {
    /// Source asset BLAKE3 hash.
    pub asset_hash: AssetHash,
    /// Streaming priority queue (`P0..=P4`).
    pub priority: StreamingPriority,
    /// Target GPU resource kind.
    pub kind: GpuUploadKind,
    /// Ready-to-copy GPU payload bytes.
    pub payload: Vec<u8>,
}

/// Frame upload batch drained from [`GpuStagingRing`] within one frame's byte ceiling.
#[derive(Debug, Clone, Default)]
pub struct FrameUploadBatch {
    /// Uploads scheduled for this render frame.
    pub uploads: Vec<StagedGpuUpload>,
    /// Total bytes scheduled in this frame (`<= per_frame_budget_bytes` unless a single atomic
    /// asset exceeds the budget, in which case it uploads alone on an empty frame).
    pub total_bytes: usize,
}

/// Priority-ordered bounded GPU staging ring enforcing strict `8–16 MiB/frame` upload cadence.
#[derive(Debug)]
pub struct GpuStagingRing {
    per_frame_budget_bytes: usize,
    queues: [VecDeque<StagedGpuUpload>; 5],
    queued_bytes: usize,
}

impl GpuStagingRing {
    /// Creates a new staging ring with a per-frame upload ceiling in bytes.
    pub fn new(per_frame_budget_bytes: usize) -> Self {
        Self {
            per_frame_budget_bytes: per_frame_budget_bytes.max(64 * 1024),
            queues: std::array::from_fn(|_| VecDeque::new()),
            queued_bytes: 0,
        }
    }

    /// Returns the configured per-frame upload ceiling in bytes.
    pub const fn per_frame_budget_bytes(&self) -> usize {
        self.per_frame_budget_bytes
    }

    /// Returns total pending bytes queued across all 5 priority lanes.
    pub const fn queued_bytes(&self) -> usize {
        self.queued_bytes
    }

    /// Returns number of pending P0 spawn-critical upload packets.
    pub fn pending_p0_count(&self) -> usize {
        self.queues[0].len()
    }

    /// Enqueues a ready GPU upload packet into its priority lane (`P0..=P4`).
    pub fn enqueue(&mut self, upload: StagedGpuUpload) {
        let lane = priority_lane(upload.priority);
        self.queued_bytes = self.queued_bytes.saturating_add(upload.payload.len());
        self.queues[lane].push_back(upload);
    }

    /// Drains the highest-priority pending uploads that fit inside `per_frame_budget_bytes`.
    pub fn drain_frame_batch(&mut self) -> FrameUploadBatch {
        let mut batch = FrameUploadBatch::default();

        for queue in &mut self.queues {
            while let Some(front) = queue.front() {
                let len = front.payload.len();
                if !batch.uploads.is_empty()
                    && batch.total_bytes.saturating_add(len) > self.per_frame_budget_bytes
                {
                    return batch;
                }
                if let Some(item) = queue.pop_front() {
                    self.queued_bytes = self.queued_bytes.saturating_sub(item.payload.len());
                    batch.total_bytes = batch.total_bytes.saturating_add(item.payload.len());
                    batch.uploads.push(item);
                    if batch.total_bytes >= self.per_frame_budget_bytes {
                        return batch;
                    }
                }
            }
        }

        batch
    }
}

impl Default for GpuStagingRing {
    fn default() -> Self {
        Self::new(DEFAULT_FRAME_UPLOAD_BUDGET_BYTES)
    }
}

const fn priority_lane(priority: StreamingPriority) -> usize {
    match priority {
        StreamingPriority::P0Spawn => 0,
        StreamingPriority::P1Immediate => 1,
        StreamingPriority::P2Horizon => 2,
        StreamingPriority::P3Detail => 3,
        StreamingPriority::P4Speculative => 4,
    }
}
