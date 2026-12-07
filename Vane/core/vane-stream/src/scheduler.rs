//! 5-Queue Priority Spatial Streaming Scheduler (`P0..=P4`) with cache-first lookup, automatic
//! multi-provider failover (`R2 Mirror` -> `Swarm` -> `Host`), BLAKE3 corruption rejection, and
//! live `vane:game/stream-budget@0.1.0` telemetry.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use vane_protocol::{AssetHash, StreamingPriority};
use vane_traits::{AssetProvider, AssetProviderError, ByteRange, CacheStore};

/// Live streaming & rendering budget snapshot matching `vane:game/stream-budget@0.1.0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamBudgetSnapshot {
    /// Resident GPU VRAM used in MiB.
    pub vram_used_mb: u32,
    /// Configured GPU VRAM budget ceiling in MiB.
    pub vram_budget_mb: u32,
    /// Active render draw calls this frame.
    pub active_draw_calls: u32,
    /// Target maximum draw call ceiling.
    pub max_draw_calls: u32,
    /// Observed effective streaming bandwidth in KiB/s.
    pub foveal_bandwidth_kbps: u32,
    /// Remaining P0 spawn-critical chunks not yet satisfied.
    pub pending_p0_chunks: u32,
}

/// Shared atomic telemetry handle feeding `vane:game/stream-budget@0.1.0` WIT calls.
#[derive(Debug)]
pub struct StreamBudgetTelemetry {
    vram_used_mb: AtomicU32,
    vram_budget_mb: AtomicU32,
    active_draw_calls: AtomicU32,
    max_draw_calls: AtomicU32,
    foveal_bandwidth_kbps: AtomicU32,
    pending_p0_chunks: AtomicU32,
    network_bytes_downloaded: AtomicU64,
    cache_hits: AtomicU64,
    corrupt_rejections: AtomicU64,
}

impl Default for StreamBudgetTelemetry {
    fn default() -> Self {
        Self::new(4096, 4000)
    }
}

impl StreamBudgetTelemetry {
    /// Creates telemetry initialized with a VRAM budget (MiB) and draw-call cap.
    pub fn new(vram_budget_mb: u32, max_draw_calls: u32) -> Self {
        Self {
            vram_used_mb: AtomicU32::new(0),
            vram_budget_mb: AtomicU32::new(vram_budget_mb),
            active_draw_calls: AtomicU32::new(0),
            max_draw_calls: AtomicU32::new(max_draw_calls),
            foveal_bandwidth_kbps: AtomicU32::new(0),
            pending_p0_chunks: AtomicU32::new(0),
            network_bytes_downloaded: AtomicU64::new(0),
            cache_hits: AtomicU64::new(0),
            corrupt_rejections: AtomicU64::new(0),
        }
    }

    /// Reads an instantaneous [`StreamBudgetSnapshot`] for `vane:game/stream-budget`.
    pub fn snapshot(&self) -> StreamBudgetSnapshot {
        StreamBudgetSnapshot {
            vram_used_mb: self.vram_used_mb.load(Ordering::Relaxed),
            vram_budget_mb: self.vram_budget_mb.load(Ordering::Relaxed),
            active_draw_calls: self.active_draw_calls.load(Ordering::Relaxed),
            max_draw_calls: self.max_draw_calls.load(Ordering::Relaxed),
            foveal_bandwidth_kbps: self.foveal_bandwidth_kbps.load(Ordering::Relaxed),
            pending_p0_chunks: self.pending_p0_chunks.load(Ordering::Relaxed),
        }
    }

    /// Updates observed VRAM usage and draw calls from the renderer.
    pub fn update_render_stats(&self, vram_used_mb: u32, active_draw_calls: u32) {
        self.vram_used_mb.store(vram_used_mb, Ordering::Relaxed);
        self.active_draw_calls
            .store(active_draw_calls, Ordering::Relaxed);
    }

    /// Updates observed streaming throughput in KiB/s.
    pub fn update_bandwidth_kbps(&self, kbps: u32) {
        self.foveal_bandwidth_kbps.store(kbps, Ordering::Relaxed);
    }

    /// Returns cumulative network bytes downloaded (remains `0` on warm cache rejoin).
    pub fn network_bytes_downloaded(&self) -> u64 {
        self.network_bytes_downloaded.load(Ordering::Relaxed)
    }

    /// Returns cumulative local cache hits.
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits.load(Ordering::Relaxed)
    }

    /// Returns cumulative corrupt payloads rejected by BLAKE3 verification.
    pub fn corrupt_rejections(&self) -> u64 {
        self.corrupt_rejections.load(Ordering::Relaxed)
    }
}

/// Ordered failover provider chain trying each [`AssetProvider`] (e.g. `R2 Mirror` -> `Swarm` ->
/// `Host`), immediately rejecting any provider returning corrupt data and falling back to the next
/// healthy source.
pub struct CompositeAssetProvider {
    providers: Vec<Arc<dyn AssetProvider>>,
    telemetry: Arc<StreamBudgetTelemetry>,
}

impl std::fmt::Debug for CompositeAssetProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let labels: Vec<&'static str> = self.providers.iter().map(|p| p.source_label()).collect();
        f.debug_struct("CompositeAssetProvider")
            .field("providers", &labels)
            .finish_non_exhaustive()
    }
}

impl CompositeAssetProvider {
    /// Builds a failover chain from `providers` in preference order.
    pub fn new(
        providers: Vec<Arc<dyn AssetProvider>>,
        telemetry: Arc<StreamBudgetTelemetry>,
    ) -> Self {
        Self {
            providers,
            telemetry,
        }
    }

    /// Fetches a full BLAKE3-verified blob, returning `(bytes, source_label)` of the healthy
    /// provider that satisfied the request.
    ///
    /// # Errors
    /// Returns the final [`AssetProviderError`] if every configured provider fails.
    pub fn fetch_blob_with_source(
        &self,
        hash: AssetHash,
        priority: StreamingPriority,
    ) -> Result<(Vec<u8>, &'static str), AssetProviderError> {
        let mut last_err = AssetProviderError::NotFound(hash);
        for provider in &self.providers {
            let label = provider.source_label();
            match provider.fetch_blob(hash, priority) {
                Ok(bytes) => {
                    // Belt-and-suspenders BLAKE3 verification at the scheduler boundary.
                    if !hash.verify_bytes(&bytes) {
                        self.telemetry
                            .corrupt_rejections
                            .fetch_add(1, Ordering::Relaxed);
                        tracing::warn!(
                            source = label,
                            hash = %hash,
                            "rejected corrupt blob payload; failing over to next provider"
                        );
                        last_err = AssetProviderError::CorruptPayload(hash);
                        continue;
                    }
                    self.telemetry.network_bytes_downloaded.fetch_add(
                        u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                        Ordering::Relaxed,
                    );
                    return Ok((bytes, label));
                }
                Err(AssetProviderError::CorruptPayload(h)) => {
                    self.telemetry
                        .corrupt_rejections
                        .fetch_add(1, Ordering::Relaxed);
                    tracing::warn!(
                        source = label,
                        hash = %h,
                        "provider reported corrupt payload; failing over"
                    );
                    last_err = AssetProviderError::CorruptPayload(h);
                }
                Err(err) => {
                    tracing::debug!(source = label, hash = %hash, error = %err, "provider miss; failing over");
                    last_err = err;
                }
            }
        }
        Err(last_err)
    }

    /// Fetches a byte range (e.g. `.ktx2` base or high-res mip), optionally verifying the range
    /// digest if `expected_range_hash` is known from the manifest.
    ///
    /// # Errors
    /// Returns the final [`AssetProviderError`] if every configured provider fails.
    pub fn fetch_range_with_source(
        &self,
        hash: AssetHash,
        range: ByteRange,
        priority: StreamingPriority,
        expected_range_hash: Option<AssetHash>,
    ) -> Result<(Vec<u8>, &'static str), AssetProviderError> {
        let mut last_err = AssetProviderError::NotFound(hash);
        for provider in &self.providers {
            let label = provider.source_label();
            match provider.fetch_range(hash, range, priority) {
                Ok(bytes) => {
                    if let Some(expected) = expected_range_hash
                        && !expected.verify_bytes(&bytes)
                    {
                        self.telemetry
                            .corrupt_rejections
                            .fetch_add(1, Ordering::Relaxed);
                        last_err = AssetProviderError::CorruptPayload(expected);
                        continue;
                    }
                    self.telemetry.network_bytes_downloaded.fetch_add(
                        u64::try_from(bytes.len()).unwrap_or(u64::MAX),
                        Ordering::Relaxed,
                    );
                    return Ok((bytes, label));
                }
                Err(AssetProviderError::CorruptPayload(h)) => {
                    self.telemetry
                        .corrupt_rejections
                        .fetch_add(1, Ordering::Relaxed);
                    last_err = AssetProviderError::CorruptPayload(h);
                }
                Err(err) => {
                    last_err = err;
                }
            }
        }
        Err(last_err)
    }
}

/// Angular foveated streaming zone assigned by `vane-fovea` (and lookahead predictor).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum FoveaStreamZone {
    /// Primary gaze cone (`0°–20°`): receives `>= 70%` of streaming bandwidth under contention.
    #[default]
    FovealCore,
    /// Mid-peripheral cone (`20°–60°`): receives `~25%` of bandwidth.
    MidPeriphery,
    /// Outer periphery (`> 60°`): receives `<= 5%` of bandwidth.
    OuterPeriphery,
}

/// Telemetry breakdown of a bounded foveated streaming batch (`pump_foveated_batch`).
#[derive(Debug, Clone, Default)]
pub struct FoveatedPumpReport {
    /// Completed and verified assets returned in this batch.
    pub completed: Vec<CompletedStreamItem>,
    /// Total bytes delivered for `FovealCore` requests (`0°–20°` + lookahead).
    pub foveal_bytes: u64,
    /// Total bytes delivered for `MidPeriphery` requests (`20°–60°`).
    pub mid_bytes: u64,
    /// Total bytes delivered for `OuterPeriphery` requests (`> 60°`).
    pub outer_bytes: u64,
}

/// Request scheduled inside the 5-queue [`StreamScheduler`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StreamRequest {
    /// Content-addressed BLAKE3 hash of the requested asset or chunk.
    pub hash: AssetHash,
    /// Priority queue (`P0..=P4`).
    pub priority: StreamingPriority,
    /// Optional byte range (used for `.ktx2` per-mip seek-table streaming).
    pub range: Option<ByteRange>,
    /// Optional expected BLAKE3 hash of the byte range slice (for verified sub-range streaming).
    pub expected_range_hash: Option<AssetHash>,
}

/// Completed asset payload returned by [`StreamScheduler::pump_next`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedStreamItem {
    /// Original request.
    pub request: StreamRequest,
    /// Verified payload bytes.
    pub bytes: Vec<u8>,
    /// Source badge (`"Cache"`, `"R2 Mirror"`, `"Swarm"`, `"Host"`).
    pub source_label: &'static str,
    /// True if served from local SSD cache (`0` network bytes).
    pub from_cache: bool,
}

/// 5-queue priority spatial streaming scheduler (`P0..=P4`) backed by a local [`CacheStore`] and
/// multi-provider [`CompositeAssetProvider`].
pub struct StreamScheduler {
    cache: Arc<dyn CacheStore>,
    providers: CompositeAssetProvider,
    telemetry: Arc<StreamBudgetTelemetry>,
    queues: [VecDeque<StreamRequest>; 5],
    queued_keys: BTreeSet<(AssetHash, Option<(u64, u64)>)>,
    zone_map: BTreeMap<(AssetHash, Option<(u64, u64)>), FoveaStreamZone>,
}

impl std::fmt::Debug for StreamScheduler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamScheduler")
            .field("pending_p0", &self.queues[0].len())
            .field("total_pending", &self.total_pending())
            .finish_non_exhaustive()
    }
}

impl StreamScheduler {
    /// Creates a new 5-queue scheduler backed by `cache` and `providers`.
    pub fn new(
        cache: Arc<dyn CacheStore>,
        providers: Vec<Arc<dyn AssetProvider>>,
        telemetry: Arc<StreamBudgetTelemetry>,
    ) -> Self {
        Self {
            cache,
            providers: CompositeAssetProvider::new(providers, Arc::clone(&telemetry)),
            telemetry,
            queues: std::array::from_fn(|_| VecDeque::new()),
            queued_keys: BTreeSet::new(),
            zone_map: BTreeMap::new(),
        }
    }

    /// Returns shared streaming telemetry handle (`vane:game/stream-budget`).
    pub fn telemetry(&self) -> &Arc<StreamBudgetTelemetry> {
        &self.telemetry
    }

    /// Enqueues an asset or byte-range request into its strict priority lane (`P0..=P4`),
    /// deduplicating identical pending requests.
    pub fn enqueue(&mut self, req: StreamRequest) {
        let key = (req.hash, req.range.map(|r| (r.start, r.len)));
        if !self.queued_keys.insert(key) {
            return;
        }
        let lane = priority_lane(req.priority);
        self.queues[lane].push_back(req);
        self.sync_p0_counter();
    }

    /// Enqueues an asset request tagged with an explicit [`FoveaStreamZone`] (`FovealCore`,
    /// `MidPeriphery`, or `OuterPeriphery`).
    pub fn enqueue_with_zone(&mut self, req: StreamRequest, zone: FoveaStreamZone) {
        let key = (req.hash, req.range.map(|r| (r.start, r.len)));
        self.zone_map.insert(key, zone);
        self.enqueue(req);
    }

    /// Promotes or reassigns a pending request's [`FoveaStreamZone`] (used when angular lookahead
    /// predicts an outer object is sweeping into the `0°–20°` foveal cone).
    pub fn promote_request_zone(
        &mut self,
        hash: AssetHash,
        range: Option<(u64, u64)>,
        zone: FoveaStreamZone,
    ) {
        let key = (hash, range);
        if self.queued_keys.contains(&key) {
            self.zone_map.insert(key, zone);
        }
    }

    /// Returns number of pending P0 blocking spawn-critical requests.
    pub fn pending_p0(&self) -> usize {
        self.queues[0].len()
    }

    /// Returns total pending requests across all 5 queues.
    pub fn total_pending(&self) -> usize {
        self.queues.iter().map(VecDeque::len).sum()
    }

    /// Executes the single highest-priority pending request (`P0` before `P1` before `P2` before
    /// `P3` before `P4`), checking local cache first and failing over across providers on miss or
    /// corruption.
    ///
    /// # Errors
    /// Returns [`AssetProviderError`] if the cache misses and every network provider fails.
    pub fn pump_next(&mut self) -> Result<Option<CompletedStreamItem>, AssetProviderError> {
        let Some(req) = self.pop_highest_priority() else {
            return Ok(None);
        };
        let key = (req.hash, req.range.map(|r| (r.start, r.len)));
        self.queued_keys.remove(&key);
        self.zone_map.remove(&key);
        self.sync_p0_counter();

        self.execute_request(req).map(Some)
    }

    /// Drains all currently queued P0 spawn-critical items synchronously so the client can enter
    /// the world immediately while P1–P4 continue streaming asynchronously.
    ///
    /// # Errors
    /// Returns [`AssetProviderError`] if any P0 item cannot be satisfied from cache or providers.
    pub fn drain_p0_blocking(&mut self) -> Result<Vec<CompletedStreamItem>, AssetProviderError> {
        let mut completed = Vec::new();
        while !self.queues[0].is_empty() {
            if let Some(item) = self.pump_next()? {
                completed.push(item);
            }
        }
        Ok(completed)
    }

    /// Pumps queued assets within `budget_bytes` while enforcing the 3-zone foveated reservation:
    /// all `P0` spawn-critical requests drain first, and at least `min_foveal_share` (clamped to
    /// `[0.70, 0.95]`) of remaining bandwidth is reserved for [`FoveaStreamZone::FovealCore`]
    /// while outer periphery is capped at `<= 5%` whenever higher-importance work is queued.
    ///
    /// # Errors
    /// Returns [`AssetProviderError`] if a cache miss fails across every provider.
    pub fn pump_foveated_batch(
        &mut self,
        budget_bytes: u64,
        min_foveal_share: f32,
    ) -> Result<FoveatedPumpReport, AssetProviderError> {
        let mut report = FoveatedPumpReport::default();
        let mut spent = 0_u64;

        // 1. P0 spawn-critical items always execute unconditionally.
        for item in self.drain_p0_blocking()? {
            let len = u64::try_from(item.bytes.len()).unwrap_or(u64::MAX);
            spent = spent.saturating_add(len);
            let zone = self.zone_for_req(&item.request);
            record_zone_bytes(&mut report, zone, len);
            report.completed.push(item);
        }

        let foveal_share = f64::from(min_foveal_share.clamp(0.70, 0.95));
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let outer_cap = ((budget_bytes as f64) * 0.05).floor() as u64;
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let mid_cap = ((budget_bytes as f64) * (0.95 - foveal_share)).ceil() as u64;

        // 2. Drain FovealCore first up to the batch budget, reserving `>= 70%` of budget whenever
        //    foveal work is pending.
        while spent < budget_bytes {
            let next_req = self
                .pop_next_for_zone(FoveaStreamZone::FovealCore)
                .or_else(|| {
                    if report.mid_bytes < mid_cap {
                        self.pop_next_for_zone(FoveaStreamZone::MidPeriphery)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    if report.outer_bytes < outer_cap {
                        self.pop_next_for_zone(FoveaStreamZone::OuterPeriphery)
                    } else {
                        None
                    }
                });
            let Some(req) = next_req else {
                break;
            };
            let key = (req.hash, req.range.map(|r| (r.start, r.len)));
            let zone = self
                .zone_map
                .remove(&key)
                .unwrap_or(FoveaStreamZone::FovealCore);
            self.queued_keys.remove(&key);
            self.sync_p0_counter();

            let item = self.execute_request(req)?;
            let len = u64::try_from(item.bytes.len()).unwrap_or(u64::MAX);
            spent = spent.saturating_add(len);
            record_zone_bytes(&mut report, zone, len);
            report.completed.push(item);
        }

        Ok(report)
    }

    fn execute_request(
        &mut self,
        req: StreamRequest,
    ) -> Result<CompletedStreamItem, AssetProviderError> {
        let cache_key = req.expected_range_hash.unwrap_or(req.hash);
        if let Ok(Some(cached)) = self.cache.get_blob(cache_key) {
            self.telemetry.cache_hits.fetch_add(1, Ordering::Relaxed);
            return Ok(CompletedStreamItem {
                request: req,
                bytes: cached,
                source_label: "Cache",
                from_cache: true,
            });
        }

        if let Some(range) = req.range
            && let Ok(Some(full_cached)) = self.cache.get_blob(req.hash)
        {
            let start = usize::try_from(range.start).unwrap_or(usize::MAX);
            let len = usize::try_from(range.len).unwrap_or(usize::MAX);
            if let Some(slice) = full_cached.get(start..start.saturating_add(len)) {
                self.telemetry.cache_hits.fetch_add(1, Ordering::Relaxed);
                return Ok(CompletedStreamItem {
                    request: req,
                    bytes: slice.to_vec(),
                    source_label: "Cache",
                    from_cache: true,
                });
            }
        }

        let (bytes, source_label) = match req.range {
            Some(range) => self.providers.fetch_range_with_source(
                req.hash,
                range,
                req.priority,
                req.expected_range_hash,
            )?,
            None => self
                .providers
                .fetch_blob_with_source(req.hash, req.priority)?,
        };

        if req.range.is_none() {
            let _ = self.cache.put_blob(req.hash, &bytes);
        } else if let Some(range_hash) = req.expected_range_hash {
            let _ = self.cache.put_blob(range_hash, &bytes);
        }

        Ok(CompletedStreamItem {
            request: req,
            bytes,
            source_label,
            from_cache: false,
        })
    }

    fn zone_for_req(&self, req: &StreamRequest) -> FoveaStreamZone {
        let key = (req.hash, req.range.map(|r| (r.start, r.len)));
        self.zone_map
            .get(&key)
            .copied()
            .unwrap_or(FoveaStreamZone::FovealCore)
    }

    fn pop_next_for_zone(&mut self, zone: FoveaStreamZone) -> Option<StreamRequest> {
        for q in &mut self.queues {
            if let Some(idx) = q.iter().position(|req| {
                let key = (req.hash, req.range.map(|r| (r.start, r.len)));
                self.zone_map
                    .get(&key)
                    .copied()
                    .unwrap_or(FoveaStreamZone::FovealCore)
                    == zone
            }) {
                return q.remove(idx);
            }
        }
        None
    }

    fn pop_highest_priority(&mut self) -> Option<StreamRequest> {
        for q in &mut self.queues {
            if let Some(req) = q.pop_front() {
                return Some(req);
            }
        }
        None
    }

    fn sync_p0_counter(&self) {
        self.telemetry.pending_p0_chunks.store(
            u32::try_from(self.queues[0].len()).unwrap_or(u32::MAX),
            Ordering::Relaxed,
        );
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

fn record_zone_bytes(report: &mut FoveatedPumpReport, zone: FoveaStreamZone, bytes: u64) {
    match zone {
        FoveaStreamZone::FovealCore => {
            report.foveal_bytes = report.foveal_bytes.saturating_add(bytes);
        }
        FoveaStreamZone::MidPeriphery => {
            report.mid_bytes = report.mid_bytes.saturating_add(bytes);
        }
        FoveaStreamZone::OuterPeriphery => {
            report.outer_bytes = report.outer_bytes.saturating_add(bytes);
        }
    }
}
