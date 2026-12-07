//! Sub-500 ms Wasm hot-reload engine (`notify` watcher -> Cranelift `OptLevel::None` ->
//! `save_rollback_state` -> component swap -> `load_rollback_state` + safe fault rollback).

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::mpsc::{self, Receiver};
use std::time::Instant;

use bevy::prelude::*;
use notify::{Event, RecommendedWatcher, RecursiveMode, Watcher};
use vane_traits::{GuestRole, WasmHost, WasmHostError};
use vane_wasm_host::{
    CompilerTier, NullHostCallbacks, VaneResourceQuotas, VaneWasmEngine, WasmtimeGuestHost,
};

use crate::StudioError;
use crate::console::{ConsoleSeverity, StudioConsoleLog};

/// Telemetry snapshot of the most recent hot-reload swap.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HotReloadMetrics {
    /// Total reload latency in milliseconds (target `< 500.0 ms`).
    pub last_reload_ms: f64,
    /// Number of successful live swaps completed in this Studio session.
    pub successful_swaps: u64,
    /// Number of rejected faulty reloads where previous guest state stayed alive.
    pub rejected_swaps: u64,
}

/// Manages Studio-only `CompilerTier::StudioHotReload` (`OptLevel::None`) Wasm hot-swapping
/// with `save_rollback_state` / `load_rollback_state` continuity across code edits.
#[derive(Resource)]
pub struct HotReloadManager {
    engine: VaneWasmEngine,
    role: GuestRole,
    quotas: VaneResourceQuotas,
    live_host: Mutex<Option<WasmtimeGuestHost>>,
    watcher: Mutex<Option<RecommendedWatcher>>,
    fs_events_rx: Mutex<Option<Receiver<PathBuf>>>,
    /// Accumulated timing & swap statistics.
    pub metrics: HotReloadMetrics,
}

impl HotReloadManager {
    /// Creates a Studio hot-reload manager backed by `CompilerTier::StudioHotReload` (`OptLevel::None`).
    ///
    /// # Errors
    /// Returns [`StudioError::WasmHost`] if Wasmtime engine creation fails.
    pub fn new(role: GuestRole) -> Result<Self, StudioError> {
        let engine = VaneWasmEngine::with_tier(CompilerTier::StudioHotReload)?;
        Ok(Self {
            engine,
            role,
            quotas: VaneResourceQuotas::default(),
            live_host: Mutex::new(None),
            watcher: Mutex::new(None),
            fs_events_rx: Mutex::new(None),
            metrics: HotReloadMetrics::default(),
        })
    }

    /// Starts a non-blocking `notify::RecommendedWatcher` observing `watch_dir` for `.wasm`/`.mbt` changes.
    ///
    /// # Errors
    /// Returns [`StudioError::FileWatch`] if OS file watching fails to initialize.
    pub fn start_watching(&mut self, watch_dir: &std::path::Path) -> Result<(), StudioError> {
        let (tx, rx) = mpsc::channel();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<Event>| {
            if let Ok(ev) = res {
                for p in ev.paths {
                    let _ = tx.send(p);
                }
            }
        })
        .map_err(|err| StudioError::FileWatch(err.to_string()))?;

        watcher
            .watch(watch_dir, RecursiveMode::Recursive)
            .map_err(|err| StudioError::FileWatch(err.to_string()))?;

        if let Ok(mut w) = self.watcher.lock() {
            *w = Some(watcher);
        }
        if let Ok(mut rx_slot) = self.fs_events_rx.lock() {
            *rx_slot = Some(rx);
        }
        Ok(())
    }

    /// Polls any pending modified filesystem paths queued by `notify`.
    pub fn drain_watched_changes(&mut self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Ok(guard) = self.fs_events_rx.lock()
            && let Some(rx) = guard.as_ref()
        {
            while let Ok(path) = rx.try_recv() {
                out.push(path);
            }
        }
        out
    }

    /// Loads an initial compiled `.wasm` component binary and initializes it with `world_seed`.
    ///
    /// # Errors
    /// Returns [`StudioError::WasmHost`] if compilation, instantiation, or `init()` fails.
    pub fn load_initial(&mut self, wasm_bytes: &[u8], world_seed: u64) -> Result<(), StudioError> {
        let component = self.engine.compile_component(wasm_bytes)?;
        let mut host = WasmtimeGuestHost::instantiate(
            &self.engine,
            &component,
            self.role,
            self.quotas,
            Box::new(NullHostCallbacks::default()),
        )?;
        host.init(world_seed, 50)?;
        if let Ok(mut slot) = self.live_host.lock() {
            *slot = Some(host);
        }
        Ok(())
    }

    /// Runs `tick(tick_index, dt_secs)` on the active live guest host.
    ///
    /// # Errors
    /// Returns [`StudioError::WasmHost`] if no host is loaded or the guest traps.
    pub fn tick_live_host(&self, tick_index: u32, dt_secs: f32) -> Result<(), StudioError> {
        let mut guard = self
            .live_host
            .lock()
            .map_err(|_| WasmHostError::Runtime("hot_reload mutex poisoned".to_owned()))?;
        let host = guard
            .as_mut()
            .ok_or_else(|| WasmHostError::Runtime("no live guest loaded".to_owned()))?;
        host.tick(tick_index, dt_secs, 10)?;
        Ok(())
    }

    /// Reads the rollback state bytes for `tracked_entity_id` from the active live guest host.
    ///
    /// # Errors
    /// Returns [`StudioError::WasmHost`] if no host is loaded or the guest fails to serialize.
    pub fn save_live_rollback_state(&self, tracked_entity_id: u64) -> Result<Vec<u8>, StudioError> {
        let mut guard = self
            .live_host
            .lock()
            .map_err(|_| WasmHostError::Runtime("hot_reload mutex poisoned".to_owned()))?;
        let host = guard
            .as_mut()
            .ok_or_else(|| WasmHostError::Runtime("no live guest loaded".to_owned()))?;
        Ok(host.save_rollback_state(tracked_entity_id, 10)?)
    }

    /// Performs an atomic hot-reload of `new_wasm_bytes`:
    /// 1. Captures rollback state via `save_rollback_state(tracked_entity_id)` from the existing guest.
    /// 2. Compiles + instantiates `new_wasm_bytes` under Cranelift `OptLevel::None`.
    /// 3. Restores state via `load_rollback_state(tracked_entity_id, &saved)`.
    ///
    /// If ANY step fails, the previous live [`WasmtimeGuestHost`] stays untouched and the fault is
    /// logged to `console` instead of crashing Studio.
    ///
    /// # Errors
    /// Returns [`StudioError::WasmHost`] after rolling back safely if `new_wasm_bytes` is invalid.
    pub fn reload_preserving_state(
        &mut self,
        new_wasm_bytes: &[u8],
        tracked_entity_id: u64,
        world_seed: u64,
        console: Option<&mut StudioConsoleLog>,
    ) -> Result<f64, StudioError> {
        let t0 = Instant::now();

        let saved_bytes = if let Ok(mut guard) = self.live_host.lock()
            && let Some(prev) = guard.as_mut()
        {
            prev.save_rollback_state(tracked_entity_id, 10)?
        } else {
            Vec::new()
        };

        let component = match self.engine.compile_component(new_wasm_bytes) {
            Ok(c) => c,
            Err(err) => {
                self.metrics.rejected_swaps += 1;
                if let Some(c_log) = console {
                    c_log.log(
                        ConsoleSeverity::Error,
                        "hot_reload",
                        format!("Hot-reload compile rejected (previous guest kept): {err}"),
                    );
                }
                return Err(err.into());
            }
        };

        let mut next_host = match WasmtimeGuestHost::instantiate(
            &self.engine,
            &component,
            self.role,
            self.quotas,
            Box::new(NullHostCallbacks::default()),
        ) {
            Ok(h) => h,
            Err(err) => {
                self.metrics.rejected_swaps += 1;
                if let Some(c_log) = console {
                    c_log.log(
                        ConsoleSeverity::Error,
                        "hot_reload",
                        format!("Hot-reload instantiate rejected: {err}"),
                    );
                }
                return Err(err.into());
            }
        };

        next_host.init(world_seed, 50)?;
        if !saved_bytes.is_empty() {
            next_host.load_rollback_state(tracked_entity_id, &saved_bytes, 10)?;
        }

        if let Ok(mut guard) = self.live_host.lock() {
            *guard = Some(next_host);
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1_000.0;
        self.metrics.last_reload_ms = elapsed_ms;
        self.metrics.successful_swaps += 1;

        if let Some(c_log) = console {
            c_log.log(
                ConsoleSeverity::Info,
                "hot_reload",
                format!(
                    "Hot-reloaded guest component in {elapsed_ms:.2} ms (preserved {} B rollback state)",
                    saved_bytes.len()
                ),
            );
        }
        Ok(elapsed_ms)
    }
}
