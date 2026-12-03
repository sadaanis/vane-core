//! Runtime low-spec & bandwidth degradation watchdog scaffolding.
//!
//! Tracks rolling frame-time samples (`ms`) and active concurrent streaming load, emitting
//! hysteresis-stabilized [`DegradationTier`] transitions so Phase 6 streaming (`vane-stream`),
//! Phase 10 VFX/volumetrics, and Studio telemetry can gracefully maintain target frame pacing.

use std::collections::VecDeque;

use bevy::prelude::*;
use tracing::info;

/// Adaptive quality/streaming degradation tier chosen by [`PerformanceWatchdog`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum DegradationTier {
    /// Full quality: normal streaming concurrency, volumetrics, and shadow cascades.
    #[default]
    Full,
    /// Moderate pressure: trim optional particle density and background prefetch streams.
    ReducedEffects,
    /// Heavy GPU/CPU or bandwidth saturation: prioritize core gameplay frame pacing & collision.
    MinimalBudget,
}

/// Configuration thresholds for [`PerformanceWatchdog`].
#[derive(Debug, Clone, Copy)]
pub struct WatchdogConfig {
    /// Number of rolling frames averaged before changing tiers (`30` = 0.5 s at 60 FPS).
    pub window_frames: usize,
    /// Frame-time threshold (`ms`) above which tier steps down to [`DegradationTier::ReducedEffects`].
    pub warn_frame_ms: f32,
    /// Frame-time threshold (`ms`) above which tier steps down to [`DegradationTier::MinimalBudget`].
    pub critical_frame_ms: f32,
    /// Active concurrent asset stream ceiling before stepping down quality.
    pub max_concurrent_streams: u32,
    /// Consecutive healthy windows required before upgrading back toward [`DegradationTier::Full`].
    pub recovery_hysteresis_frames: u32,
}

impl Default for WatchdogConfig {
    fn default() -> Self {
        Self {
            window_frames: 30,
            warn_frame_ms: 20.0,     // < 50 FPS
            critical_frame_ms: 33.3, // < 30 FPS
            max_concurrent_streams: 8,
            recovery_hysteresis_frames: 90,
        }
    }
}

/// Bevy resource monitoring live frame pacing and concurrent streaming pressure.
#[derive(Resource, Debug, Clone)]
pub struct PerformanceWatchdog {
    config: WatchdogConfig,
    frame_ms_window: VecDeque<f32>,
    active_streams: u32,
    tier: DegradationTier,
    healthy_streak: u32,
}

impl Default for PerformanceWatchdog {
    fn default() -> Self {
        Self::new(WatchdogConfig::default())
    }
}

impl PerformanceWatchdog {
    /// Creates a new [`PerformanceWatchdog`] with `config`.
    pub fn new(config: WatchdogConfig) -> Self {
        let cap = config.window_frames.max(1);
        Self {
            config,
            frame_ms_window: VecDeque::with_capacity(cap),
            active_streams: 0,
            tier: DegradationTier::Full,
            healthy_streak: 0,
        }
    }

    /// Updates the count of currently active concurrent asset downloads/streams.
    pub const fn set_active_streams(&mut self, streams: u32) {
        self.active_streams = streams;
    }

    /// Returns the currently active [`DegradationTier`].
    pub const fn tier(&self) -> DegradationTier {
        self.tier
    }

    /// Returns the rolling average frame time in milliseconds.
    pub fn rolling_avg_frame_ms(&self) -> f32 {
        if self.frame_ms_window.is_empty() {
            return 0.0;
        }
        let sum: f32 = self.frame_ms_window.iter().copied().sum();
        #[allow(clippy::cast_precision_loss)]
        {
            sum / (self.frame_ms_window.len() as f32)
        }
    }

    /// Records one frame duration in milliseconds and updates [`Self::tier`] with hysteresis.
    pub fn observe_frame(&mut self, frame_ms: f32) -> DegradationTier {
        let cap = self.config.window_frames.max(1);
        if self.frame_ms_window.len() >= cap {
            self.frame_ms_window.pop_front();
        }
        self.frame_ms_window.push_back(frame_ms.max(0.0));

        let avg = self.rolling_avg_frame_ms();
        let target = if avg >= self.config.critical_frame_ms
            || self.active_streams > self.config.max_concurrent_streams.saturating_mul(2)
        {
            DegradationTier::MinimalBudget
        } else if avg >= self.config.warn_frame_ms
            || self.active_streams > self.config.max_concurrent_streams
        {
            DegradationTier::ReducedEffects
        } else {
            DegradationTier::Full
        };

        match target.cmp(&self.tier) {
            std::cmp::Ordering::Greater => {
                // Immediate degrade to protect frame pacing.
                self.tier = target;
                self.healthy_streak = 0;
            }
            std::cmp::Ordering::Less => {
                self.healthy_streak = self.healthy_streak.saturating_add(1);
                if self.healthy_streak >= self.config.recovery_hysteresis_frames {
                    self.tier = target;
                    self.healthy_streak = 0;
                }
            }
            std::cmp::Ordering::Equal => {
                self.healthy_streak = 0;
            }
        }
        self.tier
    }
}

/// Bevy plugin registering [`PerformanceWatchdog`] and sampling real frame times every [`Update`].
#[derive(Debug, Clone, Copy, Default)]
pub struct VaneWatchdogPlugin;

impl Plugin for VaneWatchdogPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PerformanceWatchdog>()
            .add_systems(Update, sample_frame_watchdog);
    }
}

fn sample_frame_watchdog(time: Res<Time>, mut watchdog: ResMut<PerformanceWatchdog>) {
    let prev = watchdog.tier();
    let frame_ms = time.delta_secs() * 1_000.0;
    let next = watchdog.observe_frame(frame_ms);
    if next != prev {
        info!(
            from = ?prev,
            to = ?next,
            avg_frame_ms = watchdog.rolling_avg_frame_ms(),
            "Vane runtime performance watchdog adjusted degradation tier"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_degrades_immediately_and_recovers_with_hysteresis() {
        let mut wd = PerformanceWatchdog::new(WatchdogConfig {
            window_frames: 4,
            warn_frame_ms: 20.0,
            critical_frame_ms: 33.3,
            max_concurrent_streams: 4,
            recovery_hysteresis_frames: 5,
        });

        assert_eq!(wd.tier(), DegradationTier::Full);
        for _ in 0..4 {
            wd.observe_frame(40.0);
        }
        assert_eq!(wd.tier(), DegradationTier::MinimalBudget);

        // Must NOT flap back on a single fast frame.
        for _ in 0..4 {
            wd.observe_frame(8.0);
        }
        assert_eq!(wd.tier(), DegradationTier::MinimalBudget);

        // Sustained healthy frames cross hysteresis and recover cleanly.
        for _ in 0..6 {
            wd.observe_frame(8.0);
        }
        assert_eq!(wd.tier(), DegradationTier::Full);
    }
}
