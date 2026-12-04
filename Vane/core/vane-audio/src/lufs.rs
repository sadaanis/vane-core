//! Broadcast-grade EBU R128 loudness metering (`ebur128 0.1.11`) and calibrated reference signals.
//!
//! Uses `ebur128::Mode::HISTOGRAM` so integrated (global), short-term (3 s), momentary (400 ms),
//! sample-peak, and true-peak measurements execute with **zero heap allocations** and **zero
//! mutex locks** on the real-time Firewheel audio render thread.

use core::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use bevy::prelude::Component;
use ebur128::{EbuR128, Mode};
use firewheel::{
    channel_config::{ChannelConfig, ChannelCount},
    diff::{Diff, Patch},
    event::ProcEvents,
    node::{
        AudioNode, AudioNodeInfo, AudioNodeProcessor, ConstructProcessorContext, NodeError,
        ProcBuffers, ProcExtra, ProcInfo, ProcStreamCtx, ProcessStatus,
    },
};

use crate::AudioError;

/// Lock-free snapshot of EBU R128 loudness and peak telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoudnessReading {
    /// Integrated (global) loudness in LUFS.
    pub integrated_lufs: f64,
    /// Short-term (3-second sliding window) loudness in LUFS.
    pub short_term_lufs: f64,
    /// Momentary (400 ms sliding window) loudness in LUFS.
    pub momentary_lufs: f64,
    /// Maximum sample peak across all channels in dBFS.
    pub max_sample_peak_dbfs: f64,
    /// Maximum oversampled true peak across all channels in dBFS.
    pub max_true_peak_dbfs: f64,
}

/// Lock-free atomic bridge shared between [`VaneLoudnessProcessor`] (audio thread) and the UI /
/// telemetry thread.
#[derive(Debug)]
pub struct SharedLoudnessState {
    integrated_lufs: AtomicU64,
    short_term_lufs: AtomicU64,
    momentary_lufs: AtomicU64,
    sample_peak_dbfs: AtomicU64,
    true_peak_dbfs: AtomicU64,
}

impl Default for SharedLoudnessState {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedLoudnessState {
    /// Creates a new initialized atomic loudness telemetry store (`-inf` dB / LUFS).
    pub fn new() -> Self {
        let neg_inf = f64::NEG_INFINITY.to_bits();
        Self {
            integrated_lufs: AtomicU64::new(neg_inf),
            short_term_lufs: AtomicU64::new(neg_inf),
            momentary_lufs: AtomicU64::new(neg_inf),
            sample_peak_dbfs: AtomicU64::new(neg_inf),
            true_peak_dbfs: AtomicU64::new(neg_inf),
        }
    }

    /// Reads the latest lock-free [`LoudnessReading`].
    pub fn read(&self) -> LoudnessReading {
        LoudnessReading {
            integrated_lufs: f64::from_bits(self.integrated_lufs.load(Ordering::Relaxed)),
            short_term_lufs: f64::from_bits(self.short_term_lufs.load(Ordering::Relaxed)),
            momentary_lufs: f64::from_bits(self.momentary_lufs.load(Ordering::Relaxed)),
            max_sample_peak_dbfs: f64::from_bits(self.sample_peak_dbfs.load(Ordering::Relaxed)),
            max_true_peak_dbfs: f64::from_bits(self.true_peak_dbfs.load(Ordering::Relaxed)),
        }
    }

    fn store(&self, reading: LoudnessReading) {
        self.integrated_lufs
            .store(reading.integrated_lufs.to_bits(), Ordering::Relaxed);
        self.short_term_lufs
            .store(reading.short_term_lufs.to_bits(), Ordering::Relaxed);
        self.momentary_lufs
            .store(reading.momentary_lufs.to_bits(), Ordering::Relaxed);
        self.sample_peak_dbfs
            .store(reading.max_sample_peak_dbfs.to_bits(), Ordering::Relaxed);
        self.true_peak_dbfs
            .store(reading.max_true_peak_dbfs.to_bits(), Ordering::Relaxed);
    }
}

/// Converts linear amplitude peak to dBFS (`20 * log10(peak)`).
pub fn linear_to_dbfs(peak: f64) -> f64 {
    if peak <= 1e-12 {
        f64::NEG_INFINITY
    } else {
        20.0 * peak.log10()
    }
}

/// Standalone EBU R128 loudness meter wrapping [`ebur128::EbuR128`] in zero-allocation
/// `Mode::HISTOGRAM` mode.
pub struct EbuR128Meter {
    inner: EbuR128,
    channels: u32,
}

impl EbuR128Meter {
    /// Constructs a new histogram-backed EBU R128 meter for `channels` at `sample_rate_hz`.
    ///
    /// # Errors
    /// Returns [`AudioError::Meter`] if `ebur128` rejects the channel count or sample rate.
    pub fn new(channels: u32, sample_rate_hz: u32) -> Result<Self, AudioError> {
        let mode =
            Mode::I | Mode::S | Mode::M | Mode::SAMPLE_PEAK | Mode::TRUE_PEAK | Mode::HISTOGRAM;
        let inner = EbuR128::new(channels, sample_rate_hz, mode)
            .map_err(|err| AudioError::Meter(format!("ebur128 init failed: {err:?}")))?;
        Ok(Self { inner, channels })
    }

    /// Feeds planar `f32` channel slices into the meter with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`AudioError::Meter`] if the slice count does not match `channels`.
    pub fn add_planar_f32(&mut self, channels: &[&[f32]]) -> Result<(), AudioError> {
        self.inner
            .add_frames_planar_f32(channels)
            .map_err(|err| AudioError::Meter(format!("ebur128 add_frames_planar_f32: {err:?}")))
    }

    /// Feeds interleaved `f32` frames into the meter with zero heap allocations.
    ///
    /// # Errors
    /// Returns [`AudioError::Meter`] if `frames.len()` is not a multiple of `channels`.
    pub fn add_interleaved_f32(&mut self, frames: &[f32]) -> Result<(), AudioError> {
        self.inner
            .add_frames_f32(frames)
            .map_err(|err| AudioError::Meter(format!("ebur128 add_frames_f32: {err:?}")))
    }

    /// Resets integrated and sliding-window measurements.
    pub fn reset(&mut self) {
        self.inner.reset();
    }

    /// Computes the current [`LoudnessReading`].
    pub fn reading(&self) -> LoudnessReading {
        let integrated_lufs = self.inner.loudness_global().unwrap_or(f64::NEG_INFINITY);
        let short_term_lufs = self.inner.loudness_shortterm().unwrap_or(f64::NEG_INFINITY);
        let momentary_lufs = self.inner.loudness_momentary().unwrap_or(f64::NEG_INFINITY);

        let mut max_sample_peak = 0.0f64;
        let mut max_true_peak = 0.0f64;
        for ch in 0..self.channels {
            if let Ok(sp) = self.inner.sample_peak(ch) {
                max_sample_peak = max_sample_peak.max(sp);
            }
            if let Ok(tp) = self.inner.true_peak(ch) {
                max_true_peak = max_true_peak.max(tp);
            }
        }

        LoudnessReading {
            integrated_lufs,
            short_term_lufs,
            momentary_lufs,
            max_sample_peak_dbfs: linear_to_dbfs(max_sample_peak),
            max_true_peak_dbfs: linear_to_dbfs(max_true_peak),
        }
    }
}

/// Firewheel pass-through EBU R128 loudness metering node (stereo in -> stereo out).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Component, Diff, Patch)]
pub struct VaneLoudnessNode {
    /// Increment to reset integrated & peak history on the audio thread.
    pub reset_generation: u64,
}

/// Configuration for [`VaneLoudnessNode`].
#[derive(Debug, Clone, Component)]
pub struct VaneLoudnessConfig {
    /// Shared atomic telemetry store updated on every processed block.
    pub state: Arc<SharedLoudnessState>,
}

impl PartialEq for VaneLoudnessConfig {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl Default for VaneLoudnessConfig {
    fn default() -> Self {
        Self {
            state: Arc::new(SharedLoudnessState::new()),
        }
    }
}

impl AudioNode for VaneLoudnessNode {
    type Configuration = VaneLoudnessConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_ebur128_loudness")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::STEREO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        let meter = EbuR128Meter::new(2, cx.stream_info.sample_rate.get())
            .map_err(|err| NodeError(Box::new(std::io::Error::other(err.to_string()))))?;
        Ok(VaneLoudnessProcessor {
            meter,
            state: Arc::clone(&config.state),
            reset_generation: self.reset_generation,
        })
    }
}

struct VaneLoudnessProcessor {
    meter: EbuR128Meter,
    state: Arc<SharedLoudnessState>,
    reset_generation: u64,
}

impl AudioNodeProcessor for VaneLoudnessProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<VaneLoudnessNode>() {
            let VaneLoudnessNodePatch::ResetGeneration(generation) = patch;
            if generation != self.reset_generation {
                self.reset_generation = generation;
                self.meter.reset();
            }
        }
    }

    fn process(
        &mut self,
        info: &ProcInfo,
        buffers: ProcBuffers,
        _extra: &mut ProcExtra,
    ) -> ProcessStatus {
        let frames = info.frames;
        let in0 = &buffers.inputs[0][..frames];
        let in1 = &buffers.inputs[1][..frames];
        let _ = self.meter.add_planar_f32(&[in0, in1]);
        self.state.store(self.meter.reading());
        ProcessStatus::Bypass
    }

    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        if let Ok(meter) = EbuR128Meter::new(2, stream_info.sample_rate.get()) {
            self.meter = meter;
        }
    }
}

/// Generates deterministic stereo pink noise (Paul Kellet's 7-pole approximation) calibrated to
/// `target_lufs` (e.g. `-14.0 LUFS`) measured by `ebur128`.
///
/// # Errors
/// Returns [`AudioError::Meter`] if `ebur128` fails to calibrate the generated buffer.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Scalar calibration gain in dB maps cleanly from f64 to f32"
)]
pub fn generate_calibrated_pink_noise(
    sample_rate_hz: u32,
    duration_secs: f32,
    target_lufs: f64,
    seed: u64,
) -> Result<(Vec<f32>, Vec<f32>), AudioError> {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        reason = "Positive finite duration * sample_rate fits in usize"
    )]
    let frames = (sample_rate_hz as f32 * duration_secs.max(0.5)) as usize;
    let mut left = Vec::with_capacity(frames);
    let mut right = Vec::with_capacity(frames);

    // Deterministic SplitMix64 PRNG + Paul Kellet pinking filter.
    let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_white = || -> f32 {
        rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        // Map top 24 bits to [-1.0, 1.0].
        #[expect(
            clippy::cast_precision_loss,
            reason = "24-bit uniform mantissa maps exactly to f32"
        )]
        let unit = ((z >> 40) as f32) / ((1u32 << 24) as f32);
        unit * 2.0 - 1.0
    };

    let mut b = [0.0f32; 7];
    for _ in 0..frames {
        let white = next_white();
        b[0] = 0.99886 * b[0] + white * 0.055_517_9;
        b[1] = 0.99332 * b[1] + white * 0.075_075_9;
        b[2] = 0.96900 * b[2] + white * 0.153_852;
        b[3] = 0.86650 * b[3] + white * 0.310_485_6;
        b[4] = 0.55000 * b[4] + white * 0.532_952_2;
        b[5] = -0.7616 * b[5] - white * 0.016_898_0;
        let pink = (b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + white * 0.5362) * 0.08;
        b[6] = white * 0.115_926;
        left.push(pink);
        right.push(pink);
    }

    let mut meter = EbuR128Meter::new(2, sample_rate_hz)?;
    meter.add_planar_f32(&[&left, &right])?;
    let measured = meter.reading().integrated_lufs;
    if !measured.is_finite() {
        return Err(AudioError::Meter(
            "pink noise calibration produced non-finite LUFS".to_owned(),
        ));
    }
    let delta_db = target_lufs - measured;
    let gain = 10.0f64.powf(delta_db / 20.0) as f32;
    for s in &mut left {
        *s *= gain;
    }
    for s in &mut right {
        *s *= gain;
    }

    Ok((left, right))
}
