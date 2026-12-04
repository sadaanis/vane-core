//! Creator bus topology, lock-free DSP effects, automatic bus ducking, priority voice stealing,
//! broadcast master limiting (`<= -0.3 dBFS`), and `bevy_seedling` / `FirewheelContext` wiring.
//!
//! All DSP processors in this module execute with **zero heap allocations** and **zero mutex
//! locks** on the real-time audio render thread.

use core::f32::consts::TAU;
use std::num::NonZeroU32;
use std::sync::Arc;

use audioadapter_buffers::direct::InterleavedSlice;
use bevy::prelude::*;
use bevy_seedling::prelude::*;
use firewheel::{
    ActivateInfo, FirewheelConfig, FirewheelContext,
    backend::BackendProcessInfo,
    channel_config::{ChannelConfig, ChannelCount},
    diff::{Diff, Patch},
    event::ProcEvents,
    node::{
        AudioNode, AudioNodeInfo, AudioNodeProcessor, ConstructProcessorContext, NodeError, NodeID,
        ProcBuffers, ProcExtra, ProcInfo, ProcStreamCtx, ProcessStatus, StreamStatus,
    },
    nodes::{freeverb::FreeverbNode, volume::VolumeNode},
    processor::FirewheelProcessor,
};

use crate::AudioError;
use crate::fallback_panner::SpatialParams;
use crate::lufs::{LoudnessReading, SharedLoudnessState, VaneLoudnessConfig, VaneLoudnessNode};
use crate::steam_audio_node::{SpatialBackendMode, SteamAudioNode, SteamAudioNodeConfig};

/// Canonical master limiter ceiling in dBFS (`-0.3 dBFS` strict broadcast ceiling).
pub const MASTER_LIMITER_CEILING_DBFS: f32 = -0.3;

/// Converts decibels to linear amplitude multiplier (`10^(db / 20)`).
pub fn db_to_linear(db: f32) -> f32 {
    if db <= -96.0 {
        0.0
    } else {
        10.0f32.powf(db / 20.0)
    }
}

/// Canonical creator mixer bus identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AudioBusId {
    /// Final stereo master bus feeding master limiter & EBU R128 loudness meter.
    Master,
    /// Sound effects bus (weapons, impacts, footsteps, thrusters).
    Sfx,
    /// Dynamic music bus (auto-ducked by voice / high-priority stingers).
    Music,
    /// Spatial and radio player voice bus.
    Voice,
    /// Environmental ambience & weather beds.
    Ambience,
    /// Creator-defined auxiliary or custom submix bus.
    Custom(u16),
}

impl AudioBusId {
    /// Maps a numeric command-buffer `bus_id` into an [`AudioBusId`].
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            0 => Self::Master,
            1 => Self::Sfx,
            2 => Self::Music,
            3 => Self::Voice,
            4 => Self::Ambience,
            other =>
            {
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Custom bus IDs are 16-bit creator indices"
                )]
                Self::Custom(other as u16)
            }
        }
    }

    /// Returns the numeric wire identifier for this bus.
    pub const fn to_raw(self) -> u32 {
        match self {
            Self::Master => 0,
            Self::Sfx => 1,
            Self::Music => 2,
            Self::Voice => 3,
            Self::Ambience => 4,
            Self::Custom(id) => id as u32,
        }
    }
}

/// `bevy_seedling` node label for the `SFX` mixer bus.
#[derive(NodeLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct SfxBusLabel;

/// `bevy_seedling` node label for the `Music` mixer bus.
#[derive(NodeLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct MusicBusLabel;

/// `bevy_seedling` node label for the `Voice` mixer bus.
#[derive(NodeLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct VoiceBusLabel;

/// `bevy_seedling` node label for the `Ambience` mixer bus.
#[derive(NodeLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct AmbienceBusLabel;

/// `bevy_seedling` node label for the shared convolution/algorithmic reverb auxiliary bus.
#[derive(NodeLabel, Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReverbAuxBusLabel;

// ---------------------------------------------------------------------------
// 1. Lock-Free Master Brickwall Limiter Node (strictly <= -0.3 dBFS)
// ---------------------------------------------------------------------------

/// Pre-allocated lookahead ring length per channel for [`MasterBrickwallLimiterNode`] (`256` frames =
/// `5.33 ms` at `48 kHz`, zero heap allocation on audio thread).
const LIMITER_MAX_LOOKAHEAD_FRAMES: usize = 256;

/// Lock-free broadcast lookahead + brickwall master limiter Firewheel node.
///
/// Guarantees every output sample obeys `|sample| <= 10^(ceiling_dbfs / 20)` (default `-0.3 dBFS`).
#[derive(Debug, Clone, Copy, PartialEq, Component, Diff, Patch)]
pub struct MasterBrickwallLimiterNode {
    /// Output peak ceiling in dBFS (default `-0.3 dBFS`).
    pub ceiling_dbfs: f32,
    /// Release time constant in seconds (default `0.08 s`).
    pub release_secs: f32,
    /// Lookahead window in seconds (`0.002 s` default, clamped to pre-allocated ring).
    pub lookahead_secs: f32,
}

impl Default for MasterBrickwallLimiterNode {
    fn default() -> Self {
        Self {
            ceiling_dbfs: MASTER_LIMITER_CEILING_DBFS,
            release_secs: 0.08,
            lookahead_secs: 0.002,
        }
    }
}

/// Configuration for [`MasterBrickwallLimiterNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Component)]
pub struct MasterBrickwallLimiterConfig;

impl AudioNode for MasterBrickwallLimiterNode {
    type Configuration = MasterBrickwallLimiterConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_master_brickwall_limiter")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::STEREO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        _config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        Ok(MasterBrickwallLimiterProcessor::new(
            *self,
            cx.stream_info.sample_rate.get(),
        ))
    }
}

struct MasterBrickwallLimiterProcessor {
    params: MasterBrickwallLimiterNode,
    sample_rate: f32,
    ring_l: [f32; LIMITER_MAX_LOOKAHEAD_FRAMES],
    ring_r: [f32; LIMITER_MAX_LOOKAHEAD_FRAMES],
    write_idx: usize,
    gain: f32,
}

impl MasterBrickwallLimiterProcessor {
    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates fit cleanly in f32"
    )]
    const fn new(params: MasterBrickwallLimiterNode, sample_rate: u32) -> Self {
        Self {
            params,
            sample_rate: sample_rate as f32,
            ring_l: [0.0; LIMITER_MAX_LOOKAHEAD_FRAMES],
            ring_r: [0.0; LIMITER_MAX_LOOKAHEAD_FRAMES],
            write_idx: 0,
            gain: 1.0,
        }
    }
}

impl AudioNodeProcessor for MasterBrickwallLimiterProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<MasterBrickwallLimiterNode>() {
            match patch {
                MasterBrickwallLimiterNodePatch::CeilingDbfs(v) => self.params.ceiling_dbfs = v,
                MasterBrickwallLimiterNodePatch::ReleaseSecs(v) => self.params.release_secs = v,
                MasterBrickwallLimiterNodePatch::LookaheadSecs(v) => {
                    self.params.lookahead_secs = v;
                }
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Lookahead frame count is clamped to [1, LIMITER_MAX_LOOKAHEAD_FRAMES - 1]"
    )]
    fn process(
        &mut self,
        info: &ProcInfo,
        buffers: ProcBuffers,
        _extra: &mut ProcExtra,
    ) -> ProcessStatus {
        let frames = info.frames;
        let ceiling = db_to_linear(self.params.ceiling_dbfs.clamp(-24.0, 0.0));
        let lookahead = ((self.params.lookahead_secs.clamp(0.0, 0.005) * self.sample_rate)
            as usize)
            .clamp(1, LIMITER_MAX_LOOKAHEAD_FRAMES - 1);
        let release_coeff = (-1.0 / (self.params.release_secs.max(0.005) * self.sample_rate)).exp();

        let in_l = &buffers.inputs[0][..frames];
        let in_r = &buffers.inputs[1][..frames];
        let (left_slice, right_rest) = buffers.outputs.split_at_mut(1);
        let out_l = &mut left_slice[0][..frames];
        let out_r = &mut right_rest[0][..frames];

        for i in 0..frames {
            let xl = in_l[i];
            let xr = in_r[i];

            self.ring_l[self.write_idx] = xl;
            self.ring_r[self.write_idx] = xr;

            let read_idx = (self.write_idx + LIMITER_MAX_LOOKAHEAD_FRAMES - lookahead)
                & (LIMITER_MAX_LOOKAHEAD_FRAMES - 1);
            let delayed_l = self.ring_l[read_idx];
            let delayed_r = self.ring_r[read_idx];

            // Lookahead + delayed peak detector for instant gain reduction before peak arrives.
            let peak = xl
                .abs()
                .max(xr.abs())
                .max(delayed_l.abs())
                .max(delayed_r.abs());
            let target_gain = if peak > ceiling && peak > 1e-9 {
                ceiling / peak
            } else {
                1.0
            };

            if target_gain < self.gain {
                // Instant attack prevents lookahead overshoot.
                self.gain = target_gain;
            } else {
                // Smooth release back toward unity.
                self.gain = target_gain + release_coeff * (self.gain - target_gain);
            }

            // Hard brickwall safety clamp guarantees strict <= ceiling_dbfs on every sample.
            out_l[i] = (delayed_l * self.gain).clamp(-ceiling, ceiling);
            out_r[i] = (delayed_r * self.gain).clamp(-ceiling, ceiling);

            self.write_idx = (self.write_idx + 1) & (LIMITER_MAX_LOOKAHEAD_FRAMES - 1);
        }

        ProcessStatus::OutputsModified
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates fit cleanly in f32"
    )]
    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        self.sample_rate = stream_info.sample_rate.get() as f32;
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.write_idx = 0;
        self.gain = 1.0;
    }
}

// ---------------------------------------------------------------------------
// 2. Lock-Free Bus Ducking Envelope Node
// ---------------------------------------------------------------------------

/// Lock-free triggered bus ducking node (attack -> hold -> release gain reduction).
#[derive(Debug, Clone, Copy, PartialEq, Component, Diff, Patch)]
pub struct BusDuckingNode {
    /// Incrementing trigger counter — bumping triggers a new ducking envelope.
    pub trigger_generation: u64,
    /// Attenuation depth in dB (`[-48.0, 0.0]`, e.g. `-12.0`).
    pub duck_db: f32,
    /// Attack ramp duration in seconds.
    pub attack_secs: f32,
    /// Hold duration in seconds.
    pub hold_secs: f32,
    /// Release ramp duration in seconds.
    pub release_secs: f32,
}

impl Default for BusDuckingNode {
    fn default() -> Self {
        Self {
            trigger_generation: 0,
            duck_db: -9.0,
            attack_secs: 0.02,
            hold_secs: 0.35,
            release_secs: 0.30,
        }
    }
}

/// Configuration for [`BusDuckingNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Component)]
pub struct BusDuckingConfig;

impl AudioNode for BusDuckingNode {
    type Configuration = BusDuckingConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_bus_ducking")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::STEREO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        _config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        Ok(BusDuckingProcessor {
            params: *self,
            last_generation: self.trigger_generation,
            #[expect(
                clippy::cast_precision_loss,
                reason = "Audio sample rates fit cleanly in f32"
            )]
            sample_rate: cx.stream_info.sample_rate.get() as f32,
            current_gain: 1.0,
            hold_samples_remaining: 0,
            attacking: false,
        })
    }
}

struct BusDuckingProcessor {
    params: BusDuckingNode,
    last_generation: u64,
    sample_rate: f32,
    current_gain: f32,
    hold_samples_remaining: u32,
    attacking: bool,
}

impl AudioNodeProcessor for BusDuckingProcessor {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Bounded positive hold duration in samples fits in u32"
    )]
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<BusDuckingNode>() {
            match patch {
                BusDuckingNodePatch::TriggerGeneration(generation) => {
                    self.params.trigger_generation = generation;
                    if generation != self.last_generation {
                        self.last_generation = generation;
                        self.attacking = true;
                        self.hold_samples_remaining =
                            (self.params.hold_secs.clamp(0.0, 60.0) * self.sample_rate) as u32;
                    }
                }
                BusDuckingNodePatch::DuckDb(v) => self.params.duck_db = v,
                BusDuckingNodePatch::AttackSecs(v) => self.params.attack_secs = v,
                BusDuckingNodePatch::HoldSecs(v) => self.params.hold_secs = v,
                BusDuckingNodePatch::ReleaseSecs(v) => self.params.release_secs = v,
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
        let duck_linear = db_to_linear(self.params.duck_db.clamp(-48.0, 0.0));
        let attack_step = 1.0 / (self.params.attack_secs.max(0.001) * self.sample_rate);
        let release_step = 1.0 / (self.params.release_secs.max(0.005) * self.sample_rate);

        let in_l = &buffers.inputs[0][..frames];
        let in_r = &buffers.inputs[1][..frames];
        let (left_slice, right_rest) = buffers.outputs.split_at_mut(1);
        let out_l = &mut left_slice[0][..frames];
        let out_r = &mut right_rest[0][..frames];

        for i in 0..frames {
            if self.attacking {
                self.current_gain = (self.current_gain - attack_step).max(duck_linear);
                if (self.current_gain - duck_linear).abs() <= 1e-4 {
                    self.current_gain = duck_linear;
                    self.attacking = false;
                }
            } else if self.hold_samples_remaining > 0 {
                self.hold_samples_remaining -= 1;
            } else if self.current_gain < 1.0 {
                self.current_gain = (self.current_gain + release_step).min(1.0);
            }

            out_l[i] = in_l[i] * self.current_gain;
            out_r[i] = in_r[i] * self.current_gain;
        }

        ProcessStatus::OutputsModified
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates fit cleanly in f32"
    )]
    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        self.sample_rate = stream_info.sample_rate.get() as f32;
    }
}

// ---------------------------------------------------------------------------
// 3. Lock-Free 3-Band Parametric EQ, Bus Compressor & Stereo Delay Nodes
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
struct BiquadState {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl BiquadState {
    fn set_peaking(&mut self, sample_rate: f32, freq_hz: f32, q: f32, gain_db: f32) {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = TAU * (freq_hz.clamp(20.0, sample_rate * 0.45) / sample_rate);
        let alpha = w0.sin() / (2.0 * q.max(0.1));
        let cos_w0 = w0.cos();

        let b0 = 1.0 + alpha * a;
        let b1 = -2.0 * cos_w0;
        let b2 = 1.0 - alpha * a;
        let a0 = 1.0 + alpha / a;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha / a;

        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = a1 / a0;
        self.a2 = a2 / a0;
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Lock-free 3-band stereo parametric EQ Firewheel node (`low`, `mid`, `high` peaking bands).
#[derive(Debug, Clone, Copy, PartialEq, Component, Diff, Patch)]
pub struct ParametricEqNode {
    /// Low band gain in dB (`120 Hz`, `Q = 0.7`).
    pub low_gain_db: f32,
    /// Mid band center frequency in Hz (default `1_200 Hz`).
    pub mid_freq_hz: f32,
    /// Mid band gain in dB (`Q = 1.0`).
    pub mid_gain_db: f32,
    /// High band gain in dB (`6_000 Hz`, `Q = 0.7`).
    pub high_gain_db: f32,
}

impl Default for ParametricEqNode {
    fn default() -> Self {
        Self {
            low_gain_db: 0.0,
            mid_freq_hz: 1_200.0,
            mid_gain_db: 0.0,
            high_gain_db: 0.0,
        }
    }
}

/// Configuration for [`ParametricEqNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Component)]
pub struct ParametricEqConfig;

impl AudioNode for ParametricEqNode {
    type Configuration = ParametricEqConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_parametric_eq")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::STEREO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        _config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        #[expect(
            clippy::cast_precision_loss,
            reason = "Audio sample rates fit cleanly in f32"
        )]
        let sr = cx.stream_info.sample_rate.get() as f32;
        let mut proc = ParametricEqProcessor {
            params: *self,
            sample_rate: sr,
            bands_l: [BiquadState::default(); 3],
            bands_r: [BiquadState::default(); 3],
        };
        proc.recompute_coeffs();
        Ok(proc)
    }
}

struct ParametricEqProcessor {
    params: ParametricEqNode,
    sample_rate: f32,
    bands_l: [BiquadState; 3],
    bands_r: [BiquadState; 3],
}

impl ParametricEqProcessor {
    fn recompute_coeffs(&mut self) {
        self.bands_l[0].set_peaking(self.sample_rate, 120.0, 0.7, self.params.low_gain_db);
        self.bands_r[0].set_peaking(self.sample_rate, 120.0, 0.7, self.params.low_gain_db);
        self.bands_l[1].set_peaking(
            self.sample_rate,
            self.params.mid_freq_hz,
            1.0,
            self.params.mid_gain_db,
        );
        self.bands_r[1].set_peaking(
            self.sample_rate,
            self.params.mid_freq_hz,
            1.0,
            self.params.mid_gain_db,
        );
        self.bands_l[2].set_peaking(self.sample_rate, 6_000.0, 0.7, self.params.high_gain_db);
        self.bands_r[2].set_peaking(self.sample_rate, 6_000.0, 0.7, self.params.high_gain_db);
    }
}

impl AudioNodeProcessor for ParametricEqProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        let mut dirty = false;
        for patch in events.drain_patches::<ParametricEqNode>() {
            dirty = true;
            match patch {
                ParametricEqNodePatch::LowGainDb(v) => self.params.low_gain_db = v,
                ParametricEqNodePatch::MidFreqHz(v) => self.params.mid_freq_hz = v,
                ParametricEqNodePatch::MidGainDb(v) => self.params.mid_gain_db = v,
                ParametricEqNodePatch::HighGainDb(v) => self.params.high_gain_db = v,
            }
        }
        if dirty {
            self.recompute_coeffs();
        }
    }

    fn process(
        &mut self,
        info: &ProcInfo,
        buffers: ProcBuffers,
        _extra: &mut ProcExtra,
    ) -> ProcessStatus {
        let frames = info.frames;
        let in_l = &buffers.inputs[0][..frames];
        let in_r = &buffers.inputs[1][..frames];
        let (left_slice, right_rest) = buffers.outputs.split_at_mut(1);
        let out_l = &mut left_slice[0][..frames];
        let out_r = &mut right_rest[0][..frames];

        for i in 0..frames {
            let mut xl = in_l[i];
            let mut xr = in_r[i];
            for band in 0..3 {
                xl = self.bands_l[band].tick(xl);
                xr = self.bands_r[band].tick(xr);
            }
            out_l[i] = xl;
            out_r[i] = xr;
        }
        ProcessStatus::OutputsModified
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates fit cleanly in f32"
    )]
    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        self.sample_rate = stream_info.sample_rate.get() as f32;
        self.recompute_coeffs();
    }
}

/// Lock-free stereo feed-forward bus compressor Firewheel node.
#[derive(Debug, Clone, Copy, PartialEq, Component, Diff, Patch)]
pub struct BusCompressorNode {
    /// Compression threshold in dBFS (default `-12.0 dB`).
    pub threshold_db: f32,
    /// Compression ratio `>= 1.0` (default `3.0:1`).
    pub ratio: f32,
    /// Attack time constant in seconds (default `0.01 s`).
    pub attack_secs: f32,
    /// Release time constant in seconds (default `0.15 s`).
    pub release_secs: f32,
    /// Makeup gain in dB (default `0.0 dB`).
    pub makeup_db: f32,
}

impl Default for BusCompressorNode {
    fn default() -> Self {
        Self {
            threshold_db: -12.0,
            ratio: 3.0,
            attack_secs: 0.01,
            release_secs: 0.15,
            makeup_db: 0.0,
        }
    }
}

/// Configuration for [`BusCompressorNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Component)]
pub struct BusCompressorConfig;

impl AudioNode for BusCompressorNode {
    type Configuration = BusCompressorConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_bus_compressor")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::STEREO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        _config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        Ok(BusCompressorProcessor {
            params: *self,
            #[expect(
                clippy::cast_precision_loss,
                reason = "Audio sample rates fit cleanly in f32"
            )]
            sample_rate: cx.stream_info.sample_rate.get() as f32,
            envelope: 0.0,
        })
    }
}

struct BusCompressorProcessor {
    params: BusCompressorNode,
    sample_rate: f32,
    envelope: f32,
}

impl AudioNodeProcessor for BusCompressorProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<BusCompressorNode>() {
            match patch {
                BusCompressorNodePatch::ThresholdDb(v) => self.params.threshold_db = v,
                BusCompressorNodePatch::Ratio(v) => self.params.ratio = v,
                BusCompressorNodePatch::AttackSecs(v) => self.params.attack_secs = v,
                BusCompressorNodePatch::ReleaseSecs(v) => self.params.release_secs = v,
                BusCompressorNodePatch::MakeupDb(v) => self.params.makeup_db = v,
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
        let atk = (-1.0 / (self.params.attack_secs.max(0.001) * self.sample_rate)).exp();
        let rel = (-1.0 / (self.params.release_secs.max(0.005) * self.sample_rate)).exp();
        let ratio = self.params.ratio.max(1.0);
        let makeup = db_to_linear(self.params.makeup_db.clamp(-24.0, 24.0));

        let in_l = &buffers.inputs[0][..frames];
        let in_r = &buffers.inputs[1][..frames];
        let (left_slice, right_rest) = buffers.outputs.split_at_mut(1);
        let out_l = &mut left_slice[0][..frames];
        let out_r = &mut right_rest[0][..frames];

        for i in 0..frames {
            let det = in_l[i].abs().max(in_r[i].abs());
            let coeff = if det > self.envelope { atk } else { rel };
            self.envelope = det + coeff * (self.envelope - det);

            let env_db = if self.envelope > 1e-6 {
                20.0 * self.envelope.log10()
            } else {
                -120.0
            };
            let over_db = (env_db - self.params.threshold_db).max(0.0);
            let reduction_db = over_db * (1.0 - 1.0 / ratio);
            let gain = db_to_linear(-reduction_db) * makeup;

            out_l[i] = in_l[i] * gain;
            out_r[i] = in_r[i] * gain;
        }
        ProcessStatus::OutputsModified
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates fit cleanly in f32"
    )]
    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        self.sample_rate = stream_info.sample_rate.get() as f32;
    }
}

/// Lock-free stereo feedback delay line Firewheel node (pre-allocated buffer, zero RT allocs).
#[derive(Debug, Clone, Copy, PartialEq, Component, Diff, Patch)]
pub struct StereoDelayNode {
    /// Delay time in seconds (`[0.001, 1.0]`).
    pub delay_secs: f32,
    /// Feedback gain `[0.0, 0.92]`.
    pub feedback: f32,
    /// Wet/dry blend `[0.0, 1.0]`.
    pub wet_mix: f32,
}

impl Default for StereoDelayNode {
    fn default() -> Self {
        Self {
            delay_secs: 0.25,
            feedback: 0.35,
            wet_mix: 0.2,
        }
    }
}

/// Configuration for [`StereoDelayNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Component)]
pub struct StereoDelayConfig {
    /// Maximum delay buffer capacity in seconds (allocated once off the audio thread).
    pub max_delay_secs: u32,
}

impl Default for StereoDelayConfig {
    fn default() -> Self {
        Self { max_delay_secs: 1 }
    }
}

impl AudioNode for StereoDelayNode {
    type Configuration = StereoDelayConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_stereo_delay")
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
        let sr = cx.stream_info.sample_rate.get();
        let cap = (sr as usize * (config.max_delay_secs.max(1) as usize)).max(64);
        Ok(StereoDelayProcessor {
            params: *self,
            #[expect(
                clippy::cast_precision_loss,
                reason = "Audio sample rates fit cleanly in f32"
            )]
            sample_rate: sr as f32,
            buf_l: vec![0.0; cap].into_boxed_slice(),
            buf_r: vec![0.0; cap].into_boxed_slice(),
            write_idx: 0,
        })
    }
}

struct StereoDelayProcessor {
    params: StereoDelayNode,
    sample_rate: f32,
    buf_l: Box<[f32]>,
    buf_r: Box<[f32]>,
    write_idx: usize,
}

impl AudioNodeProcessor for StereoDelayProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<StereoDelayNode>() {
            match patch {
                StereoDelayNodePatch::DelaySecs(v) => self.params.delay_secs = v,
                StereoDelayNodePatch::Feedback(v) => self.params.feedback = v,
                StereoDelayNodePatch::WetMix(v) => self.params.wet_mix = v,
            }
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Delay offset in samples is clamped to [1, cap - 1]"
    )]
    fn process(
        &mut self,
        info: &ProcInfo,
        buffers: ProcBuffers,
        _extra: &mut ProcExtra,
    ) -> ProcessStatus {
        let frames = info.frames;
        let cap = self.buf_l.len();
        let delay_samples =
            ((self.params.delay_secs.max(0.001) * self.sample_rate) as usize).clamp(1, cap - 1);
        let fb = self.params.feedback.clamp(0.0, 0.92);
        let wet = self.params.wet_mix.clamp(0.0, 1.0);
        let dry = 1.0 - wet;

        let in_l = &buffers.inputs[0][..frames];
        let in_r = &buffers.inputs[1][..frames];
        let (left_slice, right_rest) = buffers.outputs.split_at_mut(1);
        let out_l = &mut left_slice[0][..frames];
        let out_r = &mut right_rest[0][..frames];

        for i in 0..frames {
            let read_idx = (self.write_idx + cap - delay_samples) % cap;
            let dl = self.buf_l[read_idx];
            let dr = self.buf_r[read_idx];

            self.buf_l[self.write_idx] = in_l[i] + dl * fb;
            self.buf_r[self.write_idx] = in_r[i] + dr * fb;

            out_l[i] = in_l[i] * dry + dl * wet;
            out_r[i] = in_r[i] * dry + dr * wet;

            self.write_idx = (self.write_idx + 1) % cap;
        }
        ProcessStatus::OutputsModified
    }
}

// ---------------------------------------------------------------------------
// 4. Priority-Based Voice-Stealing Sampler Pool Manager
// ---------------------------------------------------------------------------

/// Active voice slot tracked by [`VoicePoolManager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ActiveVoice {
    /// Stable caller-assigned voice handle.
    pub voice_id: u64,
    /// Target mixer bus.
    pub bus: AudioBusId,
    /// Priority (`0` = lowest ambient detail, `255` = critical player/HUD cue).
    pub priority: u8,
    /// Effective loudness/importance score (e.g. distance-attenuated gain).
    pub audibility: f32,
    /// Monotonic spawn tick used to break priority ties (oldest stolen first).
    pub spawned_tick: u64,
}

/// Outcome of requesting a voice slot from [`VoicePoolManager`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceAllocation {
    /// Assigned directly into a free pool slot.
    Allocated {
        /// Pool slot index.
        slot: usize,
    },
    /// Stole a lower-priority or older voice slot.
    Stolen {
        /// Reused pool slot index.
        slot: usize,
        /// Evicted voice identifier.
        evicted_voice_id: u64,
    },
    /// Pool is saturated with strictly higher-priority voices; request dropped cleanly.
    Rejected,
}

/// Fixed-capacity priority-based voice-stealing sampler pool manager.
#[derive(Debug)]
pub struct VoicePoolManager {
    slots: Vec<Option<ActiveVoice>>,
    next_tick: u64,
}

impl VoicePoolManager {
    /// Creates a voice pool with fixed `capacity` slots (e.g. `64` voices).
    pub fn new(capacity: usize) -> Self {
        Self {
            slots: vec![None; capacity.max(1)],
            next_tick: 0,
        }
    }

    /// Requests a voice slot, stealing the lowest-priority / quietest / oldest active voice if
    /// saturated and the candidate outranks it.
    pub fn allocate(
        &mut self,
        voice_id: u64,
        bus: AudioBusId,
        priority: u8,
        audibility: f32,
    ) -> VoiceAllocation {
        self.next_tick += 1;
        let candidate = ActiveVoice {
            voice_id,
            bus,
            priority,
            audibility,
            spawned_tick: self.next_tick,
        };

        if let Some((slot, entry)) = self.slots.iter_mut().enumerate().find(|(_, s)| s.is_none()) {
            *entry = Some(candidate);
            return VoiceAllocation::Allocated { slot };
        }

        // Find weakest active voice by (priority, audibility, spawned_tick).
        let mut victim: Option<(usize, ActiveVoice)> = None;
        for (idx, slot) in self.slots.iter().enumerate() {
            if let Some(v) = *slot {
                let is_weaker = match victim {
                    None => true,
                    Some((_, cur)) => {
                        v.priority < cur.priority
                            || (v.priority == cur.priority && v.audibility < cur.audibility)
                            || (v.priority == cur.priority
                                && (v.audibility - cur.audibility).abs() <= f32::EPSILON
                                && v.spawned_tick < cur.spawned_tick)
                    }
                };
                if is_weaker {
                    victim = Some((idx, v));
                }
            }
        }

        if let Some((slot, evicted)) = victim
            && (candidate.priority > evicted.priority
                || (candidate.priority == evicted.priority
                    && candidate.audibility >= evicted.audibility))
        {
            self.slots[slot] = Some(candidate);
            return VoiceAllocation::Stolen {
                slot,
                evicted_voice_id: evicted.voice_id,
            };
        }

        VoiceAllocation::Rejected
    }

    /// Releases a finished voice by `voice_id`.
    pub fn release(&mut self, voice_id: u64) -> bool {
        for slot in &mut self.slots {
            if slot.is_some_and(|v| v.voice_id == voice_id) {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// Returns the number of currently active voices.
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }
}

// ---------------------------------------------------------------------------
// 5. Real FirewheelContext Offline / Headless Graph Harness (Zero-Hardware CI)
// ---------------------------------------------------------------------------

/// Complete Firewheel DSP graph executing the full Project Vane audio signal chain:
/// `GraphIn (mono/stereo) -> SteamAudioNode (or PureRustFallback) -> Bus EQ -> Bus Compressor ->
/// Bus Ducking -> Master Volume -> MasterBrickwallLimiter (-0.3 dBFS) -> VaneLoudnessNode (EBU R128)
/// -> GraphOut` (with parallel `FreeverbNode` reverb aux send).
pub struct VaneOfflineGraph {
    context: FirewheelContext,
    processor: FirewheelProcessor,
    spatializer_id: NodeID,
    spatializer_state: SteamAudioNode,
    ducking_id: NodeID,
    ducking_state: BusDuckingNode,
    limiter_id: NodeID,
    limiter_state: MasterBrickwallLimiterNode,
    loudness_state: Arc<SharedLoudnessState>,
    sample_rate: u32,
    block_frames: usize,
}

impl VaneOfflineGraph {
    /// Constructs and activates a complete Firewheel DSP graph at `sample_rate_hz` and
    /// `block_frames` (`128`..`1024`) with zero audio hardware dependencies.
    ///
    /// # Errors
    /// Returns [`AudioError::Graph`] if Firewheel node registration, wiring, or activation fails.
    #[expect(
        clippy::too_many_lines,
        reason = "Assembles and connects the complete Firewheel DSP graph topology in one linear sequence"
    )]
    pub fn new(
        sample_rate_hz: u32,
        block_frames: usize,
        initial_backend: SpatialBackendMode,
        enable_ambisonics: bool,
    ) -> Result<Self, AudioError> {
        let sr = NonZeroU32::new(sample_rate_hz)
            .ok_or_else(|| AudioError::Graph("sample rate must be non-zero".to_owned()))?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Audio DSP block frames (64..4096) fit cleanly in u32"
        )]
        let max_block = NonZeroU32::new(block_frames as u32)
            .ok_or_else(|| AudioError::Graph("block_frames must be non-zero".to_owned()))?;

        let mut context = FirewheelContext::new(FirewheelConfig {
            num_graph_inputs: ChannelCount::STEREO,
            num_graph_outputs: ChannelCount::STEREO,
            ..Default::default()
        });

        let graph_in = context.graph_in_node_id();
        let graph_out = context.graph_out_node_id();

        let spatializer_state = SteamAudioNode {
            params: SpatialParams::default(),
            backend: initial_backend,
        };
        let spatializer_id = context
            .add_node(
                spatializer_state,
                Some(SteamAudioNodeConfig {
                    enable_ambisonics_blend: enable_ambisonics,
                }),
            )
            .map_err(|err| AudioError::Graph(format!("add SteamAudioNode: {err:?}")))?;

        let eq_id = context
            .add_node(ParametricEqNode::default(), Some(ParametricEqConfig))
            .map_err(|err| AudioError::Graph(format!("add ParametricEqNode: {err:?}")))?;

        let comp_id = context
            .add_node(
                BusCompressorNode {
                    threshold_db: 0.0,
                    ratio: 1.0,
                    ..Default::default()
                },
                Some(BusCompressorConfig),
            )
            .map_err(|err| AudioError::Graph(format!("add BusCompressorNode: {err:?}")))?;

        let ducking_state = BusDuckingNode::default();
        let ducking_id = context
            .add_node(ducking_state, Some(BusDuckingConfig))
            .map_err(|err| AudioError::Graph(format!("add BusDuckingNode: {err:?}")))?;

        let reverb_aux_id = context
            .add_node(FreeverbNode::default(), None)
            .map_err(|err| AudioError::Graph(format!("add FreeverbNode: {err:?}")))?;
        let reverb_send_vol_id = context
            .add_node(VolumeNode::from_linear(0.0), None)
            .map_err(|err| AudioError::Graph(format!("add reverb aux VolumeNode: {err:?}")))?;

        let master_vol_id = context
            .add_node(VolumeNode::default(), None)
            .map_err(|err| AudioError::Graph(format!("add VolumeNode: {err:?}")))?;

        let limiter_state = MasterBrickwallLimiterNode::default();
        let limiter_id = context
            .add_node(limiter_state, Some(MasterBrickwallLimiterConfig))
            .map_err(|err| AudioError::Graph(format!("add MasterBrickwallLimiterNode: {err:?}")))?;

        let loudness_state = Arc::new(SharedLoudnessState::new());
        let loudness_id = context
            .add_node(
                VaneLoudnessNode::default(),
                Some(VaneLoudnessConfig {
                    state: Arc::clone(&loudness_state),
                }),
            )
            .map_err(|err| AudioError::Graph(format!("add VaneLoudnessNode: {err:?}")))?;

        // Wire: GraphIn[0] (mono) -> Spatializer -> EQ -> Comp -> Ducking -> MasterVol -> Limiter -> Loudness -> GraphOut
        context
            .connect(graph_in, spatializer_id, &[(0, 0)], true)
            .map_err(|err| AudioError::Graph(format!("connect in->spatializer: {err:?}")))?;
        context
            .connect_stereo(spatializer_id, eq_id, true)
            .map_err(|err| AudioError::Graph(format!("connect spatializer->eq: {err:?}")))?;
        context
            .connect_stereo(eq_id, comp_id, true)
            .map_err(|err| AudioError::Graph(format!("connect eq->comp: {err:?}")))?;
        context
            .connect_stereo(comp_id, ducking_id, true)
            .map_err(|err| AudioError::Graph(format!("connect comp->duck: {err:?}")))?;
        context
            .connect_stereo(ducking_id, master_vol_id, true)
            .map_err(|err| AudioError::Graph(format!("connect duck->master: {err:?}")))?;
        context
            .connect_stereo(spatializer_id, reverb_aux_id, true)
            .map_err(|err| AudioError::Graph(format!("connect spatializer->reverb: {err:?}")))?;
        context
            .connect_stereo(reverb_aux_id, reverb_send_vol_id, true)
            .map_err(|err| AudioError::Graph(format!("connect reverb->send_vol: {err:?}")))?;
        context
            .connect_stereo(reverb_send_vol_id, master_vol_id, true)
            .map_err(|err| AudioError::Graph(format!("connect send_vol->master: {err:?}")))?;
        context
            .connect_stereo(master_vol_id, limiter_id, true)
            .map_err(|err| AudioError::Graph(format!("connect master->limiter: {err:?}")))?;
        context
            .connect_stereo(limiter_id, loudness_id, true)
            .map_err(|err| AudioError::Graph(format!("connect limiter->loudness: {err:?}")))?;
        context
            .connect_stereo(loudness_id, graph_out, true)
            .map_err(|err| AudioError::Graph(format!("connect loudness->out: {err:?}")))?;

        let processor = context
            .activate(ActivateInfo {
                sample_rate: sr,
                max_block_frames: max_block,
                num_stream_in_channels: 2,
                num_stream_out_channels: 2,
                input_to_output_latency_seconds: 0.0,
            })
            .map_err(|err| AudioError::Graph(format!("FirewheelContext::activate: {err:?}")))?;

        Ok(Self {
            context,
            processor,
            spatializer_id,
            spatializer_state,
            ducking_id,
            ducking_state,
            limiter_id,
            limiter_state,
            loudness_state,
            sample_rate: sample_rate_hz,
            block_frames,
        })
    }

    /// Updates spatializer parameters lock-free via Firewheel's diff event queue.
    pub fn set_spatial_params(&mut self, params: SpatialParams) {
        let mut next = self.spatializer_state;
        next.params = params;
        let mut queue = self.context.event_queue(self.spatializer_id);
        next.diff(
            &self.spatializer_state,
            firewheel::diff::PathBuilder::default(),
            &mut queue,
        );
        self.spatializer_state = next;
    }

    /// Switches live between [`SpatialBackendMode::SteamAudio`] and
    /// [`SpatialBackendMode::PureRustFallback`] without dropping audio graph state.
    pub fn set_spatial_backend(&mut self, backend: SpatialBackendMode) {
        let mut next = self.spatializer_state;
        next.backend = backend;
        let mut queue = self.context.event_queue(self.spatializer_id);
        next.diff(
            &self.spatializer_state,
            firewheel::diff::PathBuilder::default(),
            &mut queue,
        );
        self.spatializer_state = next;
    }

    /// Triggers an automatic bus ducking envelope on the graph.
    pub fn trigger_bus_duck(
        &mut self,
        duck_db: f32,
        attack_secs: f32,
        hold_secs: f32,
        release_secs: f32,
    ) {
        let mut next = self.ducking_state;
        next.duck_db = duck_db;
        next.attack_secs = attack_secs;
        next.hold_secs = hold_secs;
        next.release_secs = release_secs;
        next.trigger_generation = next.trigger_generation.wrapping_add(1);
        let mut queue = self.context.event_queue(self.ducking_id);
        next.diff(
            &self.ducking_state,
            firewheel::diff::PathBuilder::default(),
            &mut queue,
        );
        self.ducking_state = next;
    }

    /// Updates the master limiter ceiling in dBFS.
    pub fn set_master_limiter_ceiling_dbfs(&mut self, ceiling_dbfs: f32) {
        let mut next = self.limiter_state;
        next.ceiling_dbfs = ceiling_dbfs;
        let mut queue = self.context.event_queue(self.limiter_id);
        next.diff(
            &self.limiter_state,
            firewheel::diff::PathBuilder::default(),
            &mut queue,
        );
        self.limiter_state = next;
    }

    /// Flushes queued parameter events from the control thread to the audio processor.
    ///
    /// # Errors
    /// Returns [`AudioError::Graph`] if the Firewheel graph update reports an error.
    pub fn flush_control_events(&mut self) -> Result<(), AudioError> {
        self.context
            .update()
            .map_err(|err| AudioError::Graph(format!("FirewheelContext::update: {err:?}")))
    }

    /// Processes a single interleaved stereo block (`block_frames * 2` samples) through the live
    /// Firewheel processor with **zero heap allocations** and **zero mutex locks**.
    ///
    /// # Errors
    /// Returns [`AudioError::Graph`] if slice lengths do not match `block_frames * 2`.
    pub fn process_interleaved_block(
        &mut self,
        interleaved_in: &[f32],
        interleaved_out: &mut [f32],
    ) -> Result<(), AudioError> {
        let expected = self.block_frames * 2;
        if interleaved_in.len() != expected || interleaved_out.len() != expected {
            return Err(AudioError::Graph(format!(
                "expected {expected} interleaved samples, got in={} out={}",
                interleaved_in.len(),
                interleaved_out.len()
            )));
        }
        let in_slice = InterleavedSlice::new(interleaved_in, 2, self.block_frames)
            .map_err(|err| AudioError::Graph(format!("input slice: {err:?}")))?;
        let mut out_slice = InterleavedSlice::new_mut(interleaved_out, 2, self.block_frames)
            .map_err(|err| AudioError::Graph(format!("output slice: {err:?}")))?;

        self.processor.process(
            &in_slice,
            &mut out_slice,
            BackendProcessInfo {
                frames: self.block_frames,
                process_timestamp: None,
                duration_since_stream_start: std::time::Duration::ZERO,
                input_stream_status: StreamStatus::empty(),
                output_stream_status: StreamStatus::empty(),
                dropped_frames: 0,
                process_to_playback_delay: None,
            },
        );
        Ok(())
    }

    /// Reads the latest lock-free EBU R128 loudness and peak telemetry from the master bus.
    pub fn loudness(&self) -> LoudnessReading {
        self.loudness_state.read()
    }

    /// Returns the configured sample rate in Hertz.
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Returns the configured DSP block size in frames.
    pub const fn block_frames(&self) -> usize {
        self.block_frames
    }
}

// ---------------------------------------------------------------------------
// 6. Bevy 0.20.1 / bevy_seedling 0.9.0 Runtime Plugin
// ---------------------------------------------------------------------------

/// Bevy plugin registering Project Vane's `bevy_seedling` / Firewheel custom DSP nodes, creator
/// bus hierarchy (`Master`, `SFX`, `Music`, `Voice`, `Ambience`, `ReverbAux`), master limiter
/// (`<= -0.3 dBFS`), and EBU R128 loudness metering.
///
/// Set `headless = true` in CI/tests to use `bevy_seedling::platform::mock::MockBackendPlugin`
/// instead of requiring a live OS audio output device.
#[derive(Debug, Clone, Copy, Default)]
pub struct VaneAudioPlugin {
    /// When `true`, runs `bevy_seedling` on a headless mock audio backend (no OS audio device).
    pub headless: bool,
}

impl Plugin for VaneAudioPlugin {
    fn build(&self, app: &mut App) {
        if self.headless {
            app.add_plugins((
                SeedlingPlugins
                    .build()
                    .disable::<bevy_seedling::platform::cpal::CpalPlatformPlugin>(),
                bevy_seedling::platform::mock::MockBackendPlugin,
            ));
        } else {
            app.add_plugins(SeedlingPlugins);
        }

        app.register_node::<SteamAudioNode>()
            .register_node::<crate::fallback_panner::FallbackPannerNode>()
            .register_node::<MasterBrickwallLimiterNode>()
            .register_node::<BusDuckingNode>()
            .register_node::<ParametricEqNode>()
            .register_node::<BusCompressorNode>()
            .register_node::<StereoDelayNode>()
            .register_node::<VaneLoudnessNode>()
            .add_systems(Startup, setup_creator_audio_buses);
    }
}

fn setup_creator_audio_buses(mut commands: Commands) {
    let loudness_ec = commands.spawn(VaneLoudnessNode::default());
    let loudness = loudness_ec.id();
    loudness_ec.connect(MainBus);

    let limiter_ec = commands.spawn(MasterBrickwallLimiterNode::default());
    let limiter = limiter_ec.id();
    limiter_ec.connect(loudness);

    let reverb_ec = commands.spawn((ReverbAuxBusLabel, FreeverbNode::default()));
    let reverb_aux = reverb_ec.id();
    reverb_ec.connect(limiter);

    let sfx_comp_ec = commands.spawn(BusCompressorNode::default());
    let sfx_comp = sfx_comp_ec.id();
    sfx_comp_ec.connect(limiter).connect(reverb_aux);
    commands
        .spawn((SfxBusLabel, VolumeNode::default()))
        .connect(sfx_comp);

    let music_eq_ec = commands.spawn(ParametricEqNode::default());
    let music_eq = music_eq_ec.id();
    music_eq_ec.connect(limiter);
    let music_duck_ec = commands.spawn(BusDuckingNode::default());
    let music_duck = music_duck_ec.id();
    music_duck_ec.connect(music_eq);
    commands
        .spawn((MusicBusLabel, VolumeNode::default()))
        .connect(music_duck);

    let voice_comp_ec = commands.spawn(BusCompressorNode::default());
    let voice_comp = voice_comp_ec.id();
    voice_comp_ec.connect(limiter);
    commands
        .spawn((VoiceBusLabel, VolumeNode::default()))
        .connect(voice_comp);

    commands
        .spawn((AmbienceBusLabel, VolumeNode::default()))
        .connect(limiter)
        .connect(reverb_aux);
}
