//! Pure-Rust lock-free spatial panner fallback for WebGPU and low-CPU presets.
//!
//! Preserves the exact same [`SpatialParams`] interface and Firewheel bus routing, ducking,
//! compression, and master limiting as [`crate::steam_audio_node::SteamAudioNode`] while using
//! equal-power azimuth panning, pre-allocated interaural time difference (ITD) micro-delay,
//! distance rolloff, and a zero-allocation one-pole occlusion / air-absorption low-pass filter.

use core::f32::consts::FRAC_PI_4;

use bevy::prelude::Component;
use firewheel::{
    channel_config::{ChannelConfig, ChannelCount},
    diff::{Diff, Patch},
    event::ProcEvents,
    node::{
        AudioNode, AudioNodeInfo, AudioNodeProcessor, ConstructProcessorContext, NodeError,
        ProcBuffers, ProcExtra, ProcInfo, ProcStreamCtx, ProcessStatus,
    },
};

/// Maximum interaural time difference (ITD) in seconds (`0.65 ms` across average human head width).
const MAX_ITD_SECS: f32 = 0.000_65;

/// Fixed ITD delay ring buffer capacity in samples (covers up to `192 kHz` sample rate cleanly).
const ITD_RING_LEN: usize = 256;

/// Shared lock-free spatializer parameters consumed identically by both
/// [`crate::steam_audio_node::SteamAudioNode`] and [`FallbackPannerNode`].
#[derive(Debug, Clone, Copy, PartialEq, Component, Diff, Patch)]
pub struct SpatialParams {
    /// Unit direction vector from listener to source in listener-local coordinates
    /// (`+X` right, `+Y` up, `-Z` forward).
    pub direction: [f32; 3],
    /// Distance attenuation linear multiplier in `[0.0, 1.0]`.
    pub distance_attenuation: f32,
    /// Direct path occlusion factor in `[0.0, 1.0]` (`1.0` = unobstructed, `0.0` = fully occluded).
    pub occlusion: f32,
    /// Frequency-dependent transmission multipliers `[low, mid, high]` in `[0.0, 1.0]`.
    pub transmission: [f32; 3],
    /// Frequency-dependent air absorption multipliers `[low, mid, high]` in `[0.0, 1.0]`.
    pub air_absorption: [f32; 3],
    /// Wet mix gain `[0.0, 1.0]` for reflections / Ambisonic ambience.
    pub reflection_mix: f32,
    /// Output linear trim gain.
    pub gain: f32,
}

impl Default for SpatialParams {
    fn default() -> Self {
        Self {
            direction: [0.0, 0.0, -1.0],
            distance_attenuation: 1.0,
            occlusion: 1.0,
            transmission: [1.0, 1.0, 1.0],
            air_absorption: [1.0, 1.0, 1.0],
            reflection_mix: 0.0,
            gain: 1.0,
        }
    }
}

/// Pure-Rust Firewheel spatial panner node (mono input -> stereo binaural-like output).
#[derive(Debug, Clone, Copy, Default, PartialEq, Component, Diff, Patch)]
pub struct FallbackPannerNode {
    /// Active spatialization parameters.
    pub params: SpatialParams,
}

impl FallbackPannerNode {
    /// Creates a new [`FallbackPannerNode`] with the given [`SpatialParams`].
    pub const fn new(params: SpatialParams) -> Self {
        Self { params }
    }
}

/// Configuration for [`FallbackPannerNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Component)]
pub struct FallbackPannerConfig;

impl AudioNode for FallbackPannerNode {
    type Configuration = FallbackPannerConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_fallback_panner")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::MONO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        _config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        Ok(FallbackPannerProcessor::new(
            self.params,
            cx.stream_info.sample_rate.get(),
        ))
    }
}

/// Lock-free, zero-allocation pure-Rust spatial panner DSP processor.
///
/// Exposed `pub(crate)` so [`crate::steam_audio_node::SteamAudioProcessor`] can switch cleanly
/// between Steam Audio HRTF and pure-Rust fallback without rebuilding or dropping graph state.
pub(crate) struct FallbackPannerProcessor {
    params: SpatialParams,
    sample_rate: f32,
    delay_ring: [f32; ITD_RING_LEN],
    write_idx: usize,
    lp_state: f32,
}

impl FallbackPannerProcessor {
    /// Creates a new zero-allocation processor initialized for `sample_rate`.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates (44.1-192 kHz) fit exactly in f32 mantissa"
    )]
    pub(crate) const fn new(params: SpatialParams, sample_rate: u32) -> Self {
        Self {
            params,
            sample_rate: sample_rate as f32,
            delay_ring: [0.0; ITD_RING_LEN],
            write_idx: 0,
            lp_state: 0.0,
        }
    }

    /// Updates active spatial parameters without allocating or locking.
    pub(crate) const fn set_params(&mut self, params: SpatialParams) {
        self.params = params;
    }

    /// Updates sample rate on stream reconfiguration without allocating.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Audio sample rates (44.1-192 kHz) fit exactly in f32 mantissa"
    )]
    pub(crate) fn set_sample_rate(&mut self, sample_rate: u32) {
        self.sample_rate = sample_rate as f32;
        self.delay_ring.fill(0.0);
        self.write_idx = 0;
        self.lp_state = 0.0;
    }

    /// Processes a mono input block into stereo `[left, right]` output slices with ZERO
    /// heap allocations and ZERO mutex locks.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "ITD delay in samples is clamped to [0, ITD_RING_LEN - 2]"
    )]
    pub(crate) fn process_mono_to_stereo(
        &mut self,
        mono_in: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        let [dx, dy, dz] = self.params.direction;
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        let pan = if len > 1e-6 {
            (dx / len).clamp(-1.0, 1.0)
        } else {
            0.0
        };

        // Equal-power pan law in [0, PI/2].
        let angle = (pan + 1.0) * FRAC_PI_4;
        let gain_l = angle.cos();
        let gain_r = angle.sin();

        // Effective transmission & occlusion attenuation.
        let occ = self.params.occlusion.clamp(0.0, 1.0);
        let tx_low = self.params.transmission[0].clamp(0.0, 1.0);
        let tx_high = self.params.transmission[2].clamp(0.0, 1.0);
        let direct_low = occ + (1.0 - occ) * tx_low;
        let direct_high =
            (occ + (1.0 - occ) * tx_high) * self.params.air_absorption[2].clamp(0.0, 1.0);

        // One-pole lowpass coefficient derived from high/low transmission ratio so occluded
        // sources attenuate high frequencies cleanly even in pure-Rust fallback mode.
        let hf_ratio = if direct_low > 1e-5 {
            (direct_high / direct_low).clamp(0.02, 1.0)
        } else {
            0.02
        };
        let cutoff_hz = 400.0 + hf_ratio * (18_000.0 - 400.0);
        let rc = 1.0 / (core::f32::consts::TAU * cutoff_hz);
        let dt = 1.0 / self.sample_rate.max(8_000.0);
        let lp_alpha = (dt / (rc + dt)).clamp(0.001, 1.0);

        let master_gain = self.params.distance_attenuation.clamp(0.0, 1.0)
            * direct_low
            * self.params.gain.clamp(0.0, 4.0);

        // Compute ITD sample delay for the far ear.
        let itd_samples =
            ((pan.abs() * MAX_ITD_SECS * self.sample_rate) as usize).min(ITD_RING_LEN - 2);
        let (delay_l, delay_r) = if pan >= 0.0 {
            (itd_samples, 0)
        } else {
            (0, itd_samples)
        };

        let frames = mono_in.len().min(out_left.len()).min(out_right.len());
        for i in 0..frames {
            let x = mono_in[i] * master_gain;
            self.lp_state += lp_alpha * (x - self.lp_state);
            let filtered = self.lp_state;

            self.delay_ring[self.write_idx] = filtered;
            let idx_l = (self.write_idx + ITD_RING_LEN - delay_l) & (ITD_RING_LEN - 1);
            let idx_r = (self.write_idx + ITD_RING_LEN - delay_r) & (ITD_RING_LEN - 1);

            out_left[i] = self.delay_ring[idx_l] * gain_l;
            out_right[i] = self.delay_ring[idx_r] * gain_r;

            self.write_idx = (self.write_idx + 1) & (ITD_RING_LEN - 1);
        }
    }
}

impl AudioNodeProcessor for FallbackPannerProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<FallbackPannerNode>() {
            match patch {
                FallbackPannerNodePatch::Params(params_patch) => {
                    self.params.apply(params_patch);
                }
            }
        }
    }

    fn process(
        &mut self,
        info: &ProcInfo,
        buffers: ProcBuffers,
        _extra: &mut ProcExtra,
    ) -> ProcessStatus {
        if info
            .in_silence_mask
            .all_channels_silent(buffers.inputs.len())
        {
            return ProcessStatus::ClearAllOutputs;
        }
        let frames = info.frames;
        let mono_in = &buffers.inputs[0][..frames];
        let (left_slice, right_rest) = buffers.outputs.split_at_mut(1);
        let out_l = &mut left_slice[0][..frames];
        let out_r = &mut right_rest[0][..frames];

        self.process_mono_to_stereo(mono_in, out_l, out_r);
        ProcessStatus::OutputsModified
    }

    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        self.set_sample_rate(stream_info.sample_rate.get());
    }
}
