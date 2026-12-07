//! 48 kHz microphone capture (`cpal 0.18.2`) + `nnnoiseless 0.5.2` `RNNoise` denoising +
//! adaptive neural VAD + hangover voice gate.

use cpal::traits::{DeviceTrait, HostTrait};
use nnnoiseless::DenoiseState;
use serde::{Deserialize, Serialize};
use vane_audio::CANONICAL_SAMPLE_RATE_HZ;

/// Canonical `RNNoise` processing chunk length (`480` samples = `10 ms` at `48 kHz`).
pub const RNNOISE_FRAME_SAMPLES: usize = DenoiseState::FRAME_SIZE;
/// Canonical Opus voice packet length (`960` samples = `20 ms` = two `RNNoise` frames at `48 kHz`).
pub const VOICE_PACKET_SAMPLES: usize = RNNOISE_FRAME_SAMPLES * 2;

/// Enumerated microphone input device metadata returned by [`probe_voice_input_devices`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceInputDeviceInfo {
    /// OS audio device name.
    pub name: String,
    /// True if device is currently selected as host default input.
    pub is_default: bool,
    /// Native sample rate support includes `48_000 Hz`.
    pub supports_48khz: bool,
}

/// Probes host OS audio input endpoints cleanly via `cpal 0.18.2`, returning an empty list
/// without panicking on headless CI/container machines lacking a microphone.
#[must_use]
pub fn probe_voice_input_devices() -> Vec<VoiceInputDeviceInfo> {
    let host = cpal::default_host();
    let default_name = host
        .default_input_device()
        .and_then(|d| d.description().ok().map(|desc| desc.name().to_owned()));

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for dev in devices {
        let name = dev
            .description()
            .map_or_else(|_| "unknown-input".to_owned(), |d| d.name().to_owned());
        let supports_48khz = dev.supported_input_configs().is_ok_and(|cfgs| {
            cfgs.into_iter().any(|c| {
                c.min_sample_rate() <= CANONICAL_SAMPLE_RATE_HZ
                    && c.max_sample_rate() >= CANONICAL_SAMPLE_RATE_HZ
            })
        });
        let is_default = default_name.as_deref() == Some(name.as_str());
        out.push(VoiceInputDeviceInfo {
            name,
            is_default,
            supports_48khz,
        });
    }
    out
}

/// Configuration for the neural `RNNoise` + RMS hangover Voice Activity Detection gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VoiceGateConfig {
    /// Minimum `RNNoise` GRU VAD probability (`[0.0, 1.0]`) required to trigger speech.
    pub vad_prob_threshold: f32,
    /// Minimum linear RMS energy fallback floor (prevents faint noise floor false positives).
    pub rms_floor: f32,
    /// Number of consecutive `10 ms` frames kept open after speech drops below threshold.
    pub hangover_frames: u32,
}

impl Default for VoiceGateConfig {
    fn default() -> Self {
        Self {
            vad_prob_threshold: 0.42,
            rms_floor: 0.008,
            hangover_frames: 12,
        }
    }
}

/// Output of processing a single `10 ms` (`480`-sample @ `48 kHz`) microphone frame.
#[derive(Debug, Clone, PartialEq)]
pub struct ProcessedVoiceFrame {
    /// Denoised PCM samples normalized in `[-1.0, 1.0]` (`480` samples).
    pub denoised_pcm: Vec<f32>,
    /// Raw `RNNoise` GRU speech probability (`[0.0, 1.0]`).
    pub neural_vad_prob: f32,
    /// Smoothed RMS amplitude of the denoised signal.
    pub rms: f32,
    /// Final VAD gate state (`true` when speech is active or within hangover tail).
    pub voice_active: bool,
}

/// Stateful `48 kHz` `RNNoise` denoiser & Voice Activity Detection processor (`nnnoiseless 0.5.2`).
pub struct VoiceFrameProcessor {
    denoiser: Box<DenoiseState<'static>>,
    config: VoiceGateConfig,
    hangover_remaining: u32,
}

impl std::fmt::Debug for VoiceFrameProcessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceFrameProcessor")
            .field("config", &self.config)
            .field("hangover_remaining", &self.hangover_remaining)
            .finish_non_exhaustive()
    }
}

impl Default for VoiceFrameProcessor {
    fn default() -> Self {
        Self::new(VoiceGateConfig::default())
    }
}

impl VoiceFrameProcessor {
    /// Creates a stateful `48 kHz` denoiser + VAD gate using `config`.
    #[must_use]
    pub fn new(config: VoiceGateConfig) -> Self {
        Self {
            denoiser: DenoiseState::new(),
            config,
            hangover_remaining: 0,
        }
    }

    /// Processes exactly `480` normalized `[-1.0, 1.0]` samples (`10 ms` @ `48 kHz`) through
    /// `nnnoiseless::DenoiseState` and updates the hangover VAD gate.
    #[must_use]
    pub fn process_10ms_frame(&mut self, normalized_input: &[f32]) -> ProcessedVoiceFrame {
        let mut scaled_in = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        for (dst, &src) in scaled_in.iter_mut().zip(normalized_input.iter()) {
            *dst = (src * 32_767.0).clamp(-32_767.0, 32_767.0);
        }
        let mut scaled_out = [0.0_f32; RNNOISE_FRAME_SAMPLES];
        let vad_prob = self.denoiser.process_frame(&mut scaled_out, &scaled_in);

        let mut energy_sum = 0.0_f32;
        let mut denoised_pcm = Vec::with_capacity(RNNOISE_FRAME_SAMPLES);
        for s in scaled_out {
            let norm = (s / 32_767.0).clamp(-1.0, 1.0);
            energy_sum += norm * norm;
            denoised_pcm.push(norm);
        }
        #[allow(clippy::cast_precision_loss)]
        let rms = (energy_sum / (RNNOISE_FRAME_SAMPLES as f32)).sqrt();

        let speech_now = rms >= self.config.rms_floor && vad_prob >= self.config.vad_prob_threshold;
        if speech_now {
            self.hangover_remaining = self.config.hangover_frames;
        } else if self.hangover_remaining > 0 {
            self.hangover_remaining -= 1;
        }
        let voice_active = speech_now || self.hangover_remaining > 0;

        ProcessedVoiceFrame {
            denoised_pcm,
            neural_vad_prob: vad_prob,
            rms,
            voice_active,
        }
    }
}
