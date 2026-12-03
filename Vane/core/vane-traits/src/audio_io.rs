//! Abstraction seam over platform audio capture/playback (`cpal` on desktop, `WebAudio` in browsers).

use thiserror::Error;

/// Audio stream hardware parameters (canonical 48 kHz voice & DSP pipeline).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioStreamConfig {
    /// Sample rate in Hertz (default `48_000`).
    pub sample_rate_hz: u32,
    /// Channel count (`1` = mono voice capture, `2` = stereo binaural output).
    pub channels: u16,
    /// Frames per lock-free callback buffer (default `480` = `10 ms` at 48 kHz).
    pub frames_per_buffer: u32,
}

impl Default for AudioStreamConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            channels: 2,
            frames_per_buffer: 480,
        }
    }
}

/// Errors returned by an [`AudioIo`] device backend.
#[derive(Debug, Error)]
pub enum AudioIoError {
    /// No compatible audio hardware device was detected.
    #[error("no compatible audio device found")]
    NoDevice,
    /// Stream configuration or backend failure.
    #[error("audio device error: {0}")]
    Backend(String),
}

/// Platform audio hardware seam feeding `firewheel` and pure-Rust `opus_rs` voice.
pub trait AudioIo: Send {
    /// Returns the active [`AudioStreamConfig`].
    fn config(&self) -> AudioStreamConfig;

    /// Drains newly captured mono 48 kHz PCM samples into `out_samples` without blocking.
    ///
    /// # Errors
    /// Returns [`AudioIoError`] if the capture stream disconnected.
    fn drain_capture_pcm(&mut self, out_samples: &mut Vec<f32>) -> Result<usize, AudioIoError>;

    /// Submits interleaved output PCM frames for playback without blocking.
    ///
    /// # Errors
    /// Returns [`AudioIoError`] if the playback stream disconnected.
    fn push_playback_pcm(&mut self, interleaved_samples: &[f32]) -> Result<usize, AudioIoError>;
}
