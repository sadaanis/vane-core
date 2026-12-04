//! Lossless FLAC (`claxon 0.4.3`) and pure-Rust adaptive Opus (`opus-rs 0.1.42`) audio codecs.
//!
//! Zero C Opus or C FLAC build dependencies — compiles cleanly on native Linux, native Windows,
//! and WebAssembly targets alike.

use std::io::Cursor;

use opus_rs::{Application, Bandwidth, OpusDecoder, OpusEncoder, Signal};

use crate::AudioError;

/// Canonical sample rate for Project Vane voice & DSP pipelines (`48 kHz`).
pub const CANONICAL_SAMPLE_RATE_HZ: u32 = 48_000;

/// Maximum RFC 6716 Opus packet size in bytes.
pub const MAX_OPUS_PACKET_BYTES: usize = 1276;

/// Decoded interleaved floating-point PCM buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodedPcmAudio {
    /// Sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Number of interleaved audio channels (`1` = mono, `2` = stereo).
    pub channels: u16,
    /// Interleaved normalized PCM samples in `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

/// Decodes a lossless FLAC byte stream into normalized interleaved `f32` PCM via pure-Rust
/// `claxon 0.4.3`.
///
/// # Errors
/// Returns [`AudioError::Codec`] if the FLAC stream header or frames are malformed.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "FLAC channel counts (1..8) and PCM sample normalization fit cleanly in u16/f32"
)]
pub fn decode_flac_bytes(bytes: &[u8]) -> Result<DecodedPcmAudio, AudioError> {
    let cursor = Cursor::new(bytes);
    let mut reader = claxon::FlacReader::new(cursor)
        .map_err(|err| AudioError::Codec(format!("FLAC header decode failed: {err}")))?;
    let info = reader.streaminfo();
    let channels = info.channels as u16;
    let bits_per_sample = info.bits_per_sample.clamp(8, 32);
    let scale = (1u64 << (bits_per_sample - 1)) as f32;

    let mut samples = Vec::new();
    for sample_res in reader.samples() {
        let raw = sample_res
            .map_err(|err| AudioError::Codec(format!("FLAC frame decode failed: {err}")))?;
        samples.push((raw as f32) / scale);
    }

    Ok(DecodedPcmAudio {
        sample_rate_hz: info.sample_rate,
        channels,
        samples,
    })
}

/// Pure-Rust `opus-rs 0.1.42` adaptive audio & voice encoder (`48 kHz`).
pub struct OpusStreamEncoder {
    encoder: OpusEncoder,
    channels: usize,
    sample_rate_hz: u32,
}

impl OpusStreamEncoder {
    /// Creates a new pure-Rust Opus encoder (`48_000` Hz, `1` or `2` channels).
    ///
    /// # Errors
    /// Returns [`AudioError::Codec`] if `channels` or `sample_rate_hz` are invalid.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "Opus sample rates (8000..48000) fit cleanly in i32"
    )]
    pub fn new(
        sample_rate_hz: u32,
        channels: usize,
        application: Application,
    ) -> Result<Self, AudioError> {
        let mut encoder = OpusEncoder::new(sample_rate_hz as i32, channels, application)
            .map_err(|err| AudioError::Codec(format!("opus encoder init failed: {err}")))?;
        encoder.set_signal(match application {
            Application::Voip => Signal::Voice,
            Application::Audio | Application::RestrictedLowDelay => Signal::Music,
        });
        encoder.set_bandwidth(Bandwidth::Fullband);
        Ok(Self {
            encoder,
            channels,
            sample_rate_hz,
        })
    }

    /// Enables or disables discontinuous transmission (DTX) for silence suppression in voice chat.
    pub fn set_dtx(&mut self, enabled: bool) {
        self.encoder.set_dtx(enabled);
    }

    /// Encodes one PCM frame (`frame_size` samples per channel; e.g. `480` = 10 ms or `960` = 20 ms
    /// at `48 kHz`) into `out_packet`, returning the encoded byte length.
    ///
    /// # Errors
    /// Returns [`AudioError::Codec`] if input length mismatches or encoding fails.
    pub fn encode_frame(
        &mut self,
        interleaved_pcm: &[f32],
        frame_size: usize,
        out_packet: &mut [u8],
    ) -> Result<usize, AudioError> {
        let expected = frame_size * self.channels;
        if interleaved_pcm.len() != expected {
            return Err(AudioError::Codec(format!(
                "opus encode expected {expected} samples, got {}",
                interleaved_pcm.len()
            )));
        }
        self.encoder
            .encode(interleaved_pcm, frame_size, out_packet)
            .map_err(|err| AudioError::Codec(format!("opus encode failed: {err}")))
    }

    /// Returns the configured sample rate in Hertz.
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Returns the configured channel count.
    pub const fn channels(&self) -> usize {
        self.channels
    }
}

/// Pure-Rust `opus-rs 0.1.42` adaptive audio & voice decoder (`48 kHz`) with PLC & FEC support.
pub struct OpusStreamDecoder {
    decoder: OpusDecoder,
    channels: usize,
    sample_rate_hz: u32,
}

impl OpusStreamDecoder {
    /// Creates a new pure-Rust Opus decoder (`48_000` Hz, `1` or `2` channels).
    ///
    /// # Errors
    /// Returns [`AudioError::Codec`] if `channels` or `sample_rate_hz` are invalid.
    #[expect(
        clippy::cast_possible_wrap,
        reason = "Opus sample rates (8000..48000) fit cleanly in i32"
    )]
    pub fn new(sample_rate_hz: u32, channels: usize) -> Result<Self, AudioError> {
        let decoder = OpusDecoder::new(sample_rate_hz as i32, channels)
            .map_err(|err| AudioError::Codec(format!("opus decoder init failed: {err}")))?;
        Ok(Self {
            decoder,
            channels,
            sample_rate_hz,
        })
    }

    /// Decodes an Opus packet into `out_pcm` (or performs packet-loss concealment if `packet` is
    /// empty), returning the number of decoded samples per channel.
    ///
    /// # Errors
    /// Returns [`AudioError::Codec`] if decoding fails or `out_pcm` is too small.
    pub fn decode_frame(
        &mut self,
        packet: &[u8],
        frame_size: usize,
        out_pcm: &mut [f32],
    ) -> Result<usize, AudioError> {
        let needed = frame_size * self.channels;
        if out_pcm.len() < needed {
            return Err(AudioError::Codec(format!(
                "opus decode output buffer too small: need {needed}, got {}",
                out_pcm.len()
            )));
        }
        self.decoder
            .decode(packet, frame_size, out_pcm)
            .map_err(|err| AudioError::Codec(format!("opus decode failed: {err}")))
    }

    /// Recovers a lost frame using in-band Forward Error Correction (FEC) from the subsequent packet.
    ///
    /// # Errors
    /// Returns [`AudioError::Codec`] if FEC recovery fails.
    pub fn decode_fec(
        &mut self,
        next_packet: &[u8],
        frame_size: usize,
        out_pcm: &mut [f32],
    ) -> Result<usize, AudioError> {
        self.decoder
            .decode_fec(next_packet, frame_size, out_pcm)
            .map_err(|err| AudioError::Codec(format!("opus decode_fec failed: {err}")))
    }

    /// Returns the configured sample rate in Hertz.
    pub const fn sample_rate_hz(&self) -> u32 {
        self.sample_rate_hz
    }

    /// Returns the configured channel count.
    pub const fn channels(&self) -> usize {
        self.channels
    }
}
