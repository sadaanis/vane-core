//! Pure-Rust `opus-rs 0.1.42` voice packetization over unreliable QUIC datagrams and
//! distance-attenuated spatial voice gains feeding `vane-audio`.

use glam::Vec3;
use opus_rs::Application;
use serde::{Deserialize, Serialize};
use vane_audio::{
    CANONICAL_SAMPLE_RATE_HZ, MAX_OPUS_PACKET_BYTES, OpusStreamDecoder, OpusStreamEncoder,
};

use crate::VoiceVrmError;
use crate::voice_capture::VOICE_PACKET_SAMPLES;

/// Unreliable QUIC datagram envelope carrying one `20 ms` (`960`-sample @ `48 kHz`) Opus frame.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceDatagram {
    /// Sender peer / player identifier.
    pub sender_id: u64,
    /// Monotonic packet sequence number (`u32`, drops stale out-of-order datagrams cleanly).
    pub sequence: u32,
    /// Capture timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Encoded Opus payload bytes (empty = silence/DTX or packet-loss trigger).
    pub opus_payload: Vec<u8>,
}

/// Spatial proximity gain & stereo pan parameters computed from speaker head <-> listener head.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpatialVoiceAttenuation {
    /// Linear amplitude multiplier in `[0.0, 1.0]`.
    pub gain: f32,
    /// Stereo balance `[-1.0 = full left, 0.0 = center, +1.0 = full right]`.
    pub stereo_pan: f32,
}

/// Computes inverse-square proximity rolloff & azimuth stereo pan between speaker mouth and listener.
#[must_use]
pub fn compute_spatial_voice_attenuation(
    speaker_mouth_world: Vec3,
    listener_head_world: Vec3,
    listener_right_world: Vec3,
    max_audible_distance_m: f32,
) -> SpatialVoiceAttenuation {
    let delta = speaker_mouth_world - listener_head_world;
    let dist = delta.length();
    if dist >= max_audible_distance_m.max(1.0) {
        return SpatialVoiceAttenuation {
            gain: 0.0,
            stereo_pan: 0.0,
        };
    }
    let rolloff = 1.0 / (1.0 + 0.12 * dist * dist);
    let edge_fade = (1.0 - dist / max_audible_distance_m.max(1.0)).clamp(0.0, 1.0);
    let gain = (rolloff * edge_fade).clamp(0.0, 1.0);

    let stereo_pan = if dist > 1e-4 {
        delta
            .normalize()
            .dot(listener_right_world.normalize_or_zero())
            .clamp(-1.0, 1.0)
    } else {
        0.0
    };

    SpatialVoiceAttenuation { gain, stereo_pan }
}

/// Paired pure-Rust `48 kHz` `VoIP` Opus encoder/decoder reusing [`vane_audio::OpusStreamEncoder`]
/// and [`vane_audio::OpusStreamDecoder`].
pub struct VoicePacketCodec {
    encoder: OpusStreamEncoder,
    decoder: OpusStreamDecoder,
}

impl std::fmt::Debug for VoicePacketCodec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoicePacketCodec")
            .field("sample_rate_hz", &CANONICAL_SAMPLE_RATE_HZ)
            .field("frame_samples", &VOICE_PACKET_SAMPLES)
            .finish_non_exhaustive()
    }
}

impl VoicePacketCodec {
    /// Initializes `48 kHz` mono `VoIP` Opus encoder + decoder with DTX enabled.
    ///
    /// # Errors
    /// Returns [`VoiceVrmError::Codec`] if Opus codec initialization fails.
    pub fn new() -> Result<Self, VoiceVrmError> {
        let mut encoder = OpusStreamEncoder::new(CANONICAL_SAMPLE_RATE_HZ, 1, Application::Voip)
            .map_err(|err| VoiceVrmError::Codec(err.to_string()))?;
        encoder.set_dtx(true);
        let decoder = OpusStreamDecoder::new(CANONICAL_SAMPLE_RATE_HZ, 1)
            .map_err(|err| VoiceVrmError::Codec(err.to_string()))?;
        Ok(Self { encoder, decoder })
    }

    /// Encodes one `20 ms` (`960`-sample) mono `48 kHz` frame into a [`VoiceDatagram`].
    ///
    /// # Errors
    /// Returns [`VoiceVrmError::Codec`] if `mono_960.len() != 960` or Opus encoding fails.
    pub fn encode_20ms_datagram(
        &mut self,
        sender_id: u64,
        sequence: u32,
        timestamp_ms: u64,
        mono_960: &[f32],
    ) -> Result<VoiceDatagram, VoiceVrmError> {
        let mut pkt = vec![0_u8; MAX_OPUS_PACKET_BYTES];
        let written = self
            .encoder
            .encode_frame(mono_960, VOICE_PACKET_SAMPLES, &mut pkt)
            .map_err(|err| VoiceVrmError::Codec(err.to_string()))?;
        pkt.truncate(written);
        Ok(VoiceDatagram {
            sender_id,
            sequence,
            timestamp_ms,
            opus_payload: pkt,
        })
    }

    /// Decodes a received [`VoiceDatagram`] (or executes PLC when `opus_payload` is empty) and
    /// applies [`SpatialVoiceAttenuation`] gain ready for `vane-audio` / `firewheel` mixing.
    ///
    /// # Errors
    /// Returns [`VoiceVrmError::Codec`] if Opus decoding fails.
    pub fn decode_spatial_20ms(
        &mut self,
        datagram: &VoiceDatagram,
        attenuation: SpatialVoiceAttenuation,
    ) -> Result<Vec<f32>, VoiceVrmError> {
        let mut pcm = vec![0.0_f32; VOICE_PACKET_SAMPLES];
        let decoded = self
            .decoder
            .decode_frame(&datagram.opus_payload, VOICE_PACKET_SAMPLES, &mut pcm)
            .map_err(|err| VoiceVrmError::Codec(err.to_string()))?;
        pcm.truncate(decoded);
        for s in &mut pcm {
            *s *= attenuation.gain;
        }
        Ok(pcm)
    }
}
