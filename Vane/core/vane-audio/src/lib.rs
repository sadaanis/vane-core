//! Studio-grade lock-free audio DSP and physics-driven spatial acoustics for Project Vane.
//!
//! Built on:
//! - **`bevy_seedling 0.9.0` (`firewheel 0.15.0`)**: lock-free audio DSP graph, creator buses
//!   (`Master`, `SFX`, `Music`, `Voice`, `Ambience`), aux sends, parametric EQ, compressor, delay,
//!   reverb, automatic bus ducking, priority voice stealing, and master brickwall limiting
//!   (`<= -0.3 dBFS`).
//! - **`audionimbus 0.18.0` (Steam Audio 4.8.x)**: HRTF binaural spatialization, geometry-based
//!   raycast occlusion & frequency-dependent transmission over `acoustic_proxy_blob` meshes,
//!   Ambisonics decoding, and real-time reflections.
//! - **Pure-Rust Spatial Panner Fallback**: equal-power + ITD + low-pass panner preserving
//!   identical bus routing and live toggle without dropping graph state.
//! - **`ebur128 0.1.11`**: zero-allocation (`Mode::HISTOGRAM`) broadcast EBU R128 integrated,
//!   short-term, momentary LUFS, and sample/true-peak metering.
//! - **Pure-Rust Codecs**: lossless FLAC (`claxon 0.4.3`) and adaptive Opus (`opus-rs 0.1.42`)
//!   with zero C codec build dependencies.

pub mod acoustic_proxy;
pub mod buses;
pub mod codecs;
pub mod fallback_panner;
pub mod lufs;
pub mod steam_audio_node;

use thiserror::Error;

pub use acoustic_proxy::{AcousticMaterial, AcousticProxyBlob};
pub use buses::{
    ActiveVoice, AmbienceBusLabel, AudioBusId, BusCompressorConfig, BusCompressorNode,
    BusDuckingConfig, BusDuckingNode, MASTER_LIMITER_CEILING_DBFS, MasterBrickwallLimiterConfig,
    MasterBrickwallLimiterNode, MusicBusLabel, ParametricEqConfig, ParametricEqNode,
    ReverbAuxBusLabel, SfxBusLabel, StereoDelayConfig, StereoDelayNode, VaneAudioPlugin,
    VaneOfflineGraph, VoiceAllocation, VoiceBusLabel, VoicePoolManager, db_to_linear,
};
pub use codecs::{
    CANONICAL_SAMPLE_RATE_HZ, DecodedPcmAudio, MAX_OPUS_PACKET_BYTES, OpusStreamDecoder,
    OpusStreamEncoder, decode_flac_bytes,
};
pub use fallback_panner::{FallbackPannerConfig, FallbackPannerNode, SpatialParams};
pub use lufs::{
    EbuR128Meter, LoudnessReading, SharedLoudnessState, VaneLoudnessConfig, VaneLoudnessNode,
    generate_calibrated_pink_noise, linear_to_dbfs,
};
#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
pub use steam_audio_node::SteamAudioWorld;
pub use steam_audio_node::{
    AcousticListenerPose, DirectAcousticSimulation, SpatialBackendMode, SteamAudioNode,
    SteamAudioNodeConfig,
};

/// Unified error type returned by `vane-audio` DSP, acoustic simulation, metering, and codecs.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Invalid or corrupt `acoustic_proxy_blob` geometry/material table.
    #[error("invalid acoustic proxy blob: {0}")]
    InvalidProxyBlob(String),
    /// Steam Audio (`audionimbus`) initialization or simulation error.
    #[error("steam audio error: {0}")]
    SteamAudio(String),
    /// Firewheel audio graph construction or processing error.
    #[error("firewheel graph error: {0}")]
    Graph(String),
    /// EBU R128 loudness meter error.
    #[error("ebur128 loudness meter error: {0}")]
    Meter(String),
    /// FLAC or pure-Rust Opus codec error.
    #[error("audio codec error: {0}")]
    Codec(String),
}
