//! Phase 19 Exit-Gate Tests for `vane-voice-vrm` (`48 kHz cpal` + `nnnoiseless` + `opus-rs` + `bevy_vrm1`).

use std::time::Instant;

use bevy::prelude::*;
use glam::Vec3;
use vane_voice_vrm::{
    RNNOISE_FRAME_SAMPLES, VOICE_PACKET_SAMPLES, VaneVoiceVrmPlugin, VoiceFrameProcessor,
    VoiceGateConfig, VoicePacketCodec, VrmAvatarBinding, VrmRuntimeStatus,
    compute_spatial_voice_attenuation, probe_voice_input_devices, world_mouth_position,
};

#[test]
fn exit_gate_19_1_rnnoise_vad_and_opus_40ms_spatial_voice_roundtrip() {
    // 1. Headless-safe cpal 0.18.2 input enumeration must never panic.
    let _devices = probe_voice_input_devices();

    // 2. nnnoiseless 0.5.2 RNNoise processing: silence stays inactive, pitched voice activates VAD.
    let mut proc = VoiceFrameProcessor::new(VoiceGateConfig {
        vad_prob_threshold: 0.10,
        rms_floor: 0.005,
        hangover_frames: 6,
    });
    let silence = vec![0.0_f32; RNNOISE_FRAME_SAMPLES];
    let s_out = proc.process_10ms_frame(&silence);
    assert!(!s_out.voice_active);
    assert!(s_out.rms < 1e-4);

    // Synthesize harmonic speech-band waveform (220 Hz + 440 Hz + 880 Hz) at 48 kHz for 60 ms.
    let mut active_count = 0_usize;
    let mut speech_960 = Vec::with_capacity(VOICE_PACKET_SAMPLES);
    for frame in 0..6 {
        let mut buf = Vec::with_capacity(RNNOISE_FRAME_SAMPLES);
        for i in 0..RNNOISE_FRAME_SAMPLES {
            #[allow(clippy::cast_precision_loss)]
            let t = ((frame * RNNOISE_FRAME_SAMPLES + i) as f32) / 48_000.0;
            let sample = 0.25 * (220.0 * std::f32::consts::TAU * t).sin()
                + 0.15 * (440.0 * std::f32::consts::TAU * t).sin()
                + 0.08 * (880.0 * std::f32::consts::TAU * t).sin();
            buf.push(sample);
        }
        let processed = proc.process_10ms_frame(&buf);
        if processed.rms > 0.05 {
            active_count += 1;
        }
        if frame >= 4 {
            speech_960.extend_from_slice(&processed.denoised_pcm);
        }
    }
    assert!(
        active_count >= 5,
        "RNNoise after 10ms MDCT warmup must activate >= 5/6 frames (got {active_count})"
    );
    assert_eq!(speech_960.len(), VOICE_PACKET_SAMPLES);

    // 3. Encode 20 ms via pure-Rust opus-rs -> QUIC datagram -> spatial attenuation -> decode in < 40 ms.
    let mut codec = VoicePacketCodec::new().expect("Opus VoIP codec init");
    let t0 = Instant::now();
    let datagram = codec
        .encode_20ms_datagram(42, 1, 1000, &speech_960)
        .expect("encode 20ms Opus datagram");
    assert_ne!(datagram.opus_payload.len(), 0);

    let atten = compute_spatial_voice_attenuation(
        Vec3::new(3.0, 1.62, 0.0),
        Vec3::new(0.0, 1.62, 0.0),
        Vec3::X,
        32.0,
    );
    assert!(atten.gain > 0.1 && atten.stereo_pan > 0.9);

    let decoded = codec
        .decode_spatial_20ms(&datagram, atten)
        .expect("decode spatial Opus datagram");
    let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;
    assert_eq!(decoded.len(), VOICE_PACKET_SAMPLES);
    assert!(
        elapsed_ms < 40.0,
        "end-to-end 20ms encode+spatial+decode exceeded 40 ms: {elapsed_ms:.2} ms"
    );
    let denom = f32::from(u16::try_from(decoded.len()).unwrap_or(960));
    let out_rms = (decoded.iter().map(|s| s * s).sum::<f32>() / denom).sqrt();
    assert!(out_rms > 0.005, "decoded voice must retain audible energy");
}

#[test]
fn exit_gate_19_2_vrm_avatar_binding_and_plugin_headless_boot() {
    let mut app = App::new();
    app.add_plugins(VaneVoiceVrmPlugin::headless());
    app.update();

    let status = app.world().resource::<VrmRuntimeStatus>();
    assert!(!status.vrm1_render_active);

    let avatar = VrmAvatarBinding::default();
    let root = GlobalTransform::from_xyz(10.0, 0.0, -4.0);
    let mouth = world_mouth_position(&root, &avatar);
    assert!((mouth.y - 1.62).abs() < 1e-4);
}
