//! Phase 8 hard verification exit gates for `vane-audio`:
//! 1. Acoustic occlusion FFT gate (`> 10 dB` delta above `2 kHz` behind a tagged `BRICK`
//!    `acoustic_proxy_blob` wall using live Valve Steam Audio 4.8.x raycast simulation +
//!    frequency-dependent transmission inside `SteamAudioNode`).
//! 2. EBU R128 loudness gate (`-14.0 ± 0.2 LUFS` pink-noise reference tone) + master brickwall
//!    `MasterBrickwallLimiterNode` clamping peaks strictly `<= -0.3 dBFS`.
//! 3. Live fallback toggle gate (`SteamAudio` <-> `PureRustFallback`) without dropping graph state.
//! 4. Pure-Rust FLAC (`claxon`) + Opus (`opus-rs`) codecs, priority voice stealing, and headless
//!    `bevy_seedling` `VaneAudioPlugin` startup.

use core::f64::consts::TAU;

use opus_rs::Application;
use vane_audio::{
    AcousticListenerPose, AcousticMaterial, AcousticProxyBlob, AudioBusId,
    CANONICAL_SAMPLE_RATE_HZ, EbuR128Meter, MAX_OPUS_PACKET_BYTES, OpusStreamDecoder,
    OpusStreamEncoder, SpatialBackendMode, SpatialParams, SteamAudioWorld, VaneAudioPlugin,
    VaneOfflineGraph, VoiceAllocation, VoicePoolManager, decode_flac_bytes,
    generate_calibrated_pink_noise, linear_to_dbfs,
};

/// Computes total spectral energy (in dB) strictly above `min_freq_hz` over a Hann-windowed mono
/// signal via exact DFT on a 1024-sample steady-state window.
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "DFT bin indices and sample counts fit cleanly in usize/f64"
)]
fn high_frequency_energy_db(signal: &[f32], sample_rate_hz: u32, min_freq_hz: f64) -> f64 {
    const N: usize = 1024;
    let start = signal.len().saturating_sub(N);
    let slice = &signal[start..start + N];
    let min_bin = ((min_freq_hz * (N as f64)) / f64::from(sample_rate_hz)).ceil() as usize;
    let max_bin = N / 2;

    let mut total_power = 0.0f64;
    for k in min_bin..=max_bin {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let step = TAU * (k as f64) / (N as f64);
        for (n, &sample) in slice.iter().enumerate() {
            // Hann window to suppress spectral leakage.
            let w = 0.5 * (1.0 - (TAU * (n as f64) / ((N - 1) as f64)).cos());
            let x = f64::from(sample) * w;
            let angle = step * (n as f64);
            re += x * angle.cos();
            im -= x * angle.sin();
        }
        total_power += (re * re + im * im) / ((N * N) as f64);
    }

    10.0 * total_power.max(1e-18).log10()
}

/// Renders a mono broadband test signal (`300 Hz` + `3.5 kHz` + `6.0 kHz` + `10.0 kHz`) through a
/// live `VaneOfflineGraph` configured with `params` and returns the steady-state mono-summed
/// output samples.
#[expect(
    clippy::cast_precision_loss,
    reason = "Test sample index fits cleanly in f32"
)]
fn render_broadband_through_graph(params: SpatialParams, backend: SpatialBackendMode) -> Vec<f32> {
    const SR: u32 = 48_000;
    const BLOCK: usize = 512;
    const BLOCKS: usize = 32; // ~0.34 s steady-state

    let mut graph =
        VaneOfflineGraph::new(SR, BLOCK, backend, false).expect("construct offline graph");
    graph.set_spatial_params(params);
    graph.flush_control_events().expect("flush params");

    let mut in_buf = vec![0.0f32; BLOCK * 2];
    let mut out_buf = vec![0.0f32; BLOCK * 2];
    let mut mono_out = Vec::with_capacity(BLOCK * BLOCKS);

    let mut sample_idx = 0usize;
    for _ in 0..BLOCKS {
        for f in 0..BLOCK {
            let t = (sample_idx as f32) / (SR as f32);
            let s = 0.15 * (core::f32::consts::TAU * 300.0 * t).sin()
                + 0.15 * (core::f32::consts::TAU * 3_500.0 * t).sin()
                + 0.15 * (core::f32::consts::TAU * 6_000.0 * t).sin()
                + 0.15 * (core::f32::consts::TAU * 10_000.0 * t).sin();
            in_buf[f * 2] = s;
            in_buf[f * 2 + 1] = s;
            sample_idx += 1;
        }
        graph
            .process_interleaved_block(&in_buf, &mut out_buf)
            .expect("process block");
        for f in 0..BLOCK {
            mono_out.push(f32::midpoint(out_buf[f * 2], out_buf[f * 2 + 1]));
        }
    }
    mono_out
}

#[test]
fn brick_acoustic_proxy_wall_attenuates_hf_by_more_than_10db_in_fft() {
    let listener = AcousticListenerPose::default();
    let emitter_pos = [0.0, 0.0, -6.0];

    // 1. Unobstructed line-of-sight simulation.
    let mut open_world = SteamAudioWorld::new(48_000, 512).expect("init open SteamAudioWorld");
    let open_sim = open_world
        .simulate_direct(emitter_pos, listener)
        .expect("simulate unobstructed direct path");
    assert!(
        open_sim.occlusion > 0.95,
        "unobstructed occlusion should be ~1.0, got {}",
        open_sim.occlusion
    );

    // 2. Occluded path with CBOR-round-tripped BRICK acoustic_proxy_blob wall at z = -3 m.
    let brick_wall =
        AcousticProxyBlob::wall_box([0.0, 0.0, -3.0], [10.0, 10.0, 0.4], AcousticMaterial::BRICK);
    let cbor = brick_wall
        .encode_cbor()
        .expect("encode acoustic_proxy_blob");
    let decoded_wall = AcousticProxyBlob::decode_cbor(&cbor).expect("decode acoustic_proxy_blob");
    assert_eq!(
        brick_wall.content_hash().expect("hash"),
        decoded_wall.content_hash().expect("hash")
    );

    let mut occluded_world =
        SteamAudioWorld::new(48_000, 512).expect("init occluded SteamAudioWorld");
    occluded_world
        .add_proxy_blob(&decoded_wall)
        .expect("upload brick proxy wall into Steam Audio scene");
    assert_eq!(occluded_world.mesh_count(), 1);

    let occluded_sim = occluded_world
        .simulate_direct(emitter_pos, listener)
        .expect("simulate brick-occluded direct path");
    assert!(
        occluded_sim.occlusion < 0.05,
        "brick wall must occlude raycast path, got occlusion={}",
        occluded_sim.occlusion
    );
    assert!(
        occluded_sim.transmission[2] < occluded_sim.transmission[0],
        "brick wall must attenuate high-band transmission more than low-band: {:?}",
        occluded_sim.transmission
    );

    // Also verify real-time reflection simulation succeeds over the brick wall scene.
    occluded_world
        .run_reflections_pass(emitter_pos, listener)
        .expect("run Steam Audio reflections pass");

    // 3. Render both paths through real Firewheel + SteamAudioNode and measure > 2 kHz FFT delta.
    let open_pcm = render_broadband_through_graph(
        open_sim.to_spatial_params(0.0, 1.0),
        SpatialBackendMode::SteamAudio,
    );
    let occluded_pcm = render_broadband_through_graph(
        occluded_sim.to_spatial_params(0.0, 1.0),
        SpatialBackendMode::SteamAudio,
    );

    let open_hf_db = high_frequency_energy_db(&open_pcm, 48_000, 2_000.0);
    let occluded_hf_db = high_frequency_energy_db(&occluded_pcm, 48_000, 2_000.0);
    let delta_db = open_hf_db - occluded_hf_db;

    assert!(
        delta_db > 10.0,
        "expected > 10 dB high-frequency (>2 kHz) attenuation behind brick wall; open={open_hf_db:.2} dB, occluded={occluded_hf_db:.2} dB, delta={delta_db:.2} dB"
    );
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    reason = "Test waveform sample index fits cleanly in f32"
)]
fn ebur128_lufs_reference_is_minus_14_and_master_limiter_clamps_to_minus_0_3_dbfs() {
    const SR: u32 = 48_000;
    const BLOCK: usize = 512;

    // 1. Calibrated -14.0 LUFS pink noise reference tone verification.
    let (pink_l, pink_r) =
        generate_calibrated_pink_noise(SR, 4.0, -14.0, 0x5641_4E45).expect("generate pink noise");
    let mut meter = EbuR128Meter::new(2, SR).expect("create ebur128 meter");
    meter
        .add_planar_f32(&[&pink_l, &pink_r])
        .expect("feed pink noise");
    let reading = meter.reading();
    assert!(
        (reading.integrated_lufs - (-14.0)).abs() <= 0.2,
        "expected -14.0 ± 0.2 LUFS integrated, measured {:.3} LUFS",
        reading.integrated_lufs
    );
    assert!(
        (reading.short_term_lufs - (-14.0)).abs() <= 0.6,
        "expected short-term LUFS near -14.0, measured {:.3} LUFS",
        reading.short_term_lufs
    );

    // 2. Drive a hot +12 dBFS (+4.0 linear amplitude) burst through VaneOfflineGraph's
    //    MasterBrickwallLimiterNode (-0.3 dBFS ceiling) and verify strict peak clamping.
    let mut graph = VaneOfflineGraph::new(SR, BLOCK, SpatialBackendMode::PureRustFallback, false)
        .expect("construct graph");
    graph.set_spatial_params(SpatialParams {
        direction: [0.0, 0.0, -1.0],
        gain: 4.0, // Hot overload drive into master bus
        ..Default::default()
    });
    graph.flush_control_events().expect("flush hot gain");

    let mut in_buf = vec![0.0f32; BLOCK * 2];
    let mut out_buf = vec![0.0f32; BLOCK * 2];
    let mut max_abs_sample = 0.0f32;
    let mut sample_idx = 0usize;

    for _ in 0..40 {
        for f in 0..BLOCK {
            let t = (sample_idx as f32) / (SR as f32);
            let hot = (core::f32::consts::TAU * 1_000.0 * t).sin() * 2.0;
            in_buf[f * 2] = hot;
            in_buf[f * 2 + 1] = hot;
            sample_idx += 1;
        }
        graph
            .process_interleaved_block(&in_buf, &mut out_buf)
            .expect("process hot block");
        for &s in &out_buf {
            assert!(s.is_finite(), "limiter emitted non-finite sample");
            max_abs_sample = max_abs_sample.max(s.abs());
        }
    }

    let peak_dbfs = linear_to_dbfs(f64::from(max_abs_sample));
    assert!(
        peak_dbfs <= -0.299,
        "master limiter must clamp peaks <= -0.3 dBFS, measured {peak_dbfs:.4} dBFS (linear {max_abs_sample:.6})"
    );
    assert!(
        peak_dbfs > -1.0,
        "master limiter should pass hot signal close to ceiling, got {peak_dbfs:.4} dBFS"
    );

    let master_telemetry = graph.loudness();
    assert!(
        master_telemetry.max_sample_peak_dbfs <= -0.299,
        "master loudness meter reported sample peak {:.4} dBFS > -0.3 dBFS",
        master_telemetry.max_sample_peak_dbfs
    );
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    reason = "Test waveform sample index fits cleanly in f32"
)]
fn fallback_toggle_switches_cleanly_without_dropping_graph_state() {
    const SR: u32 = 48_000;
    const BLOCK: usize = 512;

    let mut graph = VaneOfflineGraph::new(SR, BLOCK, SpatialBackendMode::SteamAudio, false)
        .expect("construct graph");
    graph.set_spatial_params(SpatialParams {
        direction: [1.0, 0.0, -0.15], // Hard right azimuth
        gain: 0.8,
        ..Default::default()
    });
    graph.flush_control_events().expect("flush initial");

    let mut in_buf = vec![0.0f32; BLOCK * 2];
    let mut out_buf = vec![0.0f32; BLOCK * 2];
    let mut sample_idx = 0usize;

    let mut render_rms = |g: &mut VaneOfflineGraph, blocks: usize| -> (f32, f32) {
        let mut sum_l = 0.0f64;
        let mut sum_r = 0.0f64;
        let mut count = 0usize;
        for _ in 0..blocks {
            for f in 0..BLOCK {
                let t = (sample_idx as f32) / (SR as f32);
                let s = (core::f32::consts::TAU * 660.0 * t).sin() * 0.5;
                in_buf[f * 2] = s;
                in_buf[f * 2 + 1] = s;
                sample_idx += 1;
            }
            g.process_interleaved_block(&in_buf, &mut out_buf)
                .expect("process block");
            for f in 0..BLOCK {
                let l = out_buf[f * 2];
                let r = out_buf[f * 2 + 1];
                assert!(l.is_finite() && r.is_finite());
                sum_l += f64::from(l) * f64::from(l);
                sum_r += f64::from(r) * f64::from(r);
                count += 1;
            }
        }
        #[expect(
            clippy::cast_possible_truncation,
            reason = "RMS values in [0, 1] convert cleanly to f32"
        )]
        (
            (sum_l / count as f64).sqrt() as f32,
            (sum_r / count as f64).sqrt() as f32,
        )
    };

    // 1. Steam Audio HRTF active: right ear louder than left ear.
    let (sa_l, sa_r) = render_rms(&mut graph, 10);
    assert!(
        sa_r > sa_l && sa_r > 0.05,
        "Steam Audio should pan hard-right source to right ear: L={sa_l:.4}, R={sa_r:.4}"
    );

    // 2. Switch live to PureRustFallback without recreating graph; verify continuity & panning.
    graph.set_spatial_backend(SpatialBackendMode::PureRustFallback);
    graph.flush_control_events().expect("flush fallback toggle");
    let (fb_l, fb_r) = render_rms(&mut graph, 10);
    assert!(
        fb_r > fb_l && fb_r > 0.05,
        "PureRustFallback should preserve right-ear panning: L={fb_l:.4}, R={fb_r:.4}"
    );

    // 3. Trigger automatic bus ducking (-12 dB) on the exact same graph and verify attenuation.
    graph.trigger_bus_duck(-12.0, 0.005, 0.5, 0.2);
    graph.flush_control_events().expect("flush duck trigger");
    let (_duck_l, duck_r) = render_rms(&mut graph, 10);
    assert!(
        duck_r < fb_r * 0.45,
        "Bus ducking (-12 dB) must attenuate active output: before={fb_r:.4}, ducked={duck_r:.4}"
    );

    // 4. Switch back to SteamAudio and verify telemetry continuity.
    graph.set_spatial_backend(SpatialBackendMode::SteamAudio);
    graph
        .flush_control_events()
        .expect("flush restore steam audio");
    let (_restored_l, restored_r) = render_rms(&mut graph, 8);
    assert!(restored_r > 0.01, "Steam Audio resumed cleanly");
    assert!(graph.loudness().integrated_lufs.is_finite());
}

/// Builds a minimal RFC-compliant 16-bit mono verbatim FLAC stream for unit testing `claxon`.
fn build_minimal_verbatim_flac(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
    let mut out = Vec::new();
    // Magic "fLaC"
    out.extend_from_slice(b"fLaC");

    // Metadata block header: last block (0x80) | STREAMINFO (0x00), length = 34 bytes
    out.push(0x80);
    out.extend_from_slice(&[0x00, 0x00, 0x22]);

    let block_size = u16::try_from(samples.len()).expect("test block size fits u16");
    out.extend_from_slice(&block_size.to_be_bytes()); // min block size
    out.extend_from_slice(&block_size.to_be_bytes()); // max block size
    out.extend_from_slice(&[0, 0, 0]); // min frame size unknown
    out.extend_from_slice(&[0, 0, 0]); // max frame size unknown

    // 20-bit sample_rate | 3-bit (channels - 1 = 0) | 5-bit (bps - 1 = 15) | 36-bit total_samples
    let sr = u64::from(sample_rate) & 0xF_FFFF;
    let total = samples.len() as u64;
    let packed: u64 = (sr << 44) | (15u64 << 36) | (total & 0xF_FFFF_FFFF);
    out.extend_from_slice(&packed.to_be_bytes());
    // 16-byte MD5 (zeros = unchecked per FLAC spec)
    out.extend_from_slice(&[0u8; 16]);

    // Single FLAC audio frame header
    let frame_start = out.len();
    // Sync code 0xFFF8 (fixed blocksize)
    out.push(0xFF);
    out.push(0xF8);
    // Blocksize = 0b0111 (16-bit at end of header), sample rate = 0b1010 (48 kHz)
    out.push(0x7A);
    // Channels = 0b0000 (mono), sample size = 0b100 (16-bit), reserved = 0
    out.push(0x08);
    // Frame number 0 (UTF-8 coded = 0x00)
    out.push(0x00);
    // 16-bit (block_size - 1)
    out.extend_from_slice(&(block_size - 1).to_be_bytes());
    // CRC-8 (poly 0x07) of frame header
    let mut crc8 = 0u8;
    for &b in &out[frame_start..] {
        crc8 ^= b;
        for _ in 0..8 {
            crc8 = if (crc8 & 0x80) != 0 {
                (crc8 << 1) ^ 0x07
            } else {
                crc8 << 1
            };
        }
    }
    out.push(crc8);

    // Subframe header: 0 (pad) | 000001 (VERBATIM) | 0 (no wasted bits) = 0x02
    out.push(0x02);
    for &s in samples {
        out.extend_from_slice(&s.to_be_bytes());
    }

    // CRC-16 (poly 0x8005) over entire frame
    let mut crc16 = 0u16;
    for &b in &out[frame_start..] {
        crc16 ^= u16::from(b) << 8;
        for _ in 0..8 {
            crc16 = if (crc16 & 0x8000) != 0 {
                (crc16 << 1) ^ 0x8005
            } else {
                crc16 << 1
            };
        }
    }
    out.extend_from_slice(&crc16.to_be_bytes());
    out
}

#[test]
#[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Deterministic PCM test samples map cleanly between i16 and f32"
)]
fn flac_and_pure_rust_opus_codecs_and_voice_stealing_and_headless_plugin() {
    const FRAME: usize = 960; // 20 ms at 48 kHz

    // 1. Lossless FLAC decode via pure-Rust claxon 0.4.3.
    let flac_pcm: Vec<i16> = (0..128)
        .map(|i| ((i as f32 * 0.25).sin() * 16_384.0) as i16)
        .collect();
    let flac_bytes = build_minimal_verbatim_flac(CANONICAL_SAMPLE_RATE_HZ, &flac_pcm);
    let decoded = decode_flac_bytes(&flac_bytes).expect("decode lossless FLAC");
    assert_eq!(decoded.sample_rate_hz, CANONICAL_SAMPLE_RATE_HZ);
    assert_eq!(decoded.channels, 1);
    assert_eq!(decoded.samples.len(), 128);
    for (orig, dec) in flac_pcm.iter().zip(&decoded.samples) {
        let expected = f32::from(*orig) / 32_768.0;
        assert!((dec - expected).abs() < 1e-5);
    }

    // 2. Pure-Rust Opus encode/decode + PLC via opus-rs 0.1.42 (zero C deps).
    let mut enc =
        OpusStreamEncoder::new(CANONICAL_SAMPLE_RATE_HZ, 1, Application::Voip).expect("opus enc");
    enc.set_dtx(false);
    let mut dec = OpusStreamDecoder::new(CANONICAL_SAMPLE_RATE_HZ, 1).expect("opus dec");

    let mut pkt = [0u8; MAX_OPUS_PACKET_BYTES];
    let mut decoded_pcm = [0.0f32; FRAME];
    let mut last_energy = 0.0f32;
    for block in 0..6 {
        let pcm: Vec<f32> = (0..FRAME)
            .map(|i| {
                let idx = block * FRAME + i;
                (core::f32::consts::TAU * 440.0 * (idx as f32) / (CANONICAL_SAMPLE_RATE_HZ as f32))
                    .sin()
                    * 0.6
            })
            .collect();
        let n_bytes = enc
            .encode_frame(&pcm, FRAME, &mut pkt)
            .expect("encode 20ms opus frame");
        assert!(n_bytes > 2 && n_bytes <= MAX_OPUS_PACKET_BYTES);
        let n_out = dec
            .decode_frame(&pkt[..n_bytes], FRAME, &mut decoded_pcm)
            .expect("decode 20ms opus frame");
        assert_eq!(n_out, FRAME);
        last_energy = decoded_pcm.iter().map(|s| s * s).sum::<f32>() / (FRAME as f32);
    }
    assert!(
        last_energy > 0.05,
        "pure-Rust Opus round-trip should preserve 440 Hz tone energy, got {last_energy:.4}"
    );
    // Packet loss concealment (empty packet).
    let plc_out = dec
        .decode_frame(&[], FRAME, &mut decoded_pcm)
        .expect("opus PLC");
    assert_eq!(plc_out, FRAME);

    // 3. Priority-based voice-stealing sampler pool manager.
    let mut pool = VoicePoolManager::new(2);
    assert_eq!(
        pool.allocate(1, AudioBusId::Ambience, 10, 0.2),
        VoiceAllocation::Allocated { slot: 0 }
    );
    assert_eq!(
        pool.allocate(2, AudioBusId::Sfx, 100, 0.8),
        VoiceAllocation::Allocated { slot: 1 }
    );
    // Lower priority rejected when saturated.
    assert_eq!(
        pool.allocate(3, AudioBusId::Ambience, 5, 0.1),
        VoiceAllocation::Rejected
    );
    // Higher priority steals voice 1 (lowest priority).
    assert_eq!(
        pool.allocate(4, AudioBusId::Voice, 250, 1.0),
        VoiceAllocation::Stolen {
            slot: 0,
            evicted_voice_id: 1
        }
    );
    assert_eq!(pool.active_count(), 2);

    // 4. Headless Bevy 0.20.1 + bevy_seedling VaneAudioPlugin startup verification.
    let mut app = bevy::prelude::App::new();
    app.add_plugins((
        bevy::MinimalPlugins,
        bevy::asset::AssetPlugin::default(),
        VaneAudioPlugin { headless: true },
    ));
    app.finish();
    app.cleanup();
    app.update();
}
