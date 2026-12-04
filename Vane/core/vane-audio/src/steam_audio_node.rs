//! Real Steam Audio 4.8.x (`audionimbus 0.18.0`) spatial acoustics and Firewheel `SteamAudioNode`.
//!
//! Architecture:
//! - **Control / Simulation Thread ([`SteamAudioWorld`]):** Owns Steam Audio's `Context`, `Scene`,
//!   `Simulator` (raycast occlusion, frequency-dependent 3-band transmission over uploaded
//!   [`AcousticProxyBlob`] geometry, distance attenuation, air absorption, and real-time
//!   reflections), and produces lock-free [`SpatialParams`] snapshots for active emitters.
//! - **Real-Time Audio Render Thread ([`SteamAudioNode`] / `SteamAudioProcessor`):** Pre-allocates
//!   all Steam Audio effects (`DirectEffect`, `BinauralEffect`, `AmbisonicsEncodeEffect`,
//!   `AmbisonicsBinauralEffect`) and scratch buffers inside `construct_processor()`. Inside
//!   `process()`, performs **zero heap allocations** and **zero mutex locks**.
//! - **Seamless Runtime Fallback:** Switching [`SpatialBackendMode`] between
//!   [`SpatialBackendMode::SteamAudio`] and [`SpatialBackendMode::PureRustFallback`] takes effect
//!   lock-free on the next audio block without tearing down or dropping Firewheel graph state.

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

use crate::AudioError;
use crate::acoustic_proxy::AcousticProxyBlob;
use crate::fallback_panner::{FallbackPannerProcessor, SpatialParams};

#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
use audionimbus::r#static::{
    AudioBufferMut, AudioBufferRef, AudioSettings, Context, Convolution, CoordinateSystem,
    DefaultRayTracer, Direct, DirectSimulationParameters, DirectSimulationSettings,
    DistanceAttenuationModel, Equalizer, Hrtf, HrtfInterpolation, HrtfSettings, Occlusion,
    OcclusionAlgorithm, Reflections, Scene, SimulationInputs, SimulationParameters,
    SimulationSettings, SimulationSharedInputs, Simulator, Source, TransmissionParameters, Vector3,
};
#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
use audionimbus::{effect, geometry};

/// Active spatialization backend selected for a [`SteamAudioNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Diff, Patch)]
pub enum SpatialBackendMode {
    /// Valve Steam Audio 4.8.x HRTF binaural spatialization, frequency-dependent occlusion,
    /// transmission, and Ambisonic reflections.
    #[default]
    SteamAudio,
    /// Pure-Rust equal-power + ITD + low-pass panner (WebGPU / low-CPU preset).
    PureRustFallback,
}

/// Listener pose in right-handed world space (meters).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcousticListenerPose {
    /// Listener world position `[x, y, z]`.
    pub position: [f32; 3],
    /// Listener forward unit vector (default `[0, 0, -1]`).
    pub forward: [f32; 3],
    /// Listener up unit vector (default `[0, 1, 0]`).
    pub up: [f32; 3],
    /// Listener right unit vector (default `[1, 0, 0]`).
    pub right: [f32; 3],
}

impl Default for AcousticListenerPose {
    fn default() -> Self {
        Self {
            position: [0.0, 0.0, 0.0],
            forward: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            right: [1.0, 0.0, 0.0],
        }
    }
}

/// Result of one Steam Audio direct-path + geometry occlusion/transmission simulation step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirectAcousticSimulation {
    /// Listener-local unit direction toward emitter.
    pub local_direction: [f32; 3],
    /// Computed distance attenuation `[0.0, 1.0]`.
    pub distance_attenuation: f32,
    /// Direct path visibility/occlusion factor (`1.0` = clear line-of-sight, `0.0` = occluded).
    pub occlusion: f32,
    /// Frequency-dependent 3-band transmission `[low, mid, high]` through occluding geometry.
    pub transmission: [f32; 3],
    /// Frequency-dependent 3-band air absorption `[low, mid, high]`.
    pub air_absorption: [f32; 3],
}

impl DirectAcousticSimulation {
    /// Converts this simulation output into lock-free [`SpatialParams`] for Firewheel.
    pub const fn to_spatial_params(self, reflection_mix: f32, gain: f32) -> SpatialParams {
        SpatialParams {
            direction: self.local_direction,
            distance_attenuation: self.distance_attenuation,
            occlusion: self.occlusion,
            transmission: self.transmission,
            air_absorption: self.air_absorption,
            reflection_mix,
            gain,
        }
    }
}

/// Control-thread Steam Audio acoustic world hosting `acoustic_proxy_blob` meshes and running
/// real-time raycast occlusion, frequency-dependent transmission, and reflections simulation.
#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
pub struct SteamAudioWorld {
    context: Context,
    scene: Scene<DefaultRayTracer>,
    simulator: Simulator<DefaultRayTracer, Direct, Reflections, (), Convolution>,
    mesh_count: usize,
}

#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
impl SteamAudioWorld {
    /// Initializes a Steam Audio acoustic simulation world at `sample_rate_hz` and `frame_size`.
    ///
    /// # Errors
    /// Returns [`AudioError::SteamAudio`] if Steam Audio context, scene, or simulator creation fails.
    pub fn new(sample_rate_hz: u32, frame_size: u32) -> Result<Self, AudioError> {
        let context = Context::try_new(&audionimbus::ContextSettings::default())
            .map_err(|err| AudioError::SteamAudio(format!("Context::try_new failed: {err}")))?;
        let audio_settings = AudioSettings {
            sampling_rate: sample_rate_hz,
            frame_size,
        };
        let sim_settings = SimulationSettings::new(&audio_settings)
            .with_direct(DirectSimulationSettings {
                max_num_occlusion_samples: 8,
            })
            .with_reflections(audionimbus::ConvolutionSettings {
                max_num_rays: 1024,
                num_diffuse_samples: 16,
                max_duration: 1.5,
                max_num_sources: 16,
                num_threads: 1,
                max_order: 1,
            });
        let mut simulator = Simulator::try_new(&context, &sim_settings)
            .map_err(|err| AudioError::SteamAudio(format!("Simulator::try_new failed: {err}")))?;
        let scene = Scene::try_new(&context)
            .map_err(|err| AudioError::SteamAudio(format!("Scene::try_new failed: {err}")))?;
        simulator.set_scene(&scene);
        simulator.commit();

        Ok(Self {
            context,
            scene,
            simulator,
            mesh_count: 0,
        })
    }

    /// Uploads an [`AcousticProxyBlob`] static mesh into the Steam Audio raytracing scene and
    /// commits it to the simulator.
    ///
    /// # Errors
    /// Returns [`AudioError`] if validation or Steam Audio mesh creation fails.
    pub fn add_proxy_blob(&mut self, blob: &AcousticProxyBlob) -> Result<(), AudioError> {
        let static_mesh = blob.to_steam_audio_mesh(&self.scene)?;
        self.scene.add_static_mesh(static_mesh);
        self.scene.commit();
        self.simulator.set_scene(&self.scene);
        self.simulator.commit();
        self.mesh_count += 1;
        Ok(())
    }

    /// Returns the number of uploaded static acoustic proxy meshes.
    pub const fn mesh_count(&self) -> usize {
        self.mesh_count
    }

    /// Runs Steam Audio's direct-path raycast occlusion, frequency-dependent transmission, air
    /// absorption, and distance attenuation simulation between `emitter_pos` and `listener`.
    ///
    /// # Errors
    /// Returns [`AudioError::SteamAudio`] if source creation or simulation fails.
    pub fn simulate_direct(
        &mut self,
        emitter_pos: [f32; 3],
        listener: AcousticListenerPose,
    ) -> Result<DirectAcousticSimulation, AudioError> {
        let source = Source::try_new(&self.simulator)
            .map_err(|err| AudioError::SteamAudio(format!("Source::try_new failed: {err}")))?;
        self.simulator.add_source(&source);

        let inputs = SimulationInputs {
            source: CoordinateSystem {
                right: Vector3::new(1.0, 0.0, 0.0),
                up: Vector3::new(0.0, 1.0, 0.0),
                ahead: Vector3::new(0.0, 0.0, -1.0),
                origin: Vector3::new(emitter_pos[0], emitter_pos[1], emitter_pos[2]),
            },
            parameters: SimulationParameters::new().with_direct(
                DirectSimulationParameters::new()
                    .with_distance_attenuation(DistanceAttenuationModel::default())
                    .with_air_absorption(audionimbus::AirAbsorptionModel::default())
                    .with_occlusion(
                        Occlusion::new(OcclusionAlgorithm::Raycast).with_transmission(
                            TransmissionParameters {
                                num_transmission_rays: 4,
                            },
                        ),
                    ),
            ),
        };
        source
            .set_direct_inputs(&inputs)
            .map_err(|err| AudioError::SteamAudio(format!("set_direct_inputs failed: {err}")))?;

        let shared = SimulationSharedInputs::new(CoordinateSystem {
            right: Vector3::new(listener.right[0], listener.right[1], listener.right[2]),
            up: Vector3::new(listener.up[0], listener.up[1], listener.up[2]),
            ahead: Vector3::new(
                listener.forward[0],
                listener.forward[1],
                listener.forward[2],
            ),
            origin: Vector3::new(
                listener.position[0],
                listener.position[1],
                listener.position[2],
            ),
        });
        self.simulator
            .set_shared_direct_inputs(&shared)
            .map_err(|err| {
                AudioError::SteamAudio(format!("set_shared_direct_inputs failed: {err}"))
            })?;
        self.simulator.commit();
        self.simulator.run_direct();

        let out = source
            .get_direct_outputs()
            .map_err(|err| AudioError::SteamAudio(format!("get_direct_outputs failed: {err}")))?;

        self.simulator.remove_source(&source);
        self.simulator.commit();

        let dx = emitter_pos[0] - listener.position[0];
        let dy = emitter_pos[1] - listener.position[1];
        let dz = emitter_pos[2] - listener.position[2];
        let local_x = dx * listener.right[0] + dy * listener.right[1] + dz * listener.right[2];
        let local_y = dx * listener.up[0] + dy * listener.up[1] + dz * listener.up[2];
        // Steam Audio uses -ahead for +Z in right-handed listener coords.
        let local_z =
            -(dx * listener.forward[0] + dy * listener.forward[1] + dz * listener.forward[2]);
        let len = (local_x * local_x + local_y * local_y + local_z * local_z).sqrt();
        let local_direction = if len > 1e-6 {
            [local_x / len, local_y / len, local_z / len]
        } else {
            [0.0, 0.0, -1.0]
        };

        let transmission = match out.transmission {
            Some(
                effect::Transmission::FrequencyDependent(Equalizer(eq))
                | effect::Transmission::FrequencyIndependent(Equalizer(eq)),
            ) => eq,
            None => [1.0, 1.0, 1.0],
        };
        let air_absorption = out
            .air_absorption
            .map_or([1.0, 1.0, 1.0], |Equalizer(eq)| eq);

        Ok(DirectAcousticSimulation {
            local_direction,
            distance_attenuation: out.distance_attenuation.unwrap_or(1.0),
            occlusion: out.occlusion.unwrap_or(1.0),
            transmission,
            air_absorption,
        })
    }

    /// Runs a single real-time reflections pass to validate scene reflection raytracing.
    ///
    /// # Errors
    /// Returns [`AudioError::SteamAudio`] if reflection simulation fails.
    pub fn run_reflections_pass(
        &mut self,
        emitter_pos: [f32; 3],
        listener: AcousticListenerPose,
    ) -> Result<(), AudioError> {
        let source = Source::try_new(&self.simulator)
            .map_err(|err| AudioError::SteamAudio(format!("Source::try_new failed: {err}")))?;
        self.simulator.add_source(&source);

        let inputs = SimulationInputs {
            source: CoordinateSystem {
                right: Vector3::new(1.0, 0.0, 0.0),
                up: Vector3::new(0.0, 1.0, 0.0),
                ahead: Vector3::new(0.0, 0.0, -1.0),
                origin: Vector3::new(emitter_pos[0], emitter_pos[1], emitter_pos[2]),
            },
            parameters: SimulationParameters::new().with_reflections(
                audionimbus::ConvolutionParameters {
                    baked_data_identifier: None,
                },
            ),
        };
        source.set_reflections_inputs(&inputs).map_err(|err| {
            AudioError::SteamAudio(format!("set_reflections_inputs failed: {err}"))
        })?;

        let shared = SimulationSharedInputs::new(CoordinateSystem {
            right: Vector3::new(listener.right[0], listener.right[1], listener.right[2]),
            up: Vector3::new(listener.up[0], listener.up[1], listener.up[2]),
            ahead: Vector3::new(
                listener.forward[0],
                listener.forward[1],
                listener.forward[2],
            ),
            origin: Vector3::new(
                listener.position[0],
                listener.position[1],
                listener.position[2],
            ),
        })
        .with_reflections(audionimbus::ReflectionsSharedInputs {
            num_rays: 512,
            num_bounces: 8,
            duration: 1.0,
            order: 1,
            irradiance_min_distance: 1.0,
        });
        self.simulator
            .set_shared_reflections_inputs(&shared)
            .map_err(|err| {
                AudioError::SteamAudio(format!("set_shared_reflections_inputs failed: {err}"))
            })?;
        self.simulator.commit();
        self.simulator
            .run_reflections()
            .map_err(|err| AudioError::SteamAudio(format!("run_reflections failed: {err}")))?;

        let _params = source.get_reflections_outputs().map_err(|err| {
            AudioError::SteamAudio(format!("get_reflections_outputs failed: {err}"))
        })?;
        self.simulator.remove_source(&source);
        self.simulator.commit();
        Ok(())
    }

    /// Returns a cloned handle to the underlying Steam Audio `Context`.
    pub fn context(&self) -> &Context {
        &self.context
    }
}

/// Firewheel spatializer node combining Valve Steam Audio 4.8.x HRTF + frequency-dependent
/// occlusion/transmission + Ambisonics decoding with seamless runtime pure-Rust fallback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Component, Diff, Patch)]
pub struct SteamAudioNode {
    /// Active spatializer parameters updated from [`SteamAudioWorld`] or gameplay ECS.
    pub params: SpatialParams,
    /// Live selectable spatialization backend (`SteamAudio` vs `PureRustFallback`).
    pub backend: SpatialBackendMode,
}

impl SteamAudioNode {
    /// Creates a new [`SteamAudioNode`] targeting Steam Audio HRTF by default.
    pub const fn new(params: SpatialParams) -> Self {
        Self {
            params,
            backend: SpatialBackendMode::SteamAudio,
        }
    }

    /// Creates a new [`SteamAudioNode`] starting in [`SpatialBackendMode::PureRustFallback`].
    pub const fn fallback(params: SpatialParams) -> Self {
        Self {
            params,
            backend: SpatialBackendMode::PureRustFallback,
        }
    }
}

/// Configuration for [`SteamAudioNode`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Component)]
pub struct SteamAudioNodeConfig {
    /// Optional 1st-order Ambisonics ambience blend enabled in the Steam Audio processor.
    pub enable_ambisonics_blend: bool,
}

impl AudioNode for SteamAudioNode {
    type Configuration = SteamAudioNodeConfig;

    fn info(&self, _config: &Self::Configuration) -> Result<AudioNodeInfo, NodeError> {
        Ok(AudioNodeInfo::new()
            .debug_name("vane_steam_audio_spatializer")
            .channel_config(ChannelConfig {
                num_inputs: ChannelCount::MONO,
                num_outputs: ChannelCount::STEREO,
            }))
    }

    fn construct_processor(
        &self,
        config: &Self::Configuration,
        cx: ConstructProcessorContext,
    ) -> Result<impl AudioNodeProcessor, NodeError> {
        let sample_rate = cx.stream_info.sample_rate.get();
        let frame_size = cx.stream_info.max_block_frames.get();

        #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
        let steam = SteamDspState::try_new(sample_rate, frame_size, config.enable_ambisonics_blend)
            .map_err(|err| NodeError(Box::new(std::io::Error::other(err.to_string()))))?;

        #[cfg(not(all(feature = "steam-audio", not(target_arch = "wasm32"))))]
        let _ = (frame_size, config);

        Ok(SteamAudioProcessor {
            params: self.params,
            backend: self.backend,
            fallback: FallbackPannerProcessor::new(self.params, sample_rate),
            #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
            steam,
        })
    }
}

/// Pre-allocated Steam Audio DSP state executing with ZERO heap allocations inside `process()`.
#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
struct SteamDspState {
    frame_size: usize,
    hrtf: Hrtf,
    direct_effect: effect::DirectEffect,
    binaural_effect: effect::BinauralEffect,
    ambisonics_encode: Option<effect::AmbisonicsEncodeEffect>,
    ambisonics_binaural: Option<effect::AmbisonicsBinauralEffect>,
    mono_in: Box<[f32]>,
    direct_out: Box<[f32]>,
    binaural_out: Box<[f32]>,
    ambi_buf: Box<[f32]>,
    ambi_binaural_out: Box<[f32]>,
}

#[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
impl SteamDspState {
    fn try_new(
        sample_rate: u32,
        frame_size: u32,
        enable_ambisonics: bool,
    ) -> Result<Self, AudioError> {
        let context = Context::try_new(&audionimbus::ContextSettings::default())
            .map_err(|err| AudioError::SteamAudio(format!("Context::try_new: {err}")))?;
        let audio_settings = AudioSettings {
            sampling_rate: sample_rate,
            frame_size,
        };
        let hrtf = Hrtf::try_new(&context, &audio_settings, &HrtfSettings::default())
            .map_err(|err| AudioError::SteamAudio(format!("Hrtf::try_new: {err}")))?;
        let direct_effect = effect::DirectEffect::try_new(
            &context,
            &audio_settings,
            &effect::DirectEffectSettings { num_channels: 1 },
        )
        .map_err(|err| AudioError::SteamAudio(format!("DirectEffect::try_new: {err}")))?;
        let binaural_effect = effect::BinauralEffect::try_new(
            &context,
            &audio_settings,
            &effect::BinauralEffectSettings { hrtf: hrtf.clone() },
        )
        .map_err(|err| AudioError::SteamAudio(format!("BinauralEffect::try_new: {err}")))?;

        let (ambisonics_encode, ambisonics_binaural) = if enable_ambisonics {
            let enc = effect::AmbisonicsEncodeEffect::try_new(
                &context,
                &audio_settings,
                &effect::AmbisonicsEncodeEffectSettings { max_order: 1 },
            )
            .map_err(|err| {
                AudioError::SteamAudio(format!("AmbisonicsEncodeEffect::try_new: {err}"))
            })?;
            let dec = effect::AmbisonicsBinauralEffect::try_new(
                &context,
                &audio_settings,
                &effect::AmbisonicsBinauralEffectSettings {
                    hrtf: hrtf.clone(),
                    max_order: 1,
                },
            )
            .map_err(|err| {
                AudioError::SteamAudio(format!("AmbisonicsBinauralEffect::try_new: {err}"))
            })?;
            (Some(enc), Some(dec))
        } else {
            (None, None)
        };

        let n = frame_size as usize;
        Ok(Self {
            frame_size: n,
            hrtf,
            direct_effect,
            binaural_effect,
            ambisonics_encode,
            ambisonics_binaural,
            mono_in: vec![0.0; n].into_boxed_slice(),
            direct_out: vec![0.0; n].into_boxed_slice(),
            binaural_out: vec![0.0; n * 2].into_boxed_slice(),
            // 1st-order Ambisonics has (1 + 1)^2 = 4 channels.
            ambi_buf: vec![0.0; n * 4].into_boxed_slice(),
            ambi_binaural_out: vec![0.0; n * 2].into_boxed_slice(),
        })
    }

    fn process_block(
        &mut self,
        params: &SpatialParams,
        input: &[f32],
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) {
        let frames = input
            .len()
            .min(out_left.len())
            .min(out_right.len())
            .min(self.frame_size);
        let gain = params.gain.clamp(0.0, 4.0);
        for i in 0..frames {
            self.mono_in[i] = input[i] * gain;
        }
        if frames < self.frame_size {
            self.mono_in[frames..self.frame_size].fill(0.0);
        }

        let direct_params = effect::DirectEffectParams {
            distance_attenuation: Some(params.distance_attenuation.clamp(0.0, 1.0)),
            air_absorption: Some(Equalizer([
                params.air_absorption[0].clamp(0.0, 1.0),
                params.air_absorption[1].clamp(0.0, 1.0),
                params.air_absorption[2].clamp(0.0, 1.0),
            ])),
            directivity: None,
            occlusion: Some(params.occlusion.clamp(0.0, 1.0)),
            transmission: Some(effect::Transmission::FrequencyDependent(Equalizer([
                params.transmission[0].clamp(0.0, 1.0),
                params.transmission[1].clamp(0.0, 1.0),
                params.transmission[2].clamp(0.0, 1.0),
            ]))),
        };

        let Ok(in_buf) = AudioBufferRef::try_from(&self.mono_in[..]) else {
            out_left[..frames].fill(0.0);
            out_right[..frames].fill(0.0);
            return;
        };
        let Ok(mut direct_buf) = AudioBufferMut::try_from(&mut self.direct_out[..]) else {
            out_left[..frames].fill(0.0);
            out_right[..frames].fill(0.0);
            return;
        };
        let _ = self
            .direct_effect
            .apply(&direct_params, &in_buf, &mut direct_buf);

        let Ok(direct_ref) = AudioBufferRef::try_from(&self.direct_out[..]) else {
            out_left[..frames].fill(0.0);
            out_right[..frames].fill(0.0);
            return;
        };
        let Ok(mut binaural_buf) = AudioBufferMut::try_new(&mut self.binaural_out[..], 2) else {
            out_left[..frames].fill(0.0);
            out_right[..frames].fill(0.0);
            return;
        };

        let [dx, dy, dz] = params.direction;
        let binaural_params = effect::BinauralEffectParams {
            direction: geometry::Direction::new(dx, dy, dz),
            interpolation: HrtfInterpolation::Bilinear,
            spatial_blend: 1.0,
            hrtf: self.hrtf.clone(),
            peak_delays: None,
        };
        let _ = self
            .binaural_effect
            .apply(&binaural_params, &direct_ref, &mut binaural_buf);

        if let (Some(ch0), Some(ch1)) = (binaural_buf.channel(0), binaural_buf.channel(1)) {
            out_left[..frames].copy_from_slice(&ch0[..frames]);
            out_right[..frames].copy_from_slice(&ch1[..frames]);
        }

        // Optional 1st-order Ambisonics wet reflection/ambience blend (zero allocations).
        let wet = params.reflection_mix.clamp(0.0, 1.0);
        if wet > 1e-4
            && let (Some(enc), Some(dec)) =
                (&mut self.ambisonics_encode, &mut self.ambisonics_binaural)
            && let Ok(mut ambi_out) = AudioBufferMut::try_new(&mut self.ambi_buf[..], 4)
        {
            let enc_params = effect::AmbisonicsEncodeEffectParams {
                direction: geometry::Direction::new(dx, dy, dz),
                order: 1,
            };
            let _ = enc.apply(&enc_params, &direct_ref, &mut ambi_out);
            if let Ok(ambi_ref) = AudioBufferRef::try_new(&self.ambi_buf[..], 4)
                && let Ok(mut ambi_bin_buf) =
                    AudioBufferMut::try_new(&mut self.ambi_binaural_out[..], 2)
            {
                let dec_params = effect::AmbisonicsBinauralEffectParams {
                    hrtf: self.hrtf.clone(),
                    order: 1,
                };
                let _ = dec.apply(&dec_params, &ambi_ref, &mut ambi_bin_buf);
                if let (Some(wl), Some(wr)) = (ambi_bin_buf.channel(0), ambi_bin_buf.channel(1)) {
                    for i in 0..frames {
                        out_left[i] += wl[i] * wet;
                        out_right[i] += wr[i] * wet;
                    }
                }
            }
        }
    }
}

struct SteamAudioProcessor {
    params: SpatialParams,
    backend: SpatialBackendMode,
    fallback: FallbackPannerProcessor,
    #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
    steam: SteamDspState,
}

impl AudioNodeProcessor for SteamAudioProcessor {
    fn events(&mut self, _info: &ProcInfo, events: &mut ProcEvents, _extra: &mut ProcExtra) {
        for patch in events.drain_patches::<SteamAudioNode>() {
            match patch {
                SteamAudioNodePatch::Params(params_patch) => {
                    self.params.apply(params_patch);
                    self.fallback.set_params(self.params);
                }
                SteamAudioNodePatch::Backend(backend) => {
                    self.backend = backend;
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

        match self.backend {
            SpatialBackendMode::SteamAudio => {
                #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
                {
                    self.steam
                        .process_block(&self.params, mono_in, out_l, out_r);
                }
                #[cfg(not(all(feature = "steam-audio", not(target_arch = "wasm32"))))]
                {
                    self.fallback.process_mono_to_stereo(mono_in, out_l, out_r);
                }
            }
            SpatialBackendMode::PureRustFallback => {
                self.fallback.process_mono_to_stereo(mono_in, out_l, out_r);
            }
        }

        ProcessStatus::OutputsModified
    }

    fn new_stream(&mut self, stream_info: &firewheel::StreamInfo, _ctx: &mut ProcStreamCtx) {
        self.fallback.set_sample_rate(stream_info.sample_rate.get());
        #[cfg(all(feature = "steam-audio", not(target_arch = "wasm32")))]
        {
            let enable_ambi = self.steam.ambisonics_encode.is_some();
            if let Ok(rebuilt) = SteamDspState::try_new(
                stream_info.sample_rate.get(),
                stream_info.max_block_frames.get(),
                enable_ambi,
            ) {
                self.steam = rebuilt;
            }
        }
    }
}
