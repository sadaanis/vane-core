//! Temporal raymarched fly-through volumetric clouds (`vane-clouds`: planar + spherical shell).

use std::sync::mpsc;

use bevy::prelude::*;
use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use serde::{Deserialize, Serialize};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use wgpu::util::DeviceExt;

use crate::VolumetricsError;

/// Embedded WGSL source for temporal raymarched cloud layers (`planar` and `spherical-shell`).
pub const CLOUDS_RAYMARCH_WGSL: &str = include_str!("shaders/clouds_raymarch.wgsl");

/// Validates `shaders/clouds_raymarch.wgsl` against `vane-shader-guard`.
///
/// # Errors
/// Returns [`VolumetricsError::ShaderGuard`] if WGSL validation or loop checks fail.
pub fn validate_clouds_shader() -> Result<(), VolumetricsError> {
    validate_untrusted_shader(CLOUDS_RAYMARCH_WGSL, ShaderSourceKind::Wgsl)
        .map(|_| ())
        .map_err(|err| VolumetricsError::ShaderGuard(format!("clouds_raymarch.wgsl: {err}")))
}

/// Cloud projection topology (`vane:game/world-volumetrics/cloud-mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CloudTopology {
    /// Planar horizon-extending volumetric cloud slab above a flat/local map.
    #[default]
    Planar,
    /// Spherical volumetric cloud shell wrapping a Cube-Sphere procedural planet.
    SphericalShell,
}

/// Cloud layer configuration resource synced with `vane:game/world-volumetrics/set-cloud-layer`.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaneCloudsConfig {
    /// Cloud projection topology.
    pub topology: CloudTopology,
    /// Planet center-to-surface radius in meters (used when `topology == SphericalShell`).
    pub planet_radius_m: f32,
    /// Minimum cloud base altitude in meters above surface (`y` or `r - R`).
    pub altitude_min_m: f32,
    /// Maximum cloud top altitude in meters.
    pub altitude_max_m: f32,
    /// Cloud coverage threshold in `[0.0, 1.0]`.
    pub coverage: f32,
    /// Extinction density multiplier.
    pub density: f32,
    /// Normalized directional light vector pointing toward the sun/star.
    pub sun_dir: Vec3,
    /// Temporal jitter/accumulation frame counter.
    pub temporal_frame: u32,
}

impl Default for VaneCloudsConfig {
    fn default() -> Self {
        Self {
            topology: CloudTopology::SphericalShell,
            planet_radius_m: 12_000.0,
            altitude_min_m: 1_500.0,
            altitude_max_m: 3_500.0,
            coverage: 0.55,
            density: 0.04,
            sun_dir: Vec3::new(0.4, 0.8, 0.45).normalize(),
            temporal_frame: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct CloudsUniformsGpu {
    width: u32,
    height: u32,
    mode: u32,
    temporal_frame: u32,
    planet_radius_m: f32,
    altitude_min_m: f32,
    altitude_max_m: f32,
    coverage: f32,
    density_scale: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    cam_pos: [f32; 4],
    sun_dir: [f32; 4],
}

/// Output buffer returned by [`GpuCloudsRaymarcher::raymarch`].
#[derive(Debug, Clone)]
pub struct CloudRaymarchResult {
    /// Active GPU adapter name executing `clouds_raymarch.wgsl`.
    pub adapter_name: String,
    /// Per-pixel `[inscatter_r, inscatter_g, inscatter_b, transmittance]`.
    pub samples: Vec<[f32; 4]>,
    /// Mean optical transmittance `[0.0, 1.0]` across all pixels.
    pub mean_transmittance: f32,
}

/// Headless `wgpu 30.0.2` compute evaluator executing `clouds_raymarch.wgsl`.
pub struct GpuCloudsRaymarcher {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl GpuCloudsRaymarcher {
    /// Initializes a headless `wgpu 30.0.2` compute pipeline for `clouds_raymarch.wgsl`.
    ///
    /// # Errors
    /// Returns [`VolumetricsError`] if shader guard or GPU adapter initialization fails.
    pub fn new_headless() -> Result<Self, VolumetricsError> {
        validate_clouds_shader()?;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| VolumetricsError::Gpu(err.to_string()))?;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = rt
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .map_err(|err| VolumetricsError::Gpu(format!("no GPU adapter for clouds: {err}")))?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = rt
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vane-volumetrics-clouds"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .map_err(|err| VolumetricsError::Gpu(format!("request_device failed: {err}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("clouds_raymarch.wgsl"),
            source: wgpu::ShaderSource::Wgsl(CLOUDS_RAYMARCH_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("clouds_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("clouds_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("clouds_raymarch_pipeline"),
            layout: Some(&layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group_layout,
            adapter_name,
        })
    }

    /// Dispatches `clouds_raymarch.wgsl` across a `(width x height)` view from `cam_pos`.
    ///
    /// # Errors
    /// Returns [`VolumetricsError::Gpu`] on invalid dimensions or readback failure.
    #[allow(clippy::too_many_lines)]
    pub fn raymarch(
        &self,
        width: u32,
        height: u32,
        cam_pos: Vec3,
        cfg: &VaneCloudsConfig,
    ) -> Result<CloudRaymarchResult, VolumetricsError> {
        let count = usize::try_from(width.saturating_mul(height))
            .map_err(|err| VolumetricsError::Gpu(err.to_string()))?;
        if count == 0 {
            return Err(VolumetricsError::Gpu(
                "cloud raymarch dimensions must be non-zero".to_owned(),
            ));
        }

        let uniforms = CloudsUniformsGpu {
            width,
            height,
            mode: match cfg.topology {
                CloudTopology::Planar => 0,
                CloudTopology::SphericalShell => 1,
            },
            temporal_frame: cfg.temporal_frame,
            planet_radius_m: cfg.planet_radius_m,
            altitude_min_m: cfg.altitude_min_m,
            altitude_max_m: cfg.altitude_max_m,
            coverage: cfg.coverage,
            density_scale: cfg.density,
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
            cam_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            sun_dir: [
                cfg.sun_dir.normalize_or(Vec3::Y).x,
                cfg.sun_dir.normalize_or(Vec3::Y).y,
                cfg.sun_dir.normalize_or(Vec3::Y).z,
                0.0,
            ],
        };
        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("clouds_uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let out_bytes = u64::try_from(count * std::mem::size_of::<[f32; 4]>())
            .map_err(|err| VolumetricsError::Gpu(err.to_string()))?;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clouds_out"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("clouds_readback"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("clouds_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("clouds_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clouds_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &readback_buf, 0, out_bytes);
        self.queue.submit([encoder.finish()]);

        let slice = readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|err| VolumetricsError::Gpu(format!("map channel failed: {err}")))?
            .map_err(|err| VolumetricsError::Gpu(format!("map_async failed: {err}")))?;

        let view = slice
            .get_mapped_range()
            .map_err(|err| VolumetricsError::Gpu(format!("get_mapped_range failed: {err}")))?;
        let samples: Vec<[f32; 4]> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        readback_buf.unmap();

        #[allow(clippy::cast_precision_loss)]
        let mean_transmittance = samples.iter().map(|s| s[3]).sum::<f32>() / (samples.len() as f32);

        Ok(CloudRaymarchResult {
            adapter_name: self.adapter_name.clone(),
            samples,
            mean_transmittance,
        })
    }
}
