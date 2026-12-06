//! Real `wgpu 30.0.2` WGSL compute evaluator for `shaders/cubesphere_lod.wgsl` plus
//! `vane-shader-guard` validation and CPU-vs-GPU elevation parity verification.

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use wgpu::util::DeviceExt;

use crate::PlanetError;
use crate::cubesphere::{PlanetTerrainSpec, PlanetVertex, QuadNode, eval_planet_vertex};

/// Embedded WGSL compute source for Cube-Sphere Quadtree patch vertex synthesis.
pub const CUBESPHERE_LOD_WGSL: &str = include_str!("shaders/cubesphere_lod.wgsl");

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct PatchUniformsGpu {
    face: u32,
    grid_res: u32,
    biome_id: u32,
    seed_lo: u32,
    seed_hi: u32,
    uv_min_x: f32,
    uv_min_y: f32,
    uv_size: f32,
    planet_radius_m: f32,
    amplitude_m: f32,
    noise_freq: f32,
    skirt_depth_m: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct VertexOutGpu {
    pos_x: f32,
    pos_y: f32,
    pos_z: f32,
    height_m: f32,
    norm_x: f32,
    norm_y: f32,
    norm_z: f32,
    biome_primary: f32,
    splat0: f32,
    splat1: f32,
    splat2: f32,
    splat3: f32,
}

/// Validates `shaders/cubesphere_lod.wgsl` against Project Vane's `naga` shader guardrails.
///
/// # Errors
/// Returns [`PlanetError::ShaderGuard`] if `vane-shader-guard` rejects the WGSL source.
pub fn validate_planet_compute_shader() -> Result<(), PlanetError> {
    validate_untrusted_shader(CUBESPHERE_LOD_WGSL, ShaderSourceKind::Wgsl)
        .map(|_| ())
        .map_err(|err| PlanetError::ShaderGuard(err.to_string()))
}

/// Headless `wgpu 30.0.2` compute pipeline executing `cubesphere_lod.wgsl` on the active Vulkan/DX12
/// GPU adapter.
pub struct CubesphereComputeEvaluator {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl CubesphereComputeEvaluator {
    /// Initializes a headless `wgpu 30.0.2` GPU device and compiles `cubesphere_lod.wgsl`.
    ///
    /// # Errors
    /// Returns [`PlanetError::GpuCompute`] if no GPU adapter/device is available or shader
    /// validation fails.
    pub fn new_headless() -> Result<Self, PlanetError> {
        validate_planet_compute_shader()?;
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| PlanetError::GpuCompute(err.to_string()))?;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = rt
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .map_err(|err| PlanetError::GpuCompute(format!("no GPU adapter: {err}")))?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = rt
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vane-planet-cubesphere-compute"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .map_err(|err| PlanetError::GpuCompute(format!("request_device failed: {err}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cubesphere_lod.wgsl"),
            source: wgpu::ShaderSource::Wgsl(CUBESPHERE_LOD_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cubesphere_patch_bgl"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cubesphere_patch_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("cubesphere_lod_pipeline"),
            layout: Some(&pipeline_layout),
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

    /// Returns the active GPU adapter name (e.g. `"Intel(R) Graphics (LNL)"`).
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Executes the WGSL compute shader on GPU for `node` at resolution `grid_res x grid_res` and
    /// reads back the synthesized [`PlanetVertex`] buffer.
    ///
    /// # Errors
    /// Returns [`PlanetError::GpuCompute`] if buffer mapping or device polling fails.
    pub fn evaluate_patch_gpu(
        &self,
        spec: &PlanetTerrainSpec,
        node: &QuadNode,
        grid_res: u32,
    ) -> Result<Vec<PlanetVertex>, PlanetError> {
        let count = (grid_res as usize) * (grid_res as usize);
        let out_bytes = (count * std::mem::size_of::<VertexOutGpu>()) as u64;
        let (seed_lo, seed_hi) = spec.seed_words();

        let uniforms = PatchUniformsGpu {
            face: node.face.index(),
            grid_res,
            biome_id: spec.biome.shader_id(),
            seed_lo,
            seed_hi,
            uv_min_x: node.uv_min.x,
            uv_min_y: node.uv_min.y,
            uv_size: node.uv_size,
            planet_radius_m: spec.radius_m,
            amplitude_m: spec.amplitude_m,
            noise_freq: spec.noise_freq,
            skirt_depth_m: 0.0,
        };

        let ubo = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("patch_uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let storage = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("patch_vertices_storage"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("patch_vertices_staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cubesphere_patch_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: storage.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("cubesphere_dispatch"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cubesphere_lod_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            let groups = grid_res.div_ceil(8);
            pass.dispatch_workgroups(groups, groups, 1);
        }
        encoder.copy_buffer_to_buffer(&storage, 0, &staging, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| PlanetError::GpuCompute(format!("device poll failed: {err}")))?;
        rx.recv()
            .map_err(|err| PlanetError::GpuCompute(format!("map_async recv failed: {err}")))?
            .map_err(|err| PlanetError::GpuCompute(format!("map_async failed: {err}")))?;

        let mapped = slice
            .get_mapped_range()
            .map_err(|err| PlanetError::GpuCompute(format!("get_mapped_range failed: {err}")))?;
        let gpu_verts: &[VertexOutGpu] = bytemuck::cast_slice(&mapped);
        let out = gpu_verts
            .iter()
            .map(|v| PlanetVertex {
                position: Vec3::new(v.pos_x, v.pos_y, v.pos_z),
                height_m: v.height_m,
                normal: Vec3::new(v.norm_x, v.norm_y, v.norm_z),
                elev_frac: v.biome_primary,
                splat: [v.splat0, v.splat1, v.splat2, v.splat3],
            })
            .collect();
        drop(mapped);
        staging.unmap();
        Ok(out)
    }

    /// Evaluates the exact same patch on CPU and GPU and returns the maximum position delta in
    /// meters (`< 0.02 m` required by Exit Gate 10.2 / Trigger 10A).
    ///
    /// # Errors
    /// Returns [`PlanetError::GpuCompute`] if GPU execution fails.
    #[allow(clippy::cast_precision_loss)]
    pub fn measure_cpu_gpu_max_delta_m(
        &self,
        spec: &PlanetTerrainSpec,
        node: &QuadNode,
        grid_res: u32,
    ) -> Result<f32, PlanetError> {
        let gpu = self.evaluate_patch_gpu(spec, node, grid_res)?;
        let denom = ((grid_res.saturating_sub(1)) as f32).max(1.0);
        let mut max_delta = 0.0_f32;
        for gy in 0..grid_res {
            for gx in 0..grid_res {
                let idx = (gy * grid_res + gx) as usize;
                let u = node.uv_min.x + (gx as f32 / denom) * node.uv_size;
                let v = node.uv_min.y + (gy as f32 / denom) * node.uv_size;
                let cpu = eval_planet_vertex(spec, node.face, Vec2::new(u, v));
                let delta = (cpu.position - gpu[idx].position).length();
                if delta > max_delta {
                    max_delta = delta;
                }
            }
        }
        Ok(max_delta)
    }
}
