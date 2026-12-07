//! Hardware-agnostic WGSL compute hemisphere path tracer (`wgpu 30.0.2`) producing linear HDR
//! beauty RGBA plus albedo & normal AOVs ready for Intel `OpenImageDenoise 2.5.1`.

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use wgpu::util::DeviceExt;

use crate::uv_atlas::LightmapAtlasMesh;
use crate::{GiBakerError, LIGHTMAP_PATHTRACE_WGSL, validate_gi_baker_shaders};

/// GPU texel input record matching `TexelSample` in `shaders/lightmap_pathtrace.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct LightmapTexelInput {
    /// `xyz` = world position, `w = 1.0` if active inside UV chart else `0.0` gutter.
    pub pos: [f32; 4],
    /// `xyz` = unit world normal, `w = 0.0`.
    pub normal: [f32; 4],
    /// `rgb` = linear surface albedo `[0, 1]`, `w = 0.0`.
    pub albedo: [f32; 4],
}

/// Spherical light occluder primitive matching `LightOccluder` in `lightmap_pathtrace.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Default)]
pub struct BakeOccluderSphere {
    /// `xyz` = world center, `w` = radius in meters.
    pub center_radius: [f32; 4],
    /// `rgb` = linear bounce albedo, `w = 0.0`.
    pub albedo: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BakeUniformsGpu {
    dims: [u32; 4],
    sun_dir: [f32; 4],
    sun_rgb: [f32; 4],
}

/// Rasterized texel inputs & AOV buffers aligned 1:1 with `width * height`.
#[derive(Debug, Clone)]
pub struct BakeInputBuffers {
    /// Atlas width in texels.
    pub width: u32,
    /// Atlas height in texels.
    pub height: u32,
    /// Per-texel GPU sample descriptors (`w * h`).
    pub texels: Vec<LightmapTexelInput>,
    /// Packed 3-channel float albedo AOV (`3 * w * h`).
    pub albedo_aov: Vec<f32>,
    /// Packed 3-channel float world-normal AOV (`3 * w * h`).
    pub normal_aov: Vec<f32>,
}

/// Raw GPU-traced HDR beauty buffer returned by [`GpuLightmapPathTracer`].
#[derive(Debug, Clone)]
pub struct PathTracedBakeOutput {
    /// Active Vulkan/GPU adapter name.
    pub adapter_name: String,
    /// Atlas width.
    pub width: u32,
    /// Atlas height.
    pub height: u32,
    /// Linear HDR beauty `[r, g, b, alpha]` (`alpha = 1.0` for active chart texels, `0.0` gutters).
    pub beauty_rgba: Vec<[f32; 4]>,
}

/// Rasterizes triangle charts from [`LightmapAtlasMesh`] (`texcoord_1`) into world-space texel
/// sample coordinates and clean albedo/normal AOVs (`gutter texels remain alpha = 0.0`).
#[must_use]
pub fn rasterize_atlas_texels(atlas: &LightmapAtlasMesh) -> BakeInputBuffers {
    let w = atlas.atlas_width.max(16);
    let h = atlas.atlas_height.max(16);
    let len = (w as usize) * (h as usize);
    let mut texels = vec![LightmapTexelInput::default(); len];
    let mut albedo_aov = vec![0.0_f32; len * 3];
    let mut normal_aov = vec![0.0_f32; len * 3];

    for &[i0, i1, i2] in atlas.indices.as_chunks::<3>().0 {
        let (Some(&uv0), Some(&uv1), Some(&uv2)) = (
            atlas.texcoord_1.get(i0 as usize),
            atlas.texcoord_1.get(i1 as usize),
            atlas.texcoord_1.get(i2 as usize),
        ) else {
            continue;
        };
        #[allow(clippy::cast_precision_loss)]
        let (wf, hf) = (w as f32, h as f32);
        let p0 = Vec2::new(uv0[0] * wf, uv0[1] * hf);
        let p1 = Vec2::new(uv1[0] * wf, uv1[1] * hf);
        let p2 = Vec2::new(uv2[0] * wf, uv2[1] * hf);

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_x = (p0.x.min(p1.x).min(p2.x).floor() as i32).clamp(0, w.cast_signed() - 1) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_x = (p0.x.max(p1.x).max(p2.x).ceil() as i32).clamp(0, w.cast_signed() - 1) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_y = (p0.y.min(p1.y).min(p2.y).floor() as i32).clamp(0, h.cast_signed() - 1) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_y = (p0.y.max(p1.y).max(p2.y).ceil() as i32).clamp(0, h.cast_signed() - 1) as u32;

        let area = edge_fn(p0, p1, p2);
        if area.abs() < 1e-6 {
            continue;
        }

        for py in min_y..=max_y {
            for px in min_x..=max_x {
                #[allow(clippy::cast_precision_loss)]
                let pt = Vec2::new(px as f32 + 0.5, py as f32 + 0.5);
                let w0 = edge_fn(p1, p2, pt) / area;
                let w1 = edge_fn(p2, p0, pt) / area;
                let w2 = edge_fn(p0, p1, pt) / area;
                if w0 >= -0.01 && w1 >= -0.01 && w2 >= -0.01 {
                    let wp = Vec3::from_array(atlas.positions[i0 as usize]) * w0
                        + Vec3::from_array(atlas.positions[i1 as usize]) * w1
                        + Vec3::from_array(atlas.positions[i2 as usize]) * w2;
                    let wn = (Vec3::from_array(atlas.normals[i0 as usize]) * w0
                        + Vec3::from_array(atlas.normals[i1 as usize]) * w1
                        + Vec3::from_array(atlas.normals[i2 as usize]) * w2)
                        .normalize_or(Vec3::Y);
                    let wa = Vec3::from_array(atlas.albedos[i0 as usize]) * w0
                        + Vec3::from_array(atlas.albedos[i1 as usize]) * w1
                        + Vec3::from_array(atlas.albedos[i2 as usize]) * w2;

                    let idx = (py * w + px) as usize;
                    texels[idx] = LightmapTexelInput {
                        pos: [wp.x, wp.y, wp.z, 1.0],
                        normal: [wn.x, wn.y, wn.z, 0.0],
                        albedo: [wa.x, wa.y, wa.z, 0.0],
                    };
                    albedo_aov[idx * 3] = wa.x.clamp(0.0, 1.0);
                    albedo_aov[idx * 3 + 1] = wa.y.clamp(0.0, 1.0);
                    albedo_aov[idx * 3 + 2] = wa.z.clamp(0.0, 1.0);
                    normal_aov[idx * 3] = wn.x;
                    normal_aov[idx * 3 + 1] = wn.y;
                    normal_aov[idx * 3 + 2] = wn.z;
                }
            }
        }
    }

    BakeInputBuffers {
        width: w,
        height: h,
        texels,
        albedo_aov,
        normal_aov,
    }
}

#[inline]
fn edge_fn(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    (c.x - a.x) * (b.y - a.y) - (c.y - a.y) * (b.x - a.x)
}

/// Real `wgpu 30.0.2` compute hemisphere path tracer executing `shaders/lightmap_pathtrace.wgsl`.
pub struct GpuLightmapPathTracer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl GpuLightmapPathTracer {
    /// Creates a headless GPU compute context and compiles `shaders/lightmap_pathtrace.wgsl`.
    ///
    /// # Errors
    /// Returns [`GiBakerError`] if shader guard check fails or no Vulkan/GPU adapter exists.
    pub fn new_headless() -> Result<Self, GiBakerError> {
        validate_gi_baker_shaders()?;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| GiBakerError::Gpu(err.to_string()))?;
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = rt
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .map_err(|err| GiBakerError::Gpu(format!("no GPU adapter for gi-baker: {err}")))?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = rt
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vane_gi_baker_device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .map_err(|err| GiBakerError::Gpu(format!("request_device failed: {err}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vane_lightmap_pathtrace"),
            source: wgpu::ShaderSource::Wgsl(LIGHTMAP_PATHTRACE_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vane_bake_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
            label: Some("vane_bake_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vane_bake_pipe"),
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

    /// Runs the 16-SPP Monte Carlo compute hemisphere path tracer on GPU over `inputs`.
    ///
    /// # Errors
    /// Returns [`GiBakerError`] on buffer readback failure.
    #[allow(clippy::too_many_lines)]
    pub fn trace_lightmap(
        &self,
        inputs: &BakeInputBuffers,
        occluders: &[BakeOccluderSphere],
        sun_dir: Vec3,
        sun_rgb: Vec3,
        sun_intensity: f32,
        sky_intensity: f32,
        seed_frame: u32,
    ) -> Result<PathTracedBakeOutput, GiBakerError> {
        let occ_slice: &[BakeOccluderSphere] = if occluders.is_empty() {
            &[BakeOccluderSphere::default()]
        } else {
            occluders
        };
        #[allow(clippy::cast_possible_truncation)]
        let occ_count = occluders.len().min(32) as u32;
        let sun_n = sun_dir.normalize_or(Vec3::Y);

        let uniforms = BakeUniformsGpu {
            dims: [inputs.width, inputs.height, occ_count, seed_frame],
            sun_dir: [sun_n.x, sun_n.y, sun_n.z, sun_intensity],
            sun_rgb: [sun_rgb.x, sun_rgb.y, sun_rgb.z, sky_intensity],
        };

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bake_u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let tex_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bake_tex"),
                contents: bytemuck::cast_slice(&inputs.texels),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let occ_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("bake_occ"),
                contents: bytemuck::cast_slice(occ_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_size = (inputs.texels.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: tex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: occ_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("bake_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bake_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(inputs.width.div_ceil(8), inputs.height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|err| GiBakerError::Gpu(format!("poll failed: {err}")))?;
        rx.recv()
            .map_err(|err| GiBakerError::Gpu(format!("map channel failed: {err}")))?
            .map_err(|err| GiBakerError::Gpu(format!("map failed: {err}")))?;

        let view = slice
            .get_mapped_range()
            .map_err(|err| GiBakerError::Gpu(format!("get_mapped_range failed: {err}")))?;
        let beauty_rgba: Vec<[f32; 4]> = bytemuck::cast_slice(&view)
            .iter()
            .take(inputs.texels.len())
            .copied()
            .collect();
        drop(view);
        staging_buf.unmap();

        Ok(PathTracedBakeOutput {
            adapter_name: self.adapter_name.clone(),
            width: inputs.width,
            height: inputs.height,
            beauty_rgba,
        })
    }
}
