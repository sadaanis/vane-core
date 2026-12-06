//! WGSL compute Waveform, RGB Parade, and 8-Zone False-Color Exposure scopes for Vane VANTAGE.

use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use wgpu::util::DeviceExt;

use crate::RenderError;

/// Embedded WGSL source for AgX/PQ/scRGB HDR post-process shader.
pub const AGX_HDR_WGSL: &str = include_str!("shaders/agx_hdr.wgsl");

/// Embedded WGSL source for Waveform, RGB Parade, and False-Color Exposure compute scopes.
pub const SCOPES_COMPUTE_WGSL: &str = include_str!("shaders/scopes.wgsl");

/// Validates both `agx_hdr.wgsl` and `scopes.wgsl` against `vane-shader-guard`.
///
/// # Errors
/// Returns [`RenderError::ShaderGuard`] if any shader violates `naga` or loop bounds.
pub fn validate_render_shaders() -> Result<(), RenderError> {
    validate_untrusted_shader(AGX_HDR_WGSL, ShaderSourceKind::Wgsl)
        .map_err(|err| RenderError::ShaderGuard(format!("agx_hdr.wgsl: {err}")))?;
    validate_untrusted_shader(SCOPES_COMPUTE_WGSL, ShaderSourceKind::Wgsl)
        .map_err(|err| RenderError::ShaderGuard(format!("scopes.wgsl: {err}")))?;
    Ok(())
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ScopesUniformsGpu {
    width: u32,
    height: u32,
    sdr_white_nits: f32,
    peak_nits: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ScopesAccumGpu {
    waveform_bins: [u32; 64],
    parade_r: [u32; 64],
    parade_g: [u32; 64],
    parade_b: [u32; 64],
    exposure_zones: [u32; 8],
}

/// Analyzed frame telemetry produced by the WGSL compute scope pass (`scopes.wgsl`).
#[derive(Debug, Clone, PartialEq)]
pub struct ScopesReport {
    /// Active GPU adapter executing `scopes.wgsl`.
    pub adapter_name: String,
    /// Total pixels evaluated.
    pub total_pixels: u32,
    /// 64-bin log-scale luminance waveform counts.
    pub waveform_bins: [u32; 64],
    /// 64-bin Red channel parade histogram.
    pub parade_r: [u32; 64],
    /// 64-bin Green channel parade histogram.
    pub parade_g: [u32; 64],
    /// 64-bin Blue channel parade histogram.
    pub parade_b: [u32; 64],
    /// 8-zone False-Color exposure distribution (0 = crush .. 4 = SDR white .. 7 = >10x HDR).
    pub exposure_zones: [u32; 8],
}

/// Headless `wgpu 30.0.2` compute analyzer running `shaders/scopes.wgsl` directly on GPU.
pub struct GpuScopesAnalyzer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl GpuScopesAnalyzer {
    /// Initializes a headless `wgpu 30.0.2` compute context and compiles `scopes.wgsl`.
    ///
    /// # Errors
    /// Returns [`RenderError`] if shader guard validation fails or no GPU adapter exists.
    pub fn new_headless() -> Result<Self, RenderError> {
        validate_render_shaders()?;

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|err| RenderError::Gpu(err.to_string()))?;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = rt
            .block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                ..Default::default()
            }))
            .map_err(|err| RenderError::Gpu(format!("no GPU adapter for scopes: {err}")))?;
        let adapter_name = adapter.get_info().name;

        let (device, queue) = rt
            .block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some("vane-render-scopes-compute"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            }))
            .map_err(|err| RenderError::Gpu(format!("request_device failed: {err}")))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("scopes.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SCOPES_COMPUTE_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("scopes_bgl"),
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
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scopes_pipeline_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("scopes_compute_pipeline"),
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

    /// Executes `scopes.wgsl` across a linear RGBA HDR pixel buffer `(width x height)`.
    ///
    /// # Errors
    /// Returns [`RenderError::Gpu`] on dimension mismatch or GPU readback failure.
    #[allow(clippy::too_many_lines)]
    pub fn analyze_hdr_frame(
        &self,
        width: u32,
        height: u32,
        pixels_rgba_f32: &[[f32; 4]],
        sdr_white_nits: f32,
        peak_nits: f32,
    ) -> Result<ScopesReport, RenderError> {
        let total_pixels = width.saturating_mul(height);
        if total_pixels == 0 || pixels_rgba_f32.len() != total_pixels as usize {
            return Err(RenderError::Gpu(format!(
                "pixel buffer len {} does not match {width}x{height}",
                pixels_rgba_f32.len()
            )));
        }

        let uniforms = ScopesUniformsGpu {
            width,
            height,
            sdr_white_nits,
            peak_nits,
        };
        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scopes_uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let pixel_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scopes_pixels_hdr"),
                contents: bytemuck::cast_slice(pixels_rgba_f32),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let out_size = u64::try_from(std::mem::size_of::<ScopesAccumGpu>())
            .map_err(|err| RenderError::Gpu(err.to_string()))?;
        let zeroed = ScopesAccumGpu::zeroed();
        let accum_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("scopes_accum"),
                contents: bytemuck::bytes_of(&zeroed),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });

        let readback_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scopes_readback"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("scopes_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pixel_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: accum_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("scopes_encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("scopes_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&accum_buf, 0, &readback_buf, 0, out_size);
        self.queue.submit([encoder.finish()]);

        let slice = readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|err| RenderError::Gpu(format!("map channel failed: {err}")))?
            .map_err(|err| RenderError::Gpu(format!("map_async failed: {err}")))?;

        let view = slice
            .get_mapped_range()
            .map_err(|err| RenderError::Gpu(format!("get_mapped_range failed: {err}")))?;
        let gpu: &ScopesAccumGpu = bytemuck::from_bytes(&view);
        let report = ScopesReport {
            adapter_name: self.adapter_name.clone(),
            total_pixels,
            waveform_bins: gpu.waveform_bins,
            parade_r: gpu.parade_r,
            parade_g: gpu.parade_g,
            parade_b: gpu.parade_b,
            exposure_zones: gpu.exposure_zones,
        };
        drop(view);
        readback_buf.unmap();

        Ok(report)
    }
}
