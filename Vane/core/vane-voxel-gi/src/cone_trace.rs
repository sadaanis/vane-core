//! Half-Res Multi-Cone Anisotropic Voxel Cone Tracing & Temporal Bilateral Upsampling.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{
    VoxelGiError, create_headless_device, readback_storage_buffer, validate_voxel_gi_shaders,
};

/// Embedded WGSL source for multi-cone diffuse indirect bounce & AO compute tracing.
pub const CONE_TRACE_WGSL: &str = include_str!("shaders/cone_trace.wgsl");

/// Embedded WGSL source for depth/normal-aware bilateral & temporal upsampling.
pub const BILATERAL_UPSAMPLE_WGSL: &str = include_str!("shaders/bilateral_upsample.wgsl");

/// World-space surface probe query matching `ProbeQuery` in `shaders/cone_trace.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct ConeProbeQuery {
    /// World-space surface point `[x, y, z, 1.0]`.
    pub pos: [f32; 4],
    /// Unit surface normal `[nx, ny, nz, 0.0]`.
    pub normal: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ConeTraceUniformsGpu {
    dims: [u32; 4],
    origin_voxel: [f32; 4],
}

/// Real `wgpu 30.0.2` multi-cone anisotropic voxel cone tracer executing `cone_trace.wgsl`.
pub struct GpuVoxelConeTracer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl GpuVoxelConeTracer {
    /// Creates a headless GPU compute context and compiles `shaders/cone_trace.wgsl`.
    ///
    /// # Errors
    /// Returns [`VoxelGiError`] if shader guard validation fails or no GPU adapter exists.
    pub fn new_headless() -> Result<Self, VoxelGiError> {
        validate_voxel_gi_shaders()?;
        let (device, queue, adapter_name) = create_headless_device()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vane_cone_trace"),
            source: wgpu::ShaderSource::Wgsl(CONE_TRACE_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vane_cone_trace_bgl"),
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
            label: Some("vane_cone_trace_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vane_cone_trace_pipe"),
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

    /// Active GPU adapter name backing this cone tracer.
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Dispatches 5-cone diffuse indirect GI + AO tracing on GPU against `voxel_grid`.
    /// Returns `[indirect_r, indirect_g, indirect_b, ao_openness]` for every query in `probes`.
    ///
    /// # Errors
    /// Returns [`VoxelGiError`] on invalid dimensions, empty probes, or GPU readback error.
    pub fn trace_probes(
        &self,
        dims: [u32; 3],
        origin_m: [f32; 3],
        voxel_size_m: f32,
        voxel_grid: &[[f32; 4]],
        probes: &[ConeProbeQuery],
    ) -> Result<Vec<[f32; 4]>, VoxelGiError> {
        let expected = (dims[0] as usize)
            .saturating_mul(dims[1] as usize)
            .saturating_mul(dims[2] as usize);
        if expected == 0 || voxel_grid.len() != expected || voxel_size_m <= 0.0 {
            return Err(VoxelGiError::InvalidDimensions(format!(
                "voxel_grid len {} != expected {} for {dims:?}",
                voxel_grid.len(),
                expected
            )));
        }
        if probes.is_empty() {
            return Ok(Vec::new());
        }

        #[allow(clippy::cast_possible_truncation)]
        let q_count = probes.len() as u32;
        let uniforms = ConeTraceUniformsGpu {
            dims: [dims[0], dims[1], dims[2], q_count],
            origin_voxel: [origin_m[0], origin_m[1], origin_m[2], voxel_size_m],
        };

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cone_u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let grid_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cone_grid"),
                contents: bytemuck::cast_slice(voxel_grid),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let probe_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cone_probes"),
                contents: bytemuck::cast_slice(probes),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_size = (probes.len() * std::mem::size_of::<[f32; 4]>()) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cone_out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cone_staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cone_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: grid_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: probe_buf.as_entire_binding(),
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
                label: Some("cone_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("cone_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(q_count.div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_size);
        self.queue.submit(Some(encoder.finish()));

        readback_storage_buffer(&self.device, &staging_buf, probes.len())
    }
}
