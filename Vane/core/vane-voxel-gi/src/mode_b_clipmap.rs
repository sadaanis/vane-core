//! Mode B Geometry-Shader-Free Atomic Compute Voxelization (`array<atomic<u32>>`) Clipmaps.

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::{
    VoxelGiError, create_headless_device, readback_storage_buffer, validate_voxel_gi_shaders,
};

/// Embedded WGSL source for Mode B geometry-shader-free atomic compute voxelization.
pub const VOXELIZE_ATOMIC_WGSL: &str = include_str!("shaders/voxelize_atomic.wgsl");

/// Scene voxelization primitive matching `VoxelPrimitive` in `shaders/voxelize_atomic.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, PartialEq)]
pub struct VoxelPrimitive {
    /// `xyz` = world-space center (m), `w` = radius (m).
    pub center_radius: [f32; 4],
    /// `rgb` = linear radiance/albedo `[0, 1]`, `w` = opacity `[0, 1]`.
    pub radiance_opacity: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct VoxelizeUniformsGpu {
    dims: [u32; 4],
    origin_voxel: [f32; 4],
}

/// Single nested camera-centered dynamic `VoxelGI` clipmap cascade.
#[derive(Debug, Clone)]
pub struct VoxelClipmapCascade {
    /// Cascade index (`0` = finest detail near camera).
    pub cascade_index: u32,
    /// Grid resolution `[nx, ny, nz]`.
    pub dims: [u32; 3],
    /// World-space minimum corner `(x, y, z)` in meters.
    pub origin_m: [f32; 3],
    /// Voxel size in meters.
    pub voxel_size_m: f32,
    /// Unpacked `[r, g, b, alpha]` radiance/opacity grid (`z * nx * ny + y * nx + x`).
    pub voxels: Vec<[f32; 4]>,
    /// Active GPU adapter name that populated this cascade.
    pub adapter_name: String,
}

impl VoxelClipmapCascade {
    /// Fetches voxel `[r, g, b, alpha]` at integer coordinate `(x, y, z)`.
    #[must_use]
    pub fn get_voxel(&self, x: u32, y: u32, z: u32) -> [f32; 4] {
        if x < self.dims[0] && y < self.dims[1] && z < self.dims[2] {
            let idx = z as usize * (self.dims[0] as usize * self.dims[1] as usize)
                + y as usize * self.dims[0] as usize
                + x as usize;
            self.voxels[idx]
        } else {
            [0.0; 4]
        }
    }
}

/// Real `wgpu 30.0.2` geometry-shader-free atomic compute voxelizer executing `voxelize_atomic.wgsl`.
pub struct GpuAtomicVoxelizer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    adapter_name: String,
}

impl GpuAtomicVoxelizer {
    /// Creates a headless GPU compute context and compiles `shaders/voxelize_atomic.wgsl`.
    ///
    /// # Errors
    /// Returns [`VoxelGiError`] if shader guard validation fails or no GPU adapter exists.
    pub fn new_headless() -> Result<Self, VoxelGiError> {
        validate_voxel_gi_shaders()?;
        let (device, queue, adapter_name) = create_headless_device()?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vane_voxelize_atomic"),
            source: wgpu::ShaderSource::Wgsl(VOXELIZE_ATOMIC_WGSL.into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vane_voxelize_bgl"),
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
            label: Some("vane_voxelize_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vane_voxelize_pipe"),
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

    /// Voxelizes `primitives` on GPU into a [`VoxelClipmapCascade`] using `atomicMax` on `array<atomic<u32>>`.
    ///
    /// # Errors
    /// Returns [`VoxelGiError`] on invalid grid dimensions or GPU buffer readback error.
    pub fn voxelize(
        &self,
        cascade_index: u32,
        dims: [u32; 3],
        origin_m: [f32; 3],
        voxel_size_m: f32,
        primitives: &[VoxelPrimitive],
    ) -> Result<VoxelClipmapCascade, VoxelGiError> {
        let total = (dims[0] as usize)
            .saturating_mul(dims[1] as usize)
            .saturating_mul(dims[2] as usize);
        if total == 0 || !voxel_size_m.is_finite() || voxel_size_m <= 0.0 {
            return Err(VoxelGiError::InvalidDimensions(format!(
                "invalid voxelizer dims {dims:?} or voxel_size {voxel_size_m}"
            )));
        }

        let prims_slice: &[VoxelPrimitive] = if primitives.is_empty() {
            &[VoxelPrimitive {
                center_radius: [0.0, 0.0, 0.0, 0.0],
                radiance_opacity: [0.0; 4],
            }]
        } else {
            primitives
        };
        #[allow(clippy::cast_possible_truncation)]
        let prim_count = primitives.len().min(64) as u32;

        let uniforms = VoxelizeUniformsGpu {
            dims: [dims[0], dims[1], dims[2], prim_count],
            origin_voxel: [origin_m[0], origin_m[1], origin_m[2], voxel_size_m],
        };

        let u_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_u"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let prim_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_prims"),
                contents: bytemuck::cast_slice(prims_slice),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let grid_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vox_atomic_grid"),
                contents: bytemuck::cast_slice(&vec![0_u32; total]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let byte_size = (total * std::mem::size_of::<u32>()) as u64;
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vox_staging"),
            size: byte_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vox_bg"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: prim_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: grid_buf.as_entire_binding(),
                },
            ],
        });

        self.dispatch_and_readback(
            cascade_index,
            dims,
            origin_m,
            voxel_size_m,
            total,
            byte_size,
            &bg,
            &grid_buf,
            &staging_buf,
        )
    }

    fn dispatch_and_readback(
        &self,
        cascade_index: u32,
        dims: [u32; 3],
        origin_m: [f32; 3],
        voxel_size_m: f32,
        total: usize,
        byte_size: u64,
        bg: &wgpu::BindGroup,
        grid_buf: &wgpu::Buffer,
        staging_buf: &wgpu::Buffer,
    ) -> Result<VoxelClipmapCascade, VoxelGiError> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("vox_enc"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vox_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(
                dims[0].div_ceil(4),
                dims[1].div_ceil(4),
                dims[2].div_ceil(4),
            );
        }
        encoder.copy_buffer_to_buffer(grid_buf, 0, staging_buf, 0, byte_size);
        self.queue.submit(Some(encoder.finish()));

        let packed: Vec<u32> = readback_storage_buffer(&self.device, staging_buf, total)?;
        let voxels = packed.into_iter().map(unpack_rgba8).collect();

        Ok(VoxelClipmapCascade {
            cascade_index,
            dims,
            origin_m,
            voxel_size_m,
            voxels,
            adapter_name: self.adapter_name.clone(),
        })
    }
}

#[inline]
fn unpack_rgba8(p: u32) -> [f32; 4] {
    #[allow(clippy::cast_precision_loss)]
    [
        (p & 0xFF) as f32 / 255.0,
        ((p >> 8) & 0xFF) as f32 / 255.0,
        ((p >> 16) & 0xFF) as f32 / 255.0,
        ((p >> 24) & 0xFF) as f32 / 255.0,
    ]
}
