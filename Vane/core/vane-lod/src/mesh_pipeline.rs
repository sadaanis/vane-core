//! Capability-gated Tier 2 mesh-shader / compute-culling pipeline selector with automatic
//! Tier 1 LOD0–LOD4 fallback, plus frustum, normal-cone backface, and Hi-Z occlusion culling.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use serde::{Deserialize, Serialize};
use vane_shader_guard::{ShaderSourceKind, validate_untrusted_shader};
use wgpu::util::DeviceExt;

use crate::{LodError, MeshletNode};

/// Embedded WGSL task/meshlet culling compute shader (frustum + normal-cone + Hi-Z).
pub const MESHLET_TASK_WGSL: &str = include_str!("shaders/meshlet_task.wgsl");
/// Embedded WGSL meshlet cluster shading compute kernel.
pub const MESHLET_MESH_WGSL: &str = include_str!("shaders/meshlet_mesh.wgsl");

/// Selected rendering tier determined from active `wgpu::Adapter` capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshRenderTier {
    /// Desktop `EXPERIMENTAL_MESH_SHADER` / Tier 2 compute-culled meshlet DAG path.
    Tier2MeshletDag,
    /// Universal Tier 1 `meshopt-pure` LOD0–LOD4 `VisibilityRange` fallback (non-mesh-shader / WebGPU).
    Tier1LodChainFallback,
}

/// Hardware mesh-shader & compute-culling capability probe summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeshShaderCapabilities {
    /// Active adapter supports `wgpu::Features::EXPERIMENTAL_MESH_SHADER`.
    pub supports_mesh_shaders: bool,
    /// Active adapter supports compute shader indirect dispatch (`wgpu` downlevel compute).
    pub supports_compute_culling: bool,
}

impl MeshShaderCapabilities {
    /// Queries a live `wgpu::Adapter` for mesh-shader feature support.
    #[must_use]
    pub fn detect(adapter: &wgpu::Adapter) -> Self {
        let features = adapter.features();
        let limits = adapter.limits();
        Self {
            supports_mesh_shaders: features.contains(wgpu::Features::EXPERIMENTAL_MESH_SHADER),
            supports_compute_culling: limits.max_compute_workgroups_per_dimension > 0,
        }
    }
}

/// Chooses Tier 2 meshlet DAG if `EXPERIMENTAL_MESH_SHADER` is supported (and enabled), otherwise
/// falls back automatically to Tier 1 LOD0–LOD4 chains.
#[must_use]
pub const fn select_mesh_render_tier(
    caps: MeshShaderCapabilities,
    enable_tier2_meshlets: bool,
) -> MeshRenderTier {
    if enable_tier2_meshlets && caps.supports_mesh_shaders {
        MeshRenderTier::Tier2MeshletDag
    } else {
        MeshRenderTier::Tier1LodChainFallback
    }
}

/// Validates both embedded `vane-lod` Tier 2 WGSL shaders via `vane-shader-guard`.
///
/// # Errors
/// Returns [`LodError::InvalidMesh`] if shader guard rejects either WGSL module.
pub fn validate_meshlet_shaders() -> Result<(), LodError> {
    for (name, src) in [
        ("meshlet_task.wgsl", MESHLET_TASK_WGSL),
        ("meshlet_mesh.wgsl", MESHLET_MESH_WGSL),
    ] {
        let _report = validate_untrusted_shader(src, ShaderSourceKind::Wgsl)
            .map_err(|err| LodError::InvalidMesh(format!("{name}: {err}")))?;
    }
    Ok(())
}

/// Six normalized camera frustum planes `(nx, ny, nz, d)` (`dot(n, p) + d >= 0` inside).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrustumPlanes {
    /// `[left, right, bottom, top, near, far]`.
    pub planes: [Vec4; 6],
}

impl FrustumPlanes {
    /// Extracts Gribb/Hartmann normalized planes from a `Mat4` view-projection matrix.
    #[must_use]
    pub fn from_view_proj(vp: Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        let raw = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
        let planes = raw.map(|p| {
            let n_len = p.truncate().length().max(1e-6);
            p / n_len
        });
        Self { planes }
    }
}

/// CPU/GPU Hi-Z depth pyramid mip-0 buffer (`0.0 = near`, `1.0 = far`).
#[derive(Debug, Clone)]
pub struct HiZBuffer {
    /// Grid width in texels.
    pub width: u32,
    /// Grid height in texels.
    pub height: u32,
    /// Conservative depth samples (`[0.0, 1.0]`).
    pub depths: Vec<f32>,
}

/// Culling decision returned for a single [`MeshletNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshletCullOutcome {
    /// Survived frustum, normal cone, and Hi-Z occlusion tests.
    Visible,
    /// Outside camera view frustum.
    CulledFrustum,
    /// Entire meshlet faces away from camera (`dot(cone_axis, to_cam) >= cutoff`).
    CulledNormalCone,
    /// Occluded behind closer depth in the Hi-Z buffer.
    CulledHiZ,
}

/// Evaluates CPU-side frustum, normal-cone backface, and optional Hi-Z culling for `meshlet`.
#[must_use]
pub fn evaluate_meshlet_culling(
    meshlet: &MeshletNode,
    frustum: &FrustumPlanes,
    view_proj: Mat4,
    camera_pos: Vec3,
    hiz: Option<&HiZBuffer>,
) -> MeshletCullOutcome {
    let center = Vec3::from_array(meshlet.center);
    for plane in frustum.planes {
        let dist = plane.truncate().dot(center) + plane.w;
        if dist < -meshlet.radius {
            return MeshletCullOutcome::CulledFrustum;
        }
    }

    if meshlet.cone_cutoff < 0.999 {
        let apex = Vec3::from_array(meshlet.cone_apex);
        let axis = Vec3::from_array(meshlet.cone_axis).normalize_or_zero();
        let to_cam = (apex - camera_pos).normalize_or_zero();
        if to_cam.dot(axis) >= meshlet.cone_cutoff {
            return MeshletCullOutcome::CulledNormalCone;
        }
    }

    if let Some(hz) = hiz
        && hz.width > 0
        && hz.height > 0
    {
        let clip = view_proj * Vec4::new(center.x, center.y, center.z, 1.0);
        if clip.w > 0.001 {
            let ndc = clip.truncate() / clip.w;
            let uv_x = (ndc.x * 0.5 + 0.5).clamp(0.0, 0.999);
            let uv_y = (-ndc.y * 0.5 + 0.5).clamp(0.0, 0.999);
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let hx = ((uv_x * (hz.width as f32)) as u32).min(hz.width - 1);
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let hy = ((uv_y * (hz.height as f32)) as u32).min(hz.height - 1);
            if let Some(&hiz_z) = hz.depths.get((hy * hz.width + hx) as usize)
                && ndc.z > hiz_z + 0.01
            {
                return MeshletCullOutcome::CulledHiZ;
            }
        }
    }

    MeshletCullOutcome::Visible
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuCullUniforms {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    frustum_planes: [[f32; 4]; 6],
    meshlet_count: u32,
    hiz_width: u32,
    hiz_height: u32,
    enable_hiz: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuMeshletBounds {
    center_radius: [f32; 4],
    cone_apex_cutoff: [f32; 4],
    cone_axis_tri_count: [f32; 4],
}

/// Runs `shaders/meshlet_task.wgsl` directly on a headless Vulkan/DX12 `wgpu` GPU adapter to
/// cull `meshlets` and return `1/0` visibility flags.
///
/// # Errors
/// Returns [`LodError::InvalidMesh`] if no GPU adapter is available or buffers fail validation.
pub fn dispatch_gpu_meshlet_culling(
    meshlets: &[MeshletNode],
    frustum: &FrustumPlanes,
    view_proj: Mat4,
    camera_pos: Vec3,
    hiz: Option<&HiZBuffer>,
) -> Result<(String, Vec<u32>), LodError> {
    if meshlets.is_empty() {
        return Ok(("empty".to_owned(), Vec::new()));
    }
    let instance = wgpu::Instance::default();
    let adapter = pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    }))
    .map_err(|e| LodError::InvalidMesh(format!("no GPU adapter: {e}")))?;

    let adapter_name = adapter.get_info().name.clone();
    let (device, queue) = pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vane_lod_meshlet_cull_device"),
        required_features: wgpu::Features::empty(),
        required_limits: wgpu::Limits::downlevel_defaults(),
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        memory_hints: wgpu::MemoryHints::Performance,
        trace: wgpu::Trace::Off,
    }))
    .map_err(|e| LodError::InvalidMesh(format!("request_device failed: {e}")))?;

    let out_size = (meshlets.len() * size_of::<u32>()) as u64;
    let (u_buf, b_buf, hz_buf, out_buf, read_buf) = create_cull_buffers(
        &device, meshlets, frustum, view_proj, camera_pos, hiz, out_size,
    );

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("meshlet_task_wgsl"),
        source: wgpu::ShaderSource::Wgsl(MESHLET_TASK_WGSL.into()),
    });
    let (bgl, bg) = build_cull_bind_group(&device, &u_buf, &b_buf, &hz_buf, &out_buf);
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("cull_pl"),
        bind_group_layouts: &[Some(&bgl)],
        immediate_size: 0,
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("meshlet_cull_pipeline"),
        layout: Some(&pl),
        module: &module,
        entry_point: Some("main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });

    dispatch_and_readback(
        &device,
        &queue,
        &pipe,
        &bg,
        &out_buf,
        &read_buf,
        out_size,
        meshlets.len(),
    )
    .map(|flags| (adapter_name, flags))
}

fn create_cull_buffers(
    device: &wgpu::Device,
    meshlets: &[MeshletNode],
    frustum: &FrustumPlanes,
    view_proj: Mat4,
    camera_pos: Vec3,
    hiz: Option<&HiZBuffer>,
    out_size: u64,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::Buffer,
) {
    let gpu_bounds: Vec<GpuMeshletBounds> = meshlets
        .iter()
        .map(|m| GpuMeshletBounds {
            center_radius: [m.center[0], m.center[1], m.center[2], m.radius],
            cone_apex_cutoff: [
                m.cone_apex[0],
                m.cone_apex[1],
                m.cone_apex[2],
                m.cone_cutoff,
            ],
            cone_axis_tri_count: [
                m.cone_axis[0],
                m.cone_axis[1],
                m.cone_axis[2],
                f32::from(u16::try_from(m.triangle_count).unwrap_or(124)),
            ],
        })
        .collect();

    let (hiz_w, hiz_h, enable_hiz, hiz_data) = match hiz {
        Some(h) if !h.depths.is_empty() => (h.width, h.height, 1_u32, h.depths.as_slice()),
        _ => (1_u32, 1_u32, 0_u32, &[1.0_f32][..]),
    };

    let uniforms = GpuCullUniforms {
        view_proj: view_proj.to_cols_array_2d(),
        camera_pos: [camera_pos.x, camera_pos.y, camera_pos.z, 1.0],
        frustum_planes: frustum.planes.map(|v| v.to_array()),
        meshlet_count: u32::try_from(meshlets.len()).unwrap_or(u32::MAX),
        hiz_width: hiz_w,
        hiz_height: hiz_h,
        enable_hiz,
    };

    let u_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("cull_uniforms"),
        contents: bytemuck::bytes_of(&uniforms),
        usage: wgpu::BufferUsages::UNIFORM,
    });
    let b_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("meshlet_bounds"),
        contents: bytemuck::cast_slice(&gpu_bounds),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let hz_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("hiz_depths"),
        contents: bytemuck::cast_slice(hiz_data),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visible_flags"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("visible_flags_readback"),
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    (u_buf, b_buf, hz_buf, out_buf, read_buf)
}

fn build_cull_bind_group(
    device: &wgpu::Device,
    u_buf: &wgpu::Buffer,
    b_buf: &wgpu::Buffer,
    hz_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cull_bgl"),
        entries: &[
            entry(0, wgpu::BufferBindingType::Uniform),
            entry(1, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(2, wgpu::BufferBindingType::Storage { read_only: true }),
            entry(3, wgpu::BufferBindingType::Storage { read_only: false }),
        ],
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cull_bg"),
        layout: &bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: b_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: hz_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: out_buf.as_entire_binding(),
            },
        ],
    });
    (bgl, bg)
}

fn dispatch_and_readback(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pipe: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    out_buf: &wgpu::Buffer,
    read_buf: &wgpu::Buffer,
    out_size: u64,
    meshlet_count: usize,
) -> Result<Vec<u32>, LodError> {
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, bg, &[]);
        let wg = u32::try_from(meshlet_count)
            .unwrap_or(u32::MAX)
            .div_ceil(64)
            .max(1);
        pass.dispatch_workgroups(wg, 1, 1);
    }
    enc.copy_buffer_to_buffer(out_buf, 0, read_buf, 0, out_size);
    queue.submit([enc.finish()]);

    let slice = read_buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| LodError::InvalidMesh(format!("readback recv error: {e}")))?
        .map_err(|e| LodError::InvalidMesh(format!("map_async failed: {e:?}")))?;

    let data = slice
        .get_mapped_range()
        .map_err(|e| LodError::InvalidMesh(format!("mapped_range failed: {e:?}")))?;
    let flags: Vec<u32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    read_buf.unmap();
    Ok(flags)
}

fn pollster_block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};
    let waker = Waker::noop();
    let mut cx = Context::from_waker(waker);
    let mut boxed = Box::pin(fut);
    loop {
        match boxed.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}
