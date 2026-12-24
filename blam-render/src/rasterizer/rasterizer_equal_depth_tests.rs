//! Two passes of one surface meet at equal depth on the device: the second
//! pass of a multipass material tests `Equal` against the depth the first
//! wrote, from another pipeline and another vertex stage. The HLSL emitter
//! marks every vertex stage's position `invariant` for this
//! (`blam_shade::hlsl::emit`; its text is checked in `naga_check`'s
//! `vertex_stages_bind_buffers_and_fixed_locations`); this checks that the
//! qualifier holds on the GPU.

use std::sync::Arc;

use blam_shade::stage::{ShaderStage, StageSource};

use crate::harness::device::gpu_for;
use crate::rasterizer::rasterizer_readback::{read_back, read_back_depth};
use crate::rasterizer::rasterizer_render_targets::depth_format;
use crate::rasterizer::rasterizer_states::{PipelineLayoutKey, VertexBufferDesc};
use crate::rasterizer::{
    CompareKey, CullKey, DEPTH_CLEAR, Gpu, GpuTexture, PassState, PipelineCache, PipelineDesc, PipelineKey, PipelineState, SceneTargets, TargetSetId,
    VertexLayoutId,
};

/// The position of a rigid vertex as the game's stages compute it: the
/// compressed position scaled and offset, through the node's rows, then the
/// view projection.
const PASS_A_GLSL: &str = "#version 450 core
INVARIANTlayout(std140, set = 0, binding = 0) uniform U_vert {
    mat4x4 View_Projection;
    vec4 Position_Compression_Scale;
    vec4 Position_Compression_Offset;
    vec4 UV_Compression_Scale_Offset;
    vec4 Nodes[3];
};
layout(location = 0) in vec3 a_POSITION0;
layout(location = 1) in vec2 a_TEXCOORD0;
layout(location = 0) out vec2 v_TEXCOORD0;
void main() {
    vec3 l_pos = ((a_POSITION0 * Position_Compression_Scale.xyz) + Position_Compression_Offset.xyz);
    vec4 l_t0 = Nodes[0];
    vec4 l_t1 = Nodes[1];
    vec4 l_t2 = Nodes[2];
    vec3 l_world;
    (l_world.x = dot(vec4(l_pos, 1.0), l_t0));
    (l_world.y = dot(vec4(l_pos, 1.0), l_t1));
    (l_world.z = dot(vec4(l_pos, 1.0), l_t2));
    gl_Position = (View_Projection * vec4(l_world, 1.0));
    v_TEXCOORD0 = ((a_TEXCOORD0 * UV_Compression_Scale_Offset.xy) + UV_Compression_Scale_Offset.zw);
}
";

/// The proof's `B2` stage (rigid): the same position expression inside
/// fog, extrusion, shadow projection, an `fma` and a light loop, with the
/// block's members in another order.
const PASS_B_GLSL: &str = "#version 450 core
INVARIANTlayout(std140, set = 0, binding = 0) uniform U_vert {
    vec4 v_lighting_constant_0;
    vec4 v_lighting_constant_1;
    vec4 v_lighting_constant_2;
    vec4 v_lighting_constant_3;
    mat4x4 View;
    vec4 Fog_Plane;
    float Extrude;
    float Time;
    uint hlslb_v_always_true;
    vec4 Position_Compression_Offset;
    vec4 Light_Position[4];
    vec4 Light_Color[4];
    vec4 Nodes[3];
    vec4 UV_Compression_Scale_Offset;
    mat4x4 Shadow_Projection;
    vec4 Position_Compression_Scale;
    mat4x4 View_Projection;
    vec4 v_clip_plane;
};
layout(location = 0) in vec3 a_POSITION0;
layout(location = 1) in vec2 a_TEXCOORD0;
layout(location = 2) in vec3 a_NORMAL0;
layout(location = 0) out vec4 v_TEXCOORD0;
layout(location = 1) out vec4 v_TEXCOORD1;
layout(location = 2) out vec3 v_TEXCOORD2;
layout(location = 3) out vec4 v_TEXCOORD3;
layout(location = 4) out vec4 v_COLOR0;
layout(location = 5) out vec3 v_COLOR1;
void main() {
    vec2 l_uv = ((a_TEXCOORD0 * UV_Compression_Scale_Offset.xy) + UV_Compression_Scale_Offset.zw);
    float l_scroll = ((Time * v_lighting_constant_0.x) + v_lighting_constant_0.y);
    vec3 l_pos = ((a_POSITION0 * Position_Compression_Scale.xyz) + Position_Compression_Offset.xyz);
    vec4 l_t0 = Nodes[0];
    vec4 l_t1 = Nodes[1];
    vec4 l_t2 = Nodes[2];
    vec3 l_world;
    (l_world.x = dot(vec4(l_pos, 1.0), l_t0));
    (l_world.y = dot(vec4(l_pos, 1.0), l_t1));
    (l_world.z = dot(vec4(l_pos, 1.0), l_t2));
    float l_fog = ((((l_world.x * Fog_Plane.x) + (l_world.y * Fog_Plane.y)) + (l_world.z * Fog_Plane.z)) + Fog_Plane.w);
    vec3 l_n = normalize(vec3(dot(a_NORMAL0, l_t0.xyz), dot(a_NORMAL0, l_t1.xyz), dot(a_NORMAL0, l_t2.xyz)));
    vec3 l_pushed = ((l_n * Extrude) + l_world);
    vec4 l_clip = (View_Projection * vec4(l_world, 1.0));
    vec4 l_clip_pushed = (View_Projection * vec4(l_pushed, 1.0));
    vec4 l_shadow = (Shadow_Projection * vec4(l_world, 1.0));
    float l_w_recip = (1.0 / l_clip.w);
    vec3 l_ndc = (l_clip.xyz * l_w_recip);
    vec2 l_screen = ((l_ndc.xy * 0.5) + 0.5);
    float l_lin = fma(l_clip.z, v_lighting_constant_1.x, v_lighting_constant_1.y);
    vec3 l_light = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        vec3 l_to = (Light_Position[i].xyz - l_world);
        float l_d2 = dot(l_to, l_to);
        float l_att = (1.0 / ((l_d2 * Light_Position[i].w) + 1.0));
        l_light = ((Light_Color[i].xyz * (max(dot(l_n, l_to), 0.0) * l_att)) + l_light);
    }
    gl_Position = l_clip;
    v_TEXCOORD0 = vec4(l_uv, (l_uv * l_scroll));
    v_TEXCOORD1 = vec4(l_ndc, l_fog);
    v_TEXCOORD2 = l_light;
    v_TEXCOORD3 = l_shadow;
    v_COLOR0 = vec4(l_screen, l_lin, (l_clip_pushed.z - l_clip.z));
    v_COLOR1 = l_n;
}
";

const PASS_B_FRAGMENT_GLSL: &str = "#version 450 core
layout(location = 0) in vec4 v_TEXCOORD0;
layout(location = 1) in vec4 v_TEXCOORD1;
layout(location = 2) in vec3 v_TEXCOORD2;
layout(location = 3) in vec4 v_TEXCOORD3;
layout(location = 4) in vec4 v_COLOR0;
layout(location = 5) in vec3 v_COLOR1;
layout(location = 0) out vec4 o_color;
layout(location = 1) out vec4 o_rest;
void main() {
    o_color = vec4(0.0, 1.0, 0.0, 1.0);
    o_rest = v_TEXCOORD0 + v_TEXCOORD1 + vec4(v_TEXCOORD2, 0.0) + v_TEXCOORD3 + v_COLOR0 + vec4(v_COLOR1, 0.0);
}
";


const GRID: u32 = 160;
const SIZE: u32 = 512;

type M4 = [[f64; 4]; 4];

fn mul(a: &M4, b: &M4) -> M4 {
    let mut out = [[0.0; 4]; 4];
    for (c, column) in out.iter_mut().enumerate() {
        for (r, cell) in column.iter_mut().enumerate() {
            *cell = (0..4).map(|k| a[k][r] * b[c][k]).sum();
        }
    }
    out
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let length = dot(a, a).sqrt();
    [a[0] / length, a[1] / length, a[2] / length]
}

/// Column-major look-at, view space looking down -Z, world Z up.
fn look_at(eye: [f64; 3], target: [f64; 3]) -> M4 {
    let f = unit(sub(target, eye));
    let s = unit(cross(f, [0.0, 0.0, 1.0]));
    let u = cross(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot(s, eye), -dot(u, eye), dot(f, eye), 1.0],
    ]
}

/// Reversed depth with a far plane, column-major.
fn reversed_projection(fov_y_degrees: f64, near: f64, far: f64) -> M4 {
    let focal = 1.0 / (fov_y_degrees.to_radians() / 2.0).tan();
    [[focal, 0.0, 0.0, 0.0], [0.0, focal, 0.0, 0.0], [0.0, 0.0, near / (far - near), -1.0], [0.0, 0.0, near * far / (far - near), 0.0]]
}

fn m4_f32(m: &M4) -> Vec<f32> {
    m.iter().flatten().map(|&v| v as f32).collect()
}

/// A deterministic number source.
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as u32 & 0xff_ffff) as f32 / 16_777_216.0
    }
}

fn floats_to_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

struct Sheet {
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    index_count: u32,
    scale: [f32; 3],
    offset: [f32; 3],
}

/// A bumpy slanted sheet from 2 to 900 units ahead, positions compressed to
/// 0..1 as the game stores them; position, texcoord, normal (32 bytes).
fn sheet(gpu: &Gpu) -> Sheet {
    let mut rng = Lcg(42);
    let n = GRID as usize;
    let mut points = Vec::with_capacity(n * n);
    for j in 0..n {
        for i in 0..n {
            let (u, v) = (i as f64 / (n - 1) as f64, j as f64 / (n - 1) as f64);
            let x = (u - 0.5) * 600.0;
            let y = 2.0 + v * v * 898.0;
            let z = 15.0 * (x * 0.05).sin() * (y * 0.03).cos() + 0.04 * y + f64::from(rng.unit()) * 0.7;
            points.push([x, y, z]);
        }
    }
    let lo: [f64; 3] = std::array::from_fn(|a| points.iter().map(|p| p[a]).fold(f64::INFINITY, f64::min));
    let hi: [f64; 3] = std::array::from_fn(|a| points.iter().map(|p| p[a]).fold(f64::NEG_INFINITY, f64::max));
    let mut data = Vec::with_capacity(n * n * 8);
    for p in &points {
        for axis in 0..3 {
            data.push(((p[axis] - lo[axis]) / (hi[axis] - lo[axis])) as f32);
        }
        data.extend([rng.unit(), rng.unit()]);
        data.extend([rng.unit() - 0.5, rng.unit() - 0.5, 1.0]);
    }
    let n = GRID;
    let mut indices = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let at = j * n + i;
            indices.extend([at, at + 1, at + n, at + n, at + 1, at + n + 1]);
        }
    }
    let vertices = gpu.buffer_with_contents("equal-depth sheet", &floats_to_bytes(&data), wgpu::BufferUsages::VERTEX);
    let index_bytes: Vec<u8> = indices.iter().flat_map(|i| i.to_le_bytes()).collect();
    Sheet {
        vertices,
        indices: gpu.buffer_with_contents("equal-depth indices", &index_bytes, wgpu::BufferUsages::INDEX),
        index_count: indices.len() as u32,
        scale: std::array::from_fn(|a| (hi[a] - lo[a]) as f32),
        offset: std::array::from_fn(|a| lo[a] as f32),
    }
}

/// Write `values` at byte `offset` of `block`.
fn put(block: &mut [u8], offset: usize, values: &[f32]) {
    for (i, v) in values.iter().enumerate() {
        block[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
}

fn color_target(gpu: &Gpu, format: wgpu::TextureFormat) -> GpuTexture {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("equal depth"),
        size: wgpu::Extent3d { width: SIZE, height: SIZE, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTexture { texture, view, format, size: [SIZE, SIZE, 1], mips: 1 }
}

fn color_attachment(view: &wgpu::TextureView) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
    })
}

fn depth_attachment(depth: &GpuTexture, load: wgpu::LoadOp<f32>) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view: &depth.view,
        depth_ops: Some(wgpu::Operations { load, store: wgpu::StoreOp::Store }),
        stencil_ops: depth.format.has_stencil_aspect().then_some(wgpu::Operations { load: wgpu::LoadOp::Clear(0), store: wgpu::StoreOp::Store }),
    }
}

fn vertex_stage(label: &'static str, source: String) -> Arc<ShaderStage> {
    ShaderStage::new(label, StageSource::Glsl { source: source.into(), fragment: false }, "main")
}

fn ready(cache: &PipelineCache, key: &PipelineKey, build: impl FnOnce() -> PipelineDesc + Send + 'static) -> Arc<wgpu::RenderPipeline> {
    match cache.get_blocking(key, build) {
        PipelineState::Ready(pipeline) => pipeline,
        other => panic!("pipeline {key:?}: {other:?}"),
    }
}

/// Pixels pass A covered, and pixels of those that pass B (`Equal`, another
/// pipeline and stage) left undrawn, for one camera.
fn holes(gpu: &Gpu, cache: &PipelineCache, sheet: &Sheet, invariant: bool, eye: [f64; 3], target: [f64; 3]) -> (usize, usize) {
    let view = look_at(eye, target);
    let vp = mul(&reversed_projection(60.0, 0.4, 2000.0), &view);
    let angle = 0.2_f32;
    let nodes = [angle.cos(), -angle.sin(), 0.0, 5.0, angle.sin(), angle.cos(), 0.0, 10.0, 0.0, 0.0, 1.0, -20.0];
    let mut a = vec![0u8; 160];
    put(&mut a, 0, &m4_f32(&vp));
    put(&mut a, 64, &[sheet.scale[0], sheet.scale[1], sheet.scale[2], 0.0]);
    put(&mut a, 80, &[sheet.offset[0], sheet.offset[1], sheet.offset[2], 0.0]);
    put(&mut a, 96, &[1.0, 1.0, 0.0, 0.0]);
    put(&mut a, 112, &nodes);
    let mut b = vec![0u8; 528];
    put(&mut b, 0, &[0.3, 0.1, 0.0, 0.0, 0.002, 0.5, 0.0, 0.0, 0.2, 0.3, 0.4, 0.0, 0.1, 0.1, 0.9, 0.0]);
    put(&mut b, 64, &m4_f32(&view));
    put(&mut b, 128, &[0.0, 0.01, 0.002, -1.0, 0.5, 1.25]);
    b[152..156].copy_from_slice(&1u32.to_le_bytes());
    put(&mut b, 160, &[sheet.offset[0], sheet.offset[1], sheet.offset[2], 0.0]);
    put(&mut b, 176, &[0.0, 50.0, 30.0, 0.001, 100.0, 300.0, 20.0, 0.0005, -100.0, 600.0, 40.0, 0.0002, 0.0, 800.0, 5.0, 0.01]);
    put(&mut b, 240, &[1.0, 0.9, 0.8, 0.0, 0.2, 0.4, 1.0, 0.0, 1.0, 0.5, 0.1, 0.0, 0.3, 0.3, 0.3, 0.0]);
    put(&mut b, 304, &nodes);
    put(&mut b, 352, &[1.0, 1.0, 0.0, 0.0]);
    put(&mut b, 368, &m4_f32(&vp));
    put(&mut b, 432, &[sheet.scale[0], sheet.scale[1], sheet.scale[2], 0.0]);
    put(&mut b, 448, &m4_f32(&vp));
    put(&mut b, 512, &[0.0, 0.0, 1.0, 1000.0]);

    let group_layout = Arc::new(gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("equal depth"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
            count: None,
        }],
    }));
    let group = |bytes: &[u8]| {
        let buffer = gpu.buffer_with_contents("equal depth block", bytes, wgpu::BufferUsages::UNIFORM);
        gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("equal depth"),
            layout: &group_layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        })
    };
    let (group_a, group_b) = (group(&a), group(&b));

    let depth_fmt = depth_format(gpu);
    let qualifier = if invariant { "invariant gl_Position;\n" } else { "" };
    let buffers = || {
        vec![VertexBufferDesc {
            stride: 32,
            step: wgpu::VertexStepMode::Vertex,
            attributes: wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x3].to_vec(),
        }]
    };
    let stage_a = vertex_stage("equal depth A", PASS_A_GLSL.replace("INVARIANT", qualifier));
    let stage_b = vertex_stage("equal depth B", PASS_B_GLSL.replace("INVARIANT", qualifier));
    let fragment_b = ShaderStage::new("equal depth B", StageSource::Glsl { source: PASS_B_FRAGMENT_GLSL.into(), fragment: true }, "main");
    let id = if invariant { 300 } else { 320 };
    let key_a = PipelineKey {
        vertex: stage_a.id(),
        fragment: None,
        layout: VertexLayoutId(id),
        bind_layout: PipelineLayoutKey::Unspecified,
        targets: TargetSetId(id),
        state: PassState { cull: CullKey::NONE, ..PassState::depth_only() },
    };
    let layout_a = Arc::clone(&group_layout);
    let pipeline_a = ready(cache, &key_a, move || PipelineDesc {
        label: "equal depth A".into(),
        vertex: stage_a,
        buffers: buffers(),
        bind_group_layouts: vec![Some(layout_a)],
        depth_format: Some(depth_fmt),
        ..PipelineDesc::default()
    });
    let key_b = PipelineKey {
        vertex: stage_b.id(),
        fragment: Some(fragment_b.id()),
        layout: VertexLayoutId(id + 10),
        bind_layout: PipelineLayoutKey::Unspecified,
        targets: TargetSetId(id + 10),
        state: PassState { cull: CullKey::NONE, depth_write: false, depth_compare: CompareKey::new(wgpu::CompareFunction::Equal), ..PassState::opaque() },
    };
    let layout_b = Arc::clone(&group_layout);
    let pipeline_b = ready(cache, &key_b, move || PipelineDesc {
        label: "equal depth B".into(),
        vertex: stage_b,
        fragment: Some(fragment_b),
        buffers: buffers(),
        bind_group_layouts: vec![Some(layout_b)],
        color_formats: vec![Some(wgpu::TextureFormat::Rgba8Unorm), Some(wgpu::TextureFormat::Rgba16Float)],
        depth_format: Some(depth_fmt),
        ..PipelineDesc::default()
    });

    let targets = SceneTargets::new(gpu, [SIZE; 2]);
    let color = color_target(gpu, wgpu::TextureFormat::Rgba8Unorm);
    let rest = color_target(gpu, wgpu::TextureFormat::Rgba16Float);
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("equal depth") });
    for (pipeline, group, colors, load) in [
        (&pipeline_a, &group_a, Vec::new(), wgpu::LoadOp::Clear(DEPTH_CLEAR)),
        (&pipeline_b, &group_b, vec![color_attachment(&color.view), color_attachment(&rest.view)], wgpu::LoadOp::Load),
    ] {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("equal depth"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(depth_attachment(&targets.depth, load)),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.set_vertex_buffer(0, sheet.vertices.slice(..));
        pass.set_index_buffer(sheet.indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..sheet.index_count, 0, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    let depth = read_back_depth(gpu, &targets.depth);
    let pixels = read_back(gpu, &color.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
    let mut covered = 0;
    let mut missed = 0;
    for (d, p) in depth.iter().zip(pixels.as_chunks::<4>().0) {
        if *d != DEPTH_CLEAR {
            covered += 1;
            if p[1] != 255 {
                missed += 1;
            }
        }
    }
    (covered, missed)
}

/// Two pipelines with different vertex stages computing one position meet
/// at equal depth with `invariant gl_Position` on both: pass B (`Equal`)
/// draws every pixel pass A covered, from four cameras. The control, the
/// same stages without the qualifier, leaves holes on a driver that compiles
/// the two positions differently (Metal does); one that computes both
/// bit-identically anyway (lavapipe, WARP) leaves none, so there it is
/// reported, not asserted.
#[test]
fn equal_depth_multipass_needs_invariant_position() {
    let Some(gpu) = gpu_for("equal_depth_multipass_needs_invariant_position") else { return };
    let cache = PipelineCache::new(gpu, 4);
    let sheet = sheet(gpu);
    let cameras = [
        ([0.0, -40.0, 30.0], [0.0, 300.0, 0.0]),
        ([120.0, -10.0, 60.0], [-50.0, 500.0, 0.0]),
        ([-200.0, 100.0, 15.0], [100.0, 700.0, 10.0]),
        ([0.0, -5.0, 200.0], [0.0, 450.0, 0.0]),
    ];
    let mut totals = [(0, 0); 2];
    for (slot, invariant) in [(0, true), (1, false)] {
        for &(eye, target) in &cameras {
            let (covered, missed) = holes(gpu, &cache, &sheet, invariant, eye, target);
            eprintln!("invariant {invariant}, eye {eye:?}: {covered} covered, {missed} holes");
            totals[slot].0 += covered;
            totals[slot].1 += missed;
        }
    }
    assert!(totals[0].0 > 100_000, "pass A covered only {} pixels", totals[0].0);
    assert_eq!(totals[0].1, 0, "holes with invariant on both stages");
    if totals[1].1 == 0 {
        eprintln!("NOTE {}: no holes without invariant either; this driver computes both stages identically", gpu.info.name);
    }
}
