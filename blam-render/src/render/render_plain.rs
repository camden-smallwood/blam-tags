//! Hand-written passes for the plain look. No game shader programs are needed.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};

use blam_shade::engine_constants::ConstantFamily;
use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_shade::stage::ShaderStage;
use blam_sim::render_methods::material_resolve::textures::{DetailComposition, DetailFunction};
use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags::render_geometry::LevelVertexLayout;

use crate::cache::texture_cache::{TextureBytes, TextureFault, TextureKey, TextureLevels, TextureShape, TextureSource};
use crate::cache::texture_table::TextureTable;
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState, PolygonKey};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexAttribute, VertexFormat, VertexLayout, attribute};
use crate::rasterizer::{SamplerState, VertexLayoutId};
use crate::render::render_stages::TextureSlot;
use crate::render::render_world::WorldKind;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialTexture, ObjectRows, Pass, PassRef, PassRows, Sharing, StorageData, VertexKind,
    ViewVariant, next_revision,
};

/// The prepass: depth only (and the fade stipple).
pub const DEPTH: EntryName = EntryName("plain_depth");
/// The material's colour times its texture.
pub const MATERIAL: EntryName = EntryName("plain_material");
pub(crate) const SOLID: EntryName = EntryName("plain_solid");
pub(crate) const PALETTE: EntryName = EntryName("plain_palette");
pub(crate) const LINES: EntryName = EntryName("plain_lines");
/// A colour per cluster.
pub const CLUSTER: EntryName = EntryName("plain_cluster");
/// A colour per instance.
pub const INSTANCE: EntryName = EntryName("plain_instance");
/// A colour per BSP.
pub const BSP: EntryName = EntryName("plain_bsp");
/// A checker on the lightmap coordinates.
pub const LIGHTMAP_CHECKER: EntryName = EntryName("plain_lightmap_checker");
/// The wireframe overlay's flat colour.
pub const WIRE: EntryName = EntryName("plain_wire");
pub(crate) const DARK_WIRE: EntryName = EntryName("plain_dark_wire");

/// The colour the unlit stage clears to (linear).
pub const BACKGROUND: [f64; 4] = [0.02, 0.025, 0.035, 1.0];

/// Group 0: instance records; group 1: textures; group 3: view, material and draw blocks.
pub const PLAIN_WGSL: &str = r#"
struct View {
    view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    params: vec4<f32>,
};
// 96 bytes: color at 0, six UV scales from 16, map flags at 64, detail composition at 80.
struct Material {
    color: vec4<f32>,
    uv_base_alpha: vec4<f32>,
    uv_detail_mask: vec4<f32>,
    uv_bumps: vec4<f32>,
    flags: vec4<f32>,
    detail: vec4<f32>,
};
// 80 bytes: light at 0, palette index and studio flag at 16, camera rotation at
// 32, and the object's color, where the surface takes one, in the rows' w.
struct Draw {
    light: vec4<f32>,
    parameters: vec4<f32>,
    rotation0: vec4<f32>,
    rotation1: vec4<f32>,
    rotation2: vec4<f32>,
};
@group(3) @binding(0) var<uniform> view: View;
@group(3) @binding(1) var<uniform> material: Material;
@group(3) @binding(3) var<uniform> draw: Draw;
@group(1) @binding(0) var t0: texture_2d<f32>;
@group(1) @binding(1) var s0: sampler;
@group(1) @binding(2) var t1: texture_2d<f32>;
@group(1) @binding(3) var s1: sampler;
@group(1) @binding(4) var t2: texture_2d<f32>;
@group(1) @binding(5) var s2: sampler;
@group(1) @binding(6) var t3: texture_2d<f32>;
@group(1) @binding(7) var s3: sampler;
@group(1) @binding(8) var t4: texture_2d<f32>;
@group(1) @binding(9) var s4: sampler;
@group(1) @binding(10) var t5: texture_2d<f32>;
@group(1) @binding(11) var s5: sampler;

struct Record {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    // x: fade.
    fade: vec4<f32>,
    // material, cluster (bsp << 16 | cluster, or all ones), instance, pick.
    ids: vec4<u32>,
};
@group(0) @binding(0) var<storage, read> records: array<Record>;
@group(2) @binding(0) var<storage, read> bones: array<vec4<f32>>;

// The level's vertices carry one texture coordinate, the lightmap's: the
// checker reads it and a plain material's texture is sampled by it.
struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) @invariant clip: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) lightmap_uv: vec2<f32>,
    @location(3) @interpolate(flat) ids: vec4<u32>,
    @location(4) @interpolate(flat) fade: f32,
    @location(5) tangent: vec3<f32>,
    @location(6) binormal: vec3<f32>,
};

@vertex
fn vs_main(v: VsIn, @builtin(instance_index) instance: u32) -> VsOut {
    return vertex(v, v.uv, vec3<f32>(0.0), vec3<f32>(0.0), instance);
}

@vertex
fn vs_level(
    v: VsIn, @location(3) tangent: vec3<f32>, @location(4) binormal: vec3<f32>,
    @location(7) lightmap_uv: vec2<f32>, @builtin(instance_index) instance: u32
) -> VsOut {
    return vertex(v, lightmap_uv, tangent, binormal, instance);
}

fn native_vertex(v: VsIn, tangent: vec3<f32>, binormal: vec3<f32>, instance: u32) -> VsOut {
    var out = vertex(v, v.uv, tangent, binormal, instance);
    let r = records[instance];
    let axes = mat3x3<f32>(r.row0.xyz, r.row1.xyz, r.row2.xyz);
    // Placement scale is uniform. The pixel shaders normalize these
    // directions; remove the reflection from a negative placement scale.
    if (determinant(axes) < 0.0) {
        out.normal = -out.normal;
        out.tangent = -out.tangent;
        out.binormal = -out.binormal;
    }
    return out;
}

@vertex
fn vs_native_plain(v: VsIn, @builtin(instance_index) instance: u32) -> VsOut {
    return native_vertex(v, vec3<f32>(0.0), vec3<f32>(0.0), instance);
}

@vertex
fn vs_native_world(
    v: VsIn, @location(3) tangent: vec3<f32>, @location(4) binormal: vec3<f32>,
    @builtin(instance_index) instance: u32
) -> VsOut {
    return native_vertex(v, tangent, binormal, instance);
}

@vertex
fn vs_native_reach(
    @location(0) position: vec4<f32>, @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>, @location(3) tangent: vec4<f32>,
    @builtin(instance_index) instance: u32
) -> VsOut {
    let binormal = cross(normal.xyz, tangent.xyz) * (position.w * 2.0 - 1.0);
    return native_vertex(VsIn(position.xyz, normal.xyz, uv), tangent.xyz, binormal, instance);
}

@vertex
fn vs_native_halo4(
    @location(0) position: vec4<f32>, @location(1) normal: vec4<f32>,
    @location(2) uv: vec2<f32>, @location(3) tangent: vec4<f32>,
    @builtin(instance_index) instance: u32
) -> VsOut {
    let binormal = cross(normal.xyz, tangent.xyz) * tangent.w;
    return native_vertex(VsIn(position.xyz, normal.xyz, uv), tangent.xyz, binormal, instance);
}

@vertex
fn vs_object(
    v: VsIn, @location(3) tangent: vec3<f32>, @location(4) binormal: vec3<f32>,
    @location(5) nodes: vec4<f32>, @location(6) weights: vec4<f32>, @builtin(instance_index) instance: u32
) -> VsOut {
    var p = vec3<f32>(0.0);
    var n = vec3<f32>(0.0);
    var t = vec3<f32>(0.0);
    var b = vec3<f32>(0.0);
    var total = 0.0;
    let count = arrayLength(&bones);
    for (var i = 0u; i < 4u; i++) {
        let first = 3u * u32(nodes[i]);
        let weight = weights[i];
        if (weight != 0.0 && first + 2u < count) {
            let x = bones[first];
            let y = bones[first + 1u];
            let z = bones[first + 2u];
            let position = vec4<f32>(v.position, 1.0);
            p += vec3<f32>(dot(x, position), dot(y, position), dot(z, position)) * weight;
            let axes = mat3x3<f32>(x.xyz, y.xyz, z.xyz);
            n += (v.normal * axes) * weight;
            t += (tangent * axes) * weight;
            b += (binormal * axes) * weight;
            total += abs(weight);
        }
    }
    var posed = v;
    if (total > 0.0001) {
        posed.position = p;
        posed.normal = n;
        return vertex(posed, v.uv, t, b, instance);
    }
    return vertex(v, v.uv, tangent, binormal, instance);
}

fn vertex(v: VsIn, lightmap_uv: vec2<f32>, tangent: vec3<f32>, binormal: vec3<f32>, instance: u32) -> VsOut {
    let r = records[instance];
    let p = vec4<f32>(v.position, 1.0);
    let world = vec3<f32>(dot(r.row0, p), dot(r.row1, p), dot(r.row2, p));
    var clip = view.view_proj * vec4<f32>(world, 1.0);
    clip.y = -clip.y;
    var out: VsOut;
    out.clip = clip;
    let axes = mat3x3<f32>(r.row0.xyz, r.row1.xyz, r.row2.xyz);
    out.normal = v.normal * axes;
    out.tangent = tangent * axes;
    out.binormal = binormal * axes;
    out.uv = v.uv;
    out.lightmap_uv = lightmap_uv;
    out.ids = r.ids;
    out.fade = r.fade.x;
    return out;
}

// A 4x4 ordered dither: a fragment of a fading draw survives when its fade
// exceeds the pattern's threshold.
fn stipple(frag: vec4<f32>, fade: f32) {
    var bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    let x = u32(frag.x) & 3u;
    let y = u32(frag.y) & 3u;
    if (fade < 1.0 && fade * 16.0 <= bayer[y * 4u + x] + 0.5) {
        discard;
    }
}

fn shade(n: vec3<f32>) -> f32 {
    let l = length(n);
    if (l <= 0.0 || draw.light.w == 0.0) {
        return 1.0;
    }
    return 0.55 + 0.45 * abs(dot(n / l, draw.light.xyz));
}

fn id_color(id: u32) -> vec3<f32> {
    if (id == 0xffffffffu) {
        return vec3<f32>(0.5, 0.5, 0.5);
    }
    var x = id * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return vec3<f32>(f32(x & 255u), f32((x >> 8u) & 255u), f32((x >> 16u) & 255u)) / 255.0 * 0.75 + 0.25;
}

fn lit(frag: vec4<f32>, i: VsOut, base: vec3<f32>, alpha: f32) -> vec4<f32> {
    stipple(frag, i.fade);
    if (draw.parameters.y > 0.5 && length(i.normal) > 0.0) {
        let rotation = mat3x3<f32>(draw.rotation0.xyz, draw.rotation1.xyz, draw.rotation2.xyz);
        let n = normalize(rotation * i.normal);
        let key = max(dot(n, normalize(vec3<f32>(-0.35, -0.55, 0.76))), 0.0);
        let fill = max(dot(n, normalize(vec3<f32>(0.72, 0.22, 0.36))), 0.0);
        let rim = pow(clamp(1.0 - abs(n.y), 0.0, 1.0), 2.0);
        let overhead = clamp(n.z * 0.5 + 0.5, 0.0, 1.0);
        let light = clamp(0.42 + key * 0.46 + fill * 0.16 + rim * 0.10 + overhead * 0.08, 0.32, 1.22);
        return vec4<f32>((base * light + vec3<f32>(key * key * (22.0 / 255.0))) * view.eye.w, alpha);
    }
    return vec4<f32>(base * shade(i.normal) * view.eye.w, alpha);
}

@fragment
fn fs_depth(i: VsOut) {
    stipple(i.clip, i.fade);
}

@fragment
fn fs_textured_depth(i: VsOut) {
    stipple(i.clip, i.fade);
    if (textureSample(t1, s1, i.uv * material.uv_base_alpha.zw).a < 0.5) {
        discard;
    }
}

// The light of a stored sRGB value.
fn decoded(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_material(i: VsOut) -> @location(0) vec4<f32> {
    var texel = textureSample(t0, s0, i.uv * material.uv_base_alpha.xy);
    let alpha = textureSample(t1, s1, i.uv * material.uv_base_alpha.zw).a;
    var detail = textureSample(t2, s2, i.uv * material.uv_detail_mask.xy).rgb;
    var mask = textureSample(t3, s3, i.uv * material.uv_detail_mask.zw);
    let second_alpha = textureSample(t3, s3, i.uv * material.uv_detail_mask.zw + material.detail.xy).a;
    let bump = textureSample(t4, s4, i.uv * material.uv_bumps.xy).xy;
    let bump_detail = textureSample(t5, s5, i.uv * material.uv_bumps.zw).xy;
    if (alpha < 0.5) {
        discard;
    }
    if (material.flags.x > 1.5) {
        let tint = vec3<f32>(draw.rotation0.w, draw.rotation1.w, draw.rotation2.w);
        texel = vec4<f32>(decoded(texel.rgb * tint), texel.a);
    }
    if (material.flags.y > 1.5) {
        detail = decoded(detail);
    }
    var albedo = select(material.color.rgb, texel.rgb, material.flags.x > 0.5);
    if (material.flags.y > 0.5) {
        let operation = u32(material.detail.x);
        if (operation == 0u) {
            albedo = clamp(albedo * detail * 2.0, vec3<f32>(0.0), vec3<f32>(1.0));
        } else {
            var strength = 1.0;
            let channel = u32(material.detail.y);
            if (channel > 0u && material.detail.w > 0.5) {
                mask = select(mask, mask.agrb, material.detail.z > 0.5);
                let value = select(select(select(mask.r, mask.a, channel <= 6u), mask.g, channel <= 4u), mask.b, channel <= 2u);
                strength = select(value, 1.0 - value, (channel & 1u) != 0u);
            }
            let neutral = select(0.5, 1.0, operation == 2u);
            let d = mix(vec3<f32>(neutral), pow(max(detail, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2)), vec3<f32>(strength));
            let base = pow(max(albedo, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
            let combined = select(select(base + 2.0 * d - 1.0, base * d * 2.0, operation == 1u), base * d, operation == 2u);
            albedo = pow(clamp(combined, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
        }
    }
    var posed = i;
    if ((material.flags.z > 0.5 || material.flags.w > 0.5) && length(i.tangent) > 0.0001 && length(i.binormal) > 0.0001) {
        let xy = select(vec2<f32>(0.0), bump * (255.0 / 127.0) - (128.0 / 127.0), material.flags.z > 0.5);
        let z = sqrt(1.0 - min(dot(xy, xy), 1.0));
        let blended = xy + select(vec2<f32>(0.0), bump_detail * (255.0 / 127.0) - (128.0 / 127.0), material.flags.w > 0.5);
        posed.normal = normalize(i.tangent) * blended.x + normalize(i.binormal) * blended.y + normalize(i.normal) * z;
    }
    // Above 2: the texture's own alpha; above 3: by that of the map in the
    // mask's place, whose offset stands in the detail's.
    var opacity = select(material.color.a, texel.a, material.flags.x > 2.5);
    if (material.flags.x > 3.5) {
        opacity *= second_alpha;
    }
    return lit(i.clip, posed, albedo, opacity);
}

@fragment
fn fs_solid(i: VsOut) -> @location(0) vec4<f32> {
    return lit(i.clip, i, material.color.rgb, material.color.a);
}

@fragment
fn fs_cluster(i: VsOut) -> @location(0) vec4<f32> {
    return lit(i.clip, i, id_color(i.ids.y), material.color.a);
}

@fragment
fn fs_palette(i: VsOut) -> @location(0) vec4<f32> {
    let index = i32(draw.parameters.x);
    let width = i32(textureDimensions(t0).x);
    let rgba = textureLoad(t0, vec2<i32>(index % width, index / width), 0);
    return lit(i.clip, i, select(rgba.rgb, vec3<f32>(0.5), index < 0 || rgba.a == 0.0), material.color.a);
}

@fragment
fn fs_instance(i: VsOut) -> @location(0) vec4<f32> {
    return lit(i.clip, i, id_color(i.ids.z), material.color.a);
}

@fragment
fn fs_bsp(i: VsOut) -> @location(0) vec4<f32> {
    var bsp = 0xffffffffu;
    if (i.ids.y != 0xffffffffu) {
        bsp = i.ids.y >> 16u;
    }
    return lit(i.clip, i, id_color(bsp), material.color.a);
}

@fragment
fn fs_lightmap_checker(i: VsOut) -> @location(0) vec4<f32> {
    let cell = vec2<i32>(floor(i.lightmap_uv * 16.0));
    let odd = ((cell.x + cell.y) & 1) == 1;
    let tone = select(vec3<f32>(0.85, 0.85, 0.85), vec3<f32>(0.25, 0.25, 0.25), odd);
    return lit(i.clip, i, tone, material.color.a);
}

@fragment
fn fs_wire(i: VsOut) -> @location(0) vec4<f32> {
    stipple(i.clip, i.fade);
    return vec4<f32>(pow((vec3<f32>(190.0, 205.0, 215.0) / 255.0 + 0.055) / 1.055, vec3<f32>(2.4)), 1.0);
}

@fragment
fn fs_dark_wire(i: VsOut) -> @location(0) vec4<f32> {
    stipple(i.clip, i.fade);
    return vec4<f32>(0.019, 0.038, 0.053, 1.0);
}

@fragment
fn fs_lines(i: VsOut) -> @location(0) vec4<f32> {
    stipple(i.clip, i.fade);
    return vec4<f32>(material.color.rgb, 1.0);
}
"#;

/// Full-screen stages: one triangle covering the target, and the sRGB
/// encode, which reads input 0 (group 0, binding 0) with `textureLoad`.
pub const FULL_SCREEN_WGSL: &str = r#"
@vertex
fn vs_full_screen(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@group(0) @binding(0) var input0: texture_2d<f32>;

@fragment
fn fs_encode(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let c = textureLoad(input0, vec2<i32>(frag.xy), 0);
    let l = clamp(c.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = l * 12.92;
    let hi = 1.055 * pow(l, vec3<f32>(1.0 / 2.4)) - 0.055;
    return vec4<f32>(select(hi, lo, l <= vec3<f32>(0.0031308)), c.a);
}
"#;

pub(crate) static ENCODE: LazyLock<Arc<ShaderStage>> =
    LazyLock::new(|| ShaderStage::wgsl("plain sRGB encode", FULL_SCREEN_WGSL, "fs_encode"));

/// What the unlit stage colors by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlainColor {
    Material,
    Cluster,
    Instance,
    Bsp,
    LightmapChecker,
}

impl PlainColor {
    pub fn entry(self) -> EntryName {
        match self {
            Self::Material => MATERIAL,
            Self::Cluster => CLUSTER,
            Self::Instance => INSTANCE,
            Self::Bsp => BSP,
            Self::LightmapChecker => LIGHTMAP_CHECKER,
        }
    }
}

/// Opaque color, both faces (level geometry is not reliably wound).
pub fn opaque_state() -> PassState {
    PassState { cull: CullKey::NONE, ..PassState::opaque() }
}

/// The prepass: depth only, both faces.
pub fn depth_state() -> PassState {
    PassState { cull: CullKey::NONE, ..PassState::depth_only() }
}

/// Transparents: alpha blended over what is drawn, depth tested, not
/// written.
pub fn transparent_state() -> PassState {
    PassState { cull: CullKey::NONE, ..PassState::blended(BlendKey::alpha()) }
}

/// The wireframe: lines, depth tested (equal depth passes under
/// `GreaterEqual`), not written.
pub fn wire_state() -> PassState {
    PassState { polygon: PolygonKey::LINE, depth_write: false, ..opaque_state() }
}

pub(crate) fn level_layout() -> VertexLayout {
    let mut layout = VertexLayout::plain();
    layout.attributes.extend([
        attribute("TANGENT0", VertexFormat::Float32x3, 32),
        attribute("BINORMAL0", VertexFormat::Float32x3, 44),
        VertexAttribute { location: 7, format: VertexFormat::Float32x2, offset: 56 },
    ]);
    layout.stride = 64;
    layout
}

pub(crate) fn object_layout() -> VertexLayout {
    let mut layout = VertexLayout::plain();
    layout.attributes.extend([
        attribute("TANGENT0", VertexFormat::Float32x3, 32),
        attribute("BINORMAL0", VertexFormat::Float32x3, 44),
        attribute("BLENDINDICES0", VertexFormat::Float32x4, 56),
        attribute("BLENDWEIGHT0", VertexFormat::Float32x4, 72),
    ]);
    layout.stride = 88;
    layout
}

pub(crate) const TEXTURED_DEPTH: EntryName = EntryName("plain_textured_depth");

const FRAGMENTS: [(EntryName, &str); 12] = [
    (DEPTH, "fs_depth"),
    (TEXTURED_DEPTH, "fs_textured_depth"),
    (MATERIAL, "fs_material"),
    (SOLID, "fs_solid"),
    (CLUSTER, "fs_cluster"),
    (PALETTE, "fs_palette"),
    (INSTANCE, "fs_instance"),
    (BSP, "fs_bsp"),
    (LIGHTMAP_CHECKER, "fs_lightmap_checker"),
    (WIRE, "fs_wire"),
    (DARK_WIRE, "fs_dark_wire"),
    (LINES, "fs_lines"),
];

pub(crate) static WHITE: LazyLock<MaterialTexture> =
    LazyLock::new(|| TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::wrap()));
static NO_CLUSTER_COLORS: LazyLock<MaterialTexture> =
    LazyLock::new(|| TextureTable::constant(TextureKind::D2, [0; 4], SamplerState::wrap()));

fn make_passes(layout: VertexLayoutId, vertex: &Arc<ShaderStage>) -> [(EntryName, PassRef); FRAGMENTS.len()] {
    FRAGMENTS.map(|(entry, fragment)| {
        let state = match entry {
            DEPTH | TEXTURED_DEPTH => depth_state(),
            WIRE | DARK_WIRE => wire_state(),
            LINES => PassState {
                polygon: PolygonKey::new(wgpu::PolygonMode::Fill, wgpu::PrimitiveTopology::LineList),
                depth_write: false,
                ..opaque_state()
            },
            _ => opaque_state(),
        };
        let fragment = Some(ShaderStage::wgsl("plain", PLAIN_WGSL, fragment));
        (entry, Arc::new(Pass {
            vertex: Arc::clone(vertex),
            fragment,
            layout,
            interface: None,
            state,
            rows: PassRows { family: ConstantFamily::Plain, object: ObjectRows::None },
        }))
    })
}

static PASSES: LazyLock<[(EntryName, PassRef); FRAGMENTS.len()]> =
    LazyLock::new(|| make_passes(VertexLayout::plain().id(), &ShaderStage::wgsl("plain", PLAIN_WGSL, "vs_main")));
static LEVEL_PASSES: LazyLock<[(EntryName, PassRef); FRAGMENTS.len()]> =
    LazyLock::new(|| make_passes(level_layout().id(), &ShaderStage::wgsl("plain level", PLAIN_WGSL, "vs_level")));
static OBJECT_PASSES: LazyLock<[(EntryName, PassRef); FRAGMENTS.len()]> =
    LazyLock::new(|| make_passes(object_layout().id(), &ShaderStage::wgsl("plain object", PLAIN_WGSL, "vs_object")));

/// Plain passes over a standalone BSP's native (unconverted) vertex streams.
#[derive(Debug)]
pub(crate) struct NativePlainPasses([(EntryName, PassRef); FRAGMENTS.len()]);

impl NativePlainPasses {
    pub(crate) fn new(layout: LevelVertexLayout, id: VertexLayoutId) -> Self {
        let vertex = match layout {
            LevelVertexLayout::Plain => "vs_native_plain",
            LevelVertexLayout::Halo1Structure | LevelVertexLayout::World | LevelVertexLayout::Skinned => "vs_native_world",
            LevelVertexLayout::ReachWorld | LevelVertexLayout::ReachSkinned => "vs_native_reach",
            LevelVertexLayout::Halo4World | LevelVertexLayout::Halo4Skinned => "vs_native_halo4",
        };
        Self(make_passes(id, &ShaderStage::wgsl("plain native mesh", PLAIN_WGSL, vertex)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Plain,
    Level,
    Object,
}

/// A plain surface's immutable color and the maps its passes can sample.
#[derive(Debug, Clone)]
pub struct PlainMaterial {
    pub color: [f32; 4],
    pub texture: Option<MaterialTexture>,
    revision: u64,
    other_maps: [Option<MaterialTexture>; 5],
    scales: [[f32; 2]; 6],
    detail: DetailComposition,
    layout: Layout,
    native: Option<Arc<NativePlainPasses>>,
    lines: bool,
    /// The textures give stored sRGB values, not light.
    stored: bool,
    /// The base texture's alpha is the surface's.
    alpha: bool,
    /// Which change color of its object a stored base is multiplied by.
    change_color: Option<u8>,
    two_sided: bool,
    /// The offset of the map in the mask's place, whose alpha multiplies the
    /// base's.
    second_alpha: Option<[f32; 2]>,
}

impl PlainMaterial {
    pub fn new(color: [f32; 4]) -> Self {
        Self {
            color, texture: None, revision: next_revision(), other_maps: Default::default(), scales: [[1.0; 2]; 6],
            detail: DetailComposition::default(), layout: Layout::Plain, native: None, lines: false, stored: false, alpha: false,
            change_color: None,
            two_sided: false,
            second_alpha: None,
        }
    }

    pub(crate) fn level(mut self) -> Self {
        self.layout = Layout::Level;
        self
    }

    pub(crate) fn object(mut self) -> Self {
        self.layout = Layout::Object;
        self
    }

    pub(crate) fn native(mut self, passes: Arc<NativePlainPasses>) -> Self {
        self.layout = Layout::Plain;
        self.native = Some(passes);
        self
    }

    pub(crate) fn lines(mut self) -> Self {
        self.lines = true;
        self
    }

    pub(crate) fn stored(mut self) -> Self {
        self.stored = true;
        self
    }

    /// A stored surface that blends by its texture's `alpha`, in its object's
    /// `change_color`, and shows its back too when `two_sided`.
    pub(crate) fn blended(mut self, alpha: bool, change_color: Option<u8>, two_sided: bool) -> Self {
        self.two_sided = two_sided;
        self.alpha = alpha;
        self.change_color = change_color;
        self
    }

    /// One whose alpha is multiplied by that of `map`, with its scale and offset.
    /// Not for a surface with a detail map's mask.
    pub(crate) fn second_alpha(mut self, map: Option<(MaterialTexture, [f32; 2], [f32; 2])>) -> Self {
        if let Some((texture, scale, offset)) = map.filter(|_| self.alpha) {
            self.other_maps[2] = Some(texture);
            self.scales[3] = scale;
            self.second_alpha = Some(offset);
        }
        self
    }

    pub(crate) fn maps(mut self, maps: [Option<(MaterialTexture, [f32; 2])>; 6], detail: DetailComposition) -> Self {
        let slots = std::iter::once(&mut self.texture).chain(&mut self.other_maps).zip(&mut self.scales);
        for ((slot, uv), value) in slots.zip(maps) {
            if let Some((image, scale)) = value {
                *slot = Some(image);
                *uv = scale;
            }
        }
        self.detail = detail;
        self
    }

    fn entries(&self) -> impl Iterator<Item = &(EntryName, PassRef)> {
        let passes = match (&self.native, self.layout) {
            (Some(passes), _) => &passes.0,
            (None, Layout::Plain) => &*PASSES,
            (None, Layout::Level) => &*LEVEL_PASSES,
            (None, Layout::Object) => &*OBJECT_PASSES,
        };
        passes.iter().filter(|(entry, _)| (*entry == LINES) == self.lines)
    }
}

impl MaterialPasses for PlainMaterial {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn two_sided(&self) -> bool {
        self.two_sided
    }

    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        self.entries().find(|(name, _)| *name == entry).map(|(_, pass)| Arc::clone(pass))
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        EntryFacts {
            sharing: if self.layout == Layout::Object { Sharing::Object } else { Sharing::Stage },
            animates: false,
            variant: ViewVariant::default(),
            copies_frame: None,
            instanced: entry != PALETTE && self.layout != Layout::Object,
        }
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if self.layout == Layout::Object {
            let pose = draw.world.object_of(draw.instance).and_then(|object| object.pose.as_ref());
            out.storage(0, &bones(pose));
        }
        if entry == MATERIAL {
            for (index, map) in std::iter::once(&self.texture).chain(&self.other_maps).enumerate() {
                out.texture(index as u32, map.as_ref().unwrap_or(&WHITE), TextureKind::D2);
            }
        }
        if entry == TEXTURED_DEPTH {
            out.texture(1, self.other_maps[0].as_ref().unwrap_or(&WHITE), TextureKind::D2);
        }
        if entry == PALETTE {
            let table = draw.overrides.and_then(|values| values.textures.iter().find_map(|(slot, at, texture)| {
                (slot.is_none() && *at == TextureSlot::Index(0)).then_some(texture)
            }));
            out.texture(0, table.unwrap_or(&NO_CLUSTER_COLORS), TextureKind::D2);
        }
        if !matches!(entry, DEPTH | WIRE | DARK_WIRE) {
            out.block(BlockLifetime::Material, 96, &mut |bytes| {
                let has = |map: &Option<MaterialTexture>| f32::from(u8::from(map.is_some()));
                let color = |map| has(map) * if self.stored { 2.0 } else { 1.0 };
                let base = if self.alpha && self.texture.is_some() { if self.second_alpha.is_some() { 4.0 } else { 3.0 } } else { color(&self.texture) };
                let flags = [base, color(&self.other_maps[1]), has(&self.other_maps[3]), has(&self.other_maps[4])];
                let function = match self.detail.function {
                    DetailFunction::LinearBiasedMultiply => 0.0,
                    DetailFunction::BiasedMultiply => 1.0,
                    DetailFunction::Multiply => 2.0,
                    DetailFunction::BiasedAdd => 3.0,
                };
                let detail = self.second_alpha.map(|[u, v]| [u, v, 0.0, 0.0]).unwrap_or([function, f32::from(self.detail.mask), f32::from(u8::from(self.detail.xbox_channel_order)), has(&self.other_maps[2])]);
                let values = self.color.into_iter().chain(self.scales.into_iter().flatten()).chain(flags).chain(detail);
                for (slot, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                    *slot = value.to_le_bytes();
                }
            });
        }
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        if matches!(entry, DEPTH | TEXTURED_DEPTH | LINES | WIRE | DARK_WIRE) {
            return;
        }
        let index = if entry == PALETTE {
            cluster_index(&draw.world.assets.origins.cluster_counts, draw.world.instance(draw.instance).cluster).map_or(-1.0, |index| index as f32)
        } else {
            -1.0
        };
        draw_block(draw, index, self.change_color, out);
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        for map in self.texture.iter().chain(self.other_maps.iter().flatten()) {
            visit(map, TextureKind::D2);
        }
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        for (entry, pass) in self.entries() {
            visit(*entry, VertexKind::World, pass);
        }
    }
}

/// The WGSL's `Draw`: the page's light, and the camera's axes that its own is
/// fixed to. `palette`: the number of the cluster's color, or -1.
/// `change_color`: which of the object's the surface has, none for white.
pub(crate) fn draw_block(draw: &DrawContext<'_>, palette: f32, change_color: Option<u8>, out: &mut BindingWriter<'_>) {
    let object = change_color.and_then(|color| Some((draw.world.object_of(draw.instance)?, color)));
    let tint = object.and_then(|(object, color)| object.change_colors.get(usize::from(color)).copied()).unwrap_or([1.0; 3]);
    out.block(BlockLifetime::Draw, 80, &mut |bytes| {
        let direction = draw.frame.studio_light.unwrap_or([0.3713907, 0.278_543, 0.8854377]);
        let [x, y, z] = direction;
        let enabled = if direction == [0.0; 3] { 0.0 } else { 1.0 };
        let studio = draw.world.assets.kind == WorldKind::Object && draw.frame.studio_light.is_none();
        let flags = [x, y, z, enabled, palette, f32::from(u8::from(studio)), 0.0, 0.0];
        for (slot, value) in bytes[..32].as_chunks_mut::<4>().0.iter_mut().zip(flags) {
            *slot = value.to_le_bytes();
        }
        if studio {
            let axes = draw.view.view[..3].iter().flat_map(|&[x, y, z, _]| {
                let [x, y, z] = unit_or_unchanged([x, y, z]);
                [x, y, z, 0.0]
            });
            for (slot, value) in bytes[32..].as_chunks_mut::<4>().0.iter_mut().zip(axes) {
                *slot = value.to_le_bytes();
            }
        }
        for (row, value) in bytes[32..].as_chunks_mut::<16>().0.iter_mut().zip(tint) {
            row[12..].copy_from_slice(&value.to_le_bytes());
        }
    });
}

pub(crate) fn bones(pose: Option<&Arc<[[f32; 4]]>>) -> StorageData {
    static REST: LazyLock<StorageData> = LazyLock::new(|| StorageData::new(Arc::from([0; 16])));
    type Poses = HashMap<usize, (Weak<[[f32; 4]]>, StorageData)>;
    static POSES: LazyLock<Mutex<Poses>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let Some(pose) = pose.filter(|pose| !pose.is_empty()) else { return REST.clone() };
    let mut poses = POSES.lock().unwrap_or_else(PoisonError::into_inner);
    let address = pose.as_ptr() as usize;
    if let Some((source, data)) = poses.get(&address)
        && source.strong_count() > 0
    {
        return data.clone();
    }
    if poses.len() >= poses.capacity() {
        poses.retain(|_, (source, _)| source.strong_count() > 0);
    }
    let bytes: Vec<u8> = pose.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    let data = StorageData::new(bytes.into());
    poses.insert(address, (Arc::downgrade(pose), data.clone()));
    data
}

fn cluster_index(counts: &[(u8, usize)], cluster: Option<(u8, u16)>) -> Option<usize> {
    let (bsp, cluster) = cluster?;
    let mut first = 0;
    for &(index, count) in counts {
        if bsp == index {
            return (usize::from(cluster) < count).then_some(first + usize::from(cluster));
        }
        first += count;
    }
    None
}

/// Store colors in renderer order. Unorm bytes are already linear, and an
/// integer lookup keeps neighboring clusters from affecting one another.
pub(crate) fn cluster_map(colors: &Arc<[[u8; 4]]>) -> MaterialTexture {
    type Maps = HashMap<usize, (u64, Weak<PaletteImage>)>;
    static MAPS: LazyLock<Mutex<Maps>> = LazyLock::new(|| Mutex::new(HashMap::new()));
    let mut maps = MAPS.lock().unwrap_or_else(PoisonError::into_inner);
    let address = colors.as_ptr() as usize;
    let found = maps.get(&address).and_then(|(revision, image)| Some((*revision, image.upgrade()?)));
    let (revision, image) = found.unwrap_or_else(|| {
        maps.retain(|_, (_, image)| image.strong_count() > 0);
        let revision = next_revision();
        let image = Arc::new(PaletteImage(Arc::clone(colors)));
        maps.insert(address, (revision, Arc::downgrade(&image)));
        (revision, image)
    });
    MaterialTexture {
        key: TextureKey::of_made("plain cluster colors", revision),
        sampler: SamplerState::wrap(),
        source: image,
    }
}

#[derive(Debug)]
struct PaletteImage(Arc<[[u8; 4]]>);

impl TextureSource for PaletteImage {
    fn load(&self) -> Result<TextureLevels, TextureFault> {
        let width = self.0.len().clamp(1, 1024);
        let height = self.0.len().div_ceil(width).max(1);
        let mut bytes = vec![0; width * height * 4];
        for (texel, color) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(self.0.iter()) {
            *texel = *color;
        }
        let len = bytes.len();
        Ok(TextureLevels {
            format: wgpu::TextureFormat::Rgba8Unorm,
            shape: TextureShape::D2,
            width: width as u32,
            height: height as u32,
            layers: 1,
            mips: 1,
            bytes: TextureBytes::Owned(bytes),
            parts: std::iter::once(0..len).collect(),
        })
    }

    fn bytes(&self) -> usize {
        self.0.len() * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .expect("validates");
    }

    #[test]
    fn the_plain_shaders_validate() {
        validate(PLAIN_WGSL);
        validate(FULL_SCREEN_WGSL);
    }

    #[test]
    fn palette_uses_active_bsp_order_and_rejects_unlisted_clusters() {
        let counts = [(6, 3), (2, 4)];
        assert_eq!(cluster_index(&counts, Some((6, 1))), Some(1));
        assert_eq!(cluster_index(&counts, Some((2, 1))), Some(4));
        assert_eq!(cluster_index(&counts, Some((6, 3))), None);
        assert_eq!(cluster_index(&counts, Some((0, 0))), None);
    }

    #[test]
    fn a_cluster_palette_keeps_linear_bytes_and_reuses_the_same_source() {
        let colors: Arc<[[u8; 4]]> = Arc::from([[19, 89, 233, 255], [51, 28, 111, 255]]);
        let map = cluster_map(&colors);
        assert_eq!(map.key, cluster_map(&colors).key);
        let data = map.source.load().expect("linear cluster colors");
        assert_eq!(data.format, wgpu::TextureFormat::Rgba8Unorm);
        assert_eq!([data.width, data.height], [2, 1]);
        assert_eq!(&*data.bytes, &[19, 89, 233, 255, 51, 28, 111, 255]);
    }

    /// Each batch class answers the entries it is drawn in: a line outline
    /// only its line list, unwritten; a triangle batch every face and wire
    /// entry but no line list, its wireframe as lines that leave the depth
    /// alone.
    #[test]
    fn each_batch_class_answers_its_entries() {
        let triangles = PlainMaterial::new([0.5; 4]).object();
        for entry in [DEPTH, MATERIAL, SOLID, WIRE, DARK_WIRE] {
            assert!(triangles.pass(entry, VertexKind::Skinned).is_some(), "{entry:?}");
        }
        assert!(triangles.pass(LINES, VertexKind::Skinned).is_none(), "a triangle batch draws no line list");
        let wire = triangles.pass(WIRE, VertexKind::Skinned).unwrap().state.clone();
        assert_eq!((wire.polygon, wire.depth_write), (PolygonKey::LINE, false));
        assert!(triangles.pass(DEPTH, VertexKind::Skinned).unwrap().state.depth_write);

        let lines = PlainMaterial::new([0.5; 4]).object().lines();
        for entry in [DEPTH, MATERIAL, SOLID, WIRE, DARK_WIRE] {
            assert!(lines.pass(entry, VertexKind::Skinned).is_none(), "a line batch has no {entry:?}");
        }
        let edges = lines.pass(LINES, VertexKind::Skinned).expect("a line batch draws its line list").state.clone();
        assert_eq!(edges.polygon.topology(), wgpu::PrimitiveTopology::LineList);
        assert!(!edges.depth_write);
    }
}
