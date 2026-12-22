//! Halo 3's (and ODST's) object self shadow on the wgpu renderer (SW-H3b):
//! the GL preview's `H3Game::self_shadow` and `H3Game::after_opaque`, which
//! draw it through the dx9 shadow passes, as two stages of the featured
//! object frame (`super::object_features`).
//!
//! 1. **Generate** (`draw_dx9_shadow` with `h3_shadow_style`, layer
//!    `ShadowCaster`): every part of the object, posed, into a 512² depth
//!    map (`k_shadow_resolution`) through `shadow_matrix`, the orthographic
//!    box round the whole model looking along the dominant probe light
//!    (`h3_shadow_light`), biased as `set_shadow_generate_mode` biases it
//!    (slope 1.414, 0.003 of the depth range).
//! 2. **Apply** (`after_opaque`, layer `ShadowApply`, `shadow_apply_pass`):
//!    after the opaque lit pass, before the object's lights, every part again
//!    from the camera, depth tested `LEQUAL` against the albedo pass's depth
//!    pulled 0.00002 of the range toward the eye, darkening the accumulation
//!    by `shadow_apply.glsl`'s alpha (`ZERO, SRC_ALPHA`, alpha kept): the
//!    3×3 bilinear block of map tests at the receiver's place, faded by the
//!    receiver's normal (the albedo pass's normal target) toward the light
//!    and by its depth in the box.
//!
//! The map holds the GL preview's own depth (its window depth, compared
//! `LessEqual` from a clear of one), rows as GL's (bottom row first: the
//! stage turns y as every stage of the renderer does, so texel `(x, y)` is
//! GL's texel `(x, y)`), so the apply reads it exactly as
//! `shadow_apply.glsl` does. The constant biases are added in clip space
//! (both cameras' depth is affine in clip z, so this is the polygon
//! offset's constant term); the generate's slope term is the pipeline's
//! slope bias, in the same window units.
//!
//! The pose reaches both passes as `node_rows` (the translated passes'
//! `Nodes`), and each vertex is skinned as the dx9 stages skin it
//! (`skinned_pose`: the weighted rows over the weights' total; a vertex the
//! object view put on the spare node rides its identity rows, as the dx9
//! stages leave an unweighted vertex where it is).

use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use std::sync::Arc;

use crate::render_methods::render_method_submit::Halo3ObjectValues;
use crate::render_methods::render_method_submit::NORMAL_TARGET;
use crate::render_methods::render_method_submit::node_rows;
use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;

use crate::render::render_lightmap_shadows_dx9::shadow_matrix;
use crate::render::render::ModelGpuFrame;

use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use blam_sim::render::render_view::DepthConvention;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::VertexLayoutId;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use blam_shade::interface::texture_binding;

/// The caster pass into the map.
pub const SELF_SHADOW_GENERATE: EntryName = EntryName("halo3_self_shadow_generate");
/// The darkening pass over the accumulation.
pub const SELF_SHADOW_APPLY: EntryName = EntryName("halo3_self_shadow_apply");

/// The map: the featured frame's third target, right after the albedo
/// pass's two (`object_features` appends it first).
pub const SELF_SHADOW_MAP: TargetRef = TargetRef::Frame(2);
pub const SELF_SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// `k_shadow_resolution` (the GL preview's `H3_SHADOW_MAP_SIZE`).
pub const SELF_SHADOW_MAP_SIDE: u32 = H3_SHADOW_MAP_SIZE as u32;

/// Nodes the passes' block holds. Halo 3's `Nodes` holds 70; a model's
/// node slots past this ride the last.
pub const SELF_SHADOW_NODES: usize = 128;

/// Floats of the block after the executor's header: the camera's matrix, the
/// shadow matrix, the light, the settings, the node rows.
pub const SELF_SHADOW_BLOCK_FLOATS: usize = 16 + 16 + 4 + 4 + SELF_SHADOW_NODES * 3 * 4;

/// What the passes read of the frame's self shadow (`h3_shadow_style`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo3SelfShadow {
    /// `shadow_matrix`: column-major, as the GL preview uploads it.
    pub matrix: [f32; 16],
    /// Toward the light, and the apply's strength (`h3_shadow_light`).
    pub toward: [f32; 3],
    pub alpha: f32,
    /// The node slots the object's vertices index (the last the spare).
    pub node_slots: usize,
    /// The caster's constant bias scaled as a floating-point depth buffer
    /// scales a polygon offset's units (`2^(e - 23)`, `e` the exponent of
    /// the depth: half the bias below 0.5, a quarter below 0.25, ...), not
    /// the game's flat 0.003 (`set_rasterizer_depth_bias`: `0.003 · 2²⁴`
    /// units on `_surface_shadow_1`, a `D24_UNORM_S8_UINT` target; Ares
    /// `rasterizer_states.cpp` 2381, `rasterizer_render_targets.cpp` 127).
    /// Off for every draw; the self shadow gate turns it on once to measure
    /// whether the GL preview's `DEPTH_COMPONENT24` map biases as a float
    /// target does on its driver (S2-H3 notes).
    pub bias_by_exponent: bool,
}

impl Halo3SelfShadow {
    /// The frame's self shadow, if it is on (`frame.self_shadow`), for an
    /// object whose vertices index `node_slots` slots.
    pub fn of_frame(frame: &ModelGpuFrame, node_slots: usize) -> Option<Self> {
        if !frame.self_shadow {
            return None;
        }
        let (toward, alpha) = h3_shadow_light(frame);
        Some(Self { matrix: shadow_matrix(&frame.preview, toward), toward, alpha, node_slots, bias_by_exponent: false })
    }
}

/// The map's target description.
pub fn self_shadow_map_target() -> TargetDesc {
    TargetDesc { name: "halo3 self shadow", format: SELF_SHADOW_MAP_FORMAT, size: Some([SELF_SHADOW_MAP_SIDE; 2]) }
}

/// The generate stage: every object part into the map, cleared to the far
/// end (one: the map keeps GL's depth).
pub fn self_shadow_generate_stage() -> StageDesc {
    StageDesc {
        name: "self shadow generate",
        kind: StageKind::Draw,
        targets: TargetSet { color: Vec::new(), depth: Some(SELF_SHADOW_MAP), inputs: Vec::new() },
        clear: Some(ClearValues { color: None, depth: Some(1.0), stencil: None }),
        select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
        entry: SELF_SHADOW_GENERATE,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

/// The apply stage: every object part over the accumulation, on the albedo
/// pass's depth (`draw_dx9_layer` draws the whole order, blended parts too).
pub fn self_shadow_apply_stage() -> StageDesc {
    StageDesc {
        name: "self shadow apply",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::OBJECT, pass: PassFilter::All },
        entry: SELF_SHADOW_APPLY,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

/// The caster's state (`draw_dx9_shadow`): depth tested `LEQUAL` (the map
/// keeps GL's depth) and written, no colour, the slope bias of
/// `set_shadow_generate_mode`, faces culled as the frame culls them
/// (`Dx9Cull::Frame`: back faces unless Render Backfaces).
pub fn self_shadow_generate_state(two_sided: bool) -> PassState {
    PassState {
        depth_write: true,
        depth_compare: CompareKey::new(wgpu::CompareFunction::LessEqual),
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        bias: DepthBiasKey::new(0, H3_SHADOW_SLOPE_BIAS),
        write_mask: [0; 4],
        ..PassState::default()
    }
}

/// The apply's state (`shadow_apply_pass`): `ZERO, SRC_ALPHA` on colour, the
/// accumulation's alpha kept (it is what covers the background), depth
/// tested as the scene tests it (`LessOrEqual`, reversed here) and not
/// written, culled as the frame culls.
pub fn self_shadow_apply_state(two_sided: bool) -> PassState {
    let darken = BlendKey::new(Some(wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    }));
    PassState {
        cull: if two_sided { CullKey::NONE } else { CullKey::BACK },
        write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0],
        ..PassState::blended(darken)
    }
}

/// A material's own `shadow_generate` vertex stage (translated GLSL, before
/// `patch_stage`) as the self shadow's caster draws it: the block header,
/// then the map's depth as [`self_shadow_source`]'s `vs_generate` writes
/// it (GL's window depth plus the caster's constant bias, rows as GL's).
/// The draw supplies `View_Projection` as the shadow matrix
/// (`Halo3Material`'s self shadow values). MCC draws an object's shadow
/// casters with their material's own `shadow_generate` (entry 10:
/// `c_object_renderer::render_shadows_generate` halo3.dll 0x1802B485C, ODST
/// atlas_tag_test 0x140978700), whose pixel stage alpha-tests.
pub fn patch_self_shadow_generate(stage: &str) -> Result<String, String> {
    use blam_shade::hlsl::emit::Stage;
    const FLIP: &str = "    gl_Position.y = -gl_Position.y;\n";
    let patched = crate::render_methods::render_method_submit::patch_stage(stage, Stage::Vertex, DepthConvention::Direct)?;
    if !patched.contains(FLIP) {
        return Err("the stage's gl_Position was not patched".to_owned());
    }
    let depth = format!("{FLIP}    gl_Position.z = gl_Position.z * 0.5 + gl_Position.w * ({} + 0.5);\n", H3_SHADOW_DEPTH_BIAS);
    Ok(patched.replace(FLIP, &depth))
}

/// The passes' WGSL for a camera of `depth` (the object materials'): the
/// caster (`vs_generate`, no fragment stage), and the apply (`vs_apply`,
/// `fs_apply`: `shadow_apply.glsl`).
pub fn self_shadow_source(depth: DepthConvention) -> String {
    let at = crate::rasterizer::rasterizer_vertex_definitions::location;
    let (position, indices, weights) = (at("POSITION0"), at("BLENDINDICES0"), at("BLENDWEIGHT0"));
    // As `patch_stage` follows a translated stage's `gl_Position`.
    let fixup = if depth == DepthConvention::GlFixup { "    c.z = (c.w - c.z) * 0.5;\n" } else { "" };
    let (normal, map) = (texture_binding(0), texture_binding(1));
    let rows = SELF_SHADOW_NODES * 3;
    let last = SELF_SHADOW_NODES - 1;
    format!(
        r"struct Draw {{
{DRAW_HEADER_WGSL}    object_view_projection: mat4x4<f32>,
    shadow_matrix: mat4x4<f32>,
    // xyz: toward the light; w: the shadow's alpha.
    shadow_light: vec4<f32>,
    // x: the map's side; y: the caster's constant bias; z: the apply's,
    // toward the eye; w: one to scale y by the depth's exponent.
    settings: vec4<f32>,
    nodes: array<vec4<f32>, {rows}>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding({normal}) var normal_target: texture_2d<f32>;
@group(1) @binding({map}) var shadow_map: texture_2d<f32>;

// `skin_influence`: one node's rows, weighted.
fn influence(index: f32, weight: f32, p: vec4<f32>) -> vec3<f32> {{
    let base = min(u32(max(index, 0.0) + 0.5), {last}u) * 3u;
    let moved = vec3<f32>(dot(draw.nodes[base], p), dot(draw.nodes[base + 1u], p), dot(draw.nodes[base + 2u], p));
    return select(vec3<f32>(0.0), weight * moved, weight > 0.0);
}}

// `skinned_pose`: the weighted rows over the weights' total.
fn skinned(position: vec3<f32>, indices: vec4<f32>, weights: vec4<f32>) -> vec4<f32> {{
    let p = vec4<f32>(position, 1.0);
    let total = weights.x + weights.y + weights.z + weights.w;
    let sum = influence(indices.x, weights.x, p) + influence(indices.y, weights.y, p)
        + influence(indices.z, weights.z, p) + influence(indices.w, weights.w, p);
    return vec4<f32>(select(position, sum / max(total, 0.0001), total > 0.0001), 1.0);
}}

// The caster: GL's window depth with the constant bias (the matrix is
// orthographic, w is one), rows as GL's. With `settings.w`, the bias is
// scaled by the depth's exponent as a float target scales a polygon
// offset's units (per vertex here, per primitive there).
@vertex
fn vs_generate(@location({position}) position: vec3<f32>, @location({indices}) indices: vec4<f32>, @location({weights}) weights: vec4<f32>) -> @builtin(position) vec4<f32> {{
    let s = draw.shadow_matrix * skinned(position, indices, weights);
    let window = s.z * 0.5 + s.w * 0.5;
    let scale = select(1.0, exp2(floor(log2(max(window, 0.00000001))) + 1.0), draw.settings.w > 0.5);
    return vec4<f32>(s.x, -s.y, window + s.w * draw.settings.y * scale, s.w);
}}

struct Applied {{
    @builtin(position) clip: vec4<f32>,
    // `v_tc0`: the receiver in the shadow's box.
    @location(0) shadow: vec4<f32>,
}};

@vertex
fn vs_apply(@location({position}) position: vec3<f32>, @location({indices}) indices: vec4<f32>, @location({weights}) weights: vec4<f32>) -> Applied {{
    let p = skinned(position, indices, weights);
    var c = draw.object_view_projection * p;
    c.y = -c.y;
{fixup}    c.z = c.z + draw.settings.z * c.w;
    var out: Applied;
    out.clip = c;
    out.shadow = draw.shadow_matrix * p;
    return out;
}}

fn closer(t: vec2<i32>, o: vec2<i32>, depth: f32) -> f32 {{
    return step(depth, textureLoad(shadow_map, t + o, 0).r);
}}

@fragment
fn fs_apply(i: Applied) -> @location(0) vec4<f32> {{
    let place = i.shadow.xyz * 0.5 + vec3<f32>(0.5);
    let normal = textureLoad(normal_target, vec2<i32>(i.clip.xy), 0).xyz * 2.0 - vec3<f32>(1.0);
    let cosine = dot(normal, draw.shadow_light.xyz);
    var falloff = clamp(place.z * 2.0 - 1.0, 0.0, 1.0);
    falloff = falloff * falloff;
    let darkness = draw.shadow_light.w * (1.0 - falloff * falloff) * clamp(cosine, 0.0, 1.0);
    var darken = 1.0;
    let size = draw.settings.x;
    let pixel = place.xy * size;
    if (darkness > 0.001 && all(pixel > vec2<f32>(1.0)) && all(pixel < vec2<f32>(size - 2.0))) {{
        let t = vec2<i32>(floor(pixel));
        let f = fract(pixel);
        let r = vec2<f32>(1.0) - f;
        var lit = r.x * r.y * closer(t, vec2<i32>(-1, -1), place.z)
            + r.y * closer(t, vec2<i32>(0, -1), place.z)
            + f.x * r.y * closer(t, vec2<i32>(1, -1), place.z)
            + r.x * closer(t, vec2<i32>(-1, 0), place.z)
            + closer(t, vec2<i32>(0, 0), place.z)
            + f.x * closer(t, vec2<i32>(1, 0), place.z)
            + r.x * f.y * closer(t, vec2<i32>(-1, 1), place.z)
            + f.y * closer(t, vec2<i32>(0, 1), place.z)
            + f.x * f.y * closer(t, vec2<i32>(1, 1), place.z);
        lit = lit * 0.25;
        darken = clamp(1.01 - darkness + lit * darkness, 0.0, 1.0);
        darken = darken * darken;
    }}
    return vec4<f32>(0.0, 0.0, 0.0, darken);
}}
"
    )
}

/// A material's two self shadow passes (built when
/// `Halo3MaterialExtras::self_shadow` asks).
#[derive(Debug, Clone)]
pub struct SelfShadowPasses {
    generate: ShaderStage,
    apply_vertex: ShaderStage,
    apply_fragment: ShaderStage,
    two_sided: bool,
    /// The layout id the passes name: the skinned vertex's, or with the PRT
    /// stream beside it ([`Self::with_layout`]).
    layout: VertexLayoutId,
}

impl SelfShadowPasses {
    /// The passes for a camera of `depth`, both faces drawn if `two_sided`.
    pub fn new(depth: DepthConvention, two_sided: bool) -> Self {
        let source: Arc<str> = Arc::from(self_shadow_source(depth));
        let stage = |entry: &str| ShaderStage { label: "halo3 self shadow", source: StageSource::Wgsl(source.clone()), entry: entry.to_owned() };
        Self { generate: stage("vs_generate"), apply_vertex: stage("vs_apply"), apply_fragment: stage("fs_apply"), two_sided, layout: skinned_layout().id() }
    }

    /// The passes naming `layout` (the mesh's, streams included: SW-H3c's
    /// PRT stream rides beside the skinned vertex, which these passes read
    /// alone).
    pub fn with_layout(self, layout: VertexLayoutId) -> Self {
        Self { layout, ..self }
    }

    /// Whether `entry` is one of these passes.
    pub fn answers(entry: EntryName) -> bool {
        entry == SELF_SHADOW_GENERATE || entry == SELF_SHADOW_APPLY
    }

    /// `entry`'s pass on the skinned vertex.
    pub fn pass(&self, entry: EntryName) -> Option<PassRef> {
        let layout = self.layout;
        if entry == SELF_SHADOW_GENERATE {
            return Some(PassRef { vertex: self.generate.id(), fragment: None, layout, interface: None, state: self_shadow_generate_state(self.two_sided) });
        }
        (entry == SELF_SHADOW_APPLY).then(|| PassRef {
            vertex: self.apply_vertex.id(),
            fragment: Some(self.apply_fragment.id()),
            layout,
            interface: None,
            state: self_shadow_apply_state(self.two_sided),
        })
    }

    /// The three stages, to register.
    pub fn stages(&self) -> [&ShaderStage; 3] {
        [&self.generate, &self.apply_vertex, &self.apply_fragment]
    }

    /// The stage `id` names, if it is one of these.
    #[cfg(test)]
    pub fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.stages().into_iter().find(|stage| stage.id() == id).cloned()
    }

    /// What `entry` samples: the apply reads the albedo pass's normals and
    /// the map, each texel by texel.
    pub fn textures(entry: EntryName) -> Vec<MaterialTexture> {
        if entry != SELF_SHADOW_APPLY {
            return Vec::new();
        }
        let point = SamplerState::point_clamp();
        vec![MaterialTexture::frame(NORMAL_TARGET, point), MaterialTexture::frame(SELF_SHADOW_MAP, point)]
    }

    /// The block after the header for `values`: no self shadow in them
    /// leaves the light's alpha zero (the apply then darkens nothing).
    pub fn uniforms(values: &Halo3ObjectValues) -> Vec<u8> {
        let shadow = values.self_shadow.as_ref();
        let mut floats: Vec<f32> = Vec::with_capacity(SELF_SHADOW_BLOCK_FLOATS);
        floats.extend(values.view_projection);
        floats.extend(shadow.map_or([0.0; 16], |shadow| shadow.matrix));
        let toward = shadow.map_or([0.0; 3], |shadow| shadow.toward);
        floats.extend([toward[0], toward[1], toward[2], shadow.map_or(0.0, |shadow| shadow.alpha)]);
        let by_exponent = shadow.is_some_and(|shadow| shadow.bias_by_exponent);
        floats.extend([SELF_SHADOW_MAP_SIDE as f32, H3_SHADOW_DEPTH_BIAS, -H3_SHADOW_APPLY_BIAS, if by_exponent { 1.0 } else { 0.0 }]);
        let slots = shadow.map_or(SELF_SHADOW_NODES, |shadow| shadow.node_slots).clamp(1, SELF_SHADOW_NODES);
        for row in node_rows(slots * 3, &values.pose, values.transform.as_ref()) {
            floats.extend(row);
        }
        floats.resize(SELF_SHADOW_BLOCK_FLOATS, 0.0);
        floats.iter().flat_map(|value| value.to_le_bytes()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render::HEADER_BYTES;

    fn module(depth: DepthConvention) -> naga::Module {
        let source = self_shadow_source(depth);
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}"));
        module
    }

    /// Both cameras' source parses and validates, has the three entries,
    /// and its `Draw` block is the executor's header and exactly the bytes
    /// [`SelfShadowPasses::uniforms`] writes; the two differ only in the
    /// apply's depth fix-up.
    #[test]
    fn the_passes_validate_and_the_block_fits() {
        for depth in [DepthConvention::GlFixup, DepthConvention::Direct] {
            let module = module(depth);
            let entries: Vec<_> = module.entry_points.iter().map(|entry| entry.name.as_str()).collect();
            assert_eq!(entries, ["vs_generate", "vs_apply", "fs_apply"]);
            let span = module
                .types
                .iter()
                .find_map(|(_, ty)| match (&ty.name, &ty.inner) {
                    (Some(name), naga::TypeInner::Struct { span, .. }) if name == "Draw" => Some(*span),
                    _ => None,
                })
                .expect("the Draw block");
            assert_eq!(span as usize, HEADER_BYTES + SELF_SHADOW_BLOCK_FLOATS * 4);
        }
        assert_ne!(self_shadow_source(DepthConvention::GlFixup), self_shadow_source(DepthConvention::Direct));
        let block = SelfShadowPasses::uniforms(&Halo3ObjectValues::default());
        assert_eq!(block.len(), SELF_SHADOW_BLOCK_FLOATS * 4);
    }

    /// The block: the camera's matrix, the shadow matrix, the light, the
    /// settings (map side, the caster's 0.003, the apply's 0.00002 toward
    /// the eye), then the pose's rows with the spare node still; with no
    /// self shadow the alpha is zero (the control: the apply darkens
    /// nothing).
    #[test]
    fn the_block_carries_the_light_the_settings_and_the_pose() {
        let float = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at * 4..at * 4 + 4].try_into().unwrap());
        let shadow = Halo3SelfShadow { matrix: std::array::from_fn(|i| i as f32), toward: [0.0, 0.6, 0.8], alpha: 0.5, node_slots: 3, bias_by_exponent: false };
        let moved = [[1.0, 0.0, 0.0, 5.0], [0.0, 1.0, 0.0, 6.0], [0.0, 0.0, 1.0, 7.0]];
        let values = Halo3ObjectValues { view_projection: [2.0; 16], pose: moved.to_vec(), self_shadow: Some(shadow), ..Default::default() };
        let block = SelfShadowPasses::uniforms(&values);
        assert_eq!(float(&block, 0), 2.0);
        assert_eq!(float(&block, 16 + 5), 5.0);
        assert_eq!([float(&block, 33), float(&block, 34), float(&block, 35)], [0.6, 0.8, 0.5]);
        assert_eq!([float(&block, 36), float(&block, 37), float(&block, 38)], [512.0, 0.003, 0.00002]);
        let rows = 40;
        assert_eq!(float(&block, rows + 3), 5.0, "node 0 moved");
        assert_eq!(float(&block, rows + 12 * 2), 1.0, "the spare node (slot 2) stands still");
        assert_eq!(float(&block, rows + 12 * 2 + 3), 0.0);
        assert_eq!(float(&block, 39), 0.0, "the game's flat bias");
        let scaled = SelfShadowPasses::uniforms(&Halo3ObjectValues { self_shadow: Some(Halo3SelfShadow { bias_by_exponent: true, ..shadow }), ..values.clone() });
        assert_eq!(float(&scaled, 39), 1.0);
        let off = SelfShadowPasses::uniforms(&Halo3ObjectValues { self_shadow: None, ..values });
        assert_eq!(float(&off, 35), 0.0, "no self shadow: nothing darkens");
    }

    /// The caster keeps GL's depth (`LEQUAL`, written, slope 1.414, no
    /// colour); the apply darkens colour alone (`ZERO, SRC_ALPHA`), depth
    /// tested and not written; both cull as the frame does.
    #[test]
    fn the_states_follow_the_dx9_shadow_passes() {
        let generate = self_shadow_generate_state(false);
        assert!(generate.depth_write);
        assert_eq!(generate.depth_compare.function(), wgpu::CompareFunction::LessEqual);
        assert_eq!(generate.bias.state().slope_scale, 1.414);
        assert_eq!(generate.write_mask, [0; 4]);
        assert_eq!(generate.cull, CullKey::BACK);
        assert_eq!(self_shadow_generate_state(true).cull, CullKey::NONE);
        let apply = self_shadow_apply_state(false);
        assert!(!apply.depth_write);
        assert_eq!(apply.depth_compare.function(), crate::rasterizer::rasterizer_render_targets::DEPTH_COMPARE);
        assert_eq!(apply.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        let passes = SelfShadowPasses::new(DepthConvention::GlFixup, false);
        let generate = passes.pass(SELF_SHADOW_GENERATE).unwrap();
        assert!(generate.fragment.is_none());
        let apply = passes.pass(SELF_SHADOW_APPLY).unwrap();
        assert!(apply.fragment.and_then(|id| passes.stage(id)).is_some(), "the apply's fragment stage is the material's");
        assert!(passes.pass(EntryName("albedo")).is_none());
        assert_eq!(SelfShadowPasses::textures(SELF_SHADOW_APPLY).len(), 2);
        assert!(SelfShadowPasses::textures(SELF_SHADOW_GENERATE).is_empty());
    }
}

// ---- from Baboon app/model_preview/next/games/halo3/shadows.rs

// Halo 3's object shadows: which objects cast this frame, how strongly,
// and each caster's box, camera, map size and apply shader; and (round 2)
// the GPU rig that draws them, the expensive lights and the flares as
// stages of the level frame. Owned by B-7.
//
// `c_lightmap_shadows_view::render` (Ares
// `render/render_lightmap_shadows.cpp:1313`, G `0x1802A05F4`, 2-h3-placed
// §3): every visible root object that casts (`render_object_has_lightmap_
// shadow`, [`blam_sim::render::render_objects_static_lighting::casts_lightmap_shadow`]) with a shadow alpha
// above zero gets its own orthographic map along its lighting's shadow
// direction; there is no hard cap, the fade range shrinks instead. The map
// is then applied in screen space inside an octagonal prism round the box
// (`shadow_apply.hlsl`, read from the kit's `shaders\shadow_apply_hlsl`).
// [`Halo3LightingRig`] draws both through `StageDesc::view` (B-9).

use blam_sim::objects::object_edits::{ObjectEdit, ObjectEdits};
use blam_sim::sky_atm::atmosphere::AtmosphereConstants;
use crate::render::render_objects::Halo3LevelObjects;
use crate::render::render_structure::{SceneParts, replace_instances};
use blam_sim::render::render_lightmap_shadows::{OCTAGON_QUADS, SHADOW_RESOLUTION, ShadowBox, ShadowFrame, ShadowSettings, caster_box, shadow_view};
use blam_tags::math::real_math::{cross, dot, length};
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::Mat4;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags::math::real_math::SphereTest;
use blam_tags::math::real_math::sphere_test;
use crate::render::render_visibility::ClusterVolume;
use crate::render::render_visibility::RegionCluster;

/// Generate pass bias (`set_shadow_generate_mode`, z-buffer mode 3).
pub const GENERATE_SLOPE_BIAS: f32 = 1.414;

/// A caster's listing for [`halo3_shadow_collection`]: its attached sphere
/// and the `(BSP, cluster)` keys the object partition lists it in.
pub type CasterListing = (BoundingSphere, Vec<(u8, u16)>);

/// The root casters the camera's visibility collection keeps for the
/// shadow pass (`c_visibility_collection::collect_objects_and_lights_from_
/// regions`, Ares `visibility_collection_objects.cpp:123`, MCC halo3.dll
/// `0x180252100`): an object is found only through the walk's `region`
/// clusters that list it (`listed`: its attached sphere, the payload
/// `cluster_build_object_payload` carries, and the clusters the object
/// partition lists it in), and kept there when that sphere
/// (`object_is_visible`, `0x180252734`) or the shadow's potential bounds,
/// 3× the radius (`object_shadow_get_potential_bounds`), meet one of that
/// cluster's volumes. A caster on the floor above a room the camera's walk
/// does not reach is never collected, so its box does not darken the room
/// under it.
pub fn halo3_shadow_collection(
    objects: &Halo3LevelObjects,
    region: &[RegionCluster],
    listed: &dyn Fn(u32) -> Option<CasterListing>,
) -> Vec<u32> {
    let seen = |volumes: &[ClusterVolume], s: &BoundingSphere| {
        volumes.is_empty() || volumes.iter().any(|v| sphere_test(&v.planes, s) != SphereTest::Outside)
    };
    let mut out = Vec::new();
    for (index, o) in objects.objects.iter().enumerate() {
        if !o.casts_shadow || o.parent.is_some() || o.model.is_none() {
            continue;
        }
        let Some((sphere, clusters)) = listed(index as u32) else { continue };
        let potential = BoundingSphere { center: sphere.center, radius: sphere.radius * 3.0 };
        let kept = clusters.iter().any(|key| {
            region.iter().any(|c| c.cluster == *key && (seen(&c.volumes, &sphere) || seen(&c.volumes, &potential)))
        });
        if kept {
            out.push(index as u32);
        }
    }
    out
}

/// The casters `view` draws this frame (the engine's
/// `render_lightmap_shadows::halo3_shadow_casters`), each object's fade
/// judged by the renderer's rule ([`FadeRange::of_object`]). The game
/// collects an object only while its alpha's byte is above zero.
pub fn halo3_shadow_casters(objects: &Halo3LevelObjects, view: &View, settings: &ShadowSettings) -> ShadowFrame {
    use crate::rasterizer::rasterizer_stipple_odst::fade_byte;
    let faded_in = |i: usize| objects.objects.get(i).is_some_and(|o| fade_byte(FadeRange::of_object(o.fade).alpha(view, &o.sphere)) != 0);
    blam_sim::render::render_lightmap_shadows::halo3_shadow_casters(objects, view, settings, &faded_in)
}

// ---------------------------------------------------------------------------
// GPU: the stages the level frame composes (round 2, on B-9's stage views)
//
// Everything here draws through the executor with WGSL passes of this
// file's own, so it needs nothing from the game materials:
//
// - **Casters** are mirrors of the scene's structure, instance and object
//   instances ([`SHADOW_CASTER`]): the same vertex and index buffers (the
//   mesh cache keys by them, so nothing is uploaded twice) with one
//   depth-only material per vertex layout ([`SHADOW_GENERATE`]); a part
//   whose material alpha-tests draws that material's own `shadow_generate`
//   instead ([`OwnShadowGenerate`]), as the game draws entry 10. A shadow
//   map is a depth target drawn from the caster's orthographic camera
//   through `StageDesc::view` into a `side × side` viewport. A turning
//   gear's mirror is skinned by its pose each draw ([`PosedShadowGenerate`],
//   the node matrices the game's lit and shadow passes share), and a mirror
//   of a moving instance moves with it (`Scene::moving`). The caster's box
//   and camera stay at its placement's sphere.
// - **Apply** draws the caster's box (its octagonal prism, back faces, so a
//   camera inside the box still covers it) over the lit targets: each pixel
//   rebuilds its world position from the scene depth, keeps to the box,
//   and darkens by `shadow_apply.hlsl`'s rule (`darken = saturate(1.01 −
//   darkness + pc·darkness)²`, blended `dst·darken`). The prism's per-frame
//   values ride in the instance record's fade: `side·256 + alpha`.
//   Not the engine's stencil-64 prism (the depth reconstruction replaces it;
//   Halo 3's boxes draw it for the fade's dither alone, `VOLUME_STENCIL`),
//   no inscatter (`inscatter·(1 − darken)` is left out), first-person bit not
//   tested.
//
// [`Halo3LightingRig`] holds every part: [`Halo3LightingRig::take_layer`]
// gives the [`Halo3Layer`] to add once at load, [`Halo3LightingRig::append_targets`]
// and [`Halo3LightingRig::frame_stages`] what each frame adds.

use std::collections::{HashMap, HashSet};

use crate::render::views::render_player_view::Halo3Layer;
use crate::render::views::render_player_view::Halo3Slot;
use crate::rasterizer::rasterizer_render_targets::DEPTH_CLEAR;
use crate::rasterizer::rasterizer_stipple_halo3::{VOLUME_STENCIL, volume_stencil_state};
use blam_tags::math::real_math::Aabb;
use crate::render::render_visibility::instance_sphere;
use crate::render_methods::render_method_submit::DrawContext;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialEntry;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshEntry;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render_methods::render_method_submit::VertexKind;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::StageView;
#[cfg(test)]
use crate::render::render_stages::FrameDesc;

/// Mirrors of the scene's casters, drawn only by shadow-generate stages.
pub const SHADOW_CASTER: DrawableTags = DrawableTags::SHADOW_CASTER;
/// Shadow boxes, drawn only by shadow-apply stages.
pub const SHADOW_VOLUME: DrawableTags = DrawableTags::SHADOW_VOLUME;
/// The depth-only pass of a shadow map.
pub const SHADOW_GENERATE: EntryName = EntryName("halo3_shadow_generate");
/// The box pass that darkens the lit targets.
pub const SHADOW_APPLY: EntryName = EntryName("halo3_shadow_apply");
/// What a shadow map is.
pub const SHADOW_MAP_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// The executor's per-draw header (96 bytes) as the first members of a
/// WGSL block.
pub const DRAW_HEADER_WGSL: &str = "    view_proj: mat4x4<f32>,\n    eye: vec4<f32>,\n    params: vec4<f32>,\n";

/// The instance records (group 3) and the clip-space rule every renderer
/// shader follows (the GL fix-up under `params.x`, then `y = −y`).
pub const RECORDS_WGSL: &str = r"
struct Record {
    row0: vec4<f32>,
    row1: vec4<f32>,
    row2: vec4<f32>,
    fade: vec4<f32>,
    ids: vec4<u32>,
};
@group(3) @binding(0) var<storage, read> records: array<Record>;

fn place(r: Record, p: vec3<f32>) -> vec3<f32> {
    let q = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(r.row0, q), dot(r.row1, q), dot(r.row2, q));
}

fn to_clip(c: vec4<f32>) -> vec4<f32> {
    var o = c;
    if (draw.params.x > 0.5) {
        o.z = (o.z + o.w) * 0.5;
    }
    o.y = -o.y;
    return o;
}
";

/// A pixel's world position from the scene depth (needs
/// `draw.inverse_view_proj`): row = (GL ndc y + 1) / 2 × height, as the
/// renderer's `y = −y` leaves it.
pub const WORLD_AT_WGSL: &str = r"
fn world_at(frag: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = vec2<f32>(frag.x / draw.params.y * 2.0 - 1.0, frag.y / draw.params.z * 2.0 - 1.0);
    var z = d;
    if (draw.params.x > 0.5) {
        z = d * 2.0 - 1.0;
    }
    let h = draw.inverse_view_proj * vec4<f32>(ndc, z, 1.0);
    return h.xyz / h.w;
}
";

/// The inverse of a column-major 4×4 matrix, or `None` when singular.
pub fn invert4(m: &Mat4) -> Option<Mat4> {
    let a: [f32; 16] = std::array::from_fn(|i| m[i / 4][i % 4]);
    let mut inv = [0.0f32; 16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
    let det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if det.abs() < 1e-30 {
        return None;
    }
    Some(std::array::from_fn(|c| std::array::from_fn(|r| inv[c * 4 + r] / det)))
}

/// Floats as a block's bytes.
pub fn block(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

pub fn mat4_floats(m: &Mat4) -> impl Iterator<Item = f32> + '_ {
    m.iter().flatten().copied()
}

/// A stage of `source`'s entry `entry`.
pub fn wgsl_stage(label: &'static str, source: &Arc<str>, entry: &str) -> ShaderStage {
    ShaderStage { label, source: StageSource::Wgsl(source.clone()), entry: entry.to_owned() }
}

/// A closed mesh with outward faces (counter-clockwise seen from outside,
/// front under the renderer's winding) of `triangles`, one part.
pub fn volume_mesh(positions: &[[f32; 3]], triangles: &[[u32; 3]], material: MaterialId) -> MeshDesc {
    let center = positions.iter().fold([0.0; 3], |a, p| std::array::from_fn(|i| a[i] + p[i] / positions.len() as f32));
    let mut indices = Vec::with_capacity(triangles.len() * 3);
    for t in triangles {
        let [a, b, c] = t.map(|i| positions[i as usize]);
        let n = cross(std::array::from_fn(|i| b[i] - a[i]), std::array::from_fn(|i| c[i] - a[i]));
        let mid: [f32; 3] = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0 - center[i]);
        if dot(n, mid) >= 0.0 { indices.extend(t) } else { indices.extend([t[0], t[2], t[1]]) }
    }
    let vertices: Vec<u8> = positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let count = indices.len() as u32;
    MeshDesc {
        layout: position_layout(),
        vertices: Arc::from(vertices),
        indices: Arc::from(indices),
        parts: vec![MeshPart { index_start: 0, index_count: count, material, kind: PartKind::Opaque, sort: None }],
        streams: Vec::new(),
        bounds: Aabb::from_points(positions.iter().copied()),
    }
}

/// The octagonal prism (14 quads of [`OCTAGON_QUADS`], box-local) as a
/// closed triangle mesh.
pub fn prism_mesh(material: MaterialId) -> MeshDesc {
    let positions: Vec<[f32; 3]> = OCTAGON_QUADS.iter().map(|v| v.map(|c| f32::from(c) / 32767.0)).collect();
    let triangles: Vec<[u32; 3]> = (0..14u32).flat_map(|q| [[4 * q, 4 * q + 1, 4 * q + 2], [4 * q, 4 * q + 2, 4 * q + 3]]).collect();
    volume_mesh(&positions, &triangles, material)
}

/// Back faces only, no depth, blended `dst·src.a` (+ `src·(1 − src.a)`,
/// which is black here): `shadow_apply`'s blend into the lit targets.
pub fn shadow_apply_state(targets: usize) -> PassState {
    let darken = BlendKey::new(Some(wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            dst_factor: wgpu::BlendFactor::SrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    }));
    let mut state = PassState { depth_write: false, cull: CullKey::FRONT, ..PassState::blended(darken) };
    for (i, mask) in state.write_mask.iter_mut().enumerate() {
        if i >= targets {
            *mask = 0;
        }
    }
    state
}

/// Depth only, both faces, biased away from the light (reversed depth:
/// negative), the slope of `set_shadow_generate_mode`; its constant 0.003
/// is the apply's comparison bias instead.
pub fn shadow_generate_state() -> PassState {
    PassState { depth_write: true, cull: CullKey::NONE, bias: DepthBiasKey::new(0, -GENERATE_SLOPE_BIAS), ..PassState::default() }
}

/// The depth-only caster pass for meshes whose position (location 0) is
/// `Float32x3` or `Float32x4`.
fn generate_source(position: VertexFormat) -> Option<String> {
    let ty = match position {
        VertexFormat::Float32x3 => "vec3<f32>",
        VertexFormat::Float32x4 => "vec4<f32>",
        _ => return None,
    };
    Some(format!(
        "struct Draw {{\n{DRAW_HEADER_WGSL}}};\n@group(0) @binding(0) var<uniform> draw: Draw;\n{RECORDS_WGSL}\n\
@vertex\nfn vs_generate(@location(0) position: {ty}, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
    let w = place(records[i], position.xyz);\n    return to_clip(draw.view_proj * vec4<f32>(w, 1.0));\n}}\n"
    ))
}

/// The depth-only material of one vertex layout.
pub struct ShadowGenerateMaterial {
    layout: VertexLayoutId,
    vertex: ShaderStage,
}

impl ShadowGenerateMaterial {
    /// `None` when the layout's location 0 is no float position.
    pub fn new(layout: &VertexLayout) -> Option<Self> {
        let position = layout.attributes.iter().find(|a| a.location == 0)?;
        let source: Arc<str> = Arc::from(generate_source(position.format)?);
        Some(Self { layout: layout.id(), vertex: wgsl_stage("halo3 shadow generate", &source, "vs_generate") })
    }
}

impl MaterialPasses for ShadowGenerateMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == SHADOW_GENERATE).then(|| PassRef {
            vertex: self.vertex.id(),
            fragment: None,
            layout: self.layout,
            interface: None,
            state: shadow_generate_state(),
        })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        (id == self.vertex.id()).then(|| self.vertex.clone())
    }
}

/// Node slots a [`PosedShadowGenerate`] draw holds (the self shadow's
/// count); a vertex naming a slot past them rides the last, which stays
/// still.
pub const POSED_CASTER_NODES: usize = SELF_SHADOW_NODES;

/// The most nodes a posed caster's model may have (below the object
/// meshes' spare slot, 69 of 70: no node maps).
pub const POSED_MAX_NODES: usize = 69;

/// The posed caster's source: [`generate_source`]'s pass with each vertex
/// skinned first by the draw's node rows (object space), as the
/// self shadow skins it (`skinned_pose`: the weighted rows over the
/// weights' total; an unweighted vertex stays where it is), then placed by
/// its record.
fn posed_generate_source(position: VertexFormat) -> Option<String> {
    let ty = match position {
        VertexFormat::Float32x3 => "vec3<f32>",
        VertexFormat::Float32x4 => "vec4<f32>",
        _ => return None,
    };
    let at = |semantic: &str| blam_shade::hlsl::wgpu_layout::attribute_location(semantic);
    let (position, indices, weights) = (at("POSITION0")?, at("BLENDINDICES0")?, at("BLENDWEIGHT0")?);
    let rows = POSED_CASTER_NODES * 3;
    let last = POSED_CASTER_NODES - 1;
    Some(format!(
        "struct Draw {{\n{DRAW_HEADER_WGSL}    nodes: array<vec4<f32>, {rows}>,\n}};\n\
@group(0) @binding(0) var<uniform> draw: Draw;\n{RECORDS_WGSL}\n\
fn influence(index: f32, weight: f32, p: vec4<f32>) -> vec3<f32> {{\n\
    let base = min(u32(max(index, 0.0) + 0.5), {last}u) * 3u;\n\
    let moved = vec3<f32>(dot(draw.nodes[base], p), dot(draw.nodes[base + 1u], p), dot(draw.nodes[base + 2u], p));\n\
    return select(vec3<f32>(0.0), weight * moved, weight > 0.0);\n}}\n\
@vertex\nfn vs_generate(@location({position}) position: {ty}, @location({indices}) indices: vec4<f32>, \
@location({weights}) weights: vec4<f32>, @builtin(instance_index) i: u32) -> @builtin(position) vec4<f32> {{\n\
    let p = vec4<f32>(position.xyz, 1.0);\n\
    let total = weights.x + weights.y + weights.z + weights.w;\n\
    let sum = influence(indices.x, weights.x, p) + influence(indices.y, weights.y, p)\n\
        + influence(indices.z, weights.z, p) + influence(indices.w, weights.w, p);\n\
    let posed = select(position.xyz, sum / max(total, 0.0001), total > 0.0001);\n\
    let w = place(records[i], posed);\n    return to_clip(draw.view_proj * vec4<f32>(w, 1.0));\n}}\n"
    ))
}

/// The caster of a turning device (a gear machine: [`DeviceAnimations`]):
/// the shared depth-only pass on the object's vertices skinned by its pose
/// at the view's time, the rows its draws take
/// ([`crate::render::render_objects::device_pose_for`]). The game draws every
/// caster through `render_object_context_mesh_part`, whose node matrices
/// (`0x1802B5450` in MCC halo3.dll, copied from the frame's render node
/// buffer) are the ones the lit passes take, so a turning fan's shadow
/// turns with it. Each draw is its own (its rows are its object's).
///
/// [`DeviceAnimations`]: crate::render::render_objects::DeviceAnimations
pub struct PosedShadowGenerate {
    layout: VertexLayoutId,
    vertex: ShaderStage,
    devices: crate::render::render_objects::DeviceAnimations,
}

impl PosedShadowGenerate {
    /// `None` when the layout has no float position, node indices and
    /// weights at their semantics' locations.
    pub fn new(layout: &VertexLayout, devices: crate::render::render_objects::DeviceAnimations) -> Option<Self> {
        let at = |semantic: &str| {
            let location = blam_shade::hlsl::wgpu_layout::attribute_location(semantic)?;
            layout.attributes.iter().find(|a| a.location == location).map(|a| a.format)
        };
        if at("BLENDINDICES0")? != VertexFormat::Float32x4 || at("BLENDWEIGHT0")? != VertexFormat::Float32x4 {
            return None;
        }
        let source: Arc<str> = Arc::from(posed_generate_source(at("POSITION0")?)?);
        Some(Self { layout: layout.id(), vertex: wgsl_stage("halo3 posed shadow generate", &source, "vs_generate"), devices })
    }

    /// The node rows past the header for a draw of object `pick` at scene
    /// time `time`: its pose's rows up to the last slot, every other slot
    /// still (identity).
    pub fn rows_for(&self, pick: Option<PickId>, time: f32) -> Vec<u8> {
        let pose = crate::render::render_objects::device_pose_for(Some(&self.devices), pick, time);
        let rows = crate::render_methods::render_method_submit::node_rows(POSED_CASTER_NODES * 3, &pose, None);
        rows.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
    }
}

/// The instance last pushed into `scene`, a caster mirror of `original`,
/// moves as `original` does ([`Scene::moving`]): a moving caster's shadow
/// follows it, its placement read through `Scene::instance_now` as every
/// draw's is.
pub fn follow_moving(scene: &mut Scene, original: u32) {
    let Some(mirror) = scene.instances.len().checked_sub(1) else { return };
    if let Some(motion) = scene.moving.get(&original).cloned() {
        scene.moving.insert(mirror as u32, motion);
    }
}

/// The shared depth-only caster materials of a level's mirrors (Halo 3,
/// ODST, Reach, Halo 4): one [`ShadowGenerateMaterial`] per vertex layout,
/// and for the objects a level's turning devices pose, one
/// [`PosedShadowGenerate`] per layout (a layout it cannot skin falls back to
/// the still one).
#[derive(Default)]
pub struct CasterMaterials {
    devices: Option<crate::render::render_objects::DeviceAnimations>,
    made: HashMap<(VertexLayoutId, bool), Option<u32>>,
}

impl CasterMaterials {
    /// With `devices` the level's turning devices by object index (none:
    /// every caster is still).
    pub fn new(devices: Option<crate::render::render_objects::DeviceAnimations>) -> Self {
        Self { devices: devices.filter(|d| d.iter().any(Option::is_some)), made: HashMap::new() }
    }

    /// Whether the instance `pick` names an object that turns. One whose
    /// model has more nodes than [`POSED_MAX_NODES`] stays still: the object
    /// meshes may split such a model by node maps (Reach, Halo 4), whose
    /// slots the caster does not map.
    pub fn posed(&self, pick: PickId) -> bool {
        let crate::render::render_picking::Picked::Object(object) = pick.decode() else { return false };
        let animation = self.devices.as_ref().and_then(|d| d.get(object as usize)).and_then(Option::as_ref);
        animation.is_some_and(|a| a.node_count() <= POSED_MAX_NODES)
    }

    /// The caster material (an index into `materials`, pushed there when
    /// first made) for `layout`, posed or still; `None` when the layout's
    /// position cannot be drawn.
    pub fn material(&mut self, materials: &mut Vec<MaterialEntry>, layout: &VertexLayout, posed: bool) -> Option<u32> {
        fn push(materials: &mut Vec<MaterialEntry>, passes: Arc<dyn MaterialPasses>) -> u32 {
            materials.push(MaterialEntry { passes });
            (materials.len() - 1) as u32
        }
        let id = layout.id();
        if posed && let Some(devices) = self.devices.clone() {
            let made = *self.made.entry((id, true)).or_insert_with(|| PosedShadowGenerate::new(layout, devices).map(|m| push(materials, Arc::new(m))));
            if made.is_some() {
                return made;
            }
        }
        *self.made.entry((id, false)).or_insert_with(|| ShadowGenerateMaterial::new(layout).map(|m| push(materials, Arc::new(m))))
    }

    /// Whether `layout`'s still caster was asked for and cannot be made.
    pub fn refused(&self, layout: &VertexLayout) -> bool {
        self.made.get(&(layout.id(), false)) == Some(&None)
    }
}

impl MaterialPasses for PosedShadowGenerate {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == SHADOW_GENERATE).then(|| PassRef {
            vertex: self.vertex.id(),
            fragment: None,
            layout: self.layout,
            interface: None,
            state: shadow_generate_state(),
        })
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry != SHADOW_GENERATE {
            return Vec::new();
        }
        let pick = draw.scene.instances.get(draw.instance as usize).map(|i| i.pick);
        self.rows_for(pick, draw.scene.constants.view.time)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        (id == self.vertex.id()).then(|| self.vertex.clone())
    }
}

/// Whether `definition` under `options` alpha-tests: its `alpha_test`
/// category's choice is not off (`none` in the templates' option lists:
/// `calc_alpha_test_off_ps` is empty, every other choice clips). Every
/// template's `shadow_generate_ps` calls `calc_alpha_test_ps`
/// (`shadow_generate.fx` in the Halo 3, ODST and Reach kits), so only such
/// a material's own `shadow_generate` differs from the shared depth-only
/// [`ShadowGenerateMaterial`].
pub fn alpha_tested(definition: &blam_tags::render_method::RenderMethodDefinition, options: &[usize]) -> bool {
    blam_sim::render_methods::render_method_definitions::RenderMethodOptions::new(definition, options).alpha_tested()
}

/// Whether `material` casts through its own [`SHADOW_GENERATE`] pass on
/// `vertex`: one with a pixel stage (the alpha-tested `shadow_generate`).
pub fn casts_own_shadow(material: &dyn MaterialPasses, vertex: VertexKind) -> bool {
    material.pass(SHADOW_GENERATE, vertex).is_some_and(|pass| pass.fragment.is_some())
}

/// A scene material's own [`SHADOW_GENERATE`] pass as a mirror in the rig's
/// layer draws it: that entry alone, on the vertex type the original
/// instance draws with (a mirror's tags name none), every per-draw answer
/// the scene material's. The layer shares the material (an `Arc`), so
/// nothing is translated or copied, and no other stage draws the mirror.
pub struct OwnShadowGenerate {
    pub inner: Arc<dyn MaterialPasses>,
    pub vertex: VertexKind,
}

impl MaterialPasses for OwnShadowGenerate {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == SHADOW_GENERATE).then(|| self.inner.pass(entry, self.vertex)).flatten()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        self.inner.textures(entry)
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        self.inner.uniforms(entry)
    }

    fn merges_instances(&self, entry: EntryName) -> bool {
        self.inner.merges_instances(entry)
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        self.inner.draw_block(entry, draw)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.inner.stage(id)
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        self.inner.draw_textures(entry, draw)
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        self.inner.draw_uniforms(entry, draw)
    }

    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<crate::render_methods::render_method_submit::StorageData> {
        self.inner.draw_storage(entry, draw)
    }
}

/// The apply pass's source, writing `targets` lit targets (1 or 2).
pub fn shadow_apply_source(targets: usize) -> String {
    let (outputs, second) = if targets > 1 {
        ("    @location(0) c0: vec4<f32>,\n    @location(1) c1: vec4<f32>,\n", "    out.c1 = vec4<f32>(out.c0.rgb * draw.settings.z, out.c0.a);\n")
    } else {
        ("    @location(0) c0: vec4<f32>,\n", "")
    };
    format!(
        r"struct Draw {{
{DRAW_HEADER_WGSL}    inverse_view_proj: mat4x4<f32>,
    shadow_view_proj: mat4x4<f32>,
    // The box: centre; forward, left and up (w: the half extent along each).
    box_center: vec4<f32>,
    box_forward: vec4<f32>,
    box_left: vec4<f32>,
    box_up: vec4<f32>,
    // x: a normal target is bound; y: the shadow target's side (512);
    // z: 1 / `g_exposure.y` (the dark target's `DARK_COLOR_MULTIPLIER`).
    settings: vec4<f32>,
    // `INSCATTER_SCALE` / `INSCATTER_OFFSET` (× `g_exposure.x`) per metre of
    // view depth, and the camera's forward.
    inscatter_scale: vec4<f32>,
    inscatter_offset: vec4<f32>,
    view_forward: vec4<f32>,
}};
@group(0) @binding(0) var<uniform> draw: Draw;
@group(1) @binding(0) var zbuffer: texture_2d<f32>;
@group(1) @binding(2) var shadow_map: texture_2d<f32>;
@group(1) @binding(4) var normal_buffer: texture_2d<f32>;
{RECORDS_WGSL}
{WORLD_AT_WGSL}
struct VsOut {{
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) fade: f32,
}};

@vertex
fn vs_apply(@location(0) position: vec3<f32>, @builtin(instance_index) i: u32) -> VsOut {{
    let r = records[i];
    var out: VsOut;
    out.clip = to_clip(draw.view_proj * vec4<f32>(place(r, position), 1.0));
    out.fade = r.fade.x;
    return out;
}}

fn tap(p: vec2<f32>, o: vec2<f32>, side: f32) -> f32 {{
    let t = clamp(floor(p + o), vec2<f32>(0.0), vec2<f32>(side - 1.0));
    return textureLoad(shadow_map, vec2<i32>(t), 0).r;
}}

// Lit when the map is no nearer the light than the receiver (reversed
// depth: nearer is greater).
fn lit(stored: f32, receiver: f32) -> f32 {{
    return select(0.0, 1.0, stored <= receiver);
}}

// `sample_percentage_closer_PCF_3x3_block` with bilinear edges at full
// size, a bilinear 2×2 (`[inferred]`: the faster shader was not read) above
// 92 pixels, one tap below; the comparison depth moved to each tap's far
// corner by the slope bias (1, √20, 3 for the centre, edges and corners).
fn pcf(p: vec2<f32>, z: f32, bias: f32, side: f32) -> f32 {{
    let m0 = z + bias;
    let m1 = z + bias * sqrt(20.0);
    let m2 = z + bias * 3.0;
    if (side <= 92.0) {{
        return lit(tap(p, vec2<f32>(0.0, 0.0), side), m0);
    }}
    let b = fract(p);
    let c = vec2<f32>(1.0) - b;
    if (side < 512.0) {{
        return c.x * c.y * lit(tap(p, vec2<f32>(0.0, 0.0), side), m0)
            + b.x * c.y * lit(tap(p, vec2<f32>(1.0, 0.0), side), m1)
            + c.x * b.y * lit(tap(p, vec2<f32>(0.0, 1.0), side), m1)
            + b.x * b.y * lit(tap(p, vec2<f32>(1.0, 1.0), side), m2);
    }}
    let s = c.x * c.y * lit(tap(p, vec2<f32>(-1.0, -1.0), side), m2)
        + c.y * lit(tap(p, vec2<f32>(0.0, -1.0), side), m1)
        + b.x * c.y * lit(tap(p, vec2<f32>(1.0, -1.0), side), m2)
        + c.x * lit(tap(p, vec2<f32>(-1.0, 0.0), side), m1)
        + lit(tap(p, vec2<f32>(0.0, 0.0), side), m0)
        + b.x * lit(tap(p, vec2<f32>(1.0, 0.0), side), m1)
        + c.x * b.y * lit(tap(p, vec2<f32>(-1.0, 1.0), side), m2)
        + b.y * lit(tap(p, vec2<f32>(0.0, 1.0), side), m1)
        + b.x * b.y * lit(tap(p, vec2<f32>(1.0, 1.0), side), m2);
    return s * 0.25;
}}

struct Lit {{
{outputs}}};

@fragment
fn fs_apply(i: VsOut) -> Lit {{
    let pix = vec2<i32>(i.clip.xy);
    let d = textureLoad(zbuffer, pix, 0).r;
    if (d <= 0.0) {{
        discard;
    }}
    let w = world_at(i.clip.xy, d);
    let rel = w - draw.box_center.xyz;
    let in_box = vec3<f32>(
        dot(rel, draw.box_forward.xyz) / draw.box_forward.w,
        dot(rel, draw.box_left.xyz) / draw.box_left.w,
        dot(rel, draw.box_up.xyz) / draw.box_up.w,
    );
    if (any(abs(in_box) > vec3<f32>(1.0))) {{
        discard;
    }}
    let side = floor(i.fade / 256.0);
    let alpha = (i.fade - side * 256.0) / 255.0;
    let s = draw.shadow_view_proj * vec4<f32>(w, 1.0);
    let receiver = s.z / s.w;
    let p = vec2<f32>((s.x / s.w + 1.0) * 0.5, (s.y / s.w + 1.0) * 0.5) * side;
    var cosine = 1.0;
    if (draw.settings.x > 0.5) {{
        let n = textureLoad(normal_buffer, pix, 0).xyz * 2.0 - 1.0;
        cosine = dot(n, -draw.box_forward.xyz);
    }}
    // z from 0 at the light's end of the box to 1 at the far end.
    var falloff = clamp((1.0 - receiver) * 2.0 - 1.0, 0.0, 1.0);
    falloff = falloff * falloff;
    let darkness = alpha * (1.0 - falloff * falloff) * clamp(cosine, 0.0, 1.0);
    if (darkness <= 0.001) {{
        discard;
    }}
    let c = max(cosine, 0.24253562);
    let slope = sqrt(1.0 - c * c) / c + 0.2;
    let bias = slope * sqrt(2.0) / draw.settings.y;
    let pc = pcf(p, receiver, bias, side);
    var darken = clamp(1.01 - darkness + pc * darkness, 0.0, 1.0);
    darken = darken * darken;
    // The target holds `pixel·extinction + inscatter`; the blend leaves
    // `pixel·darken·extinction + inscatter` (`inscatter·(1 − darken)` added).
    let depth = dot(w - draw.eye.xyz, draw.view_forward.xyz);
    let inscatter = depth * draw.inscatter_scale.xyz + draw.inscatter_offset.xyz;
    var out: Lit;
    out.c0 = vec4<f32>(inscatter, darken);
{second}    return out;
}}
"
    )
}

/// The view's fog for the apply's inscatter: the atmosphere constants
/// (`restore_default_atmosphere_constants`: the view's blend) and
/// `g_exposure`, set for each view the rig draws
/// ([`Halo3LightingRig::set_view_fog`]); unset, no inscatter.
#[derive(Debug, Default)]
pub struct ShadowApplyFog(std::sync::RwLock<Option<(AtmosphereConstants, [f32; 4])>>);

impl ShadowApplyFog {
    fn get(&self) -> Option<(AtmosphereConstants, [f32; 4])> {
        self.0.read().ok().and_then(|f| *f)
    }
}

/// The apply's inscatter as a line in the pixel's view depth `t`:
/// `inscatter(t) = t·scale + offset` (`submit_visibility_and_render`, Ares
/// `render_lightmap_shadows.cpp:738–775`; the shader's `−pixel_depth ·
/// INSCATTER_SCALE + INSCATTER_OFFSET` with the view-space z negative ahead).
/// `compute_scattering` from `eye` to the box's `shadow_center` (the
/// projection's near face moved along the shadow direction by the box's
/// `up` half extent, as the engine writes it) with the distance biased by
/// ∓|extents|: the near value at `max(d − r, 0)`, the far one at `d + r`.
pub fn apply_inscatter(c: &AtmosphereConstants, eye: [f32; 3], b: &ShadowBox) -> ([f32; 3], [f32; 3]) {
    let near_face: [f32; 3] = std::array::from_fn(|i| b.center[i] - b.forward[i] * b.extents[0]);
    let shadow_center: [f32; 3] = std::array::from_fn(|i| near_face[i] + b.forward[i] * b.extents[2]);
    let radius = length(b.extents);
    let distance = length(std::array::from_fn(|i| shadow_center[i] - eye[i]));
    let biased = |bias: f32| {
        let mut constants = *c;
        constants[0][3] += bias;
        blam_sim::sky_atm::atmosphere::compute_scattering(&constants, eye, shadow_center).1
    };
    let (near, far) = (biased(-radius), biased(radius));
    let start = (distance - radius).max(0.0);
    let span = 1.0 / (distance + radius - start).max(0.0001);
    let scale: [f32; 3] = std::array::from_fn(|i| (far[i] - near[i]) * span);
    (scale, std::array::from_fn(|i| near[i] - scale[i] * start))
}

/// One caster's apply: its box and the shadow camera's matrix.
pub struct ShadowApplyMaterial {
    pub bounds: ShadowBox,
    shadow_view_proj: Mat4,
    targets: RigTargets,
    fog: Arc<ShadowApplyFog>,
    vertex: ShaderStage,
    fragment: ShaderStage,
}

impl ShadowApplyMaterial {
    pub fn new(bounds: ShadowBox, source: &Arc<str>, targets: &RigTargets, fog: &Arc<ShadowApplyFog>) -> Self {
        Self {
            bounds,
            shadow_view_proj: shadow_view(&bounds, SHADOW_RESOLUTION).view_projection(),
            targets: targets.clone(),
            fog: Arc::clone(fog),
            vertex: wgsl_stage("halo3 shadow apply", source, "vs_apply"),
            fragment: wgsl_stage("halo3 shadow apply", source, "fs_apply"),
        }
    }
}

impl MaterialPasses for ShadowApplyMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        // The stencil draw has no pixel shader (halo3_sapien 0x140829CB0).
        let (fragment, state) = match entry {
            SHADOW_APPLY => (Some(self.fragment.id()), shadow_apply_state(self.targets.lit.len())),
            VOLUME_STENCIL => (None, volume_stencil_state()),
            _ => return None,
        };
        Some(PassRef { vertex: self.vertex.id(), fragment, layout: position_layout().id(), interface: None, state })
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.fragment].into_iter().find(|s| s.id() == id).cloned()
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry != SHADOW_APPLY {
            return Vec::new();
        }
        let point = SamplerState::point_clamp();
        let normal = self.targets.normal.unwrap_or(self.targets.depth);
        vec![
            MaterialTexture::frame(self.targets.depth, point),
            MaterialTexture::frame(self.targets.object_shadow(), point),
            MaterialTexture::frame(normal, point),
        ]
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        let _ = entry;
        let inverse = invert4(&draw.view.view_projection()).unwrap_or(blam_sim::render::render_view::MAT4_IDENTITY);
        let b = &self.bounds;
        let v4 = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let mut values: Vec<f32> = mat4_floats(&inverse).chain(mat4_floats(&self.shadow_view_proj)).collect();
        for v in [v4(b.center, 1.0), v4(b.forward, b.extents[0]), v4(b.left, b.extents[1]), v4(b.up, b.extents[2])] {
            values.extend(v);
        }
        let ((scale, offset), exposure) = match self.fog.get() {
            Some((constants, exposure)) => (apply_inscatter(&constants, draw.view.position, b), exposure),
            None => (([0.0; 3], [0.0; 3]), [1.0; 4]),
        };
        let dark = if exposure[1] != 0.0 { 1.0 / exposure[1] } else { 1.0 };
        values.extend([if self.targets.normal.is_some() { 1.0 } else { 0.0 }, SHADOW_RESOLUTION as f32, dark, 0.0]);
        values.extend(v4(scale.map(|v| v * exposure[0]), 0.0));
        values.extend(v4(offset.map(|v| v * exposure[0]), 0.0));
        values.extend(v4(draw.view.forward, 0.0));
        block(&values)
    }
}

/// The frame targets the rig samples and adds. The rig's own come after
/// the frame's `base` targets: the object shadow map, the light shadow map
/// and the flare occlusion row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RigTargets {
    /// How many targets the frame has before the rig's.
    pub base: u32,
    pub depth: TargetRef,
    /// The albedo pass's targets (expensive lights read them); `None` reads
    /// white albedo and the light's own direction as the normal.
    pub albedo: Option<TargetRef>,
    pub normal: Option<TargetRef>,
    /// The lit targets shadows darken and lights add into (the main one,
    /// then the dark target); flares add into the first.
    pub lit: Vec<TargetRef>,
}

impl RigTargets {
    /// The Halo 3 level frame's (`level_frame::halo3_frame`: its fifteen
    /// own targets, `LAST_FRAME_TARGET` the last).
    pub fn halo3() -> Self {
        use crate::render::views::render_player_view::ALBEDO_TARGET;
        use crate::render::views::render_player_view::DARK_TARGET;
        use crate::render::views::render_player_view::LAST_FRAME_TARGET;
        use crate::render::views::render_player_view::NORMAL_TARGET;
        Self {
            base: LAST_FRAME_TARGET.index() - TargetRef::Frame(0).index() + 1,
            depth: TargetRef::Depth,
            albedo: Some(ALBEDO_TARGET),
            normal: Some(NORMAL_TARGET),
            lit: vec![TargetRef::Hdr, DARK_TARGET],
        }
    }

    pub fn object_shadow(&self) -> TargetRef {
        TargetRef::Frame(self.base)
    }

    pub fn light_shadow(&self) -> TargetRef {
        TargetRef::Frame(self.base + 1)
    }

    pub fn flare_occlusion(&self) -> TargetRef {
        TargetRef::Frame(self.base + 2)
    }

    /// The three targets, in their order.
    pub fn descs() -> Vec<TargetDesc> {
        let map = [SHADOW_RESOLUTION; 2];
        vec![
            TargetDesc { name: "halo3 object shadow", format: SHADOW_MAP_FORMAT, size: Some(map) },
            TargetDesc { name: "halo3 light shadow", format: SHADOW_MAP_FORMAT, size: Some(map) },
            TargetDesc { name: "halo3 flare occlusion", format: crate::render::render_lens_flares::RESOLVE_FORMAT, size: Some([crate::render::render_lens_flares::LEVEL_FLARES, 1]) },
        ]
    }
}

/// Counts of what the rig built.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RigStats {
    pub mirrored_instances: usize,
    pub mirrored_meshes: usize,
    /// Instances whose layout has no float position at location 0.
    pub unmirrored: usize,
    /// Opaque mirrored parts that cast through their material's own
    /// alpha-tested `shadow_generate` ([`OwnShadowGenerate`]).
    pub own_shadow_parts: usize,
    pub shadow_boxes: usize,
    pub light_volumes: usize,
    pub flares: usize,
}

/// What one frame asks of the rig.
pub struct RigFrame<'a> {
    pub objects: &'a Halo3LevelObjects,
    pub lights: &'a blam_sim::objects::lights::Halo3Lights,
    pub view: &'a View,
    pub shadows: &'a ShadowSettings,
    pub caps: &'a blam_sim::render::render_lights::LightCaps,
    pub flares: bool,
    /// The sky the view draws, whose flares draw with it.
    pub sky: Option<u16>,
}

/// One flare source's quads in a rig's layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlareQuad {
    /// Its instance (layer-local).
    pub instance: u32,
    /// Its place in the level's flare sources.
    pub source: u32,
    pub owner: blam_sim::render::render_lens_flares::FlareOwner,
    /// The object it goes with.
    pub object: Option<u32>,
}

/// Every GPU part of placements and lighting: caster mirrors, shadow
/// boxes, light volumes, flare quads.
pub struct Halo3LightingRig {
    pub targets: RigTargets,
    layer: Option<Halo3Layer>,
    /// Object index → its mirror instances (layer-local).
    object_mirrors: HashMap<u32, Vec<u32>>,
    /// Every mirror instance (layer-local), the original's sphere, and the
    /// object it is a part of.
    mirrors: Vec<(u32, BoundingSphere, Option<u32>)>,
    /// Object index → its box instance (layer-local).
    boxes: HashMap<u32, u32>,
    /// Light index → its volume instance (layer-local).
    pub light_volumes: HashMap<u32, u32>,
    /// The flares' quads, by source index.
    pub flare_quads: Vec<FlareQuad>,
    /// The view's fog every shadow apply reads.
    apply_fog: Arc<ShadowApplyFog>,
    /// The view's `ILLUM_EXPOSURE` every flare draw reads.
    pub flare_exposure: Arc<crate::render::render_lens_flares::FlareExposure>,
    pub stats: RigStats,
}

/// What an edit built again, for [`Halo3LightingRig::add_built`].
pub struct BuiltObjects<'a> {
    /// The objects, by their index in the level's table.
    pub objects: &'a [u32],
    /// Their new instances, a run per build.
    pub instances: &'a [std::ops::Range<u32>],
    /// The turning devices among them, by object index.
    pub devices: &'a crate::render::render_objects::DeviceAnimations,
    /// Where their lights and flares start in the tables.
    pub first_light: usize,
    pub first_flare: usize,
    /// Reads the flares' bitmaps.
    pub source: &'a blam_tags::tag_file_backends::TagSource,
}

/// The flare source a quad's pick names (`add_flare_quads`).
pub(crate) fn quad_source(instances: &[Instance], quad: u32) -> Option<usize> {
    match instances.get(quad as usize)?.pick.decode() {
        crate::render::render_picking::Picked::Other(_, source) => Some(source as usize),
        _ => None,
    }
}

/// The scene instances that cast: structure, instanced geometry, objects.
pub const CASTS: DrawableTags = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);

impl Halo3LightingRig {
    /// Build the rig over `scene` (with the structure, objects and other
    /// layers already in it). `source` reads the flares' bitmaps.
    pub fn new(
        scene: &Scene,
        objects: &Halo3LevelObjects,
        lights: &blam_sim::objects::lights::Halo3Lights,
        flares: &blam_sim::render::render_lens_flares::Halo3Flares,
        source: &blam_tags::tag_file_backends::TagSource,
        targets: RigTargets,
    ) -> Self {
        Self::with_devices(scene, objects, None, lights, flares, source, targets)
    }

    /// [`Self::new`] with the level's turning devices (`devices`, by object
    /// index): their casters are skinned by their pose each draw
    /// ([`PosedShadowGenerate`]). A mirror of an instance that moves
    /// ([`Scene::moving`]) moves with it (the layer's
    /// [`Halo3Layer::moving`]), so its shadow follows it.
    pub fn with_devices(
        scene: &Scene,
        objects: &Halo3LevelObjects,
        devices: Option<&crate::render::render_objects::DeviceAnimations>,
        lights: &blam_sim::objects::lights::Halo3Lights,
        flares: &blam_sim::render::render_lens_flares::Halo3Flares,
        source: &blam_tags::tag_file_backends::TagSource,
        targets: RigTargets,
    ) -> Self {
        let mut layer = Halo3Layer { name: "halo3 placements lighting", ..Halo3Layer::default() };
        let mut rig = Self::empty(targets, Arc::default(), Arc::default());
        rig.add_mirrors(&mut layer, scene, 0..scene.instances.len() as u32, devices);
        // `BABOON_SHADOWGEN_LIST=1`: the expensive lights that cast, and where.
        #[cfg(test)]
        if std::env::var_os("BABOON_SHADOWGEN_LIST").is_some() {
            for light in &lights.lights {
                if let Some(tag) = lights.tags.get(light.tag as usize).filter(|tag| tag.expensive() && tag.shadow_casting) {
                    let p = light.position;
                    println!("shadowgen light: {} at ({:.2}, {:.2}, {:.2}) forward {:?}", tag.path, p[0], p[1], p[2], light.forward);
                }
            }
        }
        rig.add_boxes(&mut layer, objects, 0..objects.objects.len() as u32);
        crate::render::render_lights::add_light_volumes(&mut rig, &mut layer, lights, 0);
        crate::render::render_lens_flares::add_flare_quads(&mut rig, &mut layer, flares, 0, lights, source);
        rig.layer = Some(layer);
        rig
    }

    /// A rig of nothing yet, whose shadow applies read `apply_fog` and whose
    /// flares `flare_exposure`.
    fn empty(targets: RigTargets, apply_fog: Arc<ShadowApplyFog>, flare_exposure: Arc<crate::render::render_lens_flares::FlareExposure>) -> Self {
        Self {
            targets,
            layer: None,
            object_mirrors: HashMap::new(),
            mirrors: Vec::new(),
            boxes: HashMap::new(),
            light_volumes: HashMap::new(),
            flare_quads: Vec::new(),
            apply_fog,
            flare_exposure,
            stats: RigStats::default(),
        }
    }

    /// The caster mirrors of `scene`'s `instances`, into `layer`.
    fn add_mirrors(&mut self, layer: &mut Halo3Layer, scene: &Scene, instances: std::ops::Range<u32>, devices: Option<&crate::render::render_objects::DeviceAnimations>) {
        // Caster mirrors: one depth material per layout, one mirror mesh
        // per caster mesh. A part whose material alpha-tests casts through
        // that material's own `shadow_generate` instead (entry 10, as
        // `c_object_renderer::render_shadows_generate` halo3.dll
        // 0x1802B485C and `c_structure_renderer::render_shadows_generate`
        // 0x180280054 draw every caster part): those parts go in a second
        // mirror mesh (the original's layout and streams, which their pass
        // reads) over the scene material, shared ([`OwnShadowGenerate`]).
        let mut own_materials: HashMap<(u32, VertexKind), u32> = HashMap::new();
        let mut casters = CasterMaterials::new(devices.cloned());
        let mut mirror_meshes: HashMap<(u32, VertexKind, bool), [Option<u32>; 2]> = HashMap::new();
        for index in instances {
            let Some(instance) = scene.instances.get(index as usize) else { continue };
            if !instance.tags.intersects(CASTS) || instance.tags.intersects(DrawableTags::SKY) {
                continue;
            }
            let Some(mesh) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
            let vertex = crate::render::render::vertex_kind(instance.tags);
            // Tests' before/after shots: `BABOON_SHADOWGEN_OFF=1` casts every
            // part through the shared depth-only caster, as before.
            #[cfg(test)]
            let off = std::env::var_os("BABOON_SHADOWGEN_OFF").is_some_and(|v| v == "1");
            #[cfg(not(test))]
            let off = false;
            let own = |part: &MeshPart| !off && scene.materials.get(part.material.0 as usize).is_some_and(|m| casts_own_shadow(&*m.passes, vertex));
            // `BABOON_SHADOWGEN_LIST=1`: each caster with an own-pass part, and where.
            #[cfg(test)]
            if std::env::var_os("BABOON_SHADOWGEN_LIST").is_some() && mesh.desc.parts.iter().any(|p| p.kind == PartKind::Opaque && own(p)) {
                let t = instance.transform;
                println!("shadowgen caster: tags {:?} pick {:?} at ({:.2}, {:.2}, {:.2})", instance.tags, instance.pick.decode(), t[9], t[10], t[11]);
            }
            // A turning device's shared parts cast posed (its own-pass parts
            // take its pose through their material's draw values).
            let posed = casters.posed(instance.pick);
            let meshes = *mirror_meshes.entry((instance.mesh.0, vertex, posed)).or_insert_with(|| {
                let desc = &mesh.desc;
                let opaque = || desc.parts.iter().filter(|p| p.kind == PartKind::Opaque);
                let shared_parts: Vec<&MeshPart> = opaque().filter(|p| !own(p)).collect();
                let own_parts: Vec<&MeshPart> = opaque().filter(|p| own(p)).collect();
                let shared = if shared_parts.is_empty() {
                    None
                } else {
                    let material = casters.material(&mut layer.materials, &desc.layout, posed);
                    material.map(|material| {
                        layer.meshes.push(MeshEntry {
                            desc: MeshDesc {
                                layout: desc.layout.clone(),
                                vertices: desc.vertices.clone(),
                                indices: desc.indices.clone(),
                                parts: shared_parts.iter().map(|p| MeshPart { material: MaterialId(material), sort: None, ..(*p).clone() }).collect(),
                                streams: Vec::new(),
                                bounds: desc.bounds,
                            },
                        });
                        (layer.meshes.len() - 1) as u32
                    })
                };
                let own = (!own_parts.is_empty()).then(|| {
                    let parts = own_parts
                        .iter()
                        .map(|p| {
                            let material = *own_materials.entry((p.material.0, vertex)).or_insert_with(|| {
                                let inner = Arc::clone(&scene.materials[p.material.0 as usize].passes);
                                layer.materials.push(MaterialEntry { passes: Arc::new(OwnShadowGenerate { inner, vertex }) });
                                (layer.materials.len() - 1) as u32
                            });
                            MeshPart { material: MaterialId(material), sort: None, ..(*p).clone() }
                        })
                        .collect::<Vec<_>>();
                    self.stats.own_shadow_parts += parts.len();
                    layer.meshes.push(MeshEntry {
                        desc: MeshDesc {
                            layout: desc.layout.clone(),
                            vertices: desc.vertices.clone(),
                            indices: desc.indices.clone(),
                            parts,
                            streams: desc.streams.clone(),
                            bounds: desc.bounds,
                        },
                    });
                    (layer.meshes.len() - 1) as u32
                });
                [shared, own]
            });
            if meshes.iter().all(Option::is_none) {
                // No opaque part, or none the layout's position can draw.
                if casters.refused(&mesh.desc.layout) {
                    self.stats.unmirrored += 1;
                }
                continue;
            }
            self.stats.mirrored_instances += 1;
            let sphere = instance_sphere(scene, index).unwrap_or_default();
            let object = match instance.pick.decode() {
                crate::render::render_picking::Picked::Object(object) if instance.tags.intersects(DrawableTags::OBJECT) => Some(object),
                _ => None,
            };
            for local_mesh in meshes.into_iter().flatten() {
                let local = layer.instances.len() as u32;
                layer.instances.push(Instance {
                    mesh: MeshId(local_mesh),
                    transform: instance.transform,
                    lighting: InstanceLighting::None,
                    cubemap: None,
                    fade: FadeRange::default(),
                    cluster: instance.cluster,
                    tags: SHADOW_CASTER,
                    pick: instance.pick,
                });
                self.mirrors.push((local, sphere, object));
                if let Some(motion) = scene.moving.get(&index) {
                    layer.moving.insert(local, Arc::clone(motion));
                }
                if let Some(object) = object {
                    self.object_mirrors.entry(object).or_default().push(local);
                }
            }
        }
        self.stats.mirrored_meshes = mirror_meshes.len();
    }

    /// A shadow box per object of `indices` that may cast, into `layer` (its
    /// box is fixed until an edit moves it: its lighting does not move).
    fn add_boxes(&mut self, layer: &mut Halo3Layer, objects: &Halo3LevelObjects, indices: impl IntoIterator<Item = u32>) {
        let apply_source: Arc<str> = Arc::from(shadow_apply_source(self.targets.lit.len()));
        let prism = prism_mesh(MaterialId(0));
        for index in indices {
            let Some(object) = objects.objects.get(index as usize) else { continue };
            if !object.casts_shadow || object.parent.is_some() || object.model.is_none() {
                continue;
            }
            let bounds = caster_box(objects, index as usize);
            layer.materials.push(self.box_material(bounds, &apply_source));
            let material = MaterialId((layer.materials.len() - 1) as u32);
            let mut desc = prism.clone();
            desc.parts[0].material = material;
            layer.meshes.push(MeshEntry { desc });
            let local = layer.instances.len() as u32;
            layer.instances.push(Instance {
                mesh: MeshId((layer.meshes.len() - 1) as u32),
                transform: box_transform(&bounds),
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: object.cluster,
                tags: SHADOW_VOLUME,
                pick: PickId::new(11, index),
            });
            self.boxes.insert(index, local);
        }
        self.stats.shadow_boxes = self.boxes.len();
    }

    /// The apply of a caster's box `bounds`.
    fn box_material(&self, bounds: ShadowBox, apply_source: &Arc<str>) -> MaterialEntry {
        MaterialEntry { passes: Arc::new(ShadowApplyMaterial::new(bounds, apply_source, &self.targets, &self.apply_fog)) }
    }

    /// This rig after an edit of the level's objects: `objects`, `lights`
    /// and `flares` are the level's tables with `edits` in them, and what
    /// `scene` (the edited scene, this rig's layer from `base`) holds for the
    /// edited objects is set to them. A caster's mirrors move with the
    /// object's own instances (they carry its pick); their spheres, the
    /// object's shadow box, its lights' volumes and its flares' quads move
    /// here. What an object that is gone had draws no more.
    pub fn edited(
        &self,
        scene: &mut Scene,
        base: u32,
        edits: &ObjectEdits,
        objects: &Halo3LevelObjects,
        lights: &blam_sim::objects::lights::Halo3Lights,
        flares: &blam_sim::render::render_lens_flares::Halo3Flares,
    ) -> Self {
        let mut rig = Self {
            object_mirrors: self.object_mirrors.clone(),
            mirrors: self.mirrors.clone(),
            boxes: self.boxes.clone(),
            light_volumes: self.light_volumes.clone(),
            stats: self.stats.clone(),
            ..Self::empty(self.targets.clone(), Arc::clone(&self.apply_fog), Arc::clone(&self.flare_exposure))
        };
        rig.mirrors.retain_mut(|(_, sphere, object)| match edits.of(*object) {
            Some(ObjectEdit::Moved(by)) => {
                *sphere = by.sphere(sphere);
                true
            }
            Some(ObjectEdit::Gone) => false,
            None => true,
        });
        rig.object_mirrors.retain(|&object, _| !edits.gone(Some(object)));
        rig.place_boxes(scene, base, objects, objects.edited_roots(edits).into_iter());
        let light_source: Arc<str> = Arc::from(crate::render::render_lights::light_apply_source());
        for (&light, &local) in &self.light_volumes {
            let owner = lights.lights.get(light as usize).and_then(|light| light.source.owner_object());
            if edits.moved(owner).is_some()
                && let Some((material, transform)) = crate::render::render_lights::light_volume(lights, light as usize, &self.targets, &light_source)
            {
                scene.set_volume(base + local, transform, material);
            }
        }
        for &quad in &self.flare_quads {
            match edits.of(quad.object) {
                Some(ObjectEdit::Gone) => continue,
                Some(ObjectEdit::Moved(by)) => {
                    let instance = base + quad.instance;
                    if let (Some(source), Some(instance)) = (flares.sources.get(quad.source as usize), scene.instances.get_mut(instance as usize)) {
                        instance.transform = crate::render::render_lens_flares::flare_transform(source);
                    }
                    // A projectile's flare rides its flight.
                    scene.carry_motion(instance, &by.0);
                }
                None => {}
            }
            rig.flare_quads.push(quad);
        }
        rig
    }

    /// Set the boxes of the casters `indices` to where `objects` has them.
    fn place_boxes(&self, scene: &mut Scene, base: u32, objects: &Halo3LevelObjects, indices: impl Iterator<Item = u32>) {
        let source: Arc<str> = Arc::from(shadow_apply_source(self.targets.lit.len()));
        for index in indices {
            let Some(&local) = self.boxes.get(&index) else { continue };
            let bounds = caster_box(objects, index as usize);
            scene.set_volume(base + local, box_transform(&bounds), self.box_material(bounds, &source));
        }
    }

    /// Add what the objects an edit built again (`built`) hang from the
    /// rig: their new instances' caster mirrors, their shadow boxes, and the
    /// lights and flares `lights` and `flares` list past the loaded ones.
    /// It goes at the end of `scene`.
    pub fn add_built(&mut self, scene: &mut Scene, base: u32, built: &BuiltObjects<'_>, objects: &Halo3LevelObjects, lights: &blam_sim::objects::lights::Halo3Lights, flares: &blam_sim::render::render_lens_flares::Halo3Flares) {
        let mut layer = Halo3Layer::default();
        let mut added = Self::empty(self.targets.clone(), Arc::clone(&self.apply_fog), Arc::clone(&self.flare_exposure));
        for instances in built.instances {
            added.add_mirrors(&mut layer, scene, instances.clone(), Some(built.devices));
        }
        // An object the rig has a box for keeps it, at its new place.
        let (kept, new): (Vec<u32>, Vec<u32>) = built.objects.iter().copied().partition(|object| self.boxes.contains_key(object));
        self.place_boxes(scene, base, objects, kept.into_iter());
        added.add_boxes(&mut layer, objects, new);
        crate::render::render_lights::add_light_volumes(&mut added, &mut layer, lights, built.first_light);
        crate::render::render_lens_flares::add_flare_quads(&mut added, &mut layer, flares, built.first_flare, lights, built.source);
        let start = scene.instances.len() as u32;
        replace_instances(scene, &[], SceneParts { meshes: layer.meshes, materials: layer.materials, instances: layer.instances, moving: layer.moving });
        let at = |local: u32| start - base + local;
        for (object, mirrors) in added.object_mirrors {
            self.object_mirrors.insert(object, mirrors.into_iter().map(at).collect());
        }
        self.mirrors.extend(added.mirrors.into_iter().map(|(local, sphere, object)| (at(local), sphere, object)));
        self.boxes.extend(added.boxes.into_iter().map(|(object, local)| (object, at(local))));
        self.light_volumes.extend(added.light_volumes.into_iter().map(|(light, local)| (light, at(local))));
        self.flare_quads.extend(added.flare_quads.into_iter().map(|quad| FlareQuad { instance: at(quad.instance), ..quad }));
    }

    /// The view's atmosphere constants and `g_exposure`, which every shadow
    /// apply's inscatter reads ([`apply_inscatter`]) until the next view.
    pub fn set_view_fog(&self, atmosphere: AtmosphereConstants, exposure: [f32; 4]) {
        if let Ok(mut fog) = self.apply_fog.0.write() {
            *fog = Some((atmosphere, exposure));
        }
    }

    /// The layer to add to the level once (`Halo3Scene::add_layer`). Its
    /// instances' scene indices start at the scene's instance count before
    /// the add: pass that as `instance_base` to [`Self::frame_stages`].
    pub fn take_layer(&mut self) -> Halo3Layer {
        self.layer.take().unwrap_or_default()
    }

    /// Append the rig's targets to `frame` (built by `halo3_frame`, before
    /// any other target is added): an error, and nothing appended, if the
    /// frame does not have exactly `base` targets.
    #[cfg(test)]
    pub fn append_targets(&self, frame: &mut FrameDesc) -> Result<(), String> {
        if frame.targets.len() != self.targets.base as usize {
            return Err(format!("the frame has {} targets; the rig was built for {}", frame.targets.len(), self.targets.base));
        }
        frame.targets.extend(RigTargets::descs());
        Ok(())
    }

    /// This frame's stages, each at its slot of the level frame: per caster
    /// a generate and an apply stage (slot `Shadows`), per expensive light a
    /// generate (if it casts) and an apply stage (`Lights`), and the flare
    /// resolve and draw (`AfterTransparents`).
    pub fn frame_stages(&self, instance_base: u32, frame: &RigFrame<'_>) -> Vec<(Halo3Slot, StageDesc)> {
        let mut out = Vec::new();
        let shadow = halo3_shadow_casters(frame.objects, frame.view, frame.shadows);
        let hidden = frame.objects.hidden.current();
        for caster in &shadow.casters {
            let Some(&box_instance) = self.boxes.get(&caster.object) else { continue };
            let family: Vec<(u32, f32)> = frame
                .objects
                .objects
                .iter()
                .enumerate()
                .filter(|&(i, o)| o.root == caster.object && !hidden.contains(&(i as u32)))
                .flat_map(|(i, _)| self.object_mirrors.get(&(i as u32)).into_iter().flatten())
                .map(|&local| (instance_base + local, 1.0))
                .collect();
            out.push((Halo3Slot::Shadows, self.generate_stage("halo3 shadow generate", self.targets.object_shadow(), caster.view, family, caster.map_side)));
            let fade = (caster.map_side * 256 + u32::from(caster.alpha)) as f32;
            out.push((Halo3Slot::Shadows, self.volume_stage("halo3 shadow apply", (SHADOW_VOLUME, SHADOW_APPLY), frame.view, vec![(instance_base + box_instance, fade)], self.targets.lit.clone())));
        }
        out.extend(crate::render::render_lights::light_stages(self, instance_base, frame));
        if frame.flares {
            out.extend(crate::render::render_lens_flares::flare_stages(self, instance_base, frame.view, self.shown_flare_quads(&hidden, frame.sky)));
        }
        out
    }

    /// The flares whose object is not in `hidden`, a sky's only when it is
    /// `sky`, the view's.
    pub fn shown_flare_quads<'a>(&'a self, hidden: &'a HashSet<u32>, sky: Option<u16>) -> impl Iterator<Item = FlareQuad> + 'a {
        self.flare_quads.iter().copied().filter(move |quad| quad.object.is_none_or(|object| !hidden.contains(&object)) && quad.owner.shown_under(sky))
    }

    /// A depth-only stage into `target`, from `view`, drawing `visible`
    /// mirrors into a `side × side` viewport after clearing the target.
    pub fn generate_stage(&self, name: &'static str, target: TargetRef, mut view: View, visible: Vec<(u32, f32)>, side: u32) -> StageDesc {
        view.size = [side, side];
        StageDesc {
            name,
            kind: StageKind::Draw,
            targets: TargetSet { color: Vec::new(), depth: Some(target), inputs: Vec::new() },
            clear: Some(ClearValues { color: None, depth: Some(DEPTH_CLEAR), stencil: None }),
            select: Select { tags: SHADOW_CASTER, pass: PassFilter::Opaque },
            entry: SHADOW_GENERATE,
            order: DrawOrder::StateSorted,
            view: Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: Some([0, 0, side, side]) })),
            ..StageDesc::default()
        }
    }

    /// A stage drawing the rig's own volumes (`visible`, with their fades)
    /// from the frame's view into `color`.
    pub fn volume_stage(&self, name: &'static str, select: (DrawableTags, EntryName), view: &View, visible: Vec<(u32, f32)>, color: Vec<TargetRef>) -> StageDesc {
        let (tags, entry) = select;
        StageDesc {
            name,
            kind: StageKind::Draw,
            targets: TargetSet { color, depth: None, inputs: Vec::new() },
            select: Select { tags, pass: PassFilter::All },
            entry,
            order: DrawOrder::StateSorted,
            view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: visible, objects: Vec::new() }), viewport: None })),
            ..StageDesc::default()
        }
    }

    /// The shadow and light stages a level's loading card asks for, wherever
    /// its casters and lights are: every caster material in each map, then
    /// one box and one light volume (all boxes draw with one shader, and so
    /// do all volumes); and the flares of every sky, since the frame's own
    /// stages list only those of the sky its view draws.
    pub(crate) fn warm_stages(&self, scene: &Scene, instance_base: u32, view: &View) -> Vec<StageDesc> {
        use crate::render::render_lights::{LIGHT_APPLY, LIGHT_VOLUME};
        let mirrors = self.mirrors.iter().map(|&(local, ..)| instance_base + local);
        let casters: Vec<(u32, f32)> = scene.one_per_material(mirrors, |_| ()).into_iter().map(|index| (index, 1.0)).collect();
        let first = |instances: &HashMap<u32, u32>| instances.values().min().map(|&local| vec![(instance_base + local, 1.0)]);
        let mut stages = Vec::new();
        if let Some(shadow_box) = first(&self.boxes) {
            stages.push(self.generate_stage("halo3 shadow generate", self.targets.object_shadow(), *view, casters.clone(), SHADOW_RESOLUTION));
            stages.push(self.volume_stage("halo3 shadow apply", (SHADOW_VOLUME, SHADOW_APPLY), view, shadow_box, self.targets.lit.clone()));
        }
        if let Some(volume) = first(&self.light_volumes) {
            stages.push(self.generate_stage("halo3 light shadow", self.targets.light_shadow(), *view, casters, SHADOW_RESOLUTION));
            stages.push(self.volume_stage("halo3 light apply", (LIGHT_VOLUME, LIGHT_APPLY), view, volume, self.targets.lit.clone()));
        }
        stages.extend(crate::render::render_lens_flares::sky_flare_stages(self, instance_base, view).into_iter().map(|(_, stage)| stage));
        stages
    }

    /// Every mirror whose original's sphere meets `planes` and whose object
    /// is not in `hidden`, layer-local.
    pub fn mirrors_in(&self, planes: &[blam_tags::math::real_math::Plane], hidden: &HashSet<u32>) -> Vec<u32> {
        self.mirrors
            .iter()
            .filter(|(_, sphere, object)| object.is_none_or(|object| !hidden.contains(&object)) && sphere_test(planes, sphere) != SphereTest::Outside)
            .map(|&(local, ..)| local)
            .collect()
    }
}

/// The box as an instance transform: box-local `[-1, 1]` per axis onto the
/// box.
pub fn box_transform(b: &ShadowBox) -> [f32; 12] {
    let s = |v: [f32; 3], k: f32| v.map(|x| x * k);
    let (f, l, u) = (s(b.forward, b.extents[0]), s(b.left, b.extents[1]), s(b.up, b.extents[2]));
    [f[0], f[1], f[2], l[0], l[1], l[2], u[0], u[1], u[2], b.center[0], b.center[1], b.center[2]]
}

#[cfg(test)]
pub(crate) mod tests_shadows {
    use super::*;
    use crate::render::render_visibility_publish::HidingProbe;
    use blam_sim::render::render_lightmap_shadows::shadow_box;
    use blam_sim::visibility::hidden_objects::HiddenObjects;

    /// The apply's inscatter (`submit_visibility_and_render`): a line in
    /// view depth from `compute_scattering` at the box's near distance to
    /// its far one, nothing without fog. Thicker fog further away; the line
    /// passes through both ends.
    #[test]
    fn the_apply_inscatter_runs_from_the_boxs_near_to_its_far_scattering() {
        let b = shadow_box([20.0, 0.0, 1.0], [0.0, 0.0, -1.0], 1.0, 1.0);
        let eye = [0.0, 0.0, 2.0];
        assert_eq!(apply_inscatter(&blam_sim::sky_atm::atmosphere::DISABLED, eye, &b), ([0.0; 3], [0.0; 3]), "the control: unfogged");
        let mut c: AtmosphereConstants = [[0.0; 4]; 7];
        c[0] = [0.0, 0.0, -1.0, 0.0];
        c[1] = [2.0, 1.0, 0.5, 1000.0];
        c[2] = [0.02, 0.02, 0.02, 1.0];
        c[3] = [0.01, 0.01, 0.01, -100.0];
        c[4] = [0.3, 0.3, 0.3, 50.0];
        c[5] = [0.2, 0.2, 0.2, 50.0];
        let (scale, offset) = apply_inscatter(&c, eye, &b);
        let near_face: [f32; 3] = std::array::from_fn(|i| b.center[i] - b.forward[i] * b.extents[0]);
        let center: [f32; 3] = std::array::from_fn(|i| near_face[i] + b.forward[i] * b.extents[2]);
        let (r, d) = (length(b.extents), length(std::array::from_fn(|i| center[i] - eye[i])));
        let at = |bias: f32| {
            let mut k = c;
            k[0][3] += bias;
            blam_sim::sky_atm::atmosphere::compute_scattering(&k, eye, center).1
        };
        for (t, want) in [(d - r, at(-r)), (d + r, at(r))] {
            for i in 0..3 {
                assert!((t * scale[i] + offset[i] - want[i]).abs() < 1e-4, "{t}: {scale:?} {offset:?} vs {want:?}");
            }
        }
        assert!(scale.iter().all(|&v| v > 0.0), "more inscatter further in: {scale:?}");
    }

    /// The collection keeps a caster only through a walked cluster that
    /// lists it and sees its sphere or 3× sphere: listed nowhere the walk
    /// reached, it casts no shadow; the casters then follow the collection.
    #[test]
    fn a_caster_the_walk_does_not_reach_is_not_collected() {
        let objects = cube_object(10.0);
        let sphere = objects.objects[0].sphere;
        let region = [RegionCluster { cluster: (0, 1), ..RegionCluster::default() }];
        assert_eq!(halo3_shadow_collection(&objects, &region, &|_| Some((sphere, vec![(0, 1)]))), vec![0], "listed in a walked cluster seen whole");
        assert!(halo3_shadow_collection(&objects, &region, &|_| Some((sphere, vec![(0, 2)]))).is_empty(), "listed only in a cluster the walk left out");
        // A volume that sees neither sphere: everything 100 m past x = −100.
        let far = ClusterVolume { planes: vec![[-1.0, 0.0, 0.0, -100.0]] };
        let unseen = [RegionCluster { cluster: (0, 1), volumes: vec![far], ..RegionCluster::default() }];
        assert!(halo3_shadow_collection(&objects, &unseen, &|_| Some((sphere, vec![(0, 1)]))).is_empty(), "outside its cluster's volumes");
        let view = gate_view();
        let all = halo3_shadow_casters(&objects, &view, &ShadowSettings::default());
        assert_eq!(all.casters.len(), 1, "the control: without a collection the cube casts");
        let none = ShadowSettings { collected: Some(Arc::from(Vec::new())), ..ShadowSettings::default() };
        assert!(halo3_shadow_casters(&objects, &view, &none).casters.is_empty(), "not collected, no caster");
    }

    /// An object whose fade byte is zero is not drawn, so it casts nothing,
    /// however little its alpha is above zero.
    #[test]
    fn a_caster_goes_with_its_objects_fade_byte() {
        use blam_sim::render::render_objects::mcc_object_fade;
        use blam_sim::visibility::visibility_collection::center_lod_distance;

        let mut objects = cube_object(10.0);
        let view = gate_view();
        let sphere = objects.objects[0].sphere;
        let distance = center_lod_distance(&view, sphere.center);
        for (byte, casters) in [(0.5, 0), (1.5, 1), (128.0, 1)] {
            // Fades from the eye, so as to have this alpha where it stands.
            objects.objects[0].fade = mcc_object_fade(0.0, distance / (1.0 - byte / 255.0), 1.0, &sphere);
            assert_eq!(halo3_shadow_casters(&objects, &view, &ShadowSettings::default()).casters.len(), casters, "alpha {byte}/255");
        }
    }

    /// A shadow fades by the distance the camera's field of view scales, as
    /// its object does: one that shows from where the camera stands is gone
    /// from the same place in a wider view.
    #[test]
    fn a_wider_view_fades_a_shadow_sooner() {
        let objects = cube_object(0.0);
        let casters = |fov_y: f32| halo3_shadow_casters(&objects, &gate_view_tall(fov_y), &ShadowSettings::default()).casters.len();
        assert_eq!((casters(1.0), casters(1.5)), (1, 0));
    }

    // ------------------------------------------------------------------
    // Round 2: the rig's shaders and stages

    fn validate(label: &str, source: &str) {
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label}: {e:?}"));
    }

    #[test]
    fn every_rig_shader_validates_in_naga() {
        validate("generate f32x3", &generate_source(VertexFormat::Float32x3).unwrap());
        validate("generate f32x4", &generate_source(VertexFormat::Float32x4).unwrap());
        validate("posed generate f32x3", &posed_generate_source(VertexFormat::Float32x3).unwrap());
        validate("posed generate f32x4", &posed_generate_source(VertexFormat::Float32x4).unwrap());
        assert!(generate_source(VertexFormat::Snorm16x4).is_none(), "a packed position has no caster pass");
        validate("apply, one target", &shadow_apply_source(1));
        validate("apply, two targets", &shadow_apply_source(2));
        validate("light", &crate::render::render_lights::light_apply_source());
        validate("flare resolve", &crate::render::render_lens_flares::flare_resolve_source());
    }

    /// GEARPOSE: a two-node fan whose blade (node 1) turns a quarter turn a
    /// frame over five frames, at one turn a second.
    fn turning_fan() -> Arc<blam_sim::devices::devices::DeviceAnimation> {
        use blam_sim::models::render_model_markers::RenderModelPreviewNode;
        use blam_sim::animations::animation_pose::PreviewNodeTransform;
        let identity = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
        let node = |name: &str, parent: i16| RenderModelPreviewNode { name: name.to_owned(), parent, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: [0.0; 3], inverse_bind: identity };
        let turn = |k: f32| {
            let half = k * std::f32::consts::FRAC_PI_4;
            PreviewNodeTransform { rotation: [0.0, 0.0, half.sin(), half.cos()], translation: [0.0; 3], scale: 1.0 }
        };
        let frames: Vec<Vec<PreviewNodeTransform>> = (0..5).map(|f| vec![turn(0.0), turn(f as f32)]).collect();
        let names = vec!["fan_cage".to_owned(), "fan".to_owned()];
        Arc::new(blam_sim::devices::devices::DeviceAnimation::new(&[node("fan_cage", -1), node("fan", 0)], &names, &frames, 0.0, 1.0))
    }

    /// The ground and the cube, the cube's mesh on the objects' skinned
    /// layout (its bytes unread here), with a second still cube (object 1)
    /// beside it.
    fn skinned_scene() -> Scene {
        let mut scene = scenes::ground_and_cube();
        let layout = crate::rasterizer::rasterizer_vertex_definitions::skinned_layout();
        let cube = &mut scene.meshes[1].desc;
        cube.vertices = Arc::from(vec![0u8; 24 * layout.stride as usize]);
        cube.layout = layout;
        let beside = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 3.0, 0.0, 1.0];
        let still = Instance { pick: PickId::object(1), transform: beside, ..scene.instances[1].clone() };
        scene.instances.push(still);
        scene
    }

    /// The rig's mirrors over `scene` (`devices`), added to a level scene:
    /// the scene and each mirror (scene index) by the pick it copies.
    fn mirrored(scene: Scene, devices: Option<&crate::render::render_objects::DeviceAnimations>) -> (Scene, HashMap<PickId, u32>) {
        let objects = Halo3LevelObjects::default();
        let (lights, flares) = (Default::default(), Default::default());
        let mut rig = Halo3LightingRig::with_devices(&scene, &objects, devices, &lights, &flares, &missing_source(), gate_targets());
        let mut level = crate::render::views::render_player_view::Halo3Scene { scene, ..Default::default() };
        let base = level.scene.instances.len();
        level.add_layer(rig.take_layer());
        let mirrors = (base..level.scene.instances.len())
            .filter(|&i| level.scene.instances[i].tags == SHADOW_CASTER)
            .map(|i| (level.scene.instances[i].pick, i as u32))
            .collect();
        (level.scene, mirrors)
    }

    /// The generate uniforms of mirror `instance`'s first part at scene
    /// time `time`.
    fn generate_uniforms(scene: &mut Scene, instance: u32, time: f32) -> Vec<u8> {
        scene.constants.view.time = time;
        let view = gate_view();
        let mesh = scene.instances[instance as usize].mesh;
        let material = Arc::clone(&scene.materials[scene.meshes[mesh.0 as usize].desc.parts[0].material.0 as usize].passes);
        let pass = material.pass(SHADOW_GENERATE, VertexKind::Skinned).expect("a generate pass");
        let draw = DrawContext { stage: "test", view: &view, scene: &*scene, instance, instances: &[instance], mesh, part: 0, pass: &pass };
        material.draw_uniforms(SHADOW_GENERATE, &draw)
    }

    /// GEARPOSE: a turning gear's caster is skinned by its pose at the
    /// view's time: its generate rows differ between 0 s and 0.3 s, and its
    /// draws do not merge. Controls: the still object beside it (no
    /// animation) keeps the shared position-only caster, whose uniforms are
    /// the same (none) at both times; with no devices the gear's caster is
    /// the still one too.
    #[test]
    fn a_turning_gears_caster_follows_its_pose() {
        let devices: crate::render::render_objects::DeviceAnimations = Arc::from(vec![Some(turning_fan()), None]);
        let (mut scene, mirrors) = mirrored(skinned_scene(), Some(&devices));
        let (gear, still) = (mirrors[&PickId::object(0)], mirrors[&PickId::object(1)]);
        let (early, late) = (generate_uniforms(&mut scene, gear, 0.0), generate_uniforms(&mut scene, gear, 0.3));
        assert_eq!(early.len(), POSED_CASTER_NODES * 3 * 16, "the node rows");
        assert_ne!(early, late, "the gear's caster turns");
        let gear_material = &scene.materials[scene.meshes[scene.instances[gear as usize].mesh.0 as usize].desc.parts[0].material.0 as usize];
        assert!(!gear_material.passes.merges_instances(SHADOW_GENERATE), "each gear draws its own rows");
        // Node 1 at 0.3 s: frame 1.2 of 4, about a quarter turn, x onto y.
        let float = |bytes: &[u8], i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert!((float(&early, 12) - 1.0).abs() < 1e-5 && float(&late, 12) < 0.3, "row 3 x: {} → {}", float(&early, 12), float(&late, 12));
        let (a, b) = (generate_uniforms(&mut scene, still, 0.0), generate_uniforms(&mut scene, still, 0.3));
        assert!(a.is_empty() && a == b, "control: the still object's caster is unchanged");
        let (mut plain, plain_mirrors) = mirrored(skinned_scene(), None);
        let gear = plain_mirrors[&PickId::object(0)];
        assert!(generate_uniforms(&mut plain, gear, 0.3).is_empty(), "control: no devices, no pose");
    }

    /// GEARPOSE: a mirror of an instance that moves ([`Scene::moving`])
    /// moves with it: its placement this frame is the motion's. Control: the
    /// still object's mirror stays at its own placement.
    #[test]
    fn a_moving_casters_mirror_moves_with_it() {
        struct Rising;
        impl crate::render::render_scene::InstanceMotion for Rising {
            fn transform_at(&self, time: f32) -> Option<[f32; 12]> {
                Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 + time])
            }
        }
        let mut scene = skinned_scene();
        scene.moving.insert(1, Arc::new(Rising));
        let (mut scene, mirrors) = mirrored(scene, None);
        let (moving, still) = (mirrors[&PickId::object(0)], mirrors[&PickId::object(1)]);
        scene.constants.view.time = 2.0;
        assert_eq!(scene.instance_now(moving).expect("placed").transform[11], 3.0, "the mirror rose with its caster");
        assert_eq!(scene.placed(1), scene.placed(moving), "the mirror is where its caster is");
        assert_eq!(scene.placed(still), Some(scene.instances[2].transform), "control: a still caster's mirror stays");
        // Reach and Halo 4 push their mirrors into the scene: the same rule.
        let mut direct = skinned_scene();
        direct.moving.insert(1, Arc::new(Rising));
        direct.instances.push(direct.instances[1].clone());
        follow_moving(&mut direct, 1);
        direct.instances.push(direct.instances[2].clone());
        follow_moving(&mut direct, 2);
        direct.constants.view.time = 2.0;
        assert_eq!(direct.placed(3).map(|t| t[11]), Some(3.0));
        assert!(!direct.moving.contains_key(&4), "control: a still caster's mirror does not move");
    }

    #[test]
    fn matrices_invert_and_volumes_face_out() {
        let camera = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 1.0, y: -4.0, z: 3.0 },
            yaw: 1.2,
            pitch: -0.5,
            fov_y: 1.0,
            speed: 1.0,
        };
        let vp = camera.view([320, 200]).view_projection();
        let inverse = invert4(&vp).expect("invertible");
        let id = blam_sim::render::render_view::mat_mul(&vp, &inverse);
        for (c, column) in id.iter().enumerate() {
            for (r, v) in column.iter().enumerate() {
                assert!((v - if c == r { 1.0 } else { 0.0 }).abs() < 1e-3, "{id:?}");
            }
        }
        assert!(invert4(&[[0.0; 4]; 4]).is_none());
        // Every face of the prism and the cube points away from its centre.
        for desc in [prism_mesh(MaterialId(0)), crate::render::render_lights::cube_mesh(MaterialId(0))] {
            let p = |i: u32| -> [f32; 3] {
                let at = i as usize * 12;
                std::array::from_fn(|k| f32::from_le_bytes(desc.vertices[at + k * 4..at + k * 4 + 4].try_into().unwrap()))
            };
            let count = desc.vertices.len() / 12;
            let center = (0..count as u32).fold([0.0; 3], |a, i| std::array::from_fn(|k| a[k] + p(i)[k] / count as f32));
            for t in desc.indices.chunks(3) {
                let [a, b, c] = [p(t[0]), p(t[1]), p(t[2])];
                let n = cross(std::array::from_fn(|k| b[k] - a[k]), std::array::from_fn(|k| c[k] - a[k]));
                let mid: [f32; 3] = std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0 - center[k]);
                assert!(dot(n, mid) >= 0.0, "an inward face");
            }
        }
        // The box transform puts the unit corners on the box.
        let b = shadow_box([1.0, 2.0, 3.0], [0.0, 0.0, -1.0], 2.0, 1.0);
        let t = box_transform(&b);
        let corner = blam_tags::math::matrix_math::transform_point(&t, [1.0, 1.0, 1.0]);
        assert!((0..3).all(|k| (corner[k] - b.world([1.0, 1.0, 1.0])[k]).abs() < 1e-5));
        assert_eq!(RigTargets::halo3().base, 15, "after the level frame's fifteen targets");
        assert_eq!(RigTargets::halo3().flare_occlusion(), TargetRef::Frame(17));
    }

    // A ground plane and a unit cube over it, a white plain material.
    mod scenes {
        use std::sync::Arc;

        use blam_tags::math::real_math::Aabb;
        use crate::render::render_instance::DrawableTags;
        use blam_sim::visibility::visibility_collection::FadeRange;
        use crate::render::render_instance::Instance;
        use crate::render::render_instance::InstanceLighting;
        use crate::render_methods::render_method_submit::MaterialEntry;
        use crate::render_methods::render_method_submit::MaterialId;
        use crate::render::render_mesh::MeshDesc;
        use crate::render::render_mesh::MeshEntry;
        use crate::render::render_mesh::MeshId;
        use crate::render::render_mesh::MeshPart;
        use crate::render::render_mesh::PartKind;
        use crate::render::render_instance::PickId;
        use crate::render::render_scene::Scene;
        use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
        use crate::render::render_plain::PlainMaterial;

        fn mesh(quads: &[([f32; 3], [[f32; 3]; 4])]) -> MeshDesc {
            let mut vertices = Vec::new();
            let mut indices = Vec::new();
            let mut points = Vec::new();
            for (n, corners) in quads {
                let base = (vertices.len() / 32) as u32;
                for c in corners {
                    for v in c.iter().chain(n.iter()).chain([0.0f32, 0.0].iter()) {
                        vertices.extend_from_slice(&v.to_le_bytes());
                    }
                    points.push(*c);
                }
                indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
            }
            let count = indices.len() as u32;
            MeshDesc {
                layout: VertexLayout::plain(),
                vertices: Arc::from(vertices),
                indices: Arc::from(indices),
                parts: vec![MeshPart { index_start: 0, index_count: count, material: MaterialId(0), kind: PartKind::Opaque, sort: None }],
                streams: Vec::new(),
                bounds: Aabb::from_points(points),
            }
        }

        /// Ground at z = 0 (instance 0, structure) and a unit cube centred at
        /// (0, 0, 1) (instance 1, object 0).
        pub fn ground_and_cube() -> Scene {
            let s = 10.0;
            let ground = mesh(&[([0.0, 0.0, 1.0], [[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]])]);
            let h = 0.5;
            let faces = [
                ([1.0, 0.0, 0.0], [[h, -h, -h], [h, h, -h], [h, h, h], [h, -h, h]]),
                ([-1.0, 0.0, 0.0], [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]]),
                ([0.0, 1.0, 0.0], [[-h, h, -h], [-h, h, h], [h, h, h], [h, h, -h]]),
                ([0.0, -1.0, 0.0], [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]]),
                ([0.0, 0.0, 1.0], [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]]),
                ([0.0, 0.0, -1.0], [[-h, -h, -h], [-h, h, -h], [h, h, -h], [h, -h, -h]]),
            ];
            let cube = mesh(&faces);
            let place = |mesh: u32, z: f32, tags: DrawableTags, pick: PickId| Instance {
                mesh: MeshId(mesh),
                transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, z],
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: FadeRange::default(),
                cluster: None,
                tags,
                pick,
            };
            Scene {
                bounds: ground.bounds.union(cube.bounds),
                meshes: vec![MeshEntry { desc: ground }, MeshEntry { desc: cube }],
                materials: vec![MaterialEntry { passes: Arc::new(PlainMaterial::new([0.8, 0.8, 0.8, 1.0])) }],
                instances: vec![
                    place(0, 0.0, DrawableTags::STRUCTURE, PickId::instance(0)),
                    place(1, 1.0, DrawableTags::OBJECT, PickId::object(0)),
                ],
                ..Scene::default()
            }
        }
    }

    /// The cube as a casting object lit from straight above.
    fn cube_object(reduce_to_l1: f32) -> Halo3LevelObjects {
        use blam_sim::geometry::geometry_sampling::Sh9Light;
        use blam_sim::objects::object_placement::ObjectType;
        use blam_sim::scenario::scenario_constants::BspMask;
        use blam_sim::objects::object_placement::LevelObject;
        use blam_sim::objects::object_definitions::Halo3ObjectDefinition;
        use blam_sim::render::render_objects_static_lighting::Halo3ObjectLight;
        
        let light = Halo3ObjectLight::new(Sh9Light { dominant_direction: [0.0, 0.0, 1.0], dominant_intensity: [1.0; 3], contrast: 8.0, ..Sh9Light::default_sample() });
        Halo3LevelObjects::from_list(blam_sim::objects::object_placement::LevelObjects {
            objects: vec![LevelObject {
                created: 0,
                placement: 0,
                kind: ObjectType::Biped,
                definition: Some(0),
                model: Some(0),
                name: None,
                variant: String::new(),
                permutations: Vec::new(),
                change_colors: [[1.0; 3]; 4],
                transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                sphere: BoundingSphere { center: [0.0, 0.0, 1.0], radius: 0.87 },
                parent: None,
                root: 0,
                bsps: BspMask::EMPTY,
                cluster: None,
                device: None,
                light: 0,
                casts_shadow: true,
                cubemap: None,
                fade: Default::default(),
                pose: None,
            }],
            definitions: vec![Halo3ObjectDefinition { reduce_to_l1, ..Default::default() }],
            lights: vec![light],
            ..Default::default()
        })
    }

    fn gate_targets() -> RigTargets {
        RigTargets { base: 0, depth: TargetRef::Depth, albedo: None, normal: None, lit: vec![TargetRef::Hdr] }
    }

    fn missing_source() -> blam_tags::tag_file_backends::TagSource {
        blam_tags::tag_file_backends::TagSource::LooseFolder {
            root: std::env::temp_dir().join("baboon-b7-rig-test-missing-root"),
            game: None,
            definitions_root: blam_tags::test_kits::definitions_root(),
        }
    }

    /// Looking at the cube from (0, −4, 3).
    fn gate_view() -> View {
        gate_view_tall(1.0)
    }

    /// [`gate_view`] with a vertical field of view of `fov_y`.
    fn gate_view_tall(fov_y: f32) -> View {
        let camera = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: -4.0, z: 3.0 },
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -0.6435,
            fov_y,
            speed: 1.0,
        };
        camera.view([256, 256])
    }

    /// The plain frame (prepass, white colour) with `stages` after the
    /// colour stage and the rig's targets.
    fn gate_frame(rig: &Halo3LightingRig, stages: Vec<StageDesc>) -> FrameDesc {
        use crate::render::render_plain::PlainColour;
        use crate::render::render_plain::plain_frame;
        let mut frame = plain_frame(PlainColour::Material, false);
        rig.append_targets(&mut frame).expect("the plain frame has no targets of its own");
        let tail = frame.stages.split_off(2);
        frame.stages.extend(stages);
        frame.stages.extend(tail);
        frame
    }

    /// Red of HDR pixel at world `p`, which must be on screen (a pixel past
    /// the right edge would read the next row's first ones).
    fn red_at(shot: &crate::harness::shot::Shot, view: &View, p: [f32; 3]) -> f32 {
        let (pixel, _) = crate::render::render_lens_flares::project(view, p).expect("in front");
        let on_screen = (0.0..view.size[0] as f32).contains(&pixel[0]) && (0.0..view.size[1] as f32).contains(&pixel[1]);
        assert!(on_screen, "{p:?} lands at {pixel:?}, off the {:?} screen", view.size);
        let (x, y) = (pixel[0] as usize, pixel[1] as usize);
        blam_tags::math::floating_point_tools::half_to_f32(shot.hdr[(y * view.size[0] as usize + x) * 4])
    }

    /// `harness::shot::shoot`, redrawn until a frame drew with no pipeline
    /// waiting. `shoot` stops once no pipeline is *pending* after a frame,
    /// which its read-back leaves time for: the workers finish while the
    /// first frame (which drew nothing but its clears) is read back, and
    /// that empty frame is returned. Every gate here then read the clear
    /// colour (0.02) or, against a drawn frame, the whole scene as "added".
    fn shoot(scene: &Scene, frame: &FrameDesc, view: &View) -> crate::harness::shot::Shot {
        use crate::cache::cache_budget::Budget;
        use crate::cache::ResourceCaches;
        let gpu = crate::harness::device::gpu().expect("a windowless adapter");
        let targets = crate::rasterizer::rasterizer_render_targets::SceneTargets::new(gpu, view.size);
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        let visible = crate::render::render_visibility::cull(scene, view, None);
        for _ in 0..16 {
            let shot = crate::harness::shot::shoot_into(gpu, &targets, |encoder| {
                crate::render::render::run_frame(gpu, frame, scene, &visible, &mut caches, view, encoder, &targets)
            });
            if shot.stats.draws_waiting == 0 {
                assert_eq!(shot.stats.pipelines_failed, 0, "{:?}", shot.stats.errors);
                assert!(shot.stats.draws > 0, "the frame draws");
                return shot;
            }
            caches.pipelines.wait_idle();
        }
        panic!("pipelines never finished");
    }

    struct Gate {
        scene: Scene,
        rig: Halo3LightingRig,
        base: u32,
    }

    fn gate(objects: &Halo3LevelObjects, lights: &blam_sim::objects::lights::Halo3Lights, flares: &blam_sim::render::render_lens_flares::Halo3Flares) -> Gate {
        let scene = scenes::ground_and_cube();
        let mut rig = Halo3LightingRig::new(&scene, objects, lights, flares, &missing_source(), gate_targets());
        let mut level = crate::render::views::render_player_view::Halo3Scene { scene, ..Default::default() };
        let base = level.scene.instances.len() as u32;
        level.add_layer(rig.take_layer());
        Gate { scene: level.scene, rig, base }
    }

    /// A caster's generate and apply stages darken the ground under it: the
    /// pixel under the cube reads under half the open ground's. Controls:
    /// the generate stage drawing no mirror (an empty map) darkens nothing;
    /// a caster out of its fade range (`reduce to L1` 0, 4 units away, 7
    /// radii 6.1: still cast) against one past it (no stage at all).
    #[test]
    fn a_casters_shadow_darkens_the_ground_under_it_and_only_there() {
        let Some(_gpu) = crate::harness::device::gpu_for("a_casters_shadow_darkens_the_ground_under_it_and_only_there") else { return };
        let objects = cube_object(100.0);
        let g = gate(&objects, &Default::default(), &Default::default());
        assert_eq!((g.rig.stats.mirrored_instances, g.rig.stats.shadow_boxes), (2, 1));
        let view = gate_view();
        let settings = ShadowSettings::default();
        let caps = blam_sim::render::render_lights::LightCaps::default();
        let frame_in = RigFrame { objects: &objects, lights: &Default::default(), view: &view, shadows: &settings, caps: &caps, flares: false, sky: None };
        let stages: Vec<StageDesc> = g.rig.frame_stages(g.base, &frame_in).into_iter().map(|(_, s)| s).collect();
        assert_eq!(stages.len(), 2, "one caster: generate and apply");
        let under = [0.0, -0.3, 0.0];
        // Beside the box (its half width 0.87), on screen: (3, −0.3, 0)
        // projected past the right edge (x 275 of 256).
        let open = [1.5, -0.3, 0.0];
        let shot = shoot(&g.scene, &gate_frame(&g.rig, stages.clone()), &view);
        println!("shadow gate: errors {:?}, frame textures {}", shot.stats.errors, shot.stats.frame_textures);
        let (dark, light) = (red_at(&shot, &view, under), red_at(&shot, &view, open));
        println!("shadow gate: under the cube {dark}, open ground {light}");
        assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
        assert!(light > 0.1, "the open ground is drawn");
        assert!(dark < 0.5 * light, "the shadow darkens the ground under the cube");
        // Control: the map from no caster.
        let mut empty = stages;
        if let Some(view) = &mut empty[0].view {
            Arc::make_mut(view).visible = Some(VisibleSet { instances: Vec::new(), objects: Vec::new() });
        }
        let shot = shoot(&g.scene, &gate_frame(&g.rig, empty), &view);
        let (dark, light) = (red_at(&shot, &view, under), red_at(&shot, &view, open));
        println!("shadow gate control (empty map): under {dark}, open {light}");
        assert!(dark > 0.9 * light, "with nothing in the map nothing is darkened");
        // Past its fade range the caster has no stages.
        let far = cube_object(0.0);
        let far_view = blam_sim::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: -12.0, z: 3.0 },
            yaw: std::f32::consts::FRAC_PI_2,
            pitch: -0.2,
            fov_y: 1.0,
            speed: 1.0,
        }
        .view([256, 256]);
        let frame_far = RigFrame { objects: &far, view: &far_view, ..frame_in };
        assert!(g.rig.frame_stages(g.base, &frame_far).is_empty(), "12 units off, past 7 radii, no shadow");
    }

    /// Halo 3's shadow box takes the fades' dither off where it falls on the
    /// screen and nowhere else: over a stencil of the dither's highest
    /// level, a draw of the lowest fade then shows under the cube. The
    /// control is the frame without the box's stencil draw.
    #[test]
    fn a_shadow_box_takes_the_dither_off_under_it_and_only_there() {
        use crate::rasterizer::rasterizer_stipple_halo3::{clear_under_shadow_volumes, object_rendering_stencil};
        let Some(_gpu) = crate::harness::device::gpu_for("a_shadow_box_takes_the_dither_off_under_it_and_only_there") else { return };
        let objects = cube_object(100.0);
        let g = gate(&objects, &Default::default(), &Default::default());
        let (view, shadows, caps) = (gate_view(), ShadowSettings::default(), blam_sim::render::render_lights::LightCaps::default());
        let frame_in = RigFrame { objects: &objects, lights: &Default::default(), view: &view, shadows: &shadows, caps: &caps, flares: false, sky: None };
        let targets = |color: Vec<TargetRef>| TargetSet { color, depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let dither = StageDesc {
            name: "dither",
            targets: targets(Vec::new()),
            clear: Some(ClearValues { color: None, depth: None, stencil: Some(0x1F) }),
            ..StageDesc::default()
        };
        let source: Arc<str> = Arc::from("@fragment fn mark() -> @location(0) vec4<f32> { return vec4<f32>(4.0); }");
        let mark = wgsl_stage("faded draw", &source, "mark");
        let faded = StageDesc {
            name: "faded draw",
            kind: StageKind::FullScreen(mark.id()),
            targets: targets(vec![TargetRef::Hdr]),
            state_override: Some(PassState {
                depth_write: false,
                depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
                stencil: object_rendering_stencil(),
                cull: CullKey::NONE,
                ..PassState::opaque()
            }),
            ..StageDesc::default()
        };
        let shadow = g.rig.frame_stages(g.base, &frame_in).into_iter().map(|(_, stage)| stage);
        let mut frame = gate_frame(&g.rig, std::iter::once(dither).chain(shadow).chain([faded]).collect());
        frame.shaders.push(mark);
        let marked = |frame: &FrameDesc| {
            let shot = shoot(&g.scene, frame, &view);
            assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
            [[0.0, -0.3, 0.0], [1.5, -0.3, 0.0]].map(|at| red_at(&shot, &view, at) == 4.0)
        };
        assert_eq!(marked(&frame), [false, false], "the control");
        clear_under_shadow_volumes(&mut frame);
        assert_eq!(marked(&frame), [true, false]);
    }

    /// One expensive light three units over the ground, pointing down.
    fn lights_with(casting: bool) -> blam_sim::objects::lights::Halo3Lights {
        use blam_sim::objects::lights::{Halo3Light, Halo3LightTag, Halo3Lights, LightGeometry, LightSource};
        let tag = Halo3LightTag {
            path: "t".into(),
            allow_shadows_and_gels: true,
            shadow_casting: casting,
            first_person_only: false,
            never_priority_cull: true,
            frustum: true,
            maximum_distance: 10.0,
            near_width: 0.2,
            height_scale: 1.0,
            field_of_view: 1.6,
            color: None,
            intensity: None,
            gel: None,
            diffusion: 1.0,
            smoothness: 1.0,
            spherical: 0.0,
            destroy_after: 0.0,
            priority: (0, 0, 0),
            lens_flare: None,
        };
        let geometry = LightGeometry { frustum: true, radius: 10.0, near_width: 0.2, height_scale: 1.0, field_of_view: 1.6, falloff: 10.0, cutoff: 10.0 };
        Halo3Lights {
            tags: vec![tag],
            lights: vec![Halo3Light {
                source: LightSource::Scenario(0),
                tag: 0,
                position: [0.0, 0.0, 3.0],
                forward: [0.0, 0.0, -1.0],
                up: [1.0, 0.0, 0.0],
                target: [0.0, 0.0, -7.0],
                geometry,
                cinematic_only: false,
                tint: None,
                effect: None,
                scale: None,
            }],
            ..Default::default()
        }
    }

    /// Cubes 0 and 1, each with a light and a flare of its own, both under
    /// one more light that casts.
    pub(crate) fn hiding_probes(hidden: &HiddenObjects) -> Vec<HidingProbe> {
        use blam_sim::objects::lights::{Halo3Light, Halo3LightTag, LightSource};
        use blam_sim::render::render_lens_flares::FlareOwner;
        use blam_sim::render::render_lights::LightCaps;
        use std::rc::Rc;

        let mut list = cube_object(100.0).list;
        list.hidden = hidden.clone();
        let mut beside = list.objects[0].clone();
        beside.root = 1;
        beside.transform[9] = 1.5;
        beside.sphere.center[0] = 1.5;
        let mut scene = scenes::ground_and_cube();
        let cube = Instance { pick: PickId::object(1), transform: beside.transform, ..scene.instances[1].clone() };
        scene.instances.push(cube);
        list.objects.push(beside);
        let objects = Halo3LevelObjects::from_list(list);

        let mut lights = lights_with(true);
        lights.hidden = hidden.clone();
        let simple = Halo3LightTag { allow_shadows_and_gels: false, ..lights.tags[0].clone() };
        lights.tags.push(simple);
        for object in 0..2 {
            let own = Halo3Light { source: LightSource::Object { object, attachment: 0 }, tag: 1, ..lights.lights[0].clone() };
            lights.lights.push(own);
        }

        let mut rig = Halo3LightingRig::new(&scene, &objects, &lights, &Default::default(), &missing_source(), gate_targets());
        rig.flare_quads = (0..2)
            .map(|object| FlareQuad { instance: 100 + object, source: object, owner: FlareOwner::Object { object, attachment: 0 }, object: Some(object) })
            .collect();
        let owners: HashMap<u32, u32> = rig.mirrors.iter().filter_map(|&(mirror, _, object)| Some((mirror, object?))).chain([(100, 0), (101, 1)]).collect();
        let rig = Rc::new((rig, objects, lights));
        let drawn_by = |name: &'static str| {
            let (rig, owners) = (Rc::clone(&rig), owners.clone());
            move |_: &VisibleSet| -> Vec<u32> {
                let (rig, objects, lights) = &*rig;
                let (view, shadows, caps) = (gate_view(), ShadowSettings::default(), LightCaps::default());
                let frame = RigFrame { objects, lights, view: &view, shadows: &shadows, caps: &caps, flares: true, sky: None };
                let stages = rig.frame_stages(0, &frame);
                let drawn = stages.iter().filter(|(_, stage)| stage.name == name).filter_map(|(_, stage)| stage.view.as_ref()?.visible.as_ref());
                drawn.flat_map(|visible| &visible.instances).filter_map(|(instance, _)| owners.get(instance).copied()).collect()
            }
        };
        vec![
            HidingProbe::new("lightmap shadows", drawn_by("halo3 shadow generate")),
            HidingProbe::new("shadows of a light", drawn_by("halo3 light shadow")),
            HidingProbe::new("lens flares", drawn_by("halo3 flare draw")),
            HidingProbe::new("dynamic lights", move |_| {
                let (_, _, lights) = &*rig;
                lights.for_view(&gate_view(), &LightCaps::default()).simple.iter().map(|light| light.light - 1).collect()
            }),
        ]
    }

    /// A level's loading card asks for the shadow and light passes whether
    /// or not a caster or a light is in the view, each caster material once.
    /// The control is a rig with neither.
    #[test]
    fn a_loading_card_asks_for_every_shadow_and_light_pass() {
        let g = gate(&cube_object(0.0), &lights_with(true), &Default::default());
        assert_eq!(g.rig.stats.mirrored_instances, 2, "the ground and the cube, which share a caster material");
        let stages = g.rig.warm_stages(&g.scene, g.base, &gate_view());
        let drawn = |stage: &StageDesc| {
            let own = stage.view.as_ref().expect("its own view");
            own.visible.as_ref().expect("its own list").instances.iter().map(|&(index, _)| g.scene.instances[index as usize].tags).collect::<Vec<_>>()
        };
        let asked: Vec<_> = stages.iter().map(|stage| (stage.name, drawn(stage))).collect();
        assert_eq!(asked, [
            ("halo3 shadow generate", vec![SHADOW_CASTER]),
            ("halo3 shadow apply", vec![SHADOW_VOLUME]),
            ("halo3 light shadow", vec![SHADOW_CASTER]),
            ("halo3 light apply", vec![crate::render::render_lights::LIGHT_VOLUME]),
        ]);
        let empty = gate(&Halo3LevelObjects::default(), &Default::default(), &Default::default());
        assert!(empty.rig.warm_stages(&empty.scene, empty.base, &gate_view()).is_empty());
    }

    /// Shadows darken and lights light both lit targets, blended alike (Halo
    /// 3 Sapien 0x14080BDB0 and 0x14080BD70, ODST Sapien 0x140895450 and
    /// 0x140895400), in a frame and on the loading card, whose pipelines the
    /// frame's must find made.
    #[test]
    fn shadows_and_lights_draw_into_both_lit_targets() {
        use crate::render::render_lights::{LIGHT_APPLY, light_apply_state};
        use crate::render::views::render_player_view::DARK_TARGET;
        let (objects, lights, view) = (cube_object(100.0), lights_with(true), gate_view());
        let mut g = gate(&objects, &lights, &Default::default());
        g.rig.targets.lit.push(DARK_TARGET);
        let (shadows, caps) = (ShadowSettings::default(), blam_sim::render::render_lights::LightCaps { intensity_scale: 20.0, ..Default::default() });
        let frame = RigFrame { objects: &objects, lights: &lights, view: &view, shadows: &shadows, caps: &caps, flares: false, sky: None };
        let drawn: Vec<StageDesc> = g.rig.frame_stages(g.base, &frame).into_iter().map(|(_, stage)| stage).collect();
        for (label, stages) in [("frame", drawn), ("loading card", g.rig.warm_stages(&g.scene, g.base, &view))] {
            for entry in [SHADOW_APPLY, LIGHT_APPLY] {
                let targets: Vec<_> = stages.iter().filter(|stage| stage.entry == entry).map(|stage| stage.targets.color.as_slice()).collect();
                assert_eq!(targets, [[TargetRef::Hdr, DARK_TARGET].as_slice()], "{label}, {entry:?}");
            }
        }
        let state = light_apply_state();
        assert_eq!((state.blend[1], state.write_mask[1]), (state.blend[0], state.write_mask[0]));
    }

    /// An expensive shadow-casting light over the ground adds light round
    /// the cube and none under it. Control: the same light not casting
    /// lights under the cube too.
    #[test]
    fn an_expensive_light_lights_the_ground_and_its_shadow_map_keeps_the_cube_s_shadow() {
        use blam_sim::render::render_lights::LightCaps;
        let Some(_gpu) = crate::harness::device::gpu_for("an_expensive_light_lights_the_ground_and_its_shadow_map_keeps_the_cube_s_shadow") else { return };
        let objects = Halo3LevelObjects::default();
        let view = gate_view();
        let settings = ShadowSettings::default();
        let caps = LightCaps { intensity_scale: 20.0, ..LightCaps::default() };
        let under = [0.0, -0.3, 0.0];
        let lit = [1.5, -0.3, 0.0];
        let mut added = Vec::new();
        for casting in [true, false] {
            let lights = lights_with(casting);
            let g = gate(&objects, &lights, &Default::default());
            assert_eq!(g.rig.stats.light_volumes, 1);
            let frame_in = RigFrame { objects: &objects, lights: &lights, view: &view, shadows: &settings, caps: &caps, flares: false, sky: None };
            let stages: Vec<StageDesc> = g.rig.frame_stages(g.base, &frame_in).into_iter().map(|(_, s)| s).collect();
            assert_eq!(stages.len(), if casting { 2 } else { 1 });
            let base = shoot(&g.scene, &gate_frame(&g.rig, Vec::new()), &view);
            let shot = shoot(&g.scene, &gate_frame(&g.rig, stages), &view);
            assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
            let diff = |p| red_at(&shot, &view, p) - red_at(&base, &view, p);
            added.push((diff(under), diff(lit)));
        }
        println!("light gate: (under, lit) added, casting {:?}, not casting {:?}", added[0], added[1]);
        assert!(added[0].1 > 0.01, "the light adds round the cube");
        assert!(added[0].0 < 0.1 * added[0].1, "its shadow map keeps light from under the cube");
        assert!(added[1].0 > 0.5 * added[1].1, "control: not casting, the light reaches under the cube");
    }

    /// A Halo 3 flare tag with one reflection 0.3 in radius for each of
    /// `axis_offsets`, `brightness` bright, whose map does not load and draws
    /// white.
    fn flare_tag(brightness: f32, fade: blam_sim::effects::lens_flares::FlareFade, axis_offsets: &[f32]) -> blam_sim::render::render_lens_flares::Halo3FlareTag {
        use blam_sim::effects::lens_flares::{FlareCurve, FlareRules};
        use blam_sim::effects::lens_flares_halo4::{H4LensFlare, H4Reflection};
        use blam_sim::render::render_lens_flares::{FlareMap, Halo3FlareTag};
        use blam_sim::render::render_lens_flares_halo4::{bare_flare, bare_reflection};
        let reflection = |&axis_offset: &f32| H4Reflection {
            axis_offset,
            radius: FlareCurve::Bounds([0.3; 2]),
            brightness: FlareCurve::Fraction([brightness; 2]),
            ..bare_reflection()
        };
        let [falloff, cutoff] = fade.cones;
        let lens = H4LensFlare {
            rules: &FlareRules::HALO3,
            falloff,
            cutoff,
            near_fade: fade.near_fade,
            far_fade: fade.far_fade,
            reflections: axis_offsets.iter().map(reflection).collect(),
            ..bare_flare()
        };
        Halo3FlareTag { path: "f".into(), first_person_only: false, falloff: 0, lens: Some(Arc::new(lens)), maps: vec![FlareMap { bitmap: "f".into(), index: 0 }] }
    }

    /// Every reflection of a flare has a quad of its own and all read the one
    /// count of its patch, by each game's rules, a curve as good as a bound; a
    /// light's color past 1 goes into the scale, and what is left of it drops
    /// to whole 255ths.
    #[test]
    fn a_flares_reflections_share_its_count_and_take_its_lights_color() {
        use crate::render::render_lens_flares::{FLARE_DRAW, FLARE_RESOLVE};
        use blam_sim::effects::lens_flares::{FlareCurve, FlareRules};
        use blam_sim::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares};
        let curve = |value: f32| FlareCurve::Function(Arc::new(blam_tags::TagFunction::from(blam_tags::BlobFunction::new_constant(value))));
        for rules in [&FlareRules::HALO3, &FlareRules::ODST, &FlareRules::REACH] {
            let mut tag = flare_tag(1.0, Default::default(), &[0.0, 0.5, 1.0]);
            let lens = tag.lens.as_mut().and_then(Arc::get_mut).expect("a lens of its own");
            lens.rules = rules;
            for reflection in &mut lens.reflections {
                (reflection.radius, reflection.brightness) = (curve(0.3), curve(0.5));
            }
            let source = |light: u32, tint: [f32; 3]| FlareSource {
                owner: FlareOwner::Light(light),
                tag: 0,
                position: [1.2, -1.0, 1.0],
                forward: [1.0, 0.0, 0.0],
                tint,
                scale: 0.5,
                sky_follow: None,
                live: None,
                functions: None,
            };
            let flares = Halo3Flares { tags: vec![tag], sources: vec![source(0, [1.0; 3]), source(1, [2.0, 1.0, 0.0])], warnings: Vec::new() };
            let g = gate(&Halo3LevelObjects::default(), &Default::default(), &flares);
            let instance = g.base + g.rig.flare_quads[1].instance;
            let mesh = g.scene.instances[instance as usize].mesh;
            let parts = &g.scene.meshes[mesh.0 as usize].desc.parts;
            assert_eq!(parts.len(), 4, "the count's quad and three reflections'");
            let view = gate_view();
            let block = |part: usize, entry: EntryName| -> Vec<f32> {
                let passes = &g.scene.materials[parts[part].material.0 as usize].passes;
                let pass = passes.pass(entry, VertexKind::World).expect("the part draws in its stage");
                let draw = DrawContext { stage: "flare test", view: &view, scene: &g.scene, instance, instances: &[instance], mesh, part: part as u32, pass: &pass };
                let bytes = passes.draw_block(entry, &draw).expect("its own block");
                bytes.as_chunks::<4>().0.iter().map(|value| f32::from_le_bytes(*value)).collect()
            };
            assert_eq!(block(0, FLARE_RESOLVE)[3], 1.0, "the second source counts into its own texel");
            for part in 1..4 {
                // `FlareBlock`'s rows, four floats each.
                let made = block(part, FLARE_DRAW);
                let (brightness, tint, texel, draws) = (made[18], &made[20..23], made[28], made[34]);
                assert_eq!((texel, draws), (1.0, 1.0), "{rules:?}: reflection {part} draws by the flare's count");
                assert_eq!(tint, [1.0, 127.0 / 255.0, 0.0], "{rules:?}: the light's color");
                assert!((brightness - 0.5).abs() < 1e-3, "{rules:?}: its curve's brightness: {brightness}");
            }
        }
    }

    /// A view draws the flares of the sky it draws and no other's; a loading
    /// card asks for every sky's.
    #[test]
    fn a_skys_flare_draws_with_its_sky_and_warms_without_it() {
        use blam_sim::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares};
        let source = |sky: u32| FlareSource {
            owner: FlareOwner::Sky { sky, attachment: 0 },
            tag: 0,
            position: [1.2, -1.0, 1.0],
            forward: [1.0, 0.0, 0.0],
            tint: [1.0; 3],
            scale: 1.0,
            sky_follow: None,
            live: None,
            functions: None,
        };
        let flares = Halo3Flares { tags: vec![flare_tag(1.0, Default::default(), &[0.0])], sources: vec![source(0), source(1)], warnings: Vec::new() };
        let objects = Halo3LevelObjects::default();
        let g = gate(&objects, &Default::default(), &flares);
        let (view, shadows, caps) = (gate_view(), ShadowSettings::default(), blam_sim::render::render_lights::LightCaps::default());
        let sources = |stages: Vec<StageDesc>| -> Vec<usize> {
            let drawn = stages.iter().filter(|stage| stage.name == "halo3 flare draw").filter_map(|stage| stage.view.as_ref()?.visible.as_ref());
            drawn.flat_map(|visible| &visible.instances).filter_map(|&(instance, _)| quad_source(&g.scene.instances, instance)).collect()
        };
        let drawn = |sky: Option<u16>| {
            let frame = RigFrame { objects: &objects, lights: &Default::default(), view: &view, shadows: &shadows, caps: &caps, flares: true, sky };
            sources(g.rig.frame_stages(g.base, &frame).into_iter().map(|(_, stage)| stage).collect())
        };
        assert_eq!([None, Some(0), Some(1)].map(drawn), [vec![], vec![0], vec![1]]);
        assert_eq!(sources(g.rig.warm_stages(&g.scene, g.base, &view)), [0, 1]);
    }

    /// Flares: one in the open adds light at its pixel, one inside the cube
    /// (its patch behind the cube's face) adds none — the resolve's
    /// fraction reaching the draw in the same frame. The open one's second
    /// reflection, across the middle of the screen, draws from the same count.
    #[test]
    fn a_flare_draws_where_its_patch_is_seen_and_not_where_it_is_hidden() {
        use blam_sim::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares};
        let Some(_gpu) = crate::harness::device::gpu_for("a_flare_draws_where_its_patch_is_seen_and_not_where_it_is_hidden") else { return };
        // On screen with its whole quad (x ≈ 206 of 256, half size ≈ 19
        // pixels); (2, −1, 1) sat on the right edge.
        let open = [1.2, -1.0, 1.0];
        let hidden = [0.0, 0.0, 1.0];
        let source = |p: [f32; 3], i: u32| FlareSource { owner: FlareOwner::Light(i), tag: i, position: p, forward: [1.0, 0.0, 0.0], tint: [1.0; 3], scale: 1.0, sky_follow: None, live: None, functions: None };
        let tags = vec![flare_tag(1.0, Default::default(), &[0.0, 1.0]), flare_tag(1.0, Default::default(), &[0.0])];
        let flares = Halo3Flares { tags, sources: vec![source(open, 0), source(hidden, 1)], warnings: Vec::new() };
        let objects = Halo3LevelObjects::default();
        let g = gate(&objects, &Default::default(), &flares);
        assert_eq!(g.rig.stats.flares, 2);
        let view = gate_view();
        let settings = ShadowSettings::default();
        let caps = blam_sim::render::render_lights::LightCaps::default();
        let frame_in = RigFrame { objects: &objects, lights: &Default::default(), view: &view, shadows: &settings, caps: &caps, flares: true, sky: None };
        let stages: Vec<StageDesc> = g.rig.frame_stages(g.base, &frame_in).into_iter().map(|(_, s)| s).collect();
        assert_eq!(stages.len(), 2, "resolve and draw");
        let base = shoot(&g.scene, &gate_frame(&g.rig, Vec::new()), &view);
        let shot = shoot(&g.scene, &gate_frame(&g.rig, stages), &view);
        assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
        let diff = |p| red_at(&shot, &view, p) - red_at(&base, &view, p);
        let depth = view.depth_of(open);
        let across = std::array::from_fn(|k| open[k] + 2.0 * (view.position[k] + view.forward[k] * depth - open[k]));
        let (seen, second, behind) = (diff(open), diff(across), diff(hidden));
        println!("flare gate: added at the open flare {seen}, across the screen from it {second}, at the hidden one {behind}");
        assert!(seen > 0.5, "the open flare draws (white bitmap: 2 × brightness)");
        assert!((second / seen - 1.0).abs() < 0.05, "its second reflection draws as bright");
        assert!(behind.abs() < 1e-3, "the hidden flare draws nothing");
    }

    /// M10-LAMPS: the draw takes `lens_flare_evaluate_parameters`' fades
    /// (`FlareFade`) and the view's `ILLUM_EXPOSURE` (`FlareExposure`). The
    /// open flare of the gate above, about 5.6 wu ahead of the eye along the
    /// view: whole with no fade (the control), half with its far fade
    /// running from 4.6 (whole) to 6.6 (gone), none with the far fade past
    /// at 5, none seen from past its cutoff angle; and half as bright at an
    /// `ILLUM_EXPOSURE` of half the scene's exposure.
    #[test]
    fn a_flare_takes_its_fades_and_the_views_illum_exposure() {
        use blam_sim::effects::lens_flares::FlareFade;
        use blam_sim::render::render_lens_flares::{FlareOwner, FlareSource, Halo3Flares};
        let Some(_gpu) = crate::harness::device::gpu_for("a_flare_takes_its_fades_and_the_views_illum_exposure") else { return };
        let open = [1.2, -1.0, 1.0];
        let view = gate_view();
        let depth: f32 = (0..3).map(|k| view.forward[k] * (open[k] - view.position[k])).sum();
        let to_eye: [f32; 3] = std::array::from_fn(|k| view.position[k] - open[k]);
        let added = |fade: FlareFade, forward: [f32; 3], exposure: Option<f32>| {
            let source = FlareSource { owner: FlareOwner::Light(0), tag: 0, position: open, forward, tint: [1.0; 3], scale: 1.0, sky_follow: None, live: None, functions: None };
            let flares = Halo3Flares { tags: vec![flare_tag(0.25, fade, &[0.0])], sources: vec![source], warnings: Vec::new() };
            let objects = Halo3LevelObjects::default();
            let g = gate(&objects, &Default::default(), &flares);
            // A share of the scene's exposure, which the draw takes while
            // the view's is unset.
            if let Some(share) = exposure {
                g.rig.flare_exposure.set(share * g.scene.constants.view.exposure);
            }
            let settings = ShadowSettings::default();
            let caps = blam_sim::render::render_lights::LightCaps::default();
            let frame_in = RigFrame { objects: &objects, lights: &Default::default(), view: &view, shadows: &settings, caps: &caps, flares: true, sky: None };
            let stages: Vec<StageDesc> = g.rig.frame_stages(g.base, &frame_in).into_iter().map(|(_, s)| s).collect();
            let base = shoot(&g.scene, &gate_frame(&g.rig, Vec::new()), &view);
            let shot = shoot(&g.scene, &gate_frame(&g.rig, stages), &view);
            assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
            red_at(&shot, &view, open) - red_at(&base, &view, open)
        };
        let facing = blam_tags::math::real_math::unit_or_unchanged(to_eye);
        let whole = added(FlareFade::default(), facing, None);
        let half = added(FlareFade { far_fade: [depth - 1.0, depth + 1.0], ..Default::default() }, facing, None);
        let past = added(FlareFade { far_fade: [depth - 2.0, depth - 0.6], ..Default::default() }, facing, None);
        let away = added(FlareFade { cones: [0.3, 0.6], ..Default::default() }, facing.map(|c| -c), None);
        let dimmed = added(FlareFade::default(), facing, Some(0.5));
        println!("flare fades: whole {whole}, half {half}, past {past}, away {away}; at half the exposure {dimmed}");
        assert!(whole > 0.1, "control: the flare draws");
        assert!((half / whole - 0.5).abs() < 0.05, "halfway through its far fade: half ({half} of {whole})");
        assert!(past.abs() < 1e-3, "past its far fade distance: nothing ({past})");
        assert!(away.abs() < 1e-3, "seen from behind, past its cutoff: nothing ({away})");
        assert!((dimmed / whole - 0.5).abs() < 0.05, "at half the exposure: half ({dimmed} of {whole})");
    }

    /// Halo 3's and ODST's casters draw a part through its material's own
    /// `shadow_generate` where the method alpha-tests (the generate's pixel
    /// stage clips, so the shadow is cut out as the part is), as
    /// `c_object_renderer::render_shadows_generate` and
    /// `c_structure_renderer::render_shadows_generate` draw entry 10. With
    /// the kit: `leaf` (a `shader_foliage`, alpha-tested) has the pass, its
    /// pixel stage discarding, as an object material and as a level
    /// (instanced geometry) material; the rig's mirrors of it answer the
    /// generate entry with that pass. The control `solid` (alpha test off)
    /// has none, and its mirrors keep the shared depth-only caster (no
    /// pixel stage, a full shadow).
    fn alpha_tested_parts_cast_through_their_own_shadow_generate(game: blam_tags::game::GameId, leaf: &str, solid: &str) {
        use crate::render::views::render_player_view::Halo3LevelState;
        use crate::render::views::render_player_view::Halo3MaterialBuilder;
        use crate::render::views::render_player_view::MaterialAsk;
        use crate::render::views::render_player_view::base_layout;
        use blam_sim::render::lighting_interface::Halo3Lighting;
        use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(game) else {
            eprintln!("no {game:?} kit, skipped");
            return;
        };
        let foliage = (*b"rmfl", "shader_foliage");
        let shader = (*b"rmsh", "shader");
        // The object materials.
        let mut kit = KitObjects::new(&source);
        let leaf_object = kit.material(leaf, foliage);
        let solid_object = kit.material(solid, shader);
        let pass = leaf_object.pass(SHADOW_GENERATE, VertexKind::Rigid).expect("the leaf's own shadow pass");
        let fragment = pass.fragment.and_then(|id| leaf_object.stage(id)).expect("a pixel stage");
        let StageSource::Glsl { source: text, .. } = &fragment.source else { panic!("translated GLSL") };
        assert!(text.contains("discard"), "the leaf's shadow_generate alpha-tests");
        assert!(solid_object.pass(SHADOW_GENERATE, VertexKind::Rigid).is_none(), "control: alpha test off, no own pass");
        // The level materials (instanced geometry).
        let state = Arc::new(Halo3LevelState::default());
        let mut builder = Halo3MaterialBuilder::new(&crate::host::test_host(), &source, &blam_tags::test_kits::definitions_root(), state);
        let refs = [(leaf, foliage), (solid, shader)].map(|(path, group)| blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(group.0)), path: path.to_owned() });
        for (k, method) in refs.iter().enumerate() {
            builder.request(MaterialAsk { bsp: 0, material: k as u16, method: Some(method), lighting: Halo3Lighting::Default, vertex: VertexKind::Rigid, per_vertex_layout: false, colour: [1.0; 4] });
        }
        let (level, _, stats, _) = builder.finish_with_methods();
        assert!(casts_own_shadow(&*level[0].passes, VertexKind::Rigid), "the leaf's level material: {:?}", stats.failures);
        assert!(!casts_own_shadow(&*level[1].passes, VertexKind::Rigid), "control: the solid level material");
        // The rig over two objects and two instances.
        let triangle = |layout: VertexLayout, material: u32| {
            let vertices = vec![0u8; layout.stride as usize * 3];
            MeshDesc {
                layout,
                vertices: Arc::from(vertices),
                indices: Arc::from(vec![0u32, 1, 2]),
                parts: vec![MeshPart { index_start: 0, index_count: 3, material: MaterialId(material), kind: PartKind::Opaque, sort: None }],
                streams: Vec::new(),
                bounds: Aabb::from_points([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            }
        };
        let place = |mesh: u32, tags: DrawableTags, pick: PickId| Instance {
            mesh: MeshId(mesh),
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: None,
            tags,
            pick,
        };
        let scene = Scene {
            meshes: [triangle(skinned_layout(), 0), triangle(skinned_layout(), 1), triangle(base_layout(), 2), triangle(base_layout(), 3)].map(|desc| MeshEntry { desc }).into(),
            materials: vec![
                MaterialEntry { passes: leaf_object },
                MaterialEntry { passes: solid_object },
                MaterialEntry { passes: Arc::clone(&level[0].passes) },
                MaterialEntry { passes: Arc::clone(&level[1].passes) },
            ],
            instances: vec![
                place(0, DrawableTags::OBJECT, PickId::object(0)),
                place(1, DrawableTags::OBJECT, PickId::object(1)),
                place(2, DrawableTags::INSTANCE, PickId::instance(0)),
                place(3, DrawableTags::INSTANCE, PickId::instance(1)),
            ],
            ..Scene::default()
        };
        let mut rig = Halo3LightingRig::new(&scene, &Halo3LevelObjects::default(), &Default::default(), &Default::default(), &missing_source(), gate_targets());
        assert_eq!((rig.stats.mirrored_instances, rig.stats.own_shadow_parts), (4, 2));
        let mut level_scene = crate::render::views::render_player_view::Halo3Scene { scene, ..Default::default() };
        level_scene.add_layer(rig.take_layer());
        let scene = level_scene.scene;
        // Each mirror's pass as the generate stage gathers it.
        let mut cast: Vec<(PickId, bool)> = Vec::new();
        for instance in scene.instances.iter().filter(|i| i.tags == SHADOW_CASTER) {
            let mesh = &scene.meshes[instance.mesh.0 as usize].desc;
            for part in &mesh.parts {
                let material = &scene.materials[part.material.0 as usize];
                let pass = material.passes.pass(SHADOW_GENERATE, crate::render::render::vertex_kind(instance.tags)).expect("every mirror part answers the generate entry");
                assert_eq!(pass.layout, mesh.layout_id(), "the mirror's layout is its pass's");
                cast.push((instance.pick, pass.fragment.is_some()));
            }
        }
        cast.sort_by_key(|(pick, _)| pick.0);
        let mut expected = vec![(PickId::object(0), true), (PickId::object(1), false), (PickId::instance(0), true), (PickId::instance(1), false)];
        expected.sort_by_key(|(pick, _)| pick.0);
        assert_eq!(cast, expected, "the alpha-tested parts clip, the controls cast whole");
    }

    #[test]
    fn halo3_alpha_tested_parts_cast_through_their_own_shadow_generate() {
        alpha_tested_parts_cast_through_their_own_shadow_generate(
            blam_tags::game::GameId::Halo3,
            "levels\\multi\\riverworld\\shaders\\riverworld_tree_leafa",
            "objects\\vehicles\\warthog\\shaders\\exterior",
        );
    }

    #[test]
    fn odst_alpha_tested_parts_cast_through_their_own_shadow_generate() {
        alpha_tested_parts_cast_through_their_own_shadow_generate(
            blam_tags::game::GameId::Halo3Odst,
            "levels\\dlc\\bunkerworld\\shaders\\bunkerworld_treebranch",
            "objects\\vehicles\\warthog\\shaders\\exterior",
        );
    }

    /// What share of a grid of ground points under a quad caster at z = 1
    /// (UVs 0..1 across it, lit from straight above) its shadow darkens,
    /// with `material` on the quad: the rig's generate and apply stages
    /// drawn on the GPU.
    fn quad_shadow_coverage(material: Arc<dyn MaterialPasses>) -> f32 {
        use crate::rasterizer::rasterizer_vertex_definitions::SKINNED_STRIDE;
        use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
        let mut scene = scenes::ground_and_cube();
        let h = 0.6f32;
        let mut vertices = Vec::new();
        for (x, y, u, v) in [(-h, -h, 0.0f32, 1.0f32), (h, -h, 1.0, 1.0), (h, h, 1.0, 0.0), (-h, h, 0.0, 0.0)] {
            let mut vertex = vec![0u8; SKINNED_STRIDE as usize];
            let floats: [(usize, &[f32]); 6] = [(0, &[x, y, 0.0]), (12, &[0.0, 0.0, 1.0]), (24, &[u, v]), (32, &[1.0, 0.0, 0.0]), (44, &[0.0, 1.0, 0.0]), (72, &[1.0, 0.0, 0.0, 0.0])];
            for (at, values) in floats {
                for (k, value) in values.iter().enumerate() {
                    vertex[at + 4 * k..at + 4 * k + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            vertices.extend(vertex);
        }
        scene.materials.push(MaterialEntry { passes: material });
        scene.meshes[1].desc = MeshDesc {
            layout: skinned_layout(),
            vertices: Arc::from(vertices),
            indices: Arc::from(vec![0u32, 1, 2, 0, 2, 3]),
            parts: vec![MeshPart { index_start: 0, index_count: 6, material: MaterialId(1), kind: PartKind::Opaque, sort: None }],
            streams: Vec::new(),
            bounds: Aabb::from_points([[-h, -h, 0.0], [h, h, 0.0]]),
        };
        let objects = cube_object(100.0);
        let mut rig = Halo3LightingRig::new(&scene, &objects, &Default::default(), &Default::default(), &missing_source(), gate_targets());
        let mut level = crate::render::views::render_player_view::Halo3Scene { scene, ..Default::default() };
        let base = level.scene.instances.len() as u32;
        level.add_layer(rig.take_layer());
        let view = gate_view();
        let settings = ShadowSettings::default();
        let caps = blam_sim::render::render_lights::LightCaps::default();
        let frame = RigFrame { objects: &objects, lights: &Default::default(), view: &view, shadows: &settings, caps: &caps, flares: false, sky: None };
        let stages: Vec<StageDesc> = rig.frame_stages(base, &frame).into_iter().map(|(_, s)| s).collect();
        assert_eq!(stages.len(), 2, "one caster: generate and apply");
        let shot = shoot(&level.scene, &gate_frame(&rig, stages), &view);
        assert!(shot.stats.errors.is_empty(), "{:?}", shot.stats.errors);
        println!("quad shadow: {} draws, {} layout mismatches, {} missing textures", shot.stats.draws, shot.stats.layout_mismatches, shot.stats.missing_textures);
        assert_eq!(shot.stats.layout_mismatches, 0, "every mirror part draws");
        let open = red_at(&shot, &view, [1.5, -0.3, 0.0]);
        assert!(open > 0.1, "the open ground is drawn");
        let steps = 9;
        let mut dark = 0;
        for i in 0..steps {
            for j in 0..steps {
                let at = |k: usize| -0.5 + k as f32 / (steps - 1) as f32;
                if red_at(&shot, &view, [at(i), at(j), 0.0]) < 0.5 * open {
                    dark += 1;
                }
            }
        }
        dark as f32 / (steps * steps) as f32
    }

    /// On the GPU: a leaf quad's shadow (`leaf`, alpha-tested, through its
    /// own `shadow_generate`) has holes where the leaf texture's alpha cuts
    /// the quad, while some of it still shadows. Control: the same quad
    /// with `solid` (alpha test off, the shared depth-only caster) shadows
    /// the whole grid.
    fn an_alpha_tested_quads_shadow_is_clipped(game: blam_tags::game::GameId, name: &str, leaf: &str, solid: &str) {
        let Some(_gpu) = crate::harness::device::gpu_for(name) else { return };
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(game) else {
            eprintln!("no {game:?} kit, skipped");
            return;
        };
        let mut kit = KitObjects::new(&source);
        let leaf = kit.material(leaf, (*b"rmfl", "shader_foliage"));
        let solid = kit.material(solid, (*b"rmsh", "shader"));
        let clipped = quad_shadow_coverage(leaf);
        let whole = quad_shadow_coverage(solid);
        println!("{name}: quad shadow coverage: leaf {clipped}, solid {whole}");
        assert!(whole > 0.99, "control: the solid quad shadows the whole grid");
        assert!(clipped > 0.0 && clipped < whole - 0.05, "the leaf's shadow is cut out by its alpha test");
    }

    #[test]
    fn halo3_an_alpha_tested_quads_shadow_is_clipped_and_a_solid_ones_is_whole() {
        an_alpha_tested_quads_shadow_is_clipped(
            blam_tags::game::GameId::Halo3,
            "halo3_an_alpha_tested_quads_shadow_is_clipped_and_a_solid_ones_is_whole",
            "levels\\multi\\riverworld\\shaders\\riverworld_tree_leafa",
            "objects\\vehicles\\warthog\\shaders\\exterior",
        );
    }

    #[test]
    fn odst_an_alpha_tested_quads_shadow_is_clipped_and_a_solid_ones_is_whole() {
        an_alpha_tested_quads_shadow_is_clipped(
            blam_tags::game::GameId::Halo3Odst,
            "odst_an_alpha_tested_quads_shadow_is_clipped_and_a_solid_ones_is_whole",
            "levels\\dlc\\bunkerworld\\shaders\\bunkerworld_treebranch",
            "objects\\vehicles\\warthog\\shaders\\exterior",
        );
    }

    /// Object materials from a kit, as the level's object builder makes them.
    struct KitObjects {
        reader: blam_sim::tag_files::tag_loader::TagLoader,
        caches: crate::rasterizer::rasterizer_shader_definitions::ResolveCaches,
        shaders: crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders,
    }

    impl KitObjects {
        fn new(source: &blam_tags::tag_file_backends::TagSource) -> Self {
            Self {
                reader: crate::host::loader(&crate::host::test_host(), source),
                caches: crate::host::resolve_caches(source),
                shaders: crate::rasterizer::rasterizer_shader_definitions::Halo3Shaders::new(&crate::host::test_host(), source),
            }
        }

        fn material(&mut self, path: &str, group: ([u8; 4], &str)) -> Arc<crate::render_methods::render_method_submit::Halo3Material> {
            self.material_with(path, group, crate::render_methods::render_method_submit::Halo3MaterialExtras::default())
        }

        fn material_with(&mut self, path: &str, (group, extension): ([u8; 4], &str), extras: crate::render_methods::render_method_submit::Halo3MaterialExtras) -> Arc<crate::render_methods::render_method_submit::Halo3Material> {
            use blam_sim::models::models::RenderModelMaterial;
            use blam_sim::render::render_view::DepthConvention;
            use crate::render_methods::render_method_submit::Halo3Material;
            let wanted = RenderModelMaterial { shader_path: path.to_owned(), shader_group: u32::from_be_bytes(group), ..Default::default() };
            let resolved = crate::host::test_host().resolve_model_textures(&self.reader, &mut self.caches, &[wanted]).remove(0);
            let gen3 = resolved.gen3.unwrap_or_else(|| panic!("{path}: {:?}", resolved.description.error));
            let tag = self.reader.load(path, extension, group).unwrap_or_else(|e| panic!("{path}: {e}"));
            let method = blam_tags::render_method::RenderMethod::from_tag(&tag).unwrap_or_else(|e| panic!("{path}: {e:?}"));
            Arc::new(Halo3Material::new_with(&mut self.shaders, &method, gen3, DepthConvention::Direct, false, extras).unwrap_or_else(|e| panic!("{path}: {e}")))
        }
    }

    /// The object view's self shadow casts as the object's shadow generate
    /// does (entry 10): with the kit, the leaf method (alpha-tested) built
    /// with the self shadow casts through its own `shadow_generate`, its
    /// pixel stage discarding, its vertex stage laying the self shadow map's
    /// depth (GL's window depth plus the caster's bias); the control, the
    /// warthog's `exterior` (alpha test off), keeps the depth-only caster
    /// (no pixel stage).
    fn the_self_shadow_casts_through_the_own_shadow_generate(game: blam_tags::game::GameId, leaf: &str) {
        use crate::render_methods::render_method_submit::Halo3MaterialExtras;
        use crate::render::render_lightmap_shadows::SELF_SHADOW_GENERATE;
        let Some(source) = blam_sim::tag_files::test_kits::kit_source(game) else {
            eprintln!("no {game:?} kit, skipped");
            return;
        };
        let mut kit = KitObjects::new(&source);
        let extras = Halo3MaterialExtras { self_shadow: true, ..Halo3MaterialExtras::default() };
        let leaf = kit.material_with(leaf, (*b"rmfl", "shader_foliage"), extras);
        let solid = kit.material_with("objects\\vehicles\\warthog\\shaders\\exterior", (*b"rmsh", "shader"), extras);
        assert!(leaf.casts_own_self_shadow(), "{:?}", leaf.skipped());
        let pass = leaf.pass(SELF_SHADOW_GENERATE, VertexKind::Skinned).expect("the leaf's self shadow caster");
        let fragment = pass.fragment.and_then(|id| leaf.stage(id)).expect("a pixel stage");
        let StageSource::Glsl { source: text, .. } = &fragment.source else { panic!("translated GLSL") };
        assert!(text.contains("discard"), "the caster alpha-tests");
        let vertex = leaf.stage(pass.vertex).expect("the vertex stage");
        let StageSource::Glsl { source: text, .. } = &vertex.source else { panic!("translated GLSL") };
        assert!(text.contains("gl_Position.z = gl_Position.z * 0.5 + gl_Position.w * (0.003 + 0.5);"), "the self shadow map's depth");
        assert!(solid.casts_self_shadow() && !solid.casts_own_self_shadow());
        let pass = solid.pass(SELF_SHADOW_GENERATE, VertexKind::Skinned).expect("control: the depth-only caster");
        assert!(pass.fragment.is_none(), "control: no pixel stage");
    }

    #[test]
    fn halo3_the_self_shadow_casts_through_the_own_shadow_generate() {
        the_self_shadow_casts_through_the_own_shadow_generate(blam_tags::game::GameId::Halo3, "levels\\multi\\riverworld\\shaders\\riverworld_tree_leafa");
    }

    #[test]
    fn odst_the_self_shadow_casts_through_the_own_shadow_generate() {
        the_self_shadow_casts_through_the_own_shadow_generate(blam_tags::game::GameId::Halo3Odst, "levels\\dlc\\bunkerworld\\shaders\\bunkerworld_treebranch");
    }
}

// ---- from Baboon app/model_preview/h3/shadow.rs

// Halo 3's and ODST's self shadow: drawn through the dx9 passes with its
// own map size, bias and light, and applied after the opaque pass.

use blam_sim::render::render_blend_dx9::Dx9Blend;
use blam_sim::render::render_blend_dx9::Dx9BlendEquation;
use blam_sim::render::render_blend_dx9::Dx9BlendFactor;
use blam_sim::render_methods::render_state_dx9::Dx9Compare;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_method_submit_dx9::PASS_GLSL_VERSION;
use crate::render::render_lightmap_shadows_dx9::shadow_pass;
use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
use blam_sim::render::render_objects_static_lighting::dominant_light;
use crate::render::lighting_interface::frame_probe;
use blam_sim::render::render_objects_static_lighting::gen3_shadow_alpha;

/// `c_rasterizer::render_globals.k_shadow_resolution`.
pub const H3_SHADOW_MAP_SIZE: i32 = 512;

/// `set_shadow_generate_mode`'s bias, the second in depth units.
pub const H3_SHADOW_SLOPE_BIAS: f32 = 1.414;

pub const H3_SHADOW_DEPTH_BIAS: f32 = 0.003;

/// Which way an object's shadow falls from and how dark it is: the dominant
/// light, whose shadow fades out as the probe grows even.
pub fn h3_shadow_light(frame: &ModelGpuFrame) -> ([f32; 3], f32) {
    let ([x, y, z, _], _, contrast) = dominant_light(&frame_probe(frame));
    ([x, y, z], gen3_shadow_alpha(contrast))
}

pub const H3_SHADOW_APPLY_BIAS: f32 = -0.00002;

/// `shadow_apply_bilinear`'s pixel shader in the preview's box: one object
/// filling the map. `FASTER_SHADOWS` at `DX_VERSION` 11 leaves no slope to bias
/// by, that being the shadow generate's own.
pub const H3_SHADOW_APPLY: &str =
    include_str!("shaders/shadow_apply.glsl");

/// The self shadow's apply after the opaque pass, through the dx9 shadow
/// passes' mask stage: the map's shadow multiplied over what drew.
pub fn shadow_apply_pass() -> (Dx9Layer, Dx9DrawPass) {
    (
        Dx9Layer::ShadowApply,
        Dx9DrawPass {
            depth_bias: H3_SHADOW_APPLY_BIAS,
            // The accumulation's alpha is what covers the background.
            channels: [true, true, true, false],
            blend: Some(Dx9Blend {
                equation: Dx9BlendEquation::Add,
                source: Dx9BlendFactor::Zero,
                destination: Dx9BlendFactor::SrcAlpha,
                constant: [0; 4],
            }),
            ..shadow_pass(
                Dx9VertexStage::ShadowMask,
                format!("{PASS_GLSL_VERSION}{H3_SHADOW_APPLY}"),
                // The lit pass's depth is another program's: near, not equal.
                Dx9Compare::LessOrEqual,
                false,
            )
        },
    )
}
