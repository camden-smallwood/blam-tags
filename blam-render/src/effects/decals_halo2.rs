//! Halo 2's runtime decals on the wgpu renderer (package LV-2): H2-E's
//! decal meshes (`structure_runtime_decals_halo2`: placed, clipped to the
//! collision surfaces, world positions and decal UVs) drawn as
//! `rasterizer_decals_draw` draws them (M `0x92F4D0`, 3-h2-carryover §8.4).
//!
//! - **Pixel side**: the five embedded blobs (table `M 0xEBC4FC`), from the
//!   kit's executables through H2-X's translator ([`screen_stage`]'s
//!   translation and re-binding), by the decal's `layer`:
//!
//!   | Layer | Blob | Blend |
//!   |---|---|---|
//!   | 0, 1 lit alpha-blend | `decal.lit_alpha_blend` | ONE, INVSRCALPHA |
//!   | 2 double multiply | `decal.multiply`, `decal_scalar` 0.5 | DESTCOLOR, SRCCOLOR |
//!   | 3 multiply | `decal.multiply`, `decal_scalar` 1 | DESTCOLOR, ZERO |
//!   | 4 max | `decal.max` | ONE, ONE, MAX |
//!   | 5 add | `decal.add` | ONE, INVSRCALPHA |
//!   | 6 error | `decal.error` | none, no depth test |
//!
//! - **Vertex side** (global vertex shader 3, `decal.vertex_shader`): the
//!   world position through the view, the decal UV in `TEXCOORD0`, the
//!   decal's colour (c202, rgba; its alpha fades an effect's decal at the
//!   end of its life, [`Halo2DecalLife`]) in `COLOR0`. Written here in WGSL
//!   (the tag's HLSL reads the engine's constant bank, not reduced): the
//!   outputs are the table's.
//! - **State**: the bitmap linear with mips, clamped; colour writes RGB only;
//!   depth `LESSEQUAL` (reversed: `GreaterEqual`), no depth write, the depth
//!   bias [`DECAL_DEPTH_BIAS`]; `cull
//!   CCW`, the structure's own culling (`CullKey::BACK`, as the object and
//!   structure passes map D3D's CCW cull). The level gate checks that H2-E's
//!   fans are wound as the structure's triangles are (`winding`).
//! - **Stages**: layer 0 in `h2 decals 0` (before self-illumination), 1 in
//!   `h2 decals 1`, 2–6 in `h2 decals 2-6` (`render_scene` steps 6, 10, 12).

use crate::rasterizer::rasterizer_vertex_definitions::position_texcoord_layout;
use std::fmt::Write as _;
use std::sync::Arc;

use blam_sim::structures::structure_runtime_decals_halo2::{Halo2DecalLife, Halo2DecalMesh};

use crate::render::views::render_player_view_halo2::entries;
use crate::render::screen_postprocess_halo2::H2ScreenStage;
use crate::render::screen_postprocess_halo2::screen_stage;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::render_methods::render_method_submit_halo2::h2_depth_bias;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_state_dx9::Dx9DepthBias;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::{Attribute, UniformBlock, ValueType};

/// Bytes of a decal vertex: position, then the decal UV.
pub const DECAL_STRIDE: u32 = 20;

/// `decal.layer`'s blob, its `decal_scalar` where it has one, and the stage
/// it draws in (module doc).
pub fn decal_role(layer: u8) -> (Role, Option<f32>, EntryName) {
    match layer {
        0 => (Role::DecalLitAlphaBlend, None, entries::DECALS_PRELIGHT),
        1 => (Role::DecalLitAlphaBlend, None, entries::DECALS_ALPHA_BLEND),
        2 => (Role::DecalMultiply, Some(0.5), entries::DECALS_LATE),
        3 => (Role::DecalMultiply, Some(1.0), entries::DECALS_LATE),
        4 => (Role::DecalMax, None, entries::DECALS_LATE),
        5 => (Role::DecalAdd, None, entries::DECALS_LATE),
        _ => (Role::DecalError, None, entries::DECALS_LATE),
    }
}

/// `layer`'s pass state (module doc).
pub fn decal_state(layer: u8) -> PassState {
    let component = |src, dst, operation| wgpu::BlendComponent { src_factor: src, dst_factor: dst, operation };
    use wgpu::{BlendFactor as F, BlendOperation as O};
    let over = component(F::One, F::OneMinusSrcAlpha, O::Add);
    let blend = match layer {
        0 | 1 | 5 => Some(over),
        2 => Some(component(F::Dst, F::Src, O::Add)),
        3 => Some(component(F::Dst, F::Zero, O::Add)),
        4 => Some(component(F::One, F::One, O::Max)),
        _ => None,
    };
    let compare = if layer >= 6 { wgpu::CompareFunction::Always } else { wgpu::CompareFunction::GreaterEqual };
    let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
    PassState {
        blend: [BlendKey::new(blend.map(|c| wgpu::BlendState { color: c, alpha: c })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(compare),
        cull: CullKey::BACK,
        bias: h2_depth_bias(DECAL_DEPTH_BIAS),
        write_mask: [rgb, 0, 0, 0],
        ..PassState::default()
    }
}

/// What the game draws its decals and its decorators at, whatever a
/// decorator's shader adds (Halo 2 MCC Sapien 0xA70B40, 0xAA8BE0).
pub const DECAL_DEPTH_BIAS: Dx9DepthBias = Dx9DepthBias { offset: -1e-4, slope_scale: 0.0 };

/// The vertex stage for a pixel shader of `rows` `cb0` rows: its block is
/// those rows, then the view-projection, the colour and `window`: when the
/// decal is born and dies, and the clock.
pub fn decal_vertex_stage(rows: u32) -> ShaderStage {
    let pad = if rows > 0 { format!("    pixel_rows: array<vec4<f32>, {rows}>,\n") } else { String::new() };
    let mut outputs = String::new();
    let mut writes = String::new();
    for n in 1..8 {
        let _ = writeln!(outputs, "    @location({}) tc{n}: vec4<f32>,", 3 + n);
        let _ = writeln!(writes, "    out.tc{n} = vec4<f32>(0.0, 0.0, 0.0, 1.0);");
    }
    let source = format!(
        r#"struct DecalBlock {{
{pad}    view_projection: mat4x4<f32>,
    color: vec4<f32>,
    window: vec4<f32>,
}}
@group(0) @binding(0) var<uniform> decal: DecalBlock;

struct VsIn {{
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
}}

struct VsOut {{
    @builtin(position) position: vec4<f32>,
    @location(1) color0: vec4<f32>,
    @location(2) color1: vec4<f32>,
    @location(3) tc0: vec4<f32>,
{outputs}}}

@vertex
fn vs_h2_decal(v: VsIn) -> VsOut {{
    var out: VsOut;
    var clip = decal.view_projection * vec4<f32>(v.position, 1.0);
    clip.y = -clip.y;
    // An effect's decal stands from window.x to window.y of the clock (window.z).
    if (decal.window.z < decal.window.x || decal.window.z >= decal.window.y) {{
        clip = vec4<f32>(0.0, 0.0, -2.0, 1.0);
    }}
    out.position = clip;
    out.color0 = decal.color;
    out.color1 = vec4<f32>(1.0);
    out.tc0 = vec4<f32>(v.uv, 0.0, 1.0);
{writes}    return out;
}}
"#
    );
    ShaderStage { label: "halo 2 decal vertex", source: StageSource::Wgsl(Arc::from(source)), entry: "vs_h2_decal".to_owned() }
}

/// One decal as a material: its layer's blob, its bitmap, its colour.
pub struct H2DecalMaterial {
    entry: EntryName,
    stage: H2ScreenStage,
    vertex: ShaderStage,
    pass_ref: PassRef,
    textures: Vec<MaterialTexture>,
    /// `cb0`'s bytes (`rows × 16`).
    constants: Vec<u8>,
    color: [f32; 4],
    /// When it stands, level clock seconds (an effect's decal, H2-FX-AUDIT;
    /// a scenario decal always does).
    window: [f32; 2],
    /// How it fades before its window ends.
    life: Halo2DecalLife,
}

/// A decal that always stands.
pub const ALWAYS: [f32; 2] = [-1.0e30, 1.0e30];

/// `color` as a decal of `life` is drawn in it at `age`.
fn color_at([r, g, b, a]: [f32; 4], life: Halo2DecalLife, age: f32) -> [f32; 4] {
    [r, g, b, a * (f32::from(life.alpha(age)) / 255.0)]
}

impl H2DecalMaterial {
    /// `layer`'s pass from `library` sampling `bitmap`, in `color`.
    pub fn new(library: &Library, layer: u8, bitmap: &MaterialTexture, color: [f32; 4]) -> Result<Self, String> {
        let (role, scalar, entry) = decal_role(layer);
        let stage = screen_stage(library, role)?;
        let rows = stage.rows as usize * 16;
        let mut constants = match (&stage.constants, scalar) {
            (Some(cb), Some(k)) => cb.pack(rows, &[("decal_scalar", &[k])]).map_err(|error| format!("{}: {error}", role.name()))?,
            _ => Vec::new(),
        };
        constants.resize(rows, 0);
        let vertex = decal_vertex_stage(stage.rows);
        let mut interface = (*stage.interface).clone();
        interface.block = Some(UniformBlock { size: (rows + 96) as u32, members: Vec::new() });
        interface.attributes = vec![
            Attribute { semantic: "POSITION0".to_owned(), location: 0, ty: ValueType::Vec3 },
            Attribute { semantic: "TEXCOORD0".to_owned(), location: 2, ty: ValueType::Vec2 },
        ];
        let pass_ref = PassRef {
            vertex: vertex.id(),
            fragment: Some(stage.fragment.id()),
            layout: position_texcoord_layout().id(),
            interface: Some(Arc::new(interface)),
            state: decal_state(layer),
        };
        let textures = stage.texture_slots.iter().map(|_| bitmap.clone()).collect();
        Ok(Self { entry, stage, vertex, pass_ref, textures, constants, color, window: ALWAYS, life: Halo2DecalLife::default() })
    }

    /// It stands from `born` to `dies` on the level clock, aging by `life`
    /// (an effect's decal, `games::halo2::effect_decals`).
    pub fn with_window(self, born: f32, dies: f32, life: Halo2DecalLife) -> Self {
        Self { window: [born, dies.min(ALWAYS[1])], life, ..self }
    }

    /// The whole block for a draw from `view` at the clock's `time`.
    pub fn block_for(&self, view: &View, time: f32) -> Vec<u8> {
        let mut bytes = self.constants.clone();
        let [born, dies] = self.window;
        let color = color_at(self.color, self.life, time - born);
        for value in view.view_projection().iter().flatten().chain(&color).chain(&[born, dies, time, 0.0]) {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }
}

impl MaterialPasses for H2DecalMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| self.pass_ref.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == self.entry { self.textures.clone() } else { Vec::new() }
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        (entry == self.entry).then(|| self.block_for(draw.view, draw.scene.constants.view.time))
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.vertex, &self.stage.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// A decal bitmap's sampler: linear with mips, clamped.
pub const DECAL_SAMPLER: SamplerState = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Trilinear, anisotropy: 1, border: None, lod: [None; 2] };

/// `decal`'s mesh: its vertices in [`position_texcoord_layout`], its triangles, one part
/// of `material`.
pub fn decal_mesh(decal: &Halo2DecalMesh, material: MaterialId) -> MeshDesc {
    let mut vertices = Vec::with_capacity(decal.vertices.len() * DECAL_STRIDE as usize);
    for v in &decal.vertices {
        for value in v.position.iter().chain(&v.texcoord) {
            vertices.extend_from_slice(&value.to_le_bytes());
        }
    }
    let indices: Vec<u32> = decal.triangles.iter().flatten().map(|&i| u32::from(i)).collect();
    MeshDesc {
        layout: position_texcoord_layout(),
        vertices: Arc::from(vertices),
        parts: vec![MeshPart { index_start: 0, index_count: indices.len() as u32, material, kind: PartKind::Transparent, sort: None }],
        indices: Arc::from(indices),
        streams: Vec::new(),
        bounds: Aabb::from_points(decal.vertices.iter().map(|v| v.position)),
    }
}

/// The unit right-hand normal of the triangle `a b c` (`(b − a) × (c − a)`);
/// `None` for a degenerate one.
#[cfg(any(test, feature = "test-support"))]
pub fn right_hand_normal(a: [f32; 3], b: [f32; 3], c: [f32; 3]) -> Option<[f32; 3]> {
    let (u, w) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
    let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    (length > 1e-8).then(|| n.map(|c| c / length))
}

/// The right-hand normal of `decal`'s first triangle (a gate's camera faces
/// it; its winding is checked against the structure's).
#[cfg(any(test, feature = "test-support"))]
pub fn decal_normal(decal: &Halo2DecalMesh) -> Option<[f32; 3]> {
    let t = decal.triangles.first()?;
    let p = |i: u16| decal.vertices.get(usize::from(i)).map(|v| v.position);
    right_hand_normal(p(t[0])?, p(t[1])?, p(t[2])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each layer's blob, scalar and stage follow the table; the multiply
    /// layers differ only in their scalar and blend (the control: they are
    /// not one state).
    #[test]
    fn layers_follow_rasterizer_decals_draw() {
        assert_eq!(decal_role(0).2, entries::DECALS_PRELIGHT);
        assert_eq!(decal_role(1).2, entries::DECALS_ALPHA_BLEND);
        assert_eq!((decal_role(2).0, decal_role(2).1), (Role::DecalMultiply, Some(0.5)));
        assert_eq!((decal_role(3).0, decal_role(3).1), (Role::DecalMultiply, Some(1.0)));
        assert_eq!(decal_role(9).0, Role::DecalError);
        assert_ne!(decal_state(2), decal_state(3));
        let max = decal_state(4).blend[0].state().unwrap();
        assert_eq!(max.color.operation, wgpu::BlendOperation::Max);
        assert_eq!(decal_state(6).depth_compare.function(), wgpu::CompareFunction::Always);
        assert_eq!(decal_state(0).depth_compare.function(), wgpu::CompareFunction::GreaterEqual);
        assert!(!decal_state(0).depth_write && decal_state(0).write_mask[0] == 0x7, "RGB only, no depth write");
        assert!(decal_state(6).blend[0].state().is_none());
        assert_eq!(decal_state(0).cull, CullKey::BACK, "the table's cull CCW, as the structure's");
        for layer in 0..=6 {
            let bias = decal_state(layer).bias.state();
            assert_eq!((bias.constant, bias.slope_scale), (1677, 0.0), "nearer, by steps of a float depth, not by a part of the window's");
        }
    }

    /// The vertex stage validates in naga with and without pixel rows, and
    /// writes every input a translated pixel stage can read.
    #[test]
    fn the_decal_vertex_stage_validates() {
        for rows in [0, 1] {
            let StageSource::Wgsl(text) = decal_vertex_stage(rows).source else { panic!("WGSL") };
            assert!(text.contains("@location(10) tc7") && text.contains("out.color0 = decal.color;"));
            assert!(text.contains("decal.window.z < decal.window.x"), "an effect decal's window");
            let module = naga::front::wgsl::parse_str(&text).unwrap();
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
        }
    }

    /// An effect's decal fades by its color's alpha alone; a scenario's, which
    /// has no life, keeps its color whatever the clock (the control).
    #[test]
    fn a_decal_fades_by_its_alpha() {
        let color = [0.5, 0.25, 1.0, 1.0];
        let life = Halo2DecalLife { lifetime: 8.0, decay: 4.0 };
        assert_eq!(color_at(color, life, 3.0), color);
        assert_eq!(color_at(color, life, 6.0), [0.5, 0.25, 1.0, 128.0 / 255.0]);
        assert_eq!(color_at(color, Halo2DecalLife::default(), 1000.0 - ALWAYS[0]), color);
    }

    /// A decal's mesh keeps its triangles and UVs; its normal faces out of
    /// the fan's winding; a degenerate one has none (the control).
    #[test]
    fn decal_meshes_and_normals() {
        use blam_sim::structures::structure_runtime_decals_halo2::Halo2DecalVertex;
        let vertex = |x: f32, y: f32| Halo2DecalVertex { position: [x, y, 2.0], texcoord: [x, y] };
        let decal = Halo2DecalMesh { vertices: vec![vertex(0.0, 0.0), vertex(1.0, 0.0), vertex(0.0, 1.0)], triangles: vec![[0, 1, 2]], ..Halo2DecalMesh::default() };
        let mesh = decal_mesh(&decal, MaterialId(4));
        assert_eq!((mesh.vertices.len(), mesh.indices.len(), mesh.parts[0].material), (60, 3, MaterialId(4)));
        assert_eq!(f32::from_le_bytes(mesh.vertices[32..36].try_into().unwrap()), 1.0, "vertex 1's u");
        assert_eq!(decal_normal(&decal), Some([0.0, 0.0, 1.0]));
        let flat = Halo2DecalMesh { vertices: vec![vertex(0.0, 0.0); 3], triangles: vec![[0, 1, 2]], ..Halo2DecalMesh::default() };
        assert_eq!(decal_normal(&flat), None);
    }
}
