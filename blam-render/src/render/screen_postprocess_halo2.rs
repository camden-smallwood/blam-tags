//! Halo 2's full-screen passes that ship no source (fog, bloom, gamma), on
//! the wgpu renderer (H2-B): the pixel shaders H2-X's translator finds in the
//! user's kit executables (`core::dxbc`: `Library` by role, WGSL out),
//! re-bound to the renderer's convention, with the engine's own full-screen
//! vertex side written here.
//!
//! - **Bindings.** The translator puts a shader's resources in one group; the
//!   executor's standard layout keeps the block in group 0 (binding 0,
//!   dynamic offset) and textures and samplers in group 1 (texture `k` at
//!   `2k`, its sampler at `2k + 1`). [`remap`](blam_shade::interface::remap) moves each `t<n>` to the next
//!   texture place in declaration order and each `s<n>` beside the texture of
//!   its slot (else to a free place), and keeps `cb0` at group 0 binding 0.
//!   A shader with another constant buffer, or more samplers than textures,
//!   is refused.
//! - **Vertex side** (`rasterizer_fullscreen_pass_draw` `M 0x945310`,
//!   3-h2-carryover §1.4): four corners `c` in {0,1}², position
//!   `(2c.x − 1, 1 − 2c.y, z, 1)`, white colours, and each texture
//!   coordinate an affine function of the corner, `A·c.x + B·c.y + K`
//!   ([`ScreenCoord`]): the screen UV, the half-texel UV, or a constant
//!   (the fog's depth scale and offset). The vertex stage reads them past the
//!   pixel shader's `cb0` rows in the same block, which [`H2ScreenMaterial`]
//!   writes whole (`draw_block`).
//! - **Draws.** A screen pass is a material on one part of the screen quad
//!   ([`screen_quad`]), tagged [`H2_SCREEN`], drawn by a stage whose own
//!   visible set names the quad (the quad is not culled with the scene).
//!
//! Halo 2's object frame's full-screen passes on the wgpu renderer
//! (SW-H2b): the screen quad's alpha fills and the bloom, so the GL
//! preview stays the pixel oracle of what they change.
//!
//! - **Alpha fills** ([`H2AlphaFill`]): the alpha-only clears the GL
//!   preview makes over the picture, drawn as the screen quad with only
//!   alpha written and no depth test: alpha to 1 after a masked gel light
//!   (`draw_h2_gel_lights`: `color_mask(alpha)`, `clear(0, 0, 0, 1)`), and
//!   alpha to 0 before the bloom layers (`draw_h2_bloom`: `clear(0, 0, 0,
//!   0)` under the same mask).
//! - **Bloom** ([`H2ObjectBloom`]): the level frame's chain
//!   (`level_frame`, `rasterizer_postprocess_scene` M `0x90CCA0`), the kit's
//!   own pixel shaders translated from its DXBC (`screen::screen_stage`):
//!   resolve, threshold into `bloom_downsampled`, two copies down to
//!   `bloom_primary`, four blurs, then the composite onto the picture. Its
//!   values are the level's with no fog or sky override (`H2Bloom`'s
//!   defaults: threshold 0.9, brightness 0.375, `rasterizer_postprocess_scene`
//!   with no override, as `h2/bloom.rs` says a lone model takes), and the
//!   self-illumination flag `F` on when the object has a bloom layer
//!   (`selfibloomination`, template layer `bloom`) or its hologram bloom.
//!   The composite writes colour only (`h2/bloom.rs` `add_state`: inverse
//!   destination colour and one, alpha kept). The threshold and the
//!   composite read at the scene's half-texel UV, the copies and the blurs
//!   at the corner (S4-H2, `level_frame::bloom_vertex`, read in
//!   `halo2_tag_test`).
//!
//! `[deviation: the GL preview's bloom (`h2/bloom.rs`) is its own GLSL, a
//! quarter-size target and two nine-tap Gaussian blurs; this chain is the
//! game's own (480, 240, 120 lines, four four-tap blurs). The gate against
//! the GL preview shows how far apart the two are; the game's is the one
//! ported, as the level's bloom.]`

use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};
use blam_tags::bitmap::SubresourceOrder;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_states::PassState;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_textures::TextureKind;
use blam_tags::math::real_math::Aabb;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render::render_mesh::VertexAttribute;
use crate::render::render_mesh::VertexFormat;
use crate::render::render_mesh::VertexLayout;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
use blam_sim::visibility::visibility_collection::FadeRange;
use crate::render::render_instance::Instance;
use crate::render::render_instance::InstanceLighting;
use crate::render_methods::render_method_submit::MaterialId;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_mesh::MeshId;
use crate::render::render_mesh::MeshPart;
use crate::render::render_mesh::PartKind;
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::VertexKind;
use blam_shade::dxbc::reflect::ConstantBuffer;
use blam_shade::dxbc::{Library, Role};
use blam_shade::interface::{
    TRANSLATED_BINDINGS, remap,
    Attribute, SamplerBinding, TextureBinding, TextureKind as InterfaceTextureKind, UniformBlock, ValueType, WgpuInterface, sampler_binding,
    texture_binding,
};
use crate::render::views::render_player_view_halo2::BLOOM_DOWNSAMPLED;
use crate::render::views::render_player_view_halo2::BLOOM_DOWNSAMPLED2;
use crate::render::views::render_player_view_halo2::BLOOM_PRIMARY;
use crate::render::views::render_player_view_halo2::BLOOM_SECONDARY;
use crate::render::views::render_player_view_halo2::H2Bloom;
use crate::render::views::render_player_view_halo2::RESOLVED_TARGET;
use crate::render::views::render_player_view_halo2::bloom_size;
use crate::render::views::render_player_view_halo2::bloom_vertex;
use crate::render::views::render_player_view_halo2::blur_kernels;
use crate::render::views::render_player_view_halo2::entries;
use crate::render_methods::render_method_submit_halo2::H2_TARGET_FORMAT;
use crate::rasterizer::rasterizer_shader_definitions_halo2::H2Stages;
use blam_shade::link_dx9::link_translated;
use blam_sim::render::render_view::View;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetSet;
use crate::render::render::HEADER_BYTES;
use blam_tags::tag_file_backends::TagSource;

/// The tag of the screen quad's instance ([`DrawableTags::SCREEN`]).
pub const H2_SCREEN: DrawableTags = DrawableTags::SCREEN;

/// The texture coordinates a full-screen pass writes (`TEXCOORD0..7`).
pub const SCREEN_COORDS: usize = 8;

/// One texture coordinate of a full-screen pass: `a·c.x + b·c.y + k`, `w`
/// 1, for the corner `c` in {0,1}².
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ScreenCoord {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub k: [f32; 3],
}

impl ScreenCoord {
    /// The "screen UV" (`M 0x9459E0`) of a full-viewport pass: the corner
    /// itself, no half-texel offset.
    pub const fn screen() -> Self {
        Self { a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0], k: [0.0; 3] }
    }

    /// The "half-texel UV" (`M 0x9457A0`) of a `width`×`height` viewport.
    pub fn half_texel(width: u32, height: u32) -> Self {
        Self { a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0], k: [0.5 / width.max(1) as f32, 0.5 / height.max(1) as f32, 0.0] }
    }

    /// The game's half-texel UV (`M 0x9457A0`: `corner + 0.5 / bounds`,
    /// the bounds a `width`×`height` viewport) as this renderer's targets
    /// hold it (S4-H2). The game's rows run top-down, so its `+½` texel in
    /// v reaches half a row toward the picture's bottom; the targets here
    /// keep GL's rows (bottom-up: every shader turns y, `camera/projection.rs`
    /// finding 7) while a screen pass maps memory rows onto UV rows, so the
    /// same half row toward the bottom is `−½` in v. u is unturned.
    pub fn half_texel_turned(width: u32, height: u32) -> Self {
        Self { a: [1.0, 0.0, 0.0], b: [0.0, 1.0, 0.0], k: [0.5 / width.max(1) as f32, -0.5 / height.max(1) as f32, 0.0] }
    }

    /// The same value at every corner.
    pub const fn constant(k: [f32; 3]) -> Self {
        Self { a: [0.0; 3], b: [0.0; 3], k }
    }

    /// Its value at corner `c`.
    #[cfg(test)]
    pub fn at(&self, c: [f32; 2]) -> [f32; 3] {
        std::array::from_fn(|i| self.a[i] * c[0] + self.b[i] * c[1] + self.k[i])
    }
}

/// The vertex side's values: the texture coordinates and the clip depth
/// (`z = 1`, far, which reversed depth stores as 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenVertex {
    pub coords: [ScreenCoord; SCREEN_COORDS],
    pub depth: f32,
}

impl Default for ScreenVertex {
    /// Every coordinate the screen UV, at the far plane.
    fn default() -> Self {
        Self { coords: [ScreenCoord::screen(); SCREEN_COORDS], depth: 0.0 }
    }
}

impl ScreenVertex {
    /// Bytes past the pixel shader's rows: 24 rows of coordinates, a row
    /// holding the depth.
    pub const BYTES: usize = (SCREEN_COORDS * 3 + 1) * 16;

    /// The block's vertex-side bytes ([`Self::BYTES`]).
    pub fn bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::BYTES);
        let mut row = |values: [f32; 3], w: f32| {
            for value in values.into_iter().chain([w]) {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        };
        for coord in &self.coords {
            row(coord.a, 0.0);
            row(coord.b, 0.0);
            row(coord.k, 0.0);
        }
        row([self.depth, 0.0, 0.0], 0.0);
        bytes
    }
}

/// The vertex stage of a pass whose pixel shader reads `rows` rows of `cb0`
/// (see the module doc): its block is those rows, then [`ScreenVertex`].
pub fn screen_vertex_stage(rows: u32) -> ShaderStage {
    let pad = if rows > 0 { format!("    pixel_rows: array<vec4<f32>, {rows}>,\n") } else { String::new() };
    let mut outputs = String::new();
    let mut writes = String::new();
    for n in 0..SCREEN_COORDS {
        let _ = writeln!(outputs, "    @location({}) tc{n}: vec4<f32>,", 3 + n);
        let _ = writeln!(writes, "    out.tc{n} = coord({n}u, v.corner);");
    }
    let source = format!(
        r#"struct ScreenBlock {{
{pad}    coords: array<vec4<f32>, {coord_rows}>,
    misc: vec4<f32>,
}}
@group(0) @binding(0) var<uniform> screen: ScreenBlock;

struct VsIn {{
    @location(0) corner: vec2<f32>,
}}

struct VsOut {{
    @builtin(position) position: vec4<f32>,
    @location(1) color0: vec4<f32>,
    @location(2) color1: vec4<f32>,
{outputs}}}

fn coord(n: u32, c: vec2<f32>) -> vec4<f32> {{
    let a = screen.coords[n * 3u].xyz;
    let b = screen.coords[n * 3u + 1u].xyz;
    let k = screen.coords[n * 3u + 2u].xyz;
    return vec4<f32>(a * c.x + b * c.y + k, 1.0);
}}

@vertex
fn vs_h2_screen(v: VsIn) -> VsOut {{
    var out: VsOut;
    out.position = vec4<f32>(2.0 * v.corner.x - 1.0, 1.0 - 2.0 * v.corner.y, screen.misc.x, 1.0);
    out.color0 = vec4<f32>(1.0);
    out.color1 = vec4<f32>(1.0);
{writes}    return out;
}}
"#,
        coord_rows = SCREEN_COORDS * 3,
    );
    ShaderStage { label: "halo 2 screen vertex", source: StageSource::Wgsl(Arc::from(source)), entry: "vs_h2_screen".to_owned() }
}

/// The screen quad's vertex: the corner, two floats at location 0.
pub fn screen_layout() -> VertexLayout {
    VertexLayout { stride: 8, attributes: vec![VertexAttribute { location: 0, format: VertexFormat::Float32x2, offset: 0 }] }
}

/// The four corners as two triangles, one part per material in
/// `materials` (each its own pass, drawn by its own stage).
pub fn screen_quad(materials: &[MaterialId]) -> MeshDesc {
    let corners: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    let vertices: Vec<u8> = corners.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
    let parts = materials
        .iter()
        .map(|material| MeshPart { index_start: 0, index_count: 6, material: *material, kind: PartKind::Opaque, sort: None })
        .collect();
    MeshDesc {
        layout: screen_layout(),
        vertices: Arc::from(vertices),
        indices: Arc::from([0u32, 1, 2, 2, 1, 3].as_slice()),
        parts,
        streams: Vec::new(),
        bounds: Aabb { min: [0.0; 3], max: [1.0, 1.0, 0.0] },
    }
}

/// The screen quad's instance of mesh `mesh`, tagged [`H2_SCREEN`].
pub fn screen_instance(mesh: MeshId) -> Instance {
    Instance {
        mesh,
        transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        lighting: InstanceLighting::None,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: None,
        tags: H2_SCREEN,
        pick: PickId::NONE,
    }
}

/// One full-screen role's stages, ready to draw.
#[derive(Debug, Clone)]
pub struct H2ScreenStage {
    pub role: Role,
    pub vertex: ShaderStage,
    pub fragment: ShaderStage,
    /// The texture slot (`t<n>`) of each texture place, in binding order.
    pub texture_slots: Vec<u32>,
    /// `cb0` rows the pixel shader reads (0 for none).
    pub rows: u32,
    /// `cb0` as reflection gives it, to write constants by name.
    pub constants: Option<ConstantBuffer>,
    pub interface: Arc<WgpuInterface>,
}

impl H2ScreenStage {
    /// The block's bytes: `cb0` (rows × 16) then the vertex side's values.
    pub fn block_size(&self) -> usize {
        self.rows as usize * 16 + ScreenVertex::BYTES
    }
}

/// `role`'s pixel shader from `library` as a screen stage, or why not.
pub fn screen_stage(library: &Library, role: Role) -> Result<H2ScreenStage, String> {
    let (shader, translation) = library.translate(role, &TRANSLATED_BINDINGS).map_err(|error| format!("{}: {error}", role.name()))?;
    if translation.entry != "ps_main" {
        return Err(format!("{}: not a pixel shader", role.name()));
    }
    let (wgsl, texture_slots) = remap(&translation).map_err(|why| format!("{}: {why}", role.name()))?;
    let rows = translation.constant_buffers.first().map_or(0, |cb| cb.rows);
    let constants = shader.reflection.constant_buffer_at(0).cloned();
    let interface = WgpuInterface {
        block: Some(UniformBlock { size: (rows as usize * 16 + ScreenVertex::BYTES) as u32, members: Vec::new() }),
        textures: texture_slots
            .iter()
            .enumerate()
            .map(|(k, slot)| TextureBinding { name: format!("t{slot}"), kind: InterfaceTextureKind::D2, binding: texture_binding(k as u32), sampler_slot: k as u32 })
            .collect(),
        samplers: (0..texture_slots.len() as u32).map(|k| SamplerBinding { slot: k, binding: sampler_binding(k) }).collect(),
        buffers: Vec::new(),
        attributes: vec![Attribute { semantic: "POSITION0".to_owned(), location: 0, ty: ValueType::Vec2 }],
        varyings: Vec::new(),
    };
    Ok(H2ScreenStage {
        role,
        vertex: screen_vertex_stage(rows),
        fragment: ShaderStage { label: role.name(), source: StageSource::Wgsl(Arc::from(wgsl)), entry: "ps_main".to_owned() },
        texture_slots,
        rows,
        constants,
        interface: Arc::new(interface),
    })
}

/// A screen pass's state: no depth write, nothing culled, `blend` on the
/// one target, depth tested by `compare` (`Always` for none).
pub fn screen_state(blend: BlendKey, compare: wgpu::CompareFunction) -> PassState {
    PassState {
        blend: [blend; 4],
        depth_write: false,
        depth_compare: CompareKey::new(compare),
        cull: CullKey::NONE,
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

/// A linear, clamped sampler (the fog's gradient, the bloom's sources).
pub const LINEAR_CLAMP: SamplerState = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };

/// One full-screen pass as a material: its stage, its textures by place,
/// and the block it draws with (see the module doc).
pub struct H2ScreenMaterial {
    entry: EntryName,
    stage: H2ScreenStage,
    pass_ref: PassRef,
    textures: Vec<MaterialTexture>,
    blend_constant: Option<[f64; 4]>,
    block: Mutex<Vec<u8>>,
}

impl H2ScreenMaterial {
    /// `stage` drawn for `entry` with `state`, sampling `textures` (by place:
    /// the texture slots' order, [`H2ScreenStage::texture_slots`]).
    pub fn new(stage: H2ScreenStage, entry: EntryName, state: PassState, textures: Vec<MaterialTexture>, blend_constant: Option<[f64; 4]>) -> Result<Self, String> {
        if textures.len() != stage.texture_slots.len() {
            return Err(format!("{}: {} textures for {} places", stage.role.name(), textures.len(), stage.texture_slots.len()));
        }
        let pass_ref = PassRef {
            vertex: stage.vertex.id(),
            fragment: Some(stage.fragment.id()),
            layout: screen_layout().id(),
            interface: Some(stage.interface.clone()),
            state,
        };
        let block = Mutex::new(vec![0; stage.block_size()]);
        let material = Self { entry, stage, pass_ref, textures, blend_constant, block };
        material.set(&[], &ScreenVertex::default())?;
        Ok(material)
    }

    pub fn role(&self) -> Role {
        self.stage.role
    }

    /// The pass's values: `cb0`'s constants by name (as reflection places
    /// them; an unknown name is an error) and the vertex side's.
    pub fn set(&self, constants: &[(&str, &[f32])], vertex: &ScreenVertex) -> Result<(), String> {
        let rows = self.stage.rows as usize * 16;
        let mut bytes = match &self.stage.constants {
            Some(cb) => cb.pack(rows, constants).map_err(|error| format!("{}: {error}", self.stage.role.name()))?,
            None if constants.is_empty() => Vec::new(),
            None => return Err(format!("{}: constants given to a shader with none", self.stage.role.name())),
        };
        bytes.resize(rows, 0);
        bytes.extend(vertex.bytes());
        *self.block.lock().unwrap_or_else(PoisonError::into_inner) = bytes;
        Ok(())
    }

    /// The block as last set (tests).
    pub fn block_bytes(&self) -> Vec<u8> {
        self.block.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

impl MaterialPasses for H2ScreenMaterial {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| self.pass_ref.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == self.entry { self.textures.clone() } else { Vec::new() }
    }

    /// The whole block: `cb0`, then the vertex side (no header).
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        let _ = draw;
        (entry == self.entry).then(|| self.block_bytes())
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.stage.vertex, &self.stage.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        if entry == self.entry { self.blend_constant } else { None }
    }
}

/// `S`, the 16-entry ramp of `rasterizer\gradients.bitmap` (3-h2-carryover
/// §1.6, its processed pixel data): `255 × (1 − cos(π·i/15)) / 2`.
pub const GRADIENT_RAMP: [u8; 16] = [0, 3, 11, 24, 42, 64, 88, 114, 141, 167, 191, 213, 231, 244, 252, 255];

/// `gradients.bitmap` image 0 (`GLOBAL gradient separate`): `S(u)` in RGB,
/// `S(v)` in alpha, 16×16, no mips.
struct GradientSource;

impl TextureSource for GradientSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        let mut bytes = Vec::with_capacity(16 * 16 * 4);
        for &t in &GRADIENT_RAMP {
            for &s in &GRADIENT_RAMP {
                bytes.extend_from_slice(&[s, s, s, t]);
            }
        }
        Ok(OwnedTexture::Raw { format: wgpu::TextureFormat::Rgba8Unorm, kind: TextureKind::D2, width: 16, height: 16, mips: 1, order: SubresourceOrder::ChainMajor, bytes })
    }
}

/// `GLOBAL gradient separate`, linear and clamped, as the atmospheric pass
/// binds it at stage 2.
pub fn gradient_texture() -> MaterialTexture {
    MaterialTexture { key: TextureKey::new("<halo2 gradients 0>", 0), sampler: LINEAR_CLAMP, source: Arc::new(GradientSource) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The vertex side's bytes: three rows a coordinate, the depth last; a
    /// screen UV is the corner, a half texel adds half a texel.
    #[test]
    fn screen_coordinates_are_affine_in_the_corner() {
        assert_eq!(ScreenCoord::screen().at([1.0, 0.0]), [1.0, 0.0, 0.0]);
        let half = ScreenCoord::half_texel(100, 50).at([0.0, 1.0]);
        assert!((half[0] - 0.005).abs() < 1e-7 && (half[1] - 1.01).abs() < 1e-6 && half[2] == 0.0, "{half:?}");
        // S4-H2: the turned half texel moves u the same way and v the
        // other (the control: the plain half texel's v).
        let turned = ScreenCoord::half_texel_turned(100, 50).at([0.0, 1.0]);
        assert!((turned[0] - 0.005).abs() < 1e-7 && (turned[1] - 0.99).abs() < 1e-6 && turned[2] == 0.0, "{turned:?}");
        assert!((turned[1] - half[1]).abs() > 0.015);
        assert_eq!(ScreenCoord::constant([2.0, 0.0, -0.5]).at([1.0, 1.0]), [2.0, 0.0, -0.5]);
        let bytes = ScreenVertex { depth: 0.25, ..ScreenVertex::default() }.bytes();
        assert_eq!(bytes.len(), ScreenVertex::BYTES);
        let float = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!((float(0), float(16 + 4), float(SCREEN_COORDS * 48)), (1.0, 1.0, 0.25));
    }

    /// The vertex stage validates, with and without pixel rows ahead of its
    /// own, and writes every coordinate at the translator's locations.
    #[test]
    fn the_screen_vertex_stage_validates() {
        for rows in [0, 3] {
            let StageSource::Wgsl(text) = screen_vertex_stage(rows).source else { panic!("WGSL") };
            let module = naga::front::wgsl::parse_str(&text).unwrap_or_else(|error| panic!("{}\n{text}", error.emit_to_string(&text)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
            assert!(text.contains("@location(3) tc0") && text.contains("@location(10) tc7"));
            assert_eq!(text.contains("pixel_rows"), rows > 0);
        }
    }

    /// The gradient is the ramp: 0 at the left texel, 255 at the right, the
    /// alpha running down.
    #[test]
    fn the_gradient_holds_the_ramp() {
        let OwnedTexture::Raw { bytes, .. } = GradientSource.load().unwrap() else { panic!("raw") };
        assert_eq!((bytes[0], bytes[15 * 4], bytes[15 * 16 * 4 + 3]), (0, 255, 255));
        assert_eq!(bytes[5 * 4 + 1], 64);
    }

    /// Every full-screen role the level frame draws translates from the
    /// user's kit, re-binds, and validates with its vertex stage in naga.
    #[test]
    fn kit_screen_roles_bind_and_validate() {
        let Some(root) = blam_tags::test_kits::game_kit_tags(blam_tags::game::GameId::Halo2).and_then(|tags| tags.parent().map(std::path::Path::to_path_buf)).filter(|root| root.join("halo2_tag_test.exe").is_file()) else {
            eprintln!("kit_screen_roles_bind_and_validate: kit skipped (no Halo 2 kit executables)");
            return;
        };
        let library = blam_shade::dxbc::scan::cached(&root);
        let mut failures = Vec::new();
        for role in crate::render::views::render_player_view_halo2::SCREEN_ROLES {
            match screen_stage(&library, role) {
                Ok(stage) => {
                    let StageSource::Wgsl(text) = &stage.fragment.source else { unreachable!() };
                    let checked = naga::front::wgsl::parse_str(text).map_err(|error| error.emit_to_string(text)).and_then(|module| {
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&module)
                            .map(|_| ())
                            .map_err(|error| format!("{error:?}"))
                    });
                    match checked {
                        Ok(()) => eprintln!("NOTE {}: {} textures, {} rows", role.name(), stage.texture_slots.len(), stage.rows),
                        Err(why) => failures.push(format!("{}: {why}", role.name())),
                    }
                }
                Err(why) => failures.push(why),
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}

/// Alpha to 0 before the bloom layers.
pub const ALPHA_CLEAR: EntryName = EntryName("h2 object alpha clear");
/// Alpha to 1 after a masked gel light.
pub const ALPHA_FILL: EntryName = EntryName("h2 object alpha fill");

/// The screen quad's vertex (`screen::screen_layout`: the corner in {0,1}²
/// at location 0), through the translated link, as the water's alpha clear.
const FILL_VERTEX: &str = "#version 410 core\nuniform vec4 c[208];\nin vec4 a_POSITION0;\nvoid main() {\n    gl_Position = vec4(a_POSITION0.xy * 2.0 - 1.0, 0.0, 1.0);\n}\n";

/// The fill's colour, of which only alpha is written.
fn fill_pixel(alpha: f32) -> String {
    format!("#version 330\nout vec4 out_color;\nvec4 pixel_main() {{\n    return vec4(1.0, 1.0, 1.0, {alpha:?});\n}}\nvoid main() {{ out_color = pixel_main(); }}\n")
}

/// One alpha-only clear of the picture as the screen quad (see the module
/// doc).
pub struct H2AlphaFill {
    entry: EntryName,
    stages: H2Stages,
}

impl H2AlphaFill {
    /// The fill to `alpha` drawn for `entry`.
    pub fn new(entry: EntryName, alpha: f32) -> Result<Self, String> {
        Ok(Self { entry, stages: link_translated(FILL_VERTEX, &fill_pixel(alpha)).map(H2Stages::from)? })
    }

    /// Alpha only, unblended, depth always and unwritten, no cull.
    pub fn state() -> PassState {
        PassState {
            depth_write: false,
            depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
            cull: CullKey::NONE,
            write_mask: [wgpu::ColorWrites::ALPHA.bits() as u8, 0, 0, 0],
            ..PassState::default()
        }
    }
}

impl MaterialPasses for H2AlphaFill {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| PassRef {
            vertex: self.stages.vertex.id(),
            fragment: Some(self.stages.fragment.id()),
            layout: screen_layout().id(),
            interface: Some(self.stages.interface.clone()),
            state: Self::state(),
        })
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        let _ = entry;
        Vec::new()
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        if entry != self.entry {
            return Vec::new();
        }
        let size = self.stages.interface.block.as_ref().map_or(0, |block| block.size as usize);
        vec![0u8; size.saturating_sub(HEADER_BYTES)]
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.stages.vertex, &self.stages.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }
}

/// The bloom's passes in stage order: each entry, its role, the target it
/// draws into and the one it samples (`level_frame::h2_level_frame`'s, and
/// `H2LevelScreens::new`'s sources).
pub const BLOOM_PASSES: [(EntryName, Role, TargetRef, TargetRef); 8] = [
    (entries::BLOOM_THRESHOLD, Role::BloomThreshold, BLOOM_DOWNSAMPLED, RESOLVED_TARGET),
    (entries::BLOOM_COPY[0], Role::ScreenCopy, BLOOM_DOWNSAMPLED2, BLOOM_DOWNSAMPLED),
    (entries::BLOOM_COPY[1], Role::ScreenCopy, BLOOM_PRIMARY, BLOOM_DOWNSAMPLED2),
    (entries::BLOOM_BLUR[0], Role::BloomBlur4, BLOOM_SECONDARY, BLOOM_PRIMARY),
    (entries::BLOOM_BLUR[1], Role::BloomBlur4, BLOOM_PRIMARY, BLOOM_SECONDARY),
    (entries::BLOOM_BLUR[2], Role::BloomBlur4, BLOOM_SECONDARY, BLOOM_PRIMARY),
    (entries::BLOOM_BLUR[3], Role::BloomBlur4, BLOOM_PRIMARY, BLOOM_SECONDARY),
    (entries::BLOOM_COMPOSITE, Role::BloomComposite, TargetRef::Ldr, BLOOM_PRIMARY),
];

/// The composite's `dst + src·(1 − dst)` (`SRCBLEND = INVDESTCOLOR`,
/// `DESTBLEND = ONE`), colour only.
fn composite_state() -> PassState {
    let component = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::OneMinusDst, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    let blend = BlendKey::new(Some(wgpu::BlendState { color: component, alpha: component }));
    PassState { write_mask: [wgpu::ColorWrites::COLOR.bits() as u8, 0, 0, 0], ..screen_state(blend, wgpu::CompareFunction::Always) }
}

/// The kit's DXBC library beside `source`'s tags folder, when the kit has
/// `halo2_tag_test.exe` (as `halo2_compose` finds it).
pub fn kit_library(source: &TagSource) -> Option<Arc<Library>> {
    let root = source.loose_root()?.parent()?;
    root.join("halo2_tag_test.exe").is_file().then(|| blam_shade::dxbc::scan::cached(root))
}

/// The object's bloom chain (see the module doc): one material per pass of
/// [`BLOOM_PASSES`], in that order.
pub struct H2ObjectBloom {
    pub materials: Vec<Arc<H2ScreenMaterial>>,
}

impl H2ObjectBloom {
    /// Every pass from `library`, or why one could not be made (the chain is
    /// all or nothing).
    pub fn new(library: &Library) -> Result<Self, String> {
        let mut materials = Vec::with_capacity(BLOOM_PASSES.len());
        for (entry, role, _, source) in BLOOM_PASSES {
            let stage = screen_stage(library, role)?;
            let state = if role == Role::BloomComposite { composite_state() } else { screen_state(BlendKey::NONE, wgpu::CompareFunction::Always) };
            let textures = stage.texture_slots.iter().map(|_| MaterialTexture::frame(source, LINEAR_CLAMP)).collect();
            materials.push(Arc::new(H2ScreenMaterial::new(stage, entry, state, textures, None)?));
        }
        Ok(Self { materials })
    }

    /// Every pass's values for a `scene`-sized frame (`H2LevelScreens::update`'s
    /// bloom part), with `F` = `selfibloomination`.
    pub fn update(&self, scene: [u32; 2], selfibloomination: bool) -> Result<(), String> {
        let bloom = H2Bloom { selfibloomination, ..H2Bloom::default() };
        let kernels = blur_kernels(bloom_size(scene, 120));
        let screen = ScreenVertex::default();
        let mut blur = 0;
        for material in &self.materials {
            match material.role() {
                Role::BloomThreshold => {
                    let (constants, offset) = bloom.threshold_constants(scene);
                    material.set(&[("constants", &constants), ("tex_size", &offset)], &bloom_vertex(Role::BloomThreshold, scene))?;
                }
                Role::BloomBlur4 => {
                    let kernel = kernels[blur.min(kernels.len() - 1)].as_flattened().to_vec();
                    material.set(&[("filter_kernel", &kernel)], &screen)?;
                    blur += 1;
                }
                Role::BloomComposite => {
                    let (brightness, flag) = bloom.composite_constants();
                    material.set(&[("brightness", &brightness), ("bloom_alpha_flag", &[flag])], &bloom_vertex(Role::BloomComposite, scene))?;
                }
                _ => material.set(&[], &screen)?,
            }
        }
        Ok(())
    }
}

/// The bloom's targets for a `scene`-sized frame, at the level frame's
/// places 3 to 7 (resolved, then the four bloom targets), which the chain's
/// materials sample.
pub fn bloom_targets(scene: [u32; 2]) -> [TargetDesc; 5] {
    let target = |name, size| TargetDesc { name, format: H2_TARGET_FORMAT, size };
    [
        target("resolved", None),
        target("bloom downsampled", Some(bloom_size(scene, 480))),
        target("bloom downsampled2", Some(bloom_size(scene, 240))),
        target("bloom primary", Some(bloom_size(scene, 120))),
        target("bloom secondary", Some(bloom_size(scene, 120))),
    ]
}

/// One screen-quad stage: `entry` drawn into `color`, no depth, from the
/// quad's own visible set (`screen` the quad's instance).
pub fn screen_pass(name: &'static str, entry: EntryName, color: TargetRef, view: &View, screen: u32) -> StageDesc {
    StageDesc {
        name,
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![color], depth: None, inputs: Vec::new() },
        select: Select { tags: H2_SCREEN, pass: PassFilter::All },
        entry,
        order: DrawOrder::StateSorted,
        view: Some(Arc::new(StageView { view: *view, visible: Some(VisibleSet { instances: vec![(screen, 1.0)], objects: Vec::new() }), viewport: None })),
        ..StageDesc::default()
    }
}

/// Whether `name` is one of the passes that build the bloom the chain's
/// composite adds (every [`BLOOM_PASSES`] pass but the composite): what a
/// snapshot builds once and holds (`effects::held_bloom`).
pub fn is_bloom_build_stage(name: &str) -> bool {
    BLOOM_PASSES[..BLOOM_PASSES.len() - 1].iter().any(|(entry, ..)| entry.0 == name)
}

/// The chain's stages after the bloom layers: the resolve, then
/// [`BLOOM_PASSES`] each into its target.
pub fn bloom_chain_stages(view: &View, screen: u32) -> Vec<StageDesc> {
    let mut stages = vec![StageDesc { name: "resolve", kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: RESOLVED_TARGET.index() }, ..StageDesc::default() }];
    stages.extend(BLOOM_PASSES.iter().map(|(entry, _, color, _)| screen_pass(entry.0, *entry, *color, view, screen)));
    stages
}

#[cfg(test)]
mod object_bloom_tests {
    use super::*;

    /// The fills link through the translated path and validate in naga,
    /// write alpha alone with no depth test; each answers only its entry.
    /// The control: the other entry has no pass.
    #[test]
    fn alpha_fills_write_alpha_only() {
        use crate::rasterizer::rasterizer_shader_definitions::StageSource;
        for (entry, alpha) in [(ALPHA_CLEAR, 0.0), (ALPHA_FILL, 1.0)] {
            let fill = H2AlphaFill::new(entry, alpha).unwrap_or_else(|why| panic!("{why}"));
            for (stage, kind) in [(&fill.stages.vertex, blam_shade::hlsl::emit::Stage::Vertex), (&fill.stages.fragment, blam_shade::hlsl::emit::Stage::Pixel)] {
                let StageSource::Glsl { source, .. } = &stage.source else { panic!("GLSL") };
                blam_shade::hlsl::naga_check::naga_check(source, kind).unwrap_or_else(|why| panic!("{kind:?}: {why}"));
            }
            let StageSource::Glsl { source, .. } = &fill.stages.fragment.source else { panic!("GLSL") };
            assert!(source.contains(&format!("{alpha:?})")), "{source}");
            let pass = fill.pass(entry, VertexKind::World).expect("its own entry");
            assert_eq!(pass.state.write_mask[0], wgpu::ColorWrites::ALPHA.bits() as u8);
            assert_eq!(pass.state.depth_compare.function(), wgpu::CompareFunction::Always);
            let other = if entry == ALPHA_CLEAR { ALPHA_FILL } else { ALPHA_CLEAR };
            assert!(fill.pass(other, VertexKind::World).is_none());
        }
    }

    /// The held bloom's chain is the passes that build the bloom, the last
    /// of them writing what the composite reads; the composite and the
    /// resolve are not in it (the control).
    #[test]
    fn the_bloom_build_is_every_pass_but_the_composite() {
        let stages = bloom_chain_stages(&View { size: [64, 64], ..View::default() }, 1);
        let built: Vec<&StageDesc> = stages.iter().filter(|stage| is_bloom_build_stage(stage.name)).collect();
        assert_eq!(built.len(), BLOOM_PASSES.len() - 1);
        assert_eq!(built.last().map(|stage| stage.targets.color.clone()), Some(vec![BLOOM_PASSES.last().unwrap().3]), "what the composite reads");
        assert!(!is_bloom_build_stage(BLOOM_PASSES.last().unwrap().0.0), "the composite");
        assert!(!is_bloom_build_stage("resolve"));
    }

    /// The chain draws each pass into the target the level frame does, never
    /// sampling what it draws into; the composite last, onto the picture,
    /// writing colour only; the targets at the level's places with the
    /// level's sizes. The control: the composite's state is not the plain
    /// screen state.
    #[test]
    fn the_chain_follows_the_level_frames() {
        assert!(BLOOM_PASSES.iter().all(|(_, _, color, source)| color != source));
        assert_eq!(BLOOM_PASSES.last().unwrap().2, TargetRef::Ldr);
        let composite = composite_state();
        assert_eq!(composite.write_mask[0], wgpu::ColorWrites::COLOR.bits() as u8);
        assert_ne!(composite, screen_state(BlendKey::NONE, wgpu::CompareFunction::Always));
        let targets = bloom_targets([1280, 720]);
        assert_eq!(targets[1].size, Some([853, 480]));
        assert_eq!(targets[4].size, Some([213, 120]));
        assert_eq!((RESOLVED_TARGET, BLOOM_SECONDARY), (TargetRef::Frame(3), TargetRef::Frame(7)), "the places the materials sample");
        let view = View { size: [64, 64], ..View::default() };
        let stages = bloom_chain_stages(&view, 1);
        assert_eq!(stages.len(), 1 + BLOOM_PASSES.len());
        assert!(matches!(stages[0].kind, StageKind::Copy { to, .. } if to == RESOLVED_TARGET.index()));
        assert!(stages[1..].iter().all(|stage| stage.select.tags == H2_SCREEN && stage.targets.depth.is_none()));
    }

    /// The kit's chain builds (all eight passes) and takes its values; the
    /// control: an unknown constant name is an error.
    #[cfg(any(target_os = "macos", windows))]
    #[test]
    fn kit_bloom_chain_builds() {
        use blam_sim::tag_files::test_kits::kit_source;
        use blam_tags::game::GameId;
        let Some(source) = kit_source(GameId::Halo2) else {
            eprintln!("kit_bloom_chain_builds: kit skipped (no Halo 2 kit)");
            return;
        };
        let Some(library) = kit_library(&source) else {
            eprintln!("kit_bloom_chain_builds: skipped (no halo2_tag_test.exe beside the kit's tags)");
            return;
        };
        let bloom = H2ObjectBloom::new(&library).unwrap_or_else(|why| panic!("{why}"));
        assert_eq!(bloom.materials.len(), BLOOM_PASSES.len());
        bloom.update([640, 480], true).unwrap();
        eprintln!("NOTE halo 2 object bloom: {} passes", bloom.materials.len());
        assert!(bloom.materials[0].set(&[("no such constant", &[1.0])], &ScreenVertex::default()).is_err());
    }
}
