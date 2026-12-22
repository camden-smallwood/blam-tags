//! Halo CE's structure on the wgpu renderer: the opaque environment's
//! lightmap and diffuse-texture passes from the kit's own `shaders\vsh`
//! and `shaders\fx` source, the transparent structure shaders through the
//! GL preview's CE resolve (the object passes, [`CePassMaterial`]), and the
//! level frame that draws them in the game's order.
//!
//! The game (MCC `halo1.dll`, 1-ce-level §1.2, §2.5–§2.6, §3):
//!
//! - **Lightmap** (pass 5, `_rasterizer_environment_lightmaps_begin`
//!   0x84C0D0, `_lightmap_draw` 0x84B7E0): `vsh/environment_lightmap.vsh`
//!   on both streams; `fx/env_lm_<variant>.psh`, variant = (no lightmap
//!   page ? 1 : 0) + (no self-illumination map ? 2 : 0); textures bump map
//!   (none under `bump map is specular mask`: the default vector texture, a
//!   flat normal), self-illumination `map` (point under `unfiltered`), the
//!   lightmap page (clamped), the vector-normalization cube. c10 = (bump
//!   scale, bump scale, self-illumination `map scale`, 1), c11/c12 the base
//!   map rows with the animated offset; pixel constants `material color`,
//!   the plasma and primary/secondary colours (variant 0), the alpha
//!   reference (127/255 + 0.001 when `alpha-tested`), the variant-2 flag,
//!   incident radiosity on, no debug ambient. Depth GE and written, no
//!   blend, back faces culled.
//! - **Diffuse texture** (pass 10, `_rasterizer_environment_diffuse_textures_begin`
//!   0x8489C0, `_draw_pp` 0x848BC0): `vsh/environment_texture.vsh`;
//!   `fx/env_tex_<type>_<detail>_<micro>.psh`; base (anisotropic 8),
//!   primary, secondary and micro detail maps; c10 = (primary u, v,
//!   secondary u, v), c11 = (1, 0, micro u, u offset), c12 = (0, 1, micro
//!   v, v offset), each scale times base size ÷ its map's size under
//!   `rescale detail maps`. Blend DESTCOLOR, ZERO (alpha too: what the
//!   reflection passes read as their mask), depth EQUAL, no write.
//! - Zero defaults as `shader_environment_postprocess` (0x874AD0, 1-ce
//!   §11): scales, periods and animation scales 0 → 1, `material color`
//!   black → white.
//!
//! EQUAL depth across the two pipelines holds because both translated
//! vertex stages compute the position the same way (`dot(V_POSITION,
//! C_VIEWPROJ_*)`) under `invariant gl_Position`; the GPU test checks the
//! diffuse pass lands on what the lightmap pass laid.
//!
//! Also here: the fog pass (15), the reflection lightmap mask, the mirror
//! and cube-map reflections (13), type-2 glass's mirror pass, and the
//! transparent structure in its sort slots. Elsewhere in this folder: the
//! sky and objects (`level_objects`), decals, detail objects, the fog screen
//! (22, `fog_screen`) and lens flares (23, `flares`); FX draws the weather.
//! Object shadows (7, `shadows`) and the dynamic lights' diffuse pass (8,
//! `dynamic_lights`) and their specular pass (12, `specular_lights`)
//! redraw structure triangles through their own materials, reading each
//! environment's [`CeEnvironmentLook`]. Left out:
//! the specular-lightmap pass (inert in MCC, 3-ce §C.2.2: omitted on
//! purpose), the colour-correction blit (no kit scenario sets it).

pub mod receivers;
pub(crate) mod clip;
pub mod surfaces;
pub(crate) mod receiver_surfaces;
mod bindings;
pub use receivers::*;

use self::bindings::{DrawBlock, DrawLayout, LayerSlots};
use crate::host::RenderLoader;
use crate::render::render::frame_caches_off;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_sim::geometry::geometry_definitions::{LevelGeometry, MeshOwner};

use blam_tags::render_model::RenderVertex;
use blam_sim::render::render_fog_halo1::Halo1ViewFog;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1Material, Halo1ShaderFacts, Halo1ShaderType};
use blam_sim::scenario::scenario_lightmap::{LightmapBsp, LightmapKind};
use blam_sim::structures::structures::StructureBspModel;

use crate::effects::decals_halo1::DECAL_EARLY;
use crate::effects::decals_halo1::DECAL_LATE;
use crate::effects::decals_halo1::DECAL_WATER;
use crate::effects::decals_halo1::{ALPHA_TESTED_DECAL_STENCIL, structure_diffuse_stencil};
use crate::render::views::render_player_view_halo1::level_view::CeLevelView;
use crate::render_methods::render_method_submit_halo1::materials::CeLighting;
use crate::render_methods::render_method_submit_halo1::materials::CeObjectValues;
use crate::render_methods::render_method_submit_halo1::materials::CePassMaterial;
use crate::render_methods::render_method_submit_halo1::materials::CeWaterFrame;
use crate::render_methods::render_method_submit_halo1::materials::CeWaterTint;
use crate::render_methods::render_method_submit_halo1::materials::TRANSPARENT;
use crate::render_methods::render_method_submit_halo1::materials::clamp_bilinear;
use crate::render_methods::render_method_submit_halo1::materials::image_texture;
use crate::render_methods::render_method_submit_halo1::materials::put;
use crate::render_methods::render_method_submit_halo1::materials::put_register;
use crate::render_methods::render_method_submit_halo1::materials::solid;
use crate::render::views::object_view_halo1::object_vertices;
use crate::render_methods::render_method_submit_halo1::plain_fallback::CePlainFallback;
use crate::render_methods::render_method_submit_halo1::plain_fallback::DRAWN_PLAINLY;
use crate::render_methods::render_method_submit_halo1::plain_fallback::SHADER_GROUPS;
use crate::render_methods::render_method_submit_halo1::plain_fallback::fallback_map;
use crate::render_methods::render_method_submit_halo1::special::water_depth_pass;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use crate::rasterizer::rasterizer_shader_definitions_halo1::Halo1LinkedStages;
use crate::rasterizer::rasterizer_shader_definitions_halo1::kit_vertex_stage;
use crate::rasterizer::rasterizer_shader_definitions_halo1::link_halo1;
use crate::rasterizer::rasterizer_shader_definitions_halo1::read_source;
use blam_sim::tag_files::tag_options_halo1::CeOption;
use blam_sim::tag_files::tag_options_halo1::PeriodicFunction;
use blam_sim::render::render_method_resolve_halo1::ShaderFlags;
use blam_sim::math::periodic_functions_halo1::periodic_evaluate;
use crate::render_methods::render_method_submit_halo1::resolve::resolve_ce_shader;
use blam_sim::tag_files::tag_fields::ref_path;
use blam_sim::tag_files::tag_fields::rgb;
use blam_sim::tag_files::tag_fields::scale_or_one;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::models::models::RenderModelVertex;
use blam_sim::render::render_layers_dx9::Dx9Layer;
use blam_sim::tag_files::tag_loader::TagLoader;
use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use blam_sim::bitmaps::bitmap_images::decode_game_image;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
#[cfg(any(test, feature = "test-support"))]
use crate::rasterizer::rasterizer_shader_definitions::ShaderCache;
use blam_sim::render::render_view::View;
use blam_sim::render::render_view::mat_row;
use crate::rasterizer::rasterizer_vertex_definitions::skinned_layout;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::rasterizer::rasterizer_states::CompareKey;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::DEPTH_CLEAR;
use crate::rasterizer::Filter;
use crate::rasterizer::PassState;
use crate::rasterizer::SamplerState;
use crate::rasterizer::ShaderId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render::render_instance::DrawableTags;
use crate::render_methods::render_method_submit::EntryName;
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
use crate::render_methods::render_method_submit::PassRef;
use crate::render::render_instance::PickId;
use crate::render::render_scene::Scene;
use crate::render::render_mesh::SortPoint;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::ClearValues;
use crate::render::render_stages::DrawOrder;
use crate::render::render_stages::PassFilter;
use crate::render::render_stages::Select;
use crate::render::render_stages::StageKind;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetRef;
use crate::render::render_stages::TargetSet;
use crate::render::render_stages::FrameDesc;
use crate::render::render_stages::StageDesc;
use blam_shade::interface::{TextureKind as InterfaceTextureKind, UniformBlock, WgpuInterface};
use blam_tags::bitmap::SamplerKind;
use blam_shade::translate::Target;
use blam_shade::translate::translate_halo1::{TranslatedFxShader, translate_fx_entry_for, translate_fx_for};
use blam_tags::tag_file_backends::TagSource;

/// Opaque structure's lightmap pass (pass 5).
pub const LIGHTMAP: EntryName = EntryName("ce structure lightmap");
/// Opaque structure's diffuse-texture pass (pass 10).
pub const DIFFUSE: EntryName = EntryName("ce structure diffuse");
/// Opaque structure's mirror reflection pass (pass 13), drawn only in a
/// frame that rendered a mirror view.
pub const MIRROR: EntryName = EntryName("ce structure mirror");
/// The mirror view's colour target (the game's target 2) and depth, after
/// the level frame's own six ([`ce_frame_targets`]): `FrameDesc::targets`
/// 6 and 7 of a frame that renders a mirror ([`mirror_targets`]).
pub const MIRROR_COLOR: TargetRef = TargetRef::Frame(6);
pub const MIRROR_DEPTH: TargetRef = TargetRef::Frame(7);
/// The object shadow map (the game's target 3, 128²) and its blur (target
/// 4): `FrameDesc::targets` 1 and 2 of every level frame.
pub const SHADOW_MAP: TargetRef = TargetRef::Frame(1);
pub const SHADOW_BLUR: TargetRef = TargetRef::Frame(2);

/// Opaque structure's reflection lightmap mask (pass 13, first).
pub const REFLECTION_MASK: EntryName = EntryName("ce structure reflection mask");

/// Opaque structure's cube-map reflection pass (pass 13, after the mirror's).
pub const REFLECTION: EntryName = EntryName("ce structure reflection");

/// Type-2 (`dynamic mirror`) glass, drawn only in a frame that rendered a
/// mirror view.
pub const MIRROR_GLASS: EntryName = EntryName("ce mirror glass");

/// Opaque structure's fog pass (pass 15).
pub const FOG: EntryName = EntryName("ce structure fog");
/// Transparent structure drawn at submission (pass 14): `decal`-flagged
/// shaders, and the color of water with `draw before fog` (1-ce §8.1, 3-ce
/// §B.1.2).
pub const IMMEDIATE: EntryName = EntryName("ce structure immediate");
/// The sorted groups `rasterizer_transparent_geometry_draw(1)` draws (pass
/// 18): `draw before water` shaders, then water (of `draw before fog` water,
/// only the depth).
pub const TRANSPARENT_WATER: EntryName = EntryName("ce transparent water");

/// Sort layers of the transparent sort's first two rules
/// (`rasterizer_transparent_geometry_draw`'s comparator MCC `0x83D720`):
/// `draw before water` first, water next, then the rest far to near.
pub const DRAW_BEFORE_WATER_LAYER: SortLayer = SortLayer(0);
pub const WATER_LAYER: SortLayer = SortLayer(1);

const LIGHTMAP_VERTEX: &str = "environment_lightmap.vsh";
const DIFFUSE_VERTEX: &str = "environment_texture.vsh";
const FOG_VERTEX: &str = "environment_fog.vsh";
const MIRROR_VERTEX: &str = "environment_reflection_mirror.vsh";
const FOG_PIXEL: &str = "env_fog.psh";

/// `c_alpha_ref` of an `alpha-tested` environment: 127/255 + 0.001
/// (`_rasterizer_environment_lightmap_draw`, 1-ce §2.5).
const ALPHA_REFERENCE: f32 = 127.0 / 255.0 + 0.001;

/// The register map of `vsh/rasterizer_dx9_vsh_constants.h`.
const VIEWPROJ: u32 = 0;
/// `FOG_OFFSET`: c6 atmospheric gradient, c7/c8 planar gradients, c9 the
/// densities.
const FOG_REGISTERS: u32 = 6;
pub const TEXSCALE: u32 = 10;

/// Bytes of a structure vertex: the rendered vertex (56) and the lightmap
/// vertex (20) interleaved into one record.
pub const STRUCTURE_STRIDE: u32 = 76;

/// The structure vertex: position, normal, binormal, tangent and texcoord
/// (stream 0 of declaration 2), incident radiosity (`NORMAL1`) and the
/// lightmap texcoord (`TEXCOORD1`) (stream 1), at the fixed locations the
/// translated stages read them by semantic.
pub fn structure_layout() -> VertexLayout {
    use crate::rasterizer::rasterizer_vertex_definitions::attribute;
    VertexLayout {
        stride: STRUCTURE_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x3, 0),
            attribute("NORMAL0", VertexFormat::Float32x3, 12),
            attribute("BINORMAL0", VertexFormat::Float32x3, 24),
            attribute("TANGENT0", VertexFormat::Float32x3, 36),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 48),
            attribute("NORMAL1", VertexFormat::Float32x3, 56),
            attribute("TEXCOORD1", VertexFormat::Float32x2, 68),
        ],
    }
}

/// `vertices` as [`structure_layout`] records (texcoords as stored: V down,
/// as the game samples them).
pub fn structure_vertices(vertices: &[RenderVertex]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * STRUCTURE_STRIDE as usize);
    for v in vertices {
        for value in [
            v.position.x,
            v.position.y,
            v.position.z,
            v.normal.i,
            v.normal.j,
            v.normal.k,
            v.binormal.i,
            v.binormal.j,
            v.binormal.k,
            v.tangent.i,
            v.tangent.j,
            v.tangent.k,
            v.texcoord.x,
            v.texcoord.y,
            v.vert_color.i,
            v.vert_color.j,
            v.vert_color.k,
            v.lightmap_texcoord.x,
            v.lightmap_texcoord.y,
        ] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

/// A pass's two stages from the kit, linked, and the pixel stage's
/// translation (its `cbuffer` registers).
pub struct CeLinkedPass {
    pub vertex: ShaderStage,
    pub pixel: ShaderStage,
    pub block: UniformBlock,
    pub interface: Arc<WgpuInterface>,
    pub pixel_shader: Arc<TranslatedFxShader>,
    draw_layout: DrawLayout,
}

/// The kit's structure shaders, each file translated and each pair linked
/// once.
pub struct CeStructureShaders {
    fx: PathBuf,
    vsh: PathBuf,
    vertex: HashMap<&'static str, Result<String, String>>,
    pixel: HashMap<String, Result<Arc<TranslatedFxShader>, String>>,
    linked: HashMap<(&'static str, String), Result<Arc<CeLinkedPass>, String>>,
}

impl CeStructureShaders {
    /// The shaders of the kit whose root is `root` (its `shaders\fx` and
    /// `shaders\vsh` folders).
    pub fn new(root: &Path) -> Self {
        let shaders = root.join("shaders");
        Self { fx: shaders.join("fx"), vsh: shaders.join("vsh"), vertex: HashMap::new(), pixel: HashMap::new(), linked: HashMap::new() }
    }

    /// `vertex` (a `vsh` file) and `pixel` (an `fx` file, entry `main`) as
    /// one pass.
    pub fn pass(&mut self, vertex: &'static str, pixel: &str) -> Result<Arc<CeLinkedPass>, String> {
        let key = (vertex, pixel.to_owned());
        if let Some(found) = self.linked.get(&key) {
            return found.clone();
        }
        let made = self.make(vertex, pixel, false, None);
        self.linked.insert(key, made.clone());
        made
    }

    /// [`Self::pass`] keeping only entry `entry` of a pixel file holding
    /// several (`env_spec_light_*.psh`: `main_T0_P0` spot, `main_T0_P1`
    /// point), called by its own name.
    pub fn pass_entry(&mut self, vertex: &'static str, pixel: &str, entry: &str) -> Result<Arc<CeLinkedPass>, String> {
        let key = (vertex, format!("{pixel}#{entry}"));
        if let Some(found) = self.linked.get(&key) {
            return found.clone();
        }
        let made = self.make(vertex, pixel, false, Some(entry));
        self.linked.insert(key, made.clone());
        made
    }

    /// [`Self::pass`] for a pixel file whose entry writes its colour through
    /// an `out` parameter (`eff_*.psh`, `void main(PS_INPUT i, out float4
    /// oColor)`).
    pub fn pass_writing(&mut self, vertex: &'static str, pixel: &str) -> Result<Arc<CeLinkedPass>, String> {
        let key = (vertex, format!("{pixel} (writing)"));
        if let Some(found) = self.linked.get(&key) {
            return found.clone();
        }
        let made = self.make(vertex, pixel, true, None);
        self.linked.insert(key, made.clone());
        made
    }

    fn make(&mut self, vertex: &'static str, pixel: &str, writes: bool, selected: Option<&str>) -> Result<Arc<CeLinkedPass>, String> {
        let vsh = &self.vsh;
        let vertex_text = self.vertex.entry(vertex).or_insert_with(|| kit_vertex_stage(vsh, vertex)).clone()?;
        let fx = &self.fx;
        let key = selected.map_or_else(|| pixel.to_owned(), |entry| format!("{pixel}#{entry}"));
        let shader = self
            .pixel
            .entry(key)
            .or_insert_with(|| {
                let read = |name: &str| read_source(fx, name);
                match selected {
                    Some(entry) => translate_fx_entry_for(Target::Wgpu450, pixel, entry, "#version 330\n", &[], read).map(Arc::new),
                    None => translate_fx_for(Target::Wgpu450, pixel, "#version 330\n", &[], read).map(Arc::new),
                }
            })
            .clone()?;
        let interface = shader.interface.clone().ok_or("the CE translator gave no wgpu interface")?;
        let entry = match selected {
            Some(entry) => shader.entry(&format!("{entry}(i)")),
            None if writes => shader.entry_writing("pixel_main(i, fx_out)"),
            None => shader.entry("pixel_main(i)"),
        };
        let Halo1LinkedStages { vertex: vertex_text, pixel: pixel_text, block, interface } =
            link_halo1(&vertex_text, &entry, &interface).map_err(|why| format!("{vertex} + {pixel}: {why}"))?;
        Ok(Arc::new(CeLinkedPass {
            vertex: ShaderStage { label: "ce structure vertex", source: StageSource::Glsl { source: Arc::from(vertex_text), fragment: false }, entry: "main".to_owned() },
            pixel: ShaderStage { label: "ce structure pixel", source: StageSource::Glsl { source: Arc::from(pixel_text), fragment: true }, entry: "main".to_owned() },
            draw_layout: DrawLayout::new(&block, |name| shader.register(name)),
            block,
            interface: Arc::new(interface),
            pixel_shader: shader,
        }))
    }
}

/// A base-map u or v animation: `periodic(function, time / period) ×
/// scale` (`shader_environment_get_base_map_animation` 0x8753A0).
#[derive(Debug, Clone, Copy)]
pub struct UvAnimation {
    function: PeriodicFunction,
    period: f32,
    scale: f32,
}

impl UvAnimation {
    pub fn offset(&self, time: f32) -> f32 {
        periodic_evaluate(self.function, time / self.period) * self.scale
    }
}

/// A self-illumination colour: `lerp(off, on, periodic(function, (phase +
/// time) / period))`.
#[derive(Debug, Clone, Copy)]
struct Glow {
    on: [f32; 3],
    off: [f32; 3],
    function: PeriodicFunction,
    period: f32,
    phase: f32,
}

impl Glow {
    fn value(&self, time: f32) -> f32 {
        periodic_evaluate(self.function, (self.phase + time) / self.period)
    }

    fn color(&self, time: f32) -> [f32; 4] {
        let t = self.value(time);
        let [r, g, b] = [0, 1, 2].map(|c| self.off[c] + (self.on[c] - self.off[c]) * t);
        [r, g, b, 1.0]
    }
}

/// What the lightmap pass's self-illumination animates (variant 0).
#[derive(Debug, Clone, Copy)]
struct SelfIllumination {
    primary: Glow,
    secondary: Glow,
    plasma: Glow,
}

/// One structure pass of a material: its pass, textures, and its block
/// with everything but what changes per draw.
struct StructurePass {
    entry: EntryName,
    linked: Arc<CeLinkedPass>,
    pass: PassRef,
    textures: Vec<MaterialTexture>,
    block: Vec<u8>,
    animation: [UvAnimation; 2],
    glow: Option<SelfIllumination>,
    /// The fog pass's source of the view's fog.
    fog: Option<Arc<CeLevelView>>,
    /// The mirror pass's `c_eye_forward.w` (1 without a bump map); with it,
    /// the pass writes `c_eye_forward` per draw.
    no_bump: Option<f32>,
    /// A pass whose vertex stage fogs (c6–c9 per draw).
    vertex_fog: Option<Arc<CeLevelView>>,
}

/// What the mirror pass reads from an environment shader.
struct MirrorLook {
    bump: Option<String>,
    bump_scale: f32,
    specular: bool,
    perpendicular: [f32; 4],
    parallel: [f32; 4],
}

fn view_rows(view: &View) -> [[f32; 4]; 6] {
    let vp = view.view_projection();
    // c4.w is `C_TWO` and c5.w `C_ONE_HALF` (`rasterizer_dx9_vertex_shaders_defs2.h`).
    let [x, y, z] = view.position;
    let [i, j, k] = view.forward;
    [mat_row(&vp, 0), mat_row(&vp, 1), mat_row(&vp, 2), mat_row(&vp, 3), [x, y, z, 2.0], [i, j, k, 0.5]]
}

/// The register array's view rows: c0–c3 the view-projection, c4 the eye,
/// c5 its forward (`rasterizer_dx9_vsh_constants.h`).
pub fn put_view(bytes: &mut [u8], block: &UniformBlock, view: &View) {
    put_vertex_rows(bytes, block, VIEWPROJ, &view_rows(view));
}

fn fog_rows(fog: &Halo1ViewFog) -> [[f32; 4]; 4] {
    let constants = fog.vertex_constants();
    [constants.c6, constants.c7, constants.c8, constants.c9]
}

/// c6–c9 of `fog` (`_rasterizer_window_set_fog` MCC `0x83F4D0`).
pub fn put_fog(bytes: &mut [u8], block: &UniformBlock, fog: &Halo1ViewFog) {
    put_vertex_rows(bytes, block, FOG_REGISTERS, &fog_rows(fog));
}

fn put_vertex_rows(bytes: &mut [u8], block: &UniformBlock, first: u32, rows: &[[f32; 4]]) {
    for (index, row) in rows.iter().enumerate() {
        put(bytes, block, "c", first + index as u32, row);
    }
}

impl StructurePass {
    fn block_for(&self, draw: &DrawContext<'_>) -> Vec<u8> {
        let mut bytes = self.block.clone();
        let register = |name: &str| self.linked.pixel_shader.register(name);
        let layout = (!frame_caches_off("campaign_ce_layers")).then_some(&self.linked.draw_layout);
        let mut block = DrawBlock::new(&mut bytes, &self.linked.block, layout, &register);
        block.view(draw.view);
        if let Some(source) = &self.fog {
            // `_rasterizer_environment_fog_draw` (MCC `0x849330`): c6–c9 for
            // the vertex stage, pixel c0–c3 (1-ce §5.4).
            let fog = source.fog(draw.view);
            block.fog(&fog);
            block.fog_pixels(fog.structure_fog_pass_constants());
            return bytes;
        }
        if let Some(source) = &self.vertex_fog {
            block.fog(&source.fog(draw.view));
        }
        if let Some(no_bump) = self.no_bump {
            let [x, y, z] = draw.view.forward;
            block.eye_forward([-x, -y, -z, no_bump]);
        }
        let time = draw.scene.constants.view.time;
        let [u, v] = self.animation.map(|animation| animation.offset(time));
        // c11.w and c12.w: the base map rows' offsets.
        block.uv([u, v]);
        if let Some(glow) = &self.glow {
            let p = glow.plasma.value(time);
            block.glow([[p, p, p, 0.5 - p], glow.primary.color(time), glow.secondary.color(time)]);
        }
        bytes
    }
}

/// Component `component` of `c[register]`.
pub fn put_component(bytes: &mut [u8], block: &UniformBlock, register: u32, component: u32, value: f32) {
    if let Some(member) = block.members.iter().find(|member| member.name == "c")
        && register < member.count
    {
        let at = (member.offset + register * member.stride + 4 * component) as usize;
        if let Some(slot) = bytes.get_mut(at..at + 4) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }
}

/// What the passes that redraw an environment's triangles for a light or a
/// shadow read from its shader: the bump map (none under `bump map is
/// specular mask`), its scale, `material color` (black → white), the
/// base map's animation and its specular properties.
#[derive(Clone)]
pub struct CeEnvironmentLook {
    pub bump: Option<Arc<Image>>,
    pub bump_scale: f32,
    pub material_color: [f32; 3],
    pub animation: [UvAnimation; 2],
    pub specular: CeSpecularLook,
}

/// An environment's `specular properties`, as the dynamic lights' specular
/// pass reads them (`rasterizer_environment_specular_light_draw` MCC
/// `0x84D510`): `brightness` (+656; 0 draws nothing), `perpendicular color`
/// (+680) and `parallel color` (+692), the specular `overbright` flag (+636
/// bit 0: `c_multiplier` 4, else 2), and texture 0: the `bump map` (+308)
/// read as normals, or under `bump map is specular mask` (+40 bit 1, the
/// `_flat` effect) as the mask.
#[derive(Clone, Default)]
pub struct CeSpecularLook {
    pub brightness: f32,
    pub perpendicular: [f32; 3],
    pub parallel: [f32; 3],
    pub overbright: bool,
    pub mask: bool,
    pub map: Option<Arc<Image>>,
}

/// An opaque `shader_environment` on structure: its lightmap and diffuse
/// passes.
pub struct CeStructureMaterial {
    passes: Vec<StructurePass>,
    layers: LayerSlots,
    pub shader: String,
    pub look: CeEnvironmentLook,
}

impl CeStructureMaterial {
    fn new(passes: Vec<StructurePass>, shader: String, look: CeEnvironmentLook) -> Self {
        let layers = LayerSlots::new(passes.iter().map(|pass| pass.entry));
        Self { passes, layers, shader, look }
    }

    /// Each pass's entry and linked stages (a test's look).
    #[cfg(any(test, feature = "test-support"))]
    pub fn pass_links(&self) -> impl Iterator<Item = (EntryName, &CeLinkedPass)> {
        self.passes.iter().map(|pass| (pass.entry, &*pass.linked))
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn register(&self, cache: &mut ShaderCache) {
        for pass in &self.passes {
            cache.register(pass.linked.vertex.clone());
            cache.register(pass.linked.pixel.clone());
        }
    }

    fn of(&self, entry: EntryName) -> Option<&StructurePass> {
        if frame_caches_off("campaign_ce_layers") {
            self.passes.iter().find(|pass| pass.entry == entry)
        } else {
            self.layers.index(entry).map(|index| &self.passes[index])
        }
    }

    /// The pass of `entry`: its uniform layout, the block it writes for
    /// `draw`, and its vertex and pixel GLSL (the mirror gate's probes).
    #[cfg(any(test, feature = "test-support"))]
    pub fn pass_probe(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<(UniformBlock, Vec<u8>, [String; 2])> {
        let pass = self.of(entry)?;
        let text = |stage: &ShaderStage| match &stage.source {
            StageSource::Glsl { source, .. } | StageSource::Wgsl(source) => source.to_string(),
        };
        Some((pass.linked.block.clone(), pass.block_for(draw), [text(&pass.linked.vertex), text(&pass.linked.pixel)]))
    }
}

impl MaterialPasses for CeStructureMaterial {
    fn pass(&self, entry: EntryName, _vertex: VertexKind) -> Option<PassRef> {
        self.of(entry).map(|pass| pass.pass.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        self.of(entry).map(|pass| pass.textures.clone()).unwrap_or_default()
    }

    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
        self.of(entry).map(|pass| pass.block_for(draw))
    }

    fn shares_stage_bindings(&self, entry: EntryName) -> bool {
        // The executor retains each mesh, range and instance record. Only
        // the pipeline and texture bindings are shared within the stage.
        !frame_caches_off("campaign_ce_layers") && clip::opaque(entry) && self.layers.index(entry).is_some()
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        self.passes.iter().flat_map(|pass| [&pass.linked.vertex, &pass.linked.pixel]).find(|stage| stage.id() == id).cloned()
    }
}

/// A texture of a pass: `image` with `sampler` (keyed by the image), or a
/// solid `fallback`.
pub fn texture_or(image: Option<&Arc<Image>>, sampler: SamplerState, fallback: [u8; 4]) -> MaterialTexture {
    match image {
        Some(image) => MaterialTexture { sampler, ..image_texture(image) },
        None => solid(InterfaceTextureKind::D2, Some(fallback)),
    }
}

/// The textures a pass binds, in its interface's order: unit `sN` takes
/// `units[N]`, a unit past them the placeholder of its kind.
pub fn by_slot(interface: &WgpuInterface, units: &[MaterialTexture]) -> Vec<MaterialTexture> {
    interface
        .textures
        .iter()
        .map(|binding| {
            let slot = binding.name.strip_prefix('s').and_then(|n| n.parse::<usize>().ok());
            slot.and_then(|slot| units.get(slot).cloned()).unwrap_or_else(|| solid(binding.kind, None))
        })
        .collect()
}

pub fn wrap(filter: Filter, anisotropy: u16) -> SamplerState {
    SamplerState { address: [wgpu::AddressMode::Repeat; 3], filter, anisotropy, border: None, lod: [None; 2] }
}

/// The normalization cube a lightmap pass's stage 3 binds.
pub fn normalization() -> MaterialTexture {
    let unit = crate::render_methods::render_method_submit_dx9::Dx9DrawTexture {
        slot: 3,
        kind: SamplerKind::Cube,
        source: crate::render_methods::render_method_submit_dx9::Dx9TextureSource::Normalization,
        mips: None,
        address: None,
    };
    crate::render_methods::render_method_submit_halo1::materials::unit_texture(Some(&unit), InterfaceTextureKind::Cube)
}

/// The engine's detail-function file part: 0 `bias_mul` (double/biased
/// multiply), 1 `mul`, 2 `bias_add`.
pub fn function_name(option: Option<&str>) -> &'static str {
    match option {
        Some("multiply") => "mul",
        Some("double/biased add") => "bias_add",
        _ => "bias_mul",
    }
}

/// A missing detail map's stand-in: neutral for its function (white under
/// a multiply, grey under the biased ones). The game binds `rasterizer
/// data`'s default 2D bitmap by the stage's usage; which colour that is was
/// inferred, not read (1-ce §2.5).
pub fn neutral(function: &str) -> [u8; 4] {
    if function == "mul" { [255; 4] } else { [128, 128, 128, 255] }
}

/// The opaque structure passes' culling: the game's CULLMODE 3
/// (`D3DCULL_CCW`: lightmap 1-ce §2.5, diffuse §2.6, fog §5.4, reflection
/// and mirror 3-ce §D.5.4) on the tag's own index order. The translated
/// stages turn y (`stages::turn_positions`), which mirrors the picture, so
/// the faces Direct3D culls are wgpu's front faces under `FrontFace::Cw`:
/// with `BACK`, spasm's `floor mirrored` (normal up, seen from above, wound
/// like every triangle of its BSP) drew nothing in any pass, and with no
/// cull it covered 95,695 px.
pub const STRUCTURE_CULL: CullKey = CullKey::FRONT;

/// A Direct3D cull applied to the BSP's own index order under the y turn
/// every translated stage takes (the object path's GL stages included): back
/// and front swap, none stays. The transparent structure passes, resolved
/// through the object path (which keeps the model meshes' `BACK`), take it.
pub fn turned_cull(cull: CullKey) -> CullKey {
    match cull {
        CullKey::BACK => CullKey::FRONT,
        CullKey::FRONT => CullKey::BACK,
        other => other,
    }
}

/// The fog pass's state (1-ce §5.4): blend ONE, INVSRCALPHA, RGB written,
/// depth EQUAL and not written, back faces culled (CCW in D3D's winding).
pub fn fog_pass_state() -> PassState {
    let over = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: over, alpha: over })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Equal),
        write_mask: [rgb; 4],
        cull: STRUCTURE_CULL,
        ..PassState::opaque()
    }
}

/// An environment's reflection `type` (the second `type` field, @722): 0
/// bumped cube-map, 1 flat cube-map, 2 bumped radiosity; flat when unread.
fn reflection_type(root: blam_tags::TagStruct<'_>) -> u8 {
    root.fields()
        .filter(|field| field.clean_name() == "type")
        .filter_map(|field| field.enum_option())
        .find_map(|option| {
            let option = blam_tags::clean_field_name(option).into_owned();
            if option.starts_with("bumped cube") {
                Some(0)
            } else if option.starts_with("flat cube") {
                Some(1)
            } else if option.starts_with("bumped radiosity") {
                Some(2)
            } else {
                None
            }
        })
        .unwrap_or(1)
}

/// The mirror pass's state (3-ce §D.5.4): DESTALPHA, ONE on RGB, depth
/// EQUAL, not written, back faces culled.
pub fn mirror_pass_state() -> PassState {
    let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::DstAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
    let rgb = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
    PassState {
        blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })); 4],
        depth_write: false,
        depth_compare: CompareKey::new(wgpu::CompareFunction::Equal),
        write_mask: [rgb; 4],
        cull: STRUCTURE_CULL,
        ..PassState::opaque()
    }
}

/// The mirror view's targets: the colour the reflection pass samples and
/// its own depth, both the scene's size.
pub fn mirror_targets() -> [TargetDesc; 2] {
    [
        TargetDesc { name: "mirror", format: wgpu::TextureFormat::Rgba8Unorm, size: None },
        TargetDesc { name: "mirror depth", format: crate::rasterizer::DEPTH_FORMAT, size: None },
    ]
}

/// Where a transparent structure material draws, from its shader's facts
/// (1-ce §8.1–§8.2): `decal`-flagged shaders and water with `draw before
/// fog` at submission (pass 14; that water's depth follows in pass 18,
/// `late_water_depth`), `draw before water` and water in pass 18 (in that
/// order), the rest in pass 21. Without the assembly's facts everything
/// sorts in pass 21.
pub fn transparent_slot(facts: Option<&Halo1ShaderFacts>) -> (EntryName, SortLayer) {
    let Some(facts) = facts else { return (TRANSPARENT, SortLayer::NORMAL) };
    let water = facts.shader_type == Halo1ShaderType::TransparentWater;
    if facts.decal || (water && facts.water_draw_before_fog) {
        (IMMEDIATE, SortLayer::NORMAL)
    } else if facts.draw_before_water {
        (TRANSPARENT_WATER, DRAW_BEFORE_WATER_LAYER)
    } else if water {
        (TRANSPARENT_WATER, WATER_LAYER)
    } else {
        (TRANSPARENT, SortLayer::NORMAL)
    }
}

/// The second draw of `draw before fog` water, for a shader with that flag:
/// the submission draw leaves its group in the queue
/// (`_rasterizer_environment_transparent_geometry_submit` tag_test
/// `0x84E4C0`), so it comes round again with the other waters, after the
/// fog, and lays only its depth ([`water_depth_pass`]).
fn late_water_depth(facts: Option<&Halo1ShaderFacts>) -> Option<(Dx9DrawPass, EntryName, SortLayer)> {
    facts.is_some_and(|facts| facts.water_draw_before_fog).then(|| (water_depth_pass(), TRANSPARENT_WATER, WATER_LAYER))
}

/// The tag group of a structure shader's group name, if the structure draws it.
fn structure_shader_group(group: &str) -> Option<[u8; 4]> {
    SHADER_GROUPS.iter().find(|(name, _)| *name == group && *name != "shader_model").map(|&(_, tag)| tag)
}

/// Every structure material of one BSP, built.
pub struct CeStructureBuilder {
    pub reader: TagLoader,
    pub shaders: CeStructureShaders,
    images: HashMap<(String, SamplerKind, usize), Option<Arc<Image>>>,
    resolve: ResolveCaches,
    /// With it, every environment gets the fog pass, which reads the view's
    /// fog from it.
    pub fog: Option<Arc<CeLevelView>>,
    /// `rasterizer data`'s `atmospheric fog density` and `planar fog
    /// density`, read once.
    fog_maps: Option<Result<[Arc<Image>; 2], String>>,
    /// The level's ripple target: every water reflection reads the ripples
    /// of the first water drawn each frame ([`CeWaterFrame`]).
    pub ripple_frame: Arc<CeWaterFrame>,
    pub notes: Vec<String>,
}

impl CeStructureBuilder {
    /// A builder reading `source`'s tags and its kit's shader source; `None`
    /// for a source with no kit root (a packed map).
    pub fn new(host: &crate::host::Host, source: &TagSource) -> Option<Self> {
        Self::with_reader(crate::host::loader(host, source))
    }

    /// [`Self::new`] over `reader`, whose kit root
    /// ([`TagLoader::kit_root`]) names where the shader source is.
    pub fn with_reader(reader: TagLoader) -> Option<Self> {
        let root = reader.kit_root()?;
        Some(Self {
            reader,
            shaders: CeStructureShaders::new(&root),
            images: HashMap::new(),
            resolve: ResolveCaches::default(),
            fog: None,
            fog_maps: None,
            ripple_frame: Arc::default(),
            notes: Vec::new(),
        })
    }

    /// The same builder giving every environment the fog pass, its fog
    /// read per view from `view`.
    pub fn with_fog(mut self, view: Arc<CeLevelView>) -> Self {
        self.fog = Some(view);
        self
    }

    /// `globals\\globals`' `rasterizer data` fog density maps (1-ce §5.4:
    /// 16×16 `ay8` and `a8y8`, clamped and linear).
    fn fog_maps(&mut self) -> Result<[Arc<Image>; 2], String> {
        if let Some(known) = &self.fog_maps {
            return known.clone();
        }
        let read = blam_sim::render::render_fog_halo1::read_fog_maps(&self.reader);
        self.fog_maps = Some(read.clone());
        read
    }

    pub fn image(&mut self, path: &str, kind: SamplerKind, index: usize) -> Option<Arc<Image>> {
        let reader = &self.reader;
        self.images.entry((path.to_owned(), kind, index)).or_insert_with(|| decode_game_image(reader, path, kind, index)).clone()
    }

    /// What an environment whose passes could not be made draws: the plain
    /// fill of its `base map` on the structure's vertices, in the lightmap
    /// stage ([`CePlainFallback`]).
    pub fn plain_fallback(&mut self, shader: &str) -> CePlainFallback {
        let base = self.fallback_base("shader_environment", shader);
        CePlainFallback::new(LIGHTMAP, structure_layout().id(), base.as_ref())
    }

    /// What a transparent shader whose passes could not be made draws: its
    /// map's plain fill alpha-blended in the shader's slot
    /// ([`transparent_slot`]), on the transparent parts' vertices.
    pub fn plain_transparent_fallback(&mut self, group: &str, shader: &str, material: Option<&Halo1Material>) -> CePlainFallback {
        let base = self.fallback_base(group, shader);
        let (entry, layer) = transparent_slot(material.map(|m| &m.shader_facts));
        CePlainFallback::new(entry, skinned_layout().id(), base.as_ref()).blended(layer)
    }

    /// The decoded [`fallback_map`] of `shader`.
    fn fallback_base(&mut self, group: &str, shader: &str) -> Option<Arc<Image>> {
        let path = fallback_map(&self.reader, structure_shader_group(group)?, shader)?;
        self.image(&path, SamplerKind::Texture2D, 0)
    }

    /// `Self::environment`; with `mirror` (the material's shader is a
    /// `dynamic mirror`, CE-E's `shader_facts.mirror`) and a fog source (a
    /// level), also the mirror reflection pass when a brightness is above 0.
    pub fn environment_mirrored(&mut self, shader: &str, lightmap: Option<(&str, usize)>, mirror: bool) -> Result<CeStructureMaterial, String> {
        let tag = self.reader.load(shader, "shader_environment", *b"senv").map_err(|error| error.to_string())?;
        let root = tag.root();
        let flags = ShaderFlags::of(root);
        let one = |name: &str| scale_or_one(root.read_real(name));
        let animation = |prefix: &str| UvAnimation {
            function: PeriodicFunction::read(root, &format!("{prefix}-animation function")).unwrap_or(PeriodicFunction::One),
            period: one(&format!("{prefix}-animation period")),
            scale: one(&format!("{prefix}-animation scale")),
        };
        let animation = [animation("u"), animation("v")];
        let glow = |prefix: &str| Glow {
            on: rgb(root, &format!("{prefix} on color")),
            off: rgb(root, &format!("{prefix} off color")),
            function: PeriodicFunction::read(root, &format!("{prefix} animation function")).unwrap_or(PeriodicFunction::One),
            period: one(&format!("{prefix} animation period")),
            phase: root.read_real(&format!("{prefix} animation phase")).unwrap_or(0.0),
        };
        let glows = SelfIllumination { primary: glow("primary"), secondary: glow("secondary"), plasma: glow("plasma") };
        let mut material_color = rgb(root, "material color");
        if material_color == [0.0; 3] {
            material_color = [1.0; 3];
        }

        // The lightmap pass.
        let bump = if flags.has("bump map is specular mask") { None } else { ref_path(root, "bump map").and_then(|path| self.image(&path, SamplerKind::Texture2D, 0)) };
        let illumination_path = ref_path(root, "map").filter(|path| !path.is_empty());
        let illumination = illumination_path.as_ref().and_then(|path| self.image(path, SamplerKind::Texture2D, 0));
        let page = lightmap.and_then(|(path, page)| self.image(path, SamplerKind::Texture2D, page));
        let variant = match (page.is_some(), illumination_path.is_some()) {
            (true, true) => "env_lm_normal.psh",
            (false, true) => "env_lm_no_lightmap.psh",
            (true, false) => "env_lm_no_illumination.psh",
            (false, false) => "env_lm_no_illumination_no_lightmap.psh",
        };
        let linked = self.shaders.pass(LIGHTMAP_VERTEX, variant)?;
        let illumination_filter = if flags.has("unfiltered") { Filter::Point } else { Filter::Trilinear };
        let lightmap_textures = vec![
            texture_or(bump.as_ref(), wrap(Filter::Trilinear, 1), [128, 128, 255, 255]),
            texture_or(illumination.as_ref(), wrap(illumination_filter, 1), [255; 4]),
            texture_or(page.as_ref(), clamp_bilinear(), [255; 4]),
            normalization(),
        ];
        let mut block = vec![0u8; linked.block.size as usize];
        put(&mut block, &linked.block, "c", TEXSCALE, &[one("bump map scale"), one("bump map scale"), one("map scale"), 1.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 1, &[1.0, 0.0, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 2, &[0.0, 1.0, 0.0, 0.0]);
        let shader_text = &linked.pixel_shader;
        let mut constant = |name: &str, value: [f32; 4]| {
            if let Some(register) = shader_text.register(name) {
                put_register(&mut block, &linked.block, register, value);
            }
        };
        let [r, g, b] = material_color;
        constant("c_material_color", [r, g, b, 1.0]);
        let [r, g, b] = glows.plasma.on;
        constant("c_plasma_on_color", [r, g, b, 1.0]);
        let [r, g, b] = glows.plasma.off;
        constant("c_plasma_off_color", [r, g, b, 1.0]);
        constant("c_alpha_ref", [if flags.has("alpha-tested") { ALPHA_REFERENCE } else { 0.0 }; 4]);
        constant("c_bump_attenuation_blending_v2", [if flags.has("use variant 2 for calculation bump attention") { 1.0 } else { 0.0 }; 4]);
        constant("c_lightmap_incident_radiosity_enabled", [1.0; 4]);
        constant("c_debug_lightmap_ambient", [0.0; 4]);
        let textures = by_slot(&linked.interface, &lightmap_textures);
        let lightmap_pass = StructurePass {
            entry: LIGHTMAP,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: structure_layout().id(),
                interface: Some(linked.interface.clone()),
                state: PassState { cull: STRUCTURE_CULL, ..PassState::opaque() },
            },
            linked,
            textures,
            block,
            animation,
            glow: (variant == "env_lm_normal.psh").then_some(glows),
            fog: None,
            no_bump: None,
            vertex_fog: None,
        };

        // The diffuse-texture pass.
        let kind = match root.read_enum_option("type").as_deref() {
            Some("blended") => "blended",
            Some("blended base specular") => "spec_mask",
            _ => "normal",
        };
        let detail = function_name(root.read_enum_option("detail map function").as_deref());
        let micro = function_name(root.read_enum_option("micro detail map function").as_deref());
        let file = format!("env_tex_{kind}_{detail}_{micro}.psh");
        let linked = self.shaders.pass(DIFFUSE_VERTEX, &file)?;
        let mut map = |name: &str| ref_path(root, name).and_then(|path| self.image(&path, SamplerKind::Texture2D, 0));
        let (base, primary, secondary, micro_map) = (map("base map"), map("primary detail map"), map("secondary detail map"), map("micro detail map"));
        let size = |image: &Option<Arc<Image>>| match image.as_deref() {
            Some(Image::Flat(flat)) => Some([flat.width as f32, flat.height as f32]),
            _ => None,
        };
        let rescale = flags.has("rescale detail maps");
        let scaled = |scale: f32, detail: &Option<Arc<Image>>| -> [f32; 2] {
            match (rescale, size(&base), size(detail)) {
                (true, Some([bw, bh]), Some([dw, dh])) if dw > 0.0 && dh > 0.0 => [scale * bw / dw, scale * bh / dh],
                _ => [scale, scale],
            }
        };
        let [pu, pv] = scaled(one("primary detail map scale"), &primary);
        let [su, sv] = scaled(one("secondary detail map scale"), &secondary);
        let [mu, mv] = scaled(one("micro detail map scale"), &micro_map);
        let diffuse_textures = vec![
            texture_or(base.as_ref(), wrap(Filter::Anisotropic, 8), [255; 4]),
            texture_or(primary.as_ref(), wrap(Filter::Trilinear, 1), neutral(detail)),
            texture_or(secondary.as_ref(), wrap(Filter::Trilinear, 1), neutral(detail)),
            texture_or(micro_map.as_ref(), wrap(Filter::Trilinear, 1), neutral(micro)),
        ];
        let mut block = vec![0u8; linked.block.size as usize];
        put(&mut block, &linked.block, "c", TEXSCALE, &[pu, pv, su, sv]);
        put(&mut block, &linked.block, "c", TEXSCALE + 1, &[1.0, 0.0, mu, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 2, &[0.0, 1.0, mv, 0.0]);
        let multiply = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Dst, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
        let state = PassState {
            blend: [BlendKey::new(Some(wgpu::BlendState { color: multiply, alpha: multiply })); 4],
            depth_write: false,
            depth_compare: CompareKey::new(wgpu::CompareFunction::Equal),
            stencil: structure_diffuse_stencil(),
            cull: STRUCTURE_CULL,
            ..PassState::opaque()
        };
        let textures = by_slot(&linked.interface, &diffuse_textures);
        let diffuse_pass = StructurePass {
            entry: DIFFUSE,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: structure_layout().id(),
                interface: Some(linked.interface.clone()),
                state,
            },
            linked,
            textures,
            block,
            animation,
            glow: None,
            fog: None,
            no_bump: None,
            vertex_fog: None,
        };
        let mut passes = vec![lightmap_pass, diffuse_pass];
        if let Some(view) = self.fog.clone() {
            passes.push(self.fog_pass(view, animation)?);
            let perpendicular = root.read_real("perpendicular brightness").unwrap_or(0.0);
            let parallel = root.read_real("parallel brightness").unwrap_or(0.0);
            if perpendicular > 0.0 || parallel > 0.0 {
                let [pr, pg, pb] = rgb(root, "perpendicular color");
                let [lr, lg, lb] = rgb(root, "parallel color");
                let look = MirrorLook {
                    bump: ref_path(root, "bump map").filter(|path| !path.is_empty()),
                    bump_scale: one("bump map scale"),
                    specular: flags.has("bump map is specular mask"),
                    perpendicular: [pr, pg, pb, perpendicular],
                    parallel: [lr, lg, lb, parallel],
                };
                // `_rasterizer_environment_reflection_lightmap_mask_draw` (MCC
                // `0x84C950`): with a lightmap page and `lightmap brightness
                // scale` below 1, the lightmap's brightness into the mask.
                let lightmap_scale = root.read_real("lightmap brightness scale").unwrap_or(0.0);
                if let Some(page) = page.as_ref().filter(|_| lightmap_scale < 1.0) {
                    match self.reflection_mask_pass(page, lightmap_scale, animation) {
                        Ok(pass) => passes.push(pass),
                        Err(why) => self.notes.push(format!("{shader}: reflection mask: {why}")),
                    }
                }
                if mirror {
                    passes.push(self.mirror_pass(&look, animation)?);
                }
                // `_rasterizer_environment_reflection_draw` (MCC `0x84C240`):
                // with a `reflection cube map`, by reflection `type`.
                if let Some(cube) = ref_path(root, "reflection cube map").filter(|path| !path.is_empty()) {
                    let kind = reflection_type(root);
                    match self.reflection_pass(&look, &cube, kind, animation) {
                        Ok(Some(pass)) => passes.push(pass),
                        Ok(None) => self.notes.push(format!("{shader}: `bumped radiosity` reflection: MCC's `env_reflection_radiosity.psh` is a red debug stub with no inputs; not drawn")),
                        Err(why) => self.notes.push(format!("{shader}: reflection: {why}")),
                    }
                }
            }
        }
        let brightness = root.read_real("brightness").unwrap_or(0.0);
        let specular = CeSpecularLook {
            brightness,
            perpendicular: rgb(root, "perpendicular color"),
            parallel: rgb(root, "parallel color"),
            overbright: flags.has("overbright"),
            mask: flags.has("bump map is specular mask"),
            // Read only for an environment the pass draws.
            map: if brightness > 0.0 { ref_path(root, "bump map").filter(|path| !path.is_empty()).and_then(|path| self.image(&path, SamplerKind::Texture2D, 0)) } else { None },
        };
        let look = CeEnvironmentLook { bump, bump_scale: one("bump map scale"), material_color, animation, specular };
        Ok(CeStructureMaterial::new(passes, shader.to_owned(), look))
    }

    /// The reflection lightmap mask (pass 13, first; `_rasterizer_environment_reflection_lightmap_masks_begin`
    /// MCC `0x84CC20`, 1-ce §2.7): `environment_reflection_lightmap_mask.vsh`
    /// and `env_reflection_lm_mask.psh`, texture 0 the lightmap page (clamped),
    /// `c1.a` the shader's `lightmap brightness scale`; alpha only, blend
    /// DESTALPHA, ZERO, depth EQUAL, not written, back faces culled.
    fn reflection_mask_pass(&mut self, page: &Arc<Image>, lightmap_scale: f32, animation: [UvAnimation; 2]) -> Result<StructurePass, String> {
        let linked = self.shaders.pass("environment_reflection_lightmap_mask.vsh", "env_reflection_lm_mask.psh")?;
        let units = vec![texture_or(Some(page), clamp_bilinear(), [255; 4])];
        let textures = by_slot(&linked.interface, &units);
        let mut block = vec![0u8; linked.block.size as usize];
        if let Some(register) = linked.pixel_shader.register("c1") {
            put_register(&mut block, &linked.block, register, [0.0, 0.0, 0.0, lightmap_scale]);
        }
        let multiply = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::DstAlpha, dst_factor: wgpu::BlendFactor::Zero, operation: wgpu::BlendOperation::Add };
        let state = PassState {
            blend: [BlendKey::new(Some(wgpu::BlendState { color: multiply, alpha: multiply })); 4],
            depth_write: false,
            depth_compare: CompareKey::new(wgpu::CompareFunction::Equal),
            write_mask: [wgpu::ColorWrites::ALPHA.bits() as u8; 4],
            cull: STRUCTURE_CULL,
            ..PassState::opaque()
        };
        Ok(StructurePass {
            entry: REFLECTION_MASK,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: structure_layout().id(),
                interface: Some(linked.interface.clone()),
                state,
            },
            linked,
            textures,
            block,
            animation,
            glow: None,
            fog: None,
            no_bump: None,
            vertex_fog: None,
        })
    }

    /// The cube-map reflection pass (pass 13, `_rasterizer_environment_reflection_begin`
    /// MCC `0x84C720`, `_draw` `0x84C240`; 1-ce §2.7): reflection `type` 0
    /// (`bumped cube-map`) draws `environment_reflection_bumped.vsh` +
    /// `env_reflection_bumped.psh`, type 1 (`flat cube-map`)
    /// `environment_reflection_flat.vsh` + `env_reflection_flat(_specular).psh`;
    /// types 0 and 2 fall back to flat without a bump map or when it is the
    /// specular mask. Texture 3 the cube map; the flat effect's 1 and 2 the
    /// normalization cube. State as the mirror pass. `None` for type 2 with
    /// a bump map (its effect is a stub).
    fn reflection_pass(&mut self, look: &MirrorLook, cube: &str, kind: u8, animation: [UvAnimation; 2]) -> Result<Option<StructurePass>, String> {
        let bump = look.bump.as_ref().and_then(|path| self.image(path, SamplerKind::Texture2D, 0));
        let bumped = bump.is_some() && !look.specular;
        let (vertex, pixel) = match (kind, bumped) {
            (0, true) => ("environment_reflection_bumped.vsh", "env_reflection_bumped.psh"),
            (2, true) => return Ok(None),
            _ if look.specular => ("environment_reflection_flat.vsh", "env_reflection_flat_specular.psh"),
            _ => ("environment_reflection_flat.vsh", "env_reflection_flat.psh"),
        };
        let linked = self.shaders.pass(vertex, pixel)?;
        let cube_image = self.image(cube, SamplerKind::Cube, 0);
        let units = vec![
            texture_or(bump.as_ref(), wrap(Filter::Trilinear, 1), [128, 128, 255, 255]),
            normalization(),
            normalization(),
            match &cube_image {
                Some(image) => image_texture(image),
                None => solid(InterfaceTextureKind::Cube, None),
            },
        ];
        let textures = by_slot(&linked.interface, &units);
        Ok(Some(self.reflection_like(linked, textures, look, animation, REFLECTION, bump.is_none())))
    }

    /// A pass of the reflection family: its block (c10 bump scale, c11/c12
    /// base rows, the two colours), the mirror pass's state.
    fn reflection_like(&mut self, linked: Arc<CeLinkedPass>, textures: Vec<MaterialTexture>, look: &MirrorLook, animation: [UvAnimation; 2], entry: EntryName, no_bump: bool) -> StructurePass {
        let mut block = vec![0u8; linked.block.size as usize];
        put(&mut block, &linked.block, "c", TEXSCALE, &[look.bump_scale, look.bump_scale, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 1, &[1.0, 0.0, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 2, &[0.0, 1.0, 0.0, 0.0]);
        let shader = &linked.pixel_shader;
        for (name, value) in [("c_view_perpendicular_color", look.perpendicular), ("c_view_parallel_color", look.parallel)] {
            if let Some(register) = shader.register(name) {
                put_register(&mut block, &linked.block, register, value);
            }
        }
        StructurePass {
            entry,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: structure_layout().id(),
                interface: Some(linked.interface.clone()),
                state: mirror_pass_state(),
            },
            linked,
            textures,
            block,
            animation,
            glow: None,
            fog: None,
            no_bump: Some(if no_bump { 1.0 } else { 0.0 }),
            vertex_fog: None,
        }
    }

    /// The mirror reflection pass (pass 13, `_rasterizer_environment_reflection_mirrors_begin`
    /// MCC `0x84D160`, `_draw` `0x84CD60`; 3-ce §D.5.4): `environment_reflection_mirror.vsh`
    /// and `env_reflection_mirror_flat(_specular).psh`; texture 0 the bump map
    /// (wrap, linear), 1 and 2 the normalization cube (clamp), 3 the mirror
    /// target (clamp, linear); c10 = (bump scale, bump scale), c11/c12 the
    /// base-map rows; pixel `c_eye_forward` = (−forward, 1 without a bump
    /// map), the perpendicular and parallel colours with their brightness.
    /// Blend DESTALPHA, ONE on RGB; depth EQUAL, not written; back faces
    /// culled.
    fn mirror_pass(&mut self, look: &MirrorLook, animation: [UvAnimation; 2]) -> Result<StructurePass, String> {
        let pixel = if look.specular { "env_reflection_mirror_flat_specular.psh" } else { "env_reflection_mirror_flat.psh" };
        let linked = self.shaders.pass(MIRROR_VERTEX, pixel)?;
        let bump = look.bump.as_ref().and_then(|path| self.image(path, SamplerKind::Texture2D, 0));
        let units = vec![
            texture_or(bump.as_ref(), wrap(Filter::Trilinear, 1), [128, 128, 255, 255]),
            normalization(),
            normalization(),
            MaterialTexture::frame(MIRROR_COLOR, clamp_bilinear()),
        ];
        let textures = by_slot(&linked.interface, &units);
        Ok(self.reflection_like(linked, textures, look, animation, MIRROR, bump.is_none()))
    }

    /// The fog pass over an opaque environment (pass 15,
    /// `_rasterizer_environment_fog_begin` MCC `0x849030`, 1-ce §5.4):
    /// `environment_fog.vsh` + `env_fog.psh`, the two fog density maps
    /// clamped and linear, blend ONE, INVSRCALPHA on RGB only, depth EQUAL
    /// and not written, back faces culled.
    fn fog_pass(&mut self, view: Arc<CeLevelView>, animation: [UvAnimation; 2]) -> Result<StructurePass, String> {
        let [atmospheric, planar] = self.fog_maps()?;
        let linked = self.shaders.pass(FOG_VERTEX, FOG_PIXEL)?;
        let units = vec![
            MaterialTexture { sampler: clamp_bilinear(), ..image_texture(&atmospheric) },
            MaterialTexture { sampler: clamp_bilinear(), ..image_texture(&planar) },
        ];
        let textures = by_slot(&linked.interface, &units);
        Ok(StructurePass {
            entry: FOG,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: structure_layout().id(),
                interface: Some(linked.interface.clone()),
                state: fog_pass_state(),
            },
            block: vec![0u8; linked.block.size as usize],
            linked,
            textures,
            animation,
            glow: None,
            fog: Some(view),
            no_bump: None,
            vertex_fog: None,
        })
    }

    /// `Self::transparent` for structure material `material` (CE-E's
    /// assembly): its `shader permutation`, its slot in the frame
    /// ([`transparent_slot`]), and its baked lighting for the lit stages
    /// (`render_lighting` copied for transparent surfaces, 1-ce §8.1).
    pub fn transparent_as(&mut self, group: &str, shader: &str, material: Option<&Halo1Material>) -> Result<Vec<CePassMaterial>, String> {
        let tag_group = structure_shader_group(group).filter(|_| group != "shader_environment").ok_or_else(|| format!("a structure shader of group {group}"))?;
        let tag = self.reader.load(shader, group, tag_group).map_err(|error| error.to_string())?;
        let permutation = material.map_or(0, |m| usize::try_from(m.shader_permutation).unwrap_or(0));
        let resolved = resolve_ce_shader(&self.reader, &tag, tag_group, permutation, &mut self.resolve);
        let passes = &resolved.dx9_layers[Dx9Layer::Transparent as usize];
        if passes.is_empty() {
            return Err(resolved.game_shaders_error.clone().unwrap_or_else(|| "no transparent passes".to_owned()));
        }
        let layout = skinned_layout().id();
        let (mut entry, layer) = transparent_slot(material.map(|m| &m.shader_facts));
        // Type-2 (`dynamic mirror`) glass draws only in a frame that
        // rendered a mirror (`rasterizer_transparent_geometry_group_draw`
        // MCC `0x85F3B0` case 9, 3-ce §D.5.4): its own stage then.
        if is_mirror_glass(group, material) && self.fog.is_some() {
            entry = MIRROR_GLASS;
        }
        let lighting = material.map(|m| CeLighting::of(&m.lighting));
        let fog = self.fog.clone();
        let ripple_frame = Arc::clone(&self.ripple_frame);
        // Water fogs (atmospheric only) when its shader flag says so.
        let water_fog = group == "shader_transparent_water" && ShaderFlags::of(tag.root()).has("atmospheric fog");
        // Water's reflection tint by its surface's plane, where the material
        // is coplanar (`rasterizer_water_draw`, [`CeWaterTint`]).
        let water_tint = (group == "shader_transparent_water")
            .then_some(material)
            .flatten()
            .filter(|m| m.coplanar)
            .map(|m| CeWaterTint {
                normal: [m.plane[0], m.plane[1], m.plane[2]],
                perpendicular: blam_sim::tag_files::tag_fields::rgb(tag.root(), "view perpendicular tint color"),
                parallel: blam_sim::tag_files::tag_fields::rgb(tag.root(), "view parallel tint color"),
            });
        passes
            .iter()
            .map(|pass| (pass.clone(), entry, layer))
            .chain(late_water_depth(material.map(|m| &m.shader_facts)))
            .map(|(pass, entry, layer)| {
                // The pass's Direct3D cull on the BSP's index order (models,
                // built from the preview's own winding, keep theirs).
                let made = CePassMaterial::new(pass, entry, layout, false)?
                    .with_state(|state| state.cull = turned_cull(state.cull))
                    .with_sort_layer(layer)
                    .with_water_fog(water_fog)
                    .with_water_tint(water_tint)
                    .with_ripple_frame(&ripple_frame);
                if let Some(fog) = &fog {
                    made.set_fog(Arc::clone(fog));
                }
                if lighting.is_some() {
                    made.set_object(CeObjectValues { lighting, ..CeObjectValues::default() });
                }
                Ok(made)
            })
            .collect()
    }
}

/// Whether a structure material is `dynamic mirror` glass.
fn is_mirror_glass(group: &str, material: Option<&Halo1Material>) -> bool {
    group == "shader_transparent_glass" && material.is_some_and(|m| m.shader_facts.mirror)
}

impl CeStructureBuilder {
    /// Type-2 glass's reflection pass, sampling the mirror target
    /// (`transparent_glass_reflection_mirror.vsh` + `.psh`, 3-ce §D.5.4):
    /// texture 0 the bump map, 1 and 2 the normalization cube, 3 the mirror
    /// target; c10 = (bump scale, bump scale), c12.y = 1 (`C_GLASS_ONE`),
    /// c6–c9 the view's fog (the shader writes `D0.a = F`); pixel `params`
    /// = (1, no bump map, bump map is specular mask, 0), the perpendicular
    /// and parallel tint colours with their brightness, `c_eye_forward` per
    /// draw. Blend SRCALPHA, ONE on RGB (the glass reflection's, the pass
    /// body MCC `0x84ED40` not read), depth GE, not written. `None` without
    /// a brightness above 0.
    pub fn mirror_glass_reflection(&mut self, shader: &str) -> Result<Option<CeStructureMaterial>, String> {
        let tag = self.reader.load(shader, "shader_transparent_glass", *b"sgla").map_err(|error| error.to_string())?;
        let root = tag.root();
        let perpendicular = root.read_real("perpendicular brightness").unwrap_or(0.0);
        let parallel = root.read_real("parallel brightness").unwrap_or(0.0);
        if perpendicular <= 0.0 && parallel <= 0.0 {
            return Ok(None);
        }
        let flags = ShaderFlags::of(root);
        let specular = flags.has("bump map is specular mask");
        let bump_path = ref_path(root, "bump map").filter(|path| !path.is_empty());
        let bump = bump_path.as_ref().and_then(|path| self.image(path, SamplerKind::Texture2D, 0));
        let scale = scale_or_one(root.read_real("bump map scale"));
        let [pr, pg, pb] = rgb(root, "perpendicular tint color");
        let [lr, lg, lb] = rgb(root, "parallel tint color");
        let linked = self.shaders.pass("transparent_glass_reflection_mirror.vsh", "transparent_glass_reflection_mirror.psh")?;
        let units = vec![
            texture_or(bump.as_ref(), wrap(Filter::Trilinear, 1), [128, 128, 255, 255]),
            normalization(),
            normalization(),
            MaterialTexture::frame(MIRROR_COLOR, clamp_bilinear()),
        ];
        let textures = by_slot(&linked.interface, &units);
        let mut block = vec![0u8; linked.block.size as usize];
        put(&mut block, &linked.block, "c", TEXSCALE, &[scale, scale, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 1, &[1.0, 0.0, 0.0, 0.0]);
        put(&mut block, &linked.block, "c", TEXSCALE + 2, &[0.0, 1.0, 0.0, 0.0]);
        let truth = |on: bool| if on { 1.0 } else { 0.0 };
        let pixel = &linked.pixel_shader;
        for (name, value) in [
            ("c_view_perpendicular_color", [pr, pg, pb, perpendicular]),
            ("c_view_parallel_color", [lr, lg, lb, parallel]),
            ("params", [1.0, truth(bump.is_none()), truth(specular), 0.0]),
        ] {
            if let Some(register) = pixel.register(name) {
                put_register(&mut block, &linked.block, register, value);
            }
        }
        let add = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::SrcAlpha, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add };
        let rgb_mask = (wgpu::ColorWrites::RED | wgpu::ColorWrites::GREEN | wgpu::ColorWrites::BLUE).bits() as u8;
        let state = PassState {
            blend: [BlendKey::new(Some(wgpu::BlendState { color: add, alpha: add })); 4],
            depth_write: false,
            depth_compare: CompareKey::new(wgpu::CompareFunction::GreaterEqual),
            write_mask: [rgb_mask; 4],
            cull: STRUCTURE_CULL,
            ..PassState::opaque()
        };
        let still = UvAnimation { function: PeriodicFunction::One, period: 1.0, scale: 0.0 };
        let pass = StructurePass {
            entry: MIRROR_GLASS,
            pass: PassRef {
                vertex: linked.vertex.id(),
                fragment: Some(linked.pixel.id()),
                layout: skinned_layout().id(),
                interface: Some(linked.interface.clone()),
                state,
            },
            linked,
            textures,
            block,
            animation: [still; 2],
            glow: None,
            fog: None,
            no_bump: Some(truth(bump.is_none())),
            vertex_fog: self.fog.clone(),
        };
        // The glass's own bump; no material colour or animation of its own
        // (the receivers' passes read these).
        let look = CeEnvironmentLook { bump, bump_scale: scale, material_color: [1.0; 3], animation: [still; 2], specular: CeSpecularLook::default() };
        Ok(Some(CeStructureMaterial::new(vec![pass], shader.to_owned(), look)))
    }
}

/// What a structure material became in the scene.
enum Built {
    Opaque(MaterialId),
    Transparent(Vec<MaterialId>),
    Nothing,
}

/// A CE level's part of the wgpu renderer: its scene, frame and what each
/// instance is.
pub struct CeLevelPart {
    pub scene: Scene,
    pub frame: FrameDesc,
    /// Per scene instance: its BSP and cluster.
    pub clusters: Vec<(u8, u16)>,
    /// Per scene mesh: its BSP and its index in the BSP's
    /// `LevelGeometry::meshes`.
    pub meshes: Vec<(u8, u16)>,
    pub structure: Vec<Arc<CeStructureMaterial>>,
    pub transparent: Vec<Arc<CePassMaterial>>,
    /// Type-2 glass's mirror reflection passes.
    pub mirror_glass: Vec<Arc<CeStructureMaterial>>,
    /// Scene material (`MaterialId.0`) → its index in [`Self::structure`].
    pub structure_ids: HashMap<u32, usize>,
    /// Structure instances holding surfaces several clusters name
    /// ([`SharedParts`](blam_sim::structures::structures::SharedParts)):
    /// each listed under every cluster but its own, so it draws, once, when
    /// any of them is visible.
    pub also_listed: Vec<(u32, Vec<(u8, u16)>)>,
    /// First triangle of each part in its original cluster mesh, before
    /// the shared runs were compacted. Indexed by structure instance.
    pub source_triangles: Vec<Vec<usize>>,
    water_materials: std::collections::HashSet<u32>,
    pub notes: Vec<String>,
}

impl CeLevelPart {
    /// An empty part whose frame clears to black.
    pub fn new() -> Self {
        Self {
            scene: Scene { bounds: Aabb::EMPTY, ..Scene::default() },
            frame: ce_level_frame([0.0; 3]),
            clusters: Vec::new(),
            meshes: Vec::new(),
            structure: Vec::new(),
            transparent: Vec::new(),
            mirror_glass: Vec::new(),
            structure_ids: HashMap::new(),
            also_listed: Vec::new(),
            source_triangles: Vec::new(),
            water_materials: Default::default(),
            notes: Vec::new(),
        }
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn register(&self, cache: &mut ShaderCache) {
        for material in &self.structure {
            material.register(cache);
        }
        for material in &self.transparent {
            material.register(cache);
        }
        for material in &self.mirror_glass {
            material.register(cache);
        }
    }
}

impl Default for CeLevelPart {
    fn default() -> Self {
        Self::new()
    }
}

/// The level frame of `render_window` (MCC `0x827110`, 1-ce §1.2), cleared
/// to `clear` (the atmospheric fog colour): opaque objects and their
/// blended passes (pass 3), the structure's lightmaps (5), decal layers
/// light and alpha-tested (9), the diffuse texture (10), decal layers
/// primary and secondary (11), transparent structure drawn at submission
/// (14), the fog pass (15), the frame copied for what reads it, the
/// `draw before water` and water groups (18), decal layer water (19), then
/// every other transparent, structure and objects, far to near (21). The
/// sky (1) is the view's own stage ([`ce_sky_stage`], inserted after the
/// clear); `level::ce_compose` inserts the per-view stages (detail objects
/// 20, weather, the mirror view and its passes, object shadows 7, the
/// dynamic lights' diffuse pass 8, the fog screen 22 and lens flares 23).
pub fn ce_level_frame(clear: [f32; 3]) -> FrameDesc {
    let [r, g, b] = clear.map(f64::from);
    let scene = TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
    let draw = |name, tags, pass, entry, order| StageDesc {
        name,
        kind: StageKind::Draw,
        targets: scene.clone(),
        select: Select { tags, pass },
        entry,
        order,
        ..StageDesc::default()
    };
    let transparent_tags = DrawableTags::STRUCTURE.union(DrawableTags::OBJECT);
    FrameDesc {
        targets: ce_frame_targets(),
        stages: vec![
            StageDesc {
                name: "clear",
                kind: StageKind::Clear,
                targets: scene.clone(),
                clear: Some(ClearValues { color: Some([r, g, b, 1.0]), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
                ..StageDesc::default()
            },
            draw("objects", DrawableTags::OBJECT, PassFilter::Opaque, crate::render_methods::render_method_submit_halo1::materials::OPAQUE, DrawOrder::StateSorted),
            draw("object decals", DrawableTags::OBJECT, PassFilter::Opaque, crate::render_methods::render_method_submit_halo1::materials::DECAL, DrawOrder::StateSorted),
            draw("structure lightmaps", DrawableTags::STRUCTURE, PassFilter::Opaque, LIGHTMAP, DrawOrder::StateSorted),
            StageDesc {
                stencil_reference: ALPHA_TESTED_DECAL_STENCIL,
                ..draw("decals light, alpha-tested", DrawableTags::DECAL, PassFilter::All, DECAL_EARLY, DrawOrder::StateSorted)
            },
            draw("structure diffuse texture", DrawableTags::STRUCTURE, PassFilter::Opaque, DIFFUSE, DrawOrder::StateSorted),
            draw("decals primary, secondary", DrawableTags::DECAL, PassFilter::All, DECAL_LATE, DrawOrder::StateSorted),
            draw("reflection mask", DrawableTags::STRUCTURE, PassFilter::Opaque, REFLECTION_MASK, DrawOrder::StateSorted),
            draw("reflections", DrawableTags::STRUCTURE, PassFilter::Opaque, REFLECTION, DrawOrder::StateSorted),
            draw("transparent structure", DrawableTags::STRUCTURE, PassFilter::Transparent, IMMEDIATE, DrawOrder::StateSorted),
            draw("fog", DrawableTags::STRUCTURE, PassFilter::Opaque, FOG, DrawOrder::StateSorted),
            StageDesc {
                name: "frame copy",
                kind: StageKind::Copy { from: TargetRef::Ldr.index(), to: crate::render_methods::render_method_submit_halo1::materials::FRAME_COPY.index() },
                ..StageDesc::default()
            },
            draw("transparent water", transparent_tags, PassFilter::Transparent, TRANSPARENT_WATER, DrawOrder::BackToFront),
            draw("decals water", DrawableTags::DECAL, PassFilter::All, DECAL_WATER, DrawOrder::StateSorted),
            draw("transparents", transparent_tags, PassFilter::Transparent, TRANSPARENT, DrawOrder::BackToFront),
        ],
        shaders: Vec::new(),
    }
}

/// The level frame's own targets: the frame copy (water and glass read it),
/// the object shadow map and its blur ([`SHADOW_MAP`], [`SHADOW_BLUR`], the
/// game's 128² targets 3 and 4, `rasterizer_environment_shadow_begin` MCC
/// `0x85C8A0`); a mirror's pair follows them ([`mirror_targets`]).
pub fn ce_frame_targets() -> Vec<TargetDesc> {
    let side = blam_sim::objects::object_attachments_halo1::HALO1_SHADOW_MAP_SIZE;
    let mut targets = vec![
        TargetDesc { name: "frame copy", format: wgpu::TextureFormat::Rgba8Unorm, size: None },
        TargetDesc { name: "ce shadow map", format: wgpu::TextureFormat::Rgba8Unorm, size: Some([side, side]) },
        TargetDesc { name: "ce shadow blur", format: wgpu::TextureFormat::Rgba8Unorm, size: Some([side, side]) },
    ];
    // The sun glow's mask and the game's targets 6 and 7 (G-CE2): 3, 4, 5.
    targets.extend(crate::render::render_sun_glow_halo1::sun_glow_targets());
    targets
}

/// The sky stage of a view (pass 1, `render_sky` MCC `0x831FC0`, 1-ce
/// §4.3): the sky's instances (`instances`, tagged [`DrawableTags::SKY`])
/// drawn first, from `view`, in part order (all its parts share one sort
/// point, and ties keep part order), with the passes' own blends; the sky
/// materials carry the depth test turned off.
pub fn ce_sky_stage(view: View, instances: &[u32]) -> StageDesc {
    StageDesc {
        name: "sky",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::SKY, pass: PassFilter::All },
        entry: TRANSPARENT,
        order: DrawOrder::BackToFront,
        view: Some(Arc::new(StageView {
            view,
            visible: Some(VisibleSet { instances: instances.iter().map(|&i| (i, 1.0)).collect(), objects: Vec::new() }),
            viewport: None,
        })),
        ..StageDesc::default()
    }
}

/// The mirror reflection stage (pass 13, after decal layers primary and
/// secondary): every opaque structure part's [`MIRROR`] pass, which only
/// `dynamic mirror` environments answer.
pub fn ce_mirror_reflection_stage() -> StageDesc {
    StageDesc {
        name: "mirror reflections",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Opaque },
        entry: MIRROR,
        order: DrawOrder::StateSorted,
        ..StageDesc::default()
    }
}

/// Type-2 glass's stage in a frame that rendered a mirror: its passes far to
/// near, before the other sorted transparents.
pub fn ce_mirror_glass_stage() -> StageDesc {
    StageDesc {
        name: "mirror glass",
        kind: StageKind::Draw,
        targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
        select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Transparent },
        entry: MIRROR_GLASS,
        order: DrawOrder::BackToFront,
        ..StageDesc::default()
    }
}

/// `vertices` in the object stages' records: the structure's own vertex as
/// the preview's (no skin, no weights), for the transparent passes.
fn transparent_vertices(vertices: &[RenderVertex]) -> Result<Vec<u8>, String> {
    let preview: Vec<RenderModelVertex> = vertices
        .iter()
        .map(|v| RenderModelVertex {
            position: [v.position.x, v.position.y, v.position.z],
            normal: [v.normal.i, v.normal.j, v.normal.k],
            texcoord: [v.texcoord.x, v.texcoord.y],
            tangent: [v.tangent.i, v.tangent.j, v.tangent.k],
            binormal: [v.binormal.i, v.binormal.j, v.binormal.k],
            node_indices: [0.0; 4],
            node_weights: [0.0; 4],
        })
        .collect();
    object_vertices(&preview)
}

/// The mean of the vertices a part's triangles name: where a transparent
/// structure part sorts from when the material's `centroid` (1-ce §8.2) is
/// not at hand.
fn part_centroid(vertices: &[RenderVertex], indices: &[u32]) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    for &index in indices {
        if let Some(v) = vertices.get(index as usize) {
            sum[0] += f64::from(v.position.x);
            sum[1] += f64::from(v.position.y);
            sum[2] += f64::from(v.position.z);
        }
    }
    let count = indices.len().max(1) as f64;
    sum.map(|axis| (axis / count) as f32)
}

/// One BSP's structure into `part`: each material built once (opaque
/// environments as [`CeStructureMaterial`], transparent shaders as their
/// passes), each cluster's mesh as an opaque mesh (structure records) and a
/// transparent one (object records, a part per pass in pass order), each
/// placed once as a structure instance of its cluster. With `materials`
/// (CE-E's assembly of the BSP, in the same order as the structure's), a
/// transparent part sorts from its material's stored `centroid`, as the
/// game's `z_sort` does (the game sorts with whatever is stored, zero
/// included: 1-ce §8.1), and draws in its shader's slot
/// ([`transparent_slot`]).
pub fn ce_bsp_structure(
    builder: &mut CeStructureBuilder,
    bsp: u8,
    structure: &StructureBspModel,
    geometry: &LevelGeometry,
    lightmap: Option<&LightmapBsp>,
    materials: Option<&[Halo1Material]>,
    part: &mut CeLevelPart,
) {
    let lightmap_bitmap = lightmap.and_then(|lightmap| match &lightmap.kind {
        LightmapKind::Halo1Pages { bitmap } if !bitmap.path.is_empty() => Some(bitmap.path.clone()),
        _ => None,
    });
    let mut built = Vec::with_capacity(structure.materials.len());
    for (index, shader) in structure.materials.iter().enumerate() {
        if shader.path.is_empty() {
            built.push(Built::Nothing);
            continue;
        }
        let page = lightmap.and_then(|lightmap| lightmap.material_bitmaps.get(index).copied()).filter(|page| *page >= 0);
        let lit = lightmap_bitmap.as_deref().zip(page).map(|(path, page)| (path, page as usize));
        if shader.group == Some(u32::from_be_bytes(*b"senv")) {
            let mirror = builder.fog.is_some() && materials.and_then(|m| m.get(index)).is_some_and(|m| m.shader_facts.mirror);
            match builder.environment_mirrored(&shader.path, lit, mirror) {
                Ok(material) => {
                    let id = MaterialId(part.scene.materials.len() as u32);
                    let material = Arc::new(material);
                    part.scene.materials.push(MaterialEntry { passes: material.clone() });
                    part.structure_ids.insert(id.0, part.structure.len());
                    part.structure.push(material);
                    built.push(Built::Opaque(id));
                }
                Err(why) => {
                    // Drawn plainly rather than not at all (issue 18).
                    builder.notes.push(format!("{}: {why}{DRAWN_PLAINLY}", shader.path));
                    let id = MaterialId(part.scene.materials.len() as u32);
                    let fallback = builder.plain_fallback(&shader.path);
                    part.scene.materials.push(MaterialEntry { passes: Arc::new(fallback) });
                    built.push(Built::Opaque(id));
                }
            }
            continue;
        }
        let assembled = materials.and_then(|materials| materials.get(index));
        match builder.transparent_as(blam_sim::tag_files::reference_group_name(shader), &shader.path, assembled) {
            Ok(passes) => {
                // Type-2 glass: tint, reflection, diffuse (`rasterizer_glass_draw_*`
                // order); the reflection, which the GL resolve leaves out for
                // a dynamic mirror, samples the mirror target.
                let mirror_glass = is_mirror_glass(blam_sim::tag_files::reference_group_name(shader), assembled) && builder.fog.is_some();
                let tint_count = if mirror_glass {
                    passes.iter().take_while(|pass| pass.blend().is_some_and(|blend| blend.destination == blam_sim::render::render_blend_dx9::Dx9BlendFactor::SrcColor)).count()
                } else {
                    0
                };
                let mut ids: Vec<MaterialId> = passes
                    .into_iter()
                    .map(|pass| {
                        let id = MaterialId(part.scene.materials.len() as u32);
                        let pass = Arc::new(pass);
                        part.scene.materials.push(MaterialEntry { passes: pass.clone() });
                        part.transparent.push(pass);
                        id
                    })
                    .collect();
                if mirror_glass {
                    match builder.mirror_glass_reflection(&shader.path) {
                        Ok(Some(reflection)) => {
                            let id = MaterialId(part.scene.materials.len() as u32);
                            let reflection = Arc::new(reflection);
                            part.scene.materials.push(MaterialEntry { passes: reflection.clone() });
                            part.mirror_glass.push(reflection);
                            ids.insert(tint_count.min(ids.len()), id);
                        }
                        Ok(None) => {}
                        Err(why) => builder.notes.push(format!("{}: mirror reflection: {why}", shader.path)),
                    }
                }
                if assembled.is_some_and(|m| m.shader_facts.shader_type == Halo1ShaderType::TransparentWater) {
                    part.water_materials.extend(ids.iter().map(|id| id.0));
                }
                built.push(Built::Transparent(ids));
            }
            Err(why) => {
                // Drawn plainly rather than not at all (issue 18).
                builder.notes.push(format!("{}: {why}{DRAWN_PLAINLY}", shader.path));
                let id = MaterialId(part.scene.materials.len() as u32);
                let fallback = builder.plain_transparent_fallback(blam_sim::tag_files::reference_group_name(shader), &shader.path, assembled);
                part.scene.materials.push(MaterialEntry { passes: Arc::new(fallback) });
                built.push(Built::Transparent(vec![id]));
            }
        }
    }
    for (mesh_index, mesh) in geometry.meshes.iter().enumerate() {
        let MeshOwner::Cluster(cluster) = mesh.owner else { continue };
        // The mesh's own parts, then each run of surfaces other clusters
        // name too: an instance apiece, the runs listed under those
        // clusters as well (the game draws a visible surface once).
        let runs = structure.clusters.get(usize::from(cluster)).map_or(&[][..], |c| c.shared_parts.as_slice());
        let own = 0..runs.iter().map(|run| run.parts.start).min().unwrap_or(mesh.parts.len() as u16);
        let groups = std::iter::once((own, None)).chain(runs.iter().map(|run| (run.parts.clone(), Some(run.clusters.as_slice()))));
        for (range, shared) in groups {
            let first = part.scene.instances.len() as u32;
            let level_parts = mesh.parts.get(usize::from(range.start)..usize::from(range.end)).unwrap_or(&[]);
            // A shared run gets vertex bytes of its own (only the vertices
            // it uses), so its light and shadow receivers, which share
            // their source's bytes, name it alone.
            let compacted = shared.map(|_| compact_parts(mesh, level_parts));
            let (group_mesh, group_parts) = compacted.as_ref().map_or((mesh, level_parts), |m| (m, m.parts.as_slice()));
            ce_cluster_group(builder, bsp, mesh_index, group_mesh, cluster, group_parts, &built, materials, part);
            for instance in &part.scene.instances[first as usize..] {
                let desc = &part.scene.meshes[instance.mesh.0 as usize].desc;
                let mut starts = Vec::with_capacity(desc.parts.len());
                for source in level_parts {
                    let start = source.index_start as usize / 3;
                    match built.get(usize::from(source.material_index)) {
                        Some(Built::Opaque(_)) if desc.layout.stride == STRUCTURE_STRIDE => starts.push(start),
                        Some(Built::Transparent(passes)) if desc.layout.stride != STRUCTURE_STRIDE => {
                            starts.extend(std::iter::repeat_n(start, passes.len()));
                        }
                        _ => {}
                    }
                }
                debug_assert_eq!(starts.len(), desc.parts.len());
                part.source_triangles.push(starts);
            }
            if let Some(clusters) = shared {
                let others: Vec<(u8, u16)> = clusters.iter().filter(|&&c| c != cluster).map(|&c| (bsp, c)).collect();
                for instance in first..part.scene.instances.len() as u32 {
                    part.also_listed.push((instance, others.clone()));
                }
            }
        }
    }
}

/// `parts` of `mesh` alone: the vertices they use, their indices renumbered,
/// the parts' ranges rebased.
fn compact_parts(
    mesh: &blam_sim::geometry::geometry_definitions::LevelMesh,
    parts: &[blam_tags::render_model::RenderMeshPart],
) -> blam_sim::geometry::geometry_definitions::LevelMesh {
    let mut remap: HashMap<u32, u32> = HashMap::new();
    let mut out = blam_sim::geometry::geometry_definitions::LevelMesh { owner: mesh.owner, ..Default::default() };
    out.vertex_type = mesh.vertex_type;
    for level_part in parts {
        let start = out.indices.len() as u32;
        let range = level_part.index_start as usize..(level_part.index_start + level_part.index_count) as usize;
        for &index in mesh.indices.get(range).unwrap_or(&[]) {
            let slot = *remap.entry(index).or_insert_with(|| {
                out.vertices.push(mesh.vertices[index as usize]);
                out.vertices.len() as u32 - 1
            });
            out.indices.push(slot);
        }
        let index_count = out.indices.len() as u32 - start;
        out.parts.push(blam_tags::render_model::RenderMeshPart { index_start: start, index_count, ..*level_part });
    }
    out
}

/// `level_parts` of cluster `cluster`'s mesh as its opaque instance
/// (structure records) and its transparent one (object records, a part per
/// pass in pass order).
#[allow(clippy::too_many_arguments)]
fn ce_cluster_group(
    builder: &mut CeStructureBuilder,
    bsp: u8,
    mesh_index: usize,
    mesh: &blam_sim::geometry::geometry_definitions::LevelMesh,
    cluster: u16,
    level_parts: &[blam_tags::render_model::RenderMeshPart],
    built: &[Built],
    materials: Option<&[Halo1Material]>,
    part: &mut CeLevelPart,
) {
    if level_parts.is_empty() {
        return;
    }
    let mut opaque = Vec::new();
    let mut transparent = Vec::new();
    for level_part in level_parts {
        let range = level_part.index_start..level_part.index_start + level_part.index_count;
        match built.get(usize::from(level_part.material_index)) {
            Some(Built::Opaque(material)) => opaque.push(MeshPart {
                index_start: range.start,
                index_count: level_part.index_count,
                material: *material,
                kind: PartKind::Opaque,
                sort: None,
            }),
            Some(Built::Transparent(materials_built)) => {
                let stored = materials.and_then(|materials| materials.get(usize::from(level_part.material_index))).map(|m| m.centroid);
                let position = stored.unwrap_or_else(|| {
                    let indices = mesh.indices.get(range.start as usize..range.end as usize).unwrap_or(&[]);
                    part_centroid(&mesh.vertices, indices)
                });
                let sort = Some(SortPoint { position, farther: 0.0, plane: None });
                transparent.extend(materials_built.iter().map(|&material| MeshPart {
                    index_start: range.start,
                    index_count: level_part.index_count,
                    material,
                    kind: PartKind::Transparent,
                    sort,
                }));
            }
            _ => {}
        }
    }
    let bounds = Aabb::from_points(mesh.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]));
    let place = |part: &mut CeLevelPart, desc: MeshDesc| {
        let mesh_id = MeshId(part.scene.meshes.len() as u32);
        part.scene.meshes.push(MeshEntry { desc });
        part.meshes.push((bsp, mesh_index as u16));
        let pick = PickId::instance(part.scene.instances.len() as u32);
        part.scene.instances.push(Instance {
            mesh: mesh_id,
            transform: IDENTITY_TRANSFORM,
            lighting: InstanceLighting::None,
            cubemap: None,
            fade: FadeRange::default(),
            cluster: Some((bsp, cluster)),
            tags: DrawableTags::STRUCTURE,
            pick,
        });
        part.clusters.push((bsp, cluster));
        part.scene.bounds = part.scene.bounds.union(bounds);
    };
    if !opaque.is_empty() {
        let desc = MeshDesc {
            layout: structure_layout(),
            vertices: Arc::from(structure_vertices(&mesh.vertices)),
            indices: Arc::from(mesh.indices.as_slice()),
            parts: opaque,
            streams: Vec::new(),
            bounds,
        };
        place(part, desc);
    }
    if !transparent.is_empty() {
        match transparent_vertices(&mesh.vertices) {
            Ok(vertices) => {
                let desc = MeshDesc {
                    layout: skinned_layout(),
                    vertices: Arc::from(vertices),
                    indices: Arc::from(mesh.indices.as_slice()),
                    parts: transparent,
                    streams: Vec::new(),
                    bounds,
                };
                place(part, desc);
            }
            Err(why) => builder.notes.push(format!("cluster {cluster}'s transparents: {why}")),
        }
    }
}

/// Two-sided water can be compiled as coincident front and back triangles.
/// Metal may round their depth planes differently when the vertex order
/// differs, causing the second additive pass to fail GE on some tiles.
/// Keep both contributions and their own UVs and normals. Water disables
/// face culling, so match the first triangle's position order exactly.
fn align_water_triangles(indices: &mut [u32], position: impl Fn(u32) -> Option<[f32; 3]>) {
    let mut orders = HashMap::new();
    for triangle in indices.as_chunks_mut::<3>().0 {
        let [Some(a), Some(b), Some(c)] = triangle.map(&position) else { continue };
        let keys = [a, b, c].map(|p| p.map(f32::to_bits));
        let mut sorted = keys;
        sorted.sort_unstable();
        if sorted[0] == sorted[1] || sorted[1] == sorted[2] {
            continue;
        }
        let order = orders.entry(sorted).or_insert(keys);
        *triangle = order.map(|point| triangle[keys.iter().position(|k| *k == point).expect("same three positions")]);
    }
}

#[cfg(test)]
#[test]
fn coincident_water_keeps_both_faces_and_their_vertex_attributes() {
    let mut indices = [0, 1, 2, 3, 4, 5, 0, 1, 6];
    let x = [0.0, 1.0, 2.0, 2.0, 1.0, 0.0, 2.0001];
    align_water_triangles(&mut indices, |i| Some([x[i as usize], 0.0, 0.0]));
    assert_eq!(indices, [0, 1, 2, 5, 4, 3, 0, 1, 6]);
}

#[cfg(test)]
#[test]
fn water_before_the_fog_comes_round_again_with_the_other_waters() {
    let after_fog = Halo1ShaderFacts { shader_type: Halo1ShaderType::TransparentWater, ..Default::default() };
    let before_fog = Halo1ShaderFacts { water_draw_before_fog: true, ..after_fog };
    assert_eq!(transparent_slot(Some(&before_fog)), (IMMEDIATE, SortLayer::NORMAL));
    let (pass, entry, layer) = late_water_depth(Some(&before_fog)).unwrap();
    assert!(pass.depth.write);
    assert_eq!((entry, layer), transparent_slot(Some(&after_fog)));
    // Other shaders draw once.
    assert!(late_water_depth(Some(&after_fog)).is_none() && late_water_depth(None).is_none());
}
