//! Halo 2's level drawables on the wgpu renderer (package LV-2): the
//! structure's and the level models' vertices, and one material per
//! resolved level pass (`h2::shader::level_resolve`) whose values come from
//! the level view, not from a GL preview frame.
//!
//! - **Vertices** ([`h2_level_layout`], [`H2_LEVEL_STRIDE`] bytes): the object
//!   preview's skinned vertex (so every written-out dx9 stage reads it as the
//!   object frame's passes do), then the world lightmap stages' three:
//!   `secondary texcoord` (the lightmap UV, TEXCOORD1), the `incident
//!   radiosity` direction (TEXCOORD2; its length is the "accuracy", 1-h2-level
//!   §3.5) and a per-vertex bucket's colour (COLOR0). Every vertex is bound to
//!   node 0 with weight 1: node 0 is the draw's placement.
//! - **Placement**: the GL stages place a vertex through `skinned_pose`, so
//!   each draw writes its placement as bone 0 (`u_animated` 1, `u_bones[0..3]`
//!   the rows of the instance's `real_matrix4x3`, as the HLSL's
//!   classification 1 reads its node matrix `c[50..52]`); a cluster's is the
//!   identity (classification 0 reads world positions). A sky's is
//!   `render_sky_build_matrices`' (M `0x6BC990`, 1-h2-level §4.3): scale
//!   `render model scale`, yaw `global sky rotation`, translation the camera
//!   × `movement scale`; it is pinned to the far plane (`*_sky` vertex
//!   shaders) with culling off and no depth write.
//! - **Values**, per draw: the view's eye and axes, the pass's texture rows,
//!   tints and constants at the scene's clock, the decal bias, and the
//!   lighting record. Structure draws with the NULL record
//!   (`visibility_collection_submit_clusters` submits clusters with none,
//!   2-h2-placed §2.7): every `LIGHTMAP object …` colour and vector black,
//!   `env brightness` 1. An object draws with its own record
//!   ([`object_extern_value`], 2-h2-placed §2.1).
//! - **Textures**: what the object frame binds ([`pass_textures`]), and the
//!   `LIGHTMAP` extern bound per draw to the instance's lightmap page
//!   (`cluster/instance render info[i].bitmap index` of the lightmap tag's
//!   `bitmap group`, stored values, no palette: 1-h2-level §3.3–3.4), or
//!   `rasterizer\default_2d` where it has none.
//!
//! ## Level shaders (from h2/shader/level_resolve)
//!
//! Halo 2 shaders resolved for a level (package LV-2): a structure part's or
//! a level model's passes on the layers the level frame draws, with render
//! layer 3's implementation chosen by the part's lightmap mode
//! (`render_visible_section_get_lightmap_mode` M `0x6C2830`,
//! `rasterizer_visible_section_build_rendered_geometry` M `0x9493D0`;
//! 1-h2-level §2.4): 0 per-pixel, 1 per-vertex, 2 an object's own record,
//! 3 default lighting. Every other layer draws implementation 0
//! (`[inferred]`, as the engine's `render_primitive_halo2::implementation`).
//!
//! The world's lightmap passes (implementations 0 and 1) draw through vertex
//! shaders the object preview never needed, `lightmap_perpixel_*` and
//! `lightmap_pervertex_*`. Each has a `lightmap_dynamic_*` twin of the same
//! suffix, and the kit's HLSL (`geometry classifications dx9[0]` and `[1]`,
//! read for `_tex_detail` and `_tex_env`) shows the twins agree on every
//! output but three:
//!
//! | Output | dynamic (objects) | per-pixel | per-vertex |
//! |---|---|---|---|
//! | `oT3` | direct light, tangent space | `secondary texcoord` (the lightmap UV) | `incident radiosity`, tangent space, unnormalised |
//! | `oD0.xyz` | eye vector, tangent space | `c[6]` in tangent space ×½+½ | the same |
//! | `oD1` | indirect light ×½+½ | normalised incident radiosity in tangent space ×½+½, `w` its length | `color`, `w` the incident length |
//!
//! So a world stage is its twin's GL stage (`Dx9VertexStage::source`, which
//! the object preview draws and the gate checks) with those three outputs
//! written last. `c[6]` is a per-view constant whose meaning was not read: in
//! `lightmap_dynamic_tex_detail` `c[7]` is the eye and `c[6].w` the
//! reflection scale; it is taken as the vector toward the viewer
//! (`u_view_back`), which makes the combine's `2((N·L)(N·E) − ½ L·E)` the
//! reflected light toward the eye `[inferred]`.
//!
//! What the level binds that the object preview does not: texture extern 11
//! `LIGHTMAP` (recorded per pass, [`H2LevelPass::lightmap_slot`]), and an
//! object's lighting record in place of the `LIGHTMAP object …` defaults
//! (recorded per constant component, [`H2LevelPass::object_externs`];
//! 2-h2-placed §2.1).

use crate::host::RenderLoader;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use blam_sim::geometry::geometry_definitions::LevelMesh;
use blam_sim::render::render_objects_static_lighting_halo2::Halo2RenderLighting;
use blam_sim::scenario::scenario_fog_halo2::Halo2RenderFog;
use blam_sim::objects::objects_halo2::H2ObjectState;
use blam_sim::objects::lights_halo2::{H2DrawLight, H2LevelEffectLight};
use blam_sim::geometry::geometry_definitions_halo2::H2PrtLighting;
use blam_sim::scenario::scenario_lightmap::PerVertexBlock;
use blam_tags::bitmap::BitmapType;
use crate::render_methods::render_method_submit_halo2::h2_pass_state;
use crate::render_methods::render_method_submit_halo2::pass_textures;
use crate::render_methods::render_method_submit_halo2::write_member;
use crate::rasterizer::rasterizer_shader_definitions_halo2::H2Stages;
use crate::rasterizer::rasterizer_shader_definitions_halo2::PIN_FAR_MEMBER;
use crate::rasterizer::rasterizer_shader_definitions_halo2::level_pass_stages;
use blam_sim::models::models::RenderModelVertex;
use crate::render_methods::render_method_submit_dx9::DX9_REFLECTION_SCALE;
use blam_sim::render::pass_animation_dx9::Dx9Clock;
use crate::render_methods::render_method_submit_dx9::Dx9DrawPass;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::cache::texture_cache::OwnedTexture;
use crate::cache::texture_cache::TextureKey;
use crate::cache::texture_cache::TextureSource;
use blam_sim::render::render_view::View;
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_sampler_state_cache::Filter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::ShaderId;
use crate::rasterizer::rasterizer_textures::TextureKind;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::render_method_submit::SortLayer;
use crate::rasterizer::rasterizer_vertex_definitions::VertexFormat;
use crate::rasterizer::rasterizer_vertex_definitions::VertexLayout;
use crate::render_methods::render_method_submit::DrawContext;
use crate::render_methods::render_method_submit::EntryName;
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render_methods::render_method_submit::PassRef;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render::render::HEADER_BYTES;
use crate::render::render::frame_caches_off;
use crate::render::render_light_suppression_halo2::H2LightLevel;
use blam_shade::interface::UniformBlock;
use blam_tags::tag_file_backends::TagSource;
use std::fmt::Write as _;
use blam_tags::{TagFile, TagStruct};
use blam_sim::render_methods::render_method_definitions_halo2::Dx9ParameterValue;
use blam_sim::render_methods::render_method_definitions_halo2::Dx9Pass;
use blam_sim::render_methods::render_method_definitions_halo2::h2_stored_mips;
use blam_sim::render_methods::render_state_dx9::Dx9DepthBias;
use crate::render_methods::render_method_submit_halo2::H2Map;
use crate::render_methods::render_method_submit_halo2::prepare_draw_pass_stored;
use blam_sim::render_methods::render_method_definitions_halo2::passes::{resolve_h2_layer_passes, shader_depth_bias};
use blam_sim::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_method_submit_dx9::PASS_GLSL_VERSION;
use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_sim::bitmaps::bitmap_images::Image;
use blam_sim::bitmaps::bitmap_images::decode_image;
use blam_tags::bitmap::SamplerKind;
use blam_shade::translate::translate_halo2::{PixelShaderOptions, translate};
use blam_sim::render::render_primitive_halo2::{BitmapScales, H2LevelUse, H2LightmapMode, H2ShadowLayers, shader_sort_layer, world_lightmap_kind};
use blam_sim::scenario::scenario_fog_halo2::fog_rows;
use blam_sim::render_methods::render_method_definitions_halo2::externs::{fog_extern_value, object_extern_value};

/// Bytes of one [`h2_level_layout`] vertex: the skinned 88, then the
/// lightmap UV (8), the incident radiosity (12) and the bucket colour (12).
pub const H2_LEVEL_STRIDE: u32 = 120;

/// The bitmap the `LIGHTMAP` extern binds where a part has no lightmap
/// page (globals `rasterizer data` `default 2D`, 1-h2-level §3.3).
pub const DEFAULT_LIGHTMAP: &str = "rasterizer\\default_2d";

/// The level's vertex (see the module doc).
pub fn h2_level_layout() -> VertexLayout {
    use crate::rasterizer::rasterizer_vertex_definitions::attribute;
    VertexLayout {
        stride: H2_LEVEL_STRIDE,
        attributes: vec![
            attribute("POSITION0", VertexFormat::Float32x3, 0),
            attribute("NORMAL0", VertexFormat::Float32x3, 12),
            attribute("TEXCOORD0", VertexFormat::Float32x2, 24),
            attribute("TANGENT0", VertexFormat::Float32x3, 32),
            attribute("BINORMAL0", VertexFormat::Float32x3, 44),
            attribute("BLENDINDICES0", VertexFormat::Float32x4, 56),
            attribute("BLENDWEIGHT0", VertexFormat::Float32x4, 72),
            attribute("TEXCOORD1", VertexFormat::Float32x2, 88),
            attribute("TEXCOORD2", VertexFormat::Float32x3, 96),
            attribute("COLOR0", VertexFormat::Float32x3, 108),
        ],
    }
}

/// One vertex's floats in [`h2_level_layout`] order.
pub struct LevelVertexRecord {
    position: [f32; 3],
    normal: [f32; 3],
    texcoord: [f32; 2],
    tangent: [f32; 3],
    binormal: [f32; 3],
    lightmap: [f32; 2],
    incident: [f32; 3],
    color: [f32; 3],
}

impl LevelVertexRecord {
    fn write(&self, bytes: &mut Vec<u8>) {
        // Node 0, weight 1: placed by the draw's bone 0.
        const NODES: [f32; 4] = [0.0; 4];
        const WEIGHTS: [f32; 4] = [1.0, 0.0, 0.0, 0.0];
        let floats = self
            .position
            .iter()
            .chain(&self.normal)
            .chain(&self.texcoord)
            .chain(&self.tangent)
            .chain(&self.binormal)
            .chain(&NODES)
            .chain(&WEIGHTS)
            .chain(&self.lightmap)
            .chain(&self.incident)
            .chain(&self.color);
        for value in floats {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
}

/// Vertex `k` of a Halo 2 geometry bucket: its colour and its incident
/// direction (six floats, each its `f32` bits split low word first:
/// `structures_halo2`'s `PerVertexEncoding::Halo2Bucket`).
pub fn bucket_vertex(block: &PerVertexBlock, k: usize) -> Option<([f32; 3], [f32; 3])> {
    let stride = usize::from(block.stride);
    let words = block.halves.get(k * stride..k * stride + 12)?;
    let float = |i: usize| f32::from_bits(u32::from(words[2 * i]) | (u32::from(words[2 * i + 1]) << 16));
    Some(([float(0), float(1), float(2)], [float(3), float(4), float(5)]))
}

/// `mesh`'s vertices as [`h2_level_layout`] records. With `bucket` (a
/// per-vertex instance's geometry bucket and its first vertex, `instance
/// bucket refs[i].section offsets[0]`) each vertex's colour, and its
/// incident direction where the bucket has one, come from the bucket
/// (1-h2-level §3.3); else the section's own incident direction.
pub fn structure_vertex_bytes(mesh: &LevelMesh, bucket: Option<(&PerVertexBlock, usize)>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * H2_LEVEL_STRIDE as usize);
    for (i, v) in mesh.vertices.iter().enumerate() {
        let own = [v.vert_color.i, v.vert_color.j, v.vert_color.k];
        let (color, incident) = match bucket.and_then(|(block, first)| Some((block, bucket_vertex(block, first + i)?))) {
            Some((block, (color, incident))) => (if block.has_color { color } else { [0.0; 3] }, if block.has_incident_direction { incident } else { own }),
            None => ([0.0; 3], own),
        };
        LevelVertexRecord {
            position: [v.position.x, v.position.y, v.position.z],
            normal: [v.normal.i, v.normal.j, v.normal.k],
            texcoord: [v.texcoord.x, v.texcoord.y],
            tangent: [v.tangent.i, v.tangent.j, v.tangent.k],
            binormal: [v.binormal.i, v.binormal.j, v.binormal.k],
            lightmap: [v.lightmap_texcoord.x, v.lightmap_texcoord.y],
            incident,
            color,
        }
        .write(&mut bytes);
    }
    bytes
}

/// A level model's vertices (a sky's): the preview's vertex in its default
/// pose, bound to node 0 (the draw's placement), no lightmap data.
///
/// `prt` (F16 H2-MAT): the model's PRT cluster and four weights per vertex
/// (`H2Prt::vertices`, parallel to `vertices`), packed into the world-lightmap
/// slots an object's stages never read, as `level_resolve::level_prt_stage`
/// reads them back: `lightmap` = (cluster, weight 0), `incident` = weights
/// 1..3. A vertex past the PRT's own reads zero.
///
/// `lit` (F16 H2-MAT): a per-vertex scenery's bucket colour and incident
/// direction per vertex, in the slots the per-vertex lightmap stage reads
/// (`incident`, `color`); it takes the place of the PRT packing.
pub fn model_vertex_bytes(vertices: &[RenderModelVertex], prt: Option<&[[f32; 5]]>, lit: Option<&[([f32; 3], [f32; 3])]>) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vertices.len() * H2_LEVEL_STRIDE as usize);
    for (at, v) in vertices.iter().enumerate() {
        let [cluster, w0, w1, w2, w3] = prt.and_then(|p| p.get(at)).copied().unwrap_or([0.0; 5]);
        let (lightmap, incident, color) = match lit.and_then(|l| l.get(at)) {
            Some((color, incident)) => ([0.0; 2], *incident, *color),
            None => ([cluster, w0], [w1, w2, w3], [0.0; 3]),
        };
        LevelVertexRecord {
            position: v.position,
            normal: v.normal,
            texcoord: v.texcoord,
            tangent: v.tangent,
            binormal: v.binormal,
            lightmap,
            incident,
            color,
        }
        .write(&mut bytes);
    }
    bytes
}

/// A scene transform (three scaled axes, then the position) as the three
/// rows of its affine matrix: bone 0's `u_bones` rows.
pub fn bone_rows(transform: &[f32; 12]) -> [[f32; 4]; 3] {
    std::array::from_fn(|r| [transform[r], transform[3 + r], transform[6 + r], transform[9 + r]])
}

/// `render_sky_build_matrices` (see the module doc): scale, yaw about world
/// up `[inferred: the up axis]`, translation the camera × `movement`.
pub fn sky_transform(scale: f32, rotation: f32, movement: f32, camera: [f32; 3]) -> [f32; 12] {
    let (sin, cos) = rotation.sin_cos();
    [
        cos * scale,
        sin * scale,
        0.0,
        -sin * scale,
        cos * scale,
        0.0,
        0.0,
        0.0,
        scale,
        camera[0] * movement,
        camera[1] * movement,
        camera[2] * movement,
    ]
}

/// The view's right, up and back (toward the viewer) axes in the world.
pub fn view_axes(view: &View) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let f = view.forward;
    use blam_tags::math::real_math::cross;
    use blam_tags::math::real_math::unit_above;
    let right = unit_above(cross(f, [0.0, 0.0, 1.0]), 1e-6).unwrap_or([0.0, -1.0, 0.0]);
    let up = cross(right, f);
    (right, up, f.map(|c| -c))
}

/// What the planar fog pass reads of one view: its vertex rows (c12, c16,
/// c14, c13 of `rasterizer_fog_set_vertex_constants` M `0x934BA0`) and the
/// view's fog for its `FOG …` externs.
#[derive(Debug, Clone, Default)]
pub struct H2FogView {
    pub rows: [[f32; 4]; 4],
    /// The vertex fog's c12, c13, c14, c15 ([`particle_fog`]'s rows), which
    /// the `transparent_generic*` stages read as `u_h2_fog`.
    pub vertex: [[f32; 4]; 4],
    pub fog: Halo2RenderFog,
}

/// The view's fog, shared by the planar fog materials and set each frame.
pub type H2FogShared = Arc<Mutex<H2FogView>>;

/// The particle fog's vertex constants for `fog` seen from `camera` along
/// `forward` (`rasterizer_fog_set_vertex_constants` M `0x934BA0`, F16
/// H2-FOG): c12 and c14 and c13 as [`fog_rows`] gives them, and c15 =
/// (clamp01(−eye distance / opaque depth), 0, atmospheric max density,
/// planar max density), the opaque depth floored at 1e-4 as the game does.
pub fn particle_fog(fog: &Halo2RenderFog, camera: [f32; 3], forward: [f32; 3]) -> crate::effects::particle_emitter::H2ParticleFog {
    let [c12, _, c14, c13] = fog_rows(fog, camera, forward);
    let eye = (-fog.planar.eye_distance / fog.planar.max_depth.max(1e-4)).clamp(0.0, 1.0);
    let c15 = [eye, 0.0, fog.atmospheric.max_density, fog.planar.max_density];
    crate::effects::particle_emitter::H2ParticleFog { rows: [c12, c13, c14, c15] }
}

/// The vertex fog's rows every pass reads (`u_h2_fog`, the
/// `transparent_generic*` stages' c12..c15 → `oD1`), skies included: the
/// constants are set once per window (`rasterizer_window_begin_set` M
/// `0x910670` → `rasterizer_fog_set_vertex_constants`), `render_sky` (M
/// `0x6BC5E0`) and `rasterizer_sky_draw` set none of c12..c15, and the
/// sky's vertices are in the world (`render_sky_build_matrices` M
/// `0x6BC990`: scale, rotation and the camera × movement, our
/// [`sky_transform`]).
pub fn vertex_fog(fog: &H2FogView) -> Vec<f32> {
    fog.vertex.as_flattened().to_vec()
}

/// A particle system's c15 (`sub_936850` M `0x936850`, around each `part
/// system` draw in `sub_5DFC30` / `sub_5E0280`): a system whose cluster is
/// not in the view's planar fog (`structure_cluster_in_planar_fog`) draws
/// with c15.w, the planar max density, 0 (no planar fog; the atmospheric
/// term stays).
pub fn particle_fog_in_cluster(fog: crate::effects::particle_emitter::H2ParticleFog, in_planar_fog: bool) -> crate::effects::particle_emitter::H2ParticleFog {
    let mut rows = fog.rows;
    if !in_planar_fog {
        rows[3][3] = 0.0;
    }
    crate::effects::particle_emitter::H2ParticleFog { rows }
}

/// The stages of `level_pass` bound to a flat image, with the address modes
/// its pass gives them (`materials::unit_address`, MCC's `AddressU/V/W` per
/// stage).
pub fn stage_addresses(level_pass: &H2LevelPass) -> Vec<(u32, [wgpu::AddressMode; 3])> {
    level_pass.pass.textures.iter().filter_map(|unit| Some((unit.slot, crate::render_methods::render_method_submit_halo2::unit_address(unit)?))).collect()
}

/// The engine's vertex constant bank (`float4 c[208]`) as a translated
/// stage reads it, from what the kit's HLSL shows of it: `c0..c3` the
/// view-projection's rows (here the view's own reversed-depth matrix, so
/// the clip position needs no fix-up), `c5.w` ½ (the ×½+½ packing),
/// `c6` the eye vector with the reflection scale in `w` (`lightmap_*`), `c7`
/// the eye (`c[7] − position`), `c18..c27` the pass's texture rows
/// (`c[18 + n]`), `c50..c52` the node matrix (classification 1's `_XFORM`;
/// the draw's placement), `c170`/`c171` the position decompression and
/// `c172` the texcoord's (identity: raw vertices). The rest 0, among them a
/// decorator's own `c203..c207` (its placement rows, not composed yet).
pub fn engine_bank(view: &View, bones: &[[f32; 4]; 3], rows: &[[f32; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS], back: [f32; 3]) -> Vec<[f32; 4]> {
    let mut bank = vec![[0.0f32; 4]; 208];
    let (right, up, _) = view_axes(view);
    fill_engine_bank(&mut bank, view, bones, rows, (right, up, back));
    bank
}

fn fill_engine_bank(
    bank: &mut [[f32; 4]],
    view: &View,
    bones: &[[f32; 4]; 3],
    rows: &[[f32; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS],
    (right, up, back): ([f32; 3], [f32; 3], [f32; 3]),
) {
    let vp = view.view_projection();
    for (r, slot) in bank.iter_mut().take(4).enumerate() {
        *slot = [vp[0][r], vp[1][r], vp[2][r], vp[3][r]];
    }
    // `sub_9108A0` (M 0x9108A0), the window's constants: c4..c6 the
    // view-to-world axes (`render_cameras.cpp` M 0x6A63B0: right, up and
    // −forward) with w 1, ½ and 2; c7 the eye with w 768 (F16 H2-MAT).
    bank[4] = [right[0], right[1], right[2], 1.0];
    bank[5] = [up[0], up[1], up[2], 0.5];
    bank[6] = [back[0], back[1], back[2], DX9_REFLECTION_SCALE];
    bank[7] = [view.position[0], view.position[1], view.position[2], 768.0];
    for (n, row) in rows.iter().enumerate() {
        bank[18 + n] = *row;
    }
    bank[50..53].copy_from_slice(bones);
    bank[170] = [1.0, 1.0, 1.0, 0.0];
    bank[172] = [1.0, 1.0, 0.0, 0.0];
}

/// A lightmap page: one image of the lightmap tag's bitmap group, as
/// stored (no sRGB decode, as every Halo 2 combine reads stored values).
pub struct H2LightmapSource {
    pub source: TagSource,
    pub path: String,
    pub image: usize,
}

impl TextureSource for H2LightmapSource {
    fn load(&self) -> Result<OwnedTexture, String> {
        // Read once for every page of the bitmap a burst decodes (TAG-LOAD W1).
        let tag = crate::cache::texture_cache_burst_tags::bitmap_tag(&self.source, &self.path)?;
        let stored = blam_sim::bitmaps::bitmap_stored::stored_bitmap(&tag, self.image).map_err(|e| format!("{} image {}: {e}", self.path, self.image))?;
        if !matches!(stored.kind, BitmapType::TwoDimensional) {
            return Err(format!("{} image {}: not a 2D image", self.path, self.image));
        }
        // A palettized image (`p8`, `p8_bump`) has no GPU format: its stored
        // levels decoded with the bitmap's own palette, linear, as every
        // Halo 2 combine reads stored values (H4-WARTHOG; the upload refuses
        // a palette it does not know).
        if matches!(stored.format, blam_tags::bitmap::BitmapFormat::P8 | blam_tags::bitmap::BitmapFormat::P8Bump) {
            let palette = blam_tags::bitmap::Bitmap::new(&tag).map_err(|e| format!("{}: {e}", self.path))?.p8_palette();
            let mips = stored.mips.max(1);
            let mut bytes = Vec::new();
            for level in 0..mips {
                let (w, h) = ((stored.width >> level).max(1), (stored.height >> level).max(1));
                let at = blam_tags::bitmap::subresource_offset(stored.format, stored.width, stored.height, mips, 1, stored.order, 0, level) as usize;
                let size = stored.format.level_bytes(w, h) as usize;
                let input = stored.bytes.get(at..at + size).ok_or_else(|| format!("{} image {}: level {level} past its bytes", self.path, self.image))?;
                bytes.extend(blam_tags::bitmap::decode::decode_to_rgba8(stored.format, w, h, input, palette).map_err(|e| format!("{}: {e}", self.path))?);
            }
            return Ok(OwnedTexture::Raw {
                format: wgpu::TextureFormat::Rgba8Unorm,
                kind: TextureKind::D2,
                width: stored.width,
                height: stored.height,
                mips,
                order: blam_tags::bitmap::SubresourceOrder::ChainMajor,
                bytes,
            });
        }
        Ok(OwnedTexture::Bitmap {
            format: stored.format,
            kind: TextureKind::D2,
            width: stored.width,
            height: stored.height,
            mips: stored.mips.max(1),
            srgb: false,
            order: stored.order,
            bytes: stored.bytes,
        })
    }
}

/// Image `image` of the bitmap `path` as the `LIGHTMAP` extern's texture:
/// bilinear and clamped `[inferred: the address mode was not read]`.
pub fn lightmap_texture(source: &TagSource, path: &str, image: usize) -> MaterialTexture {
    let sampler = SamplerState { address: [wgpu::AddressMode::ClampToEdge; 3], filter: Filter::Bilinear, anisotropy: 1, border: None, lod: [None; 2] };
    bitmap_texture(source, path, image, sampler)
}

/// Image `image` of the 2D bitmap `path` as stored (its own mips), sampled
/// by `sampler` (a decal's bitmap too).
pub fn bitmap_texture(source: &TagSource, path: &str, image: usize, sampler: SamplerState) -> MaterialTexture {
    MaterialTexture {
        key: TextureKey::in_source(source.root_path(), &format!("<halo2 bitmap {path}>"), image as u32),
        sampler,
        source: Arc::new(H2LightmapSource { source: source.clone(), path: path.to_owned(), image }),
    }
}

/// Where a level material's draws are placed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum H2Placement {
    /// By its instance's transform (structure, objects).
    Instance,
    /// A sky (module doc).
    Sky { scale: f32, rotation: f32, movement: f32 },
}

/// What one scene instance's draws read beyond their material.
#[derive(Clone, Default)]
pub struct H2InstanceData {
    /// The `LIGHTMAP` extern's page.
    pub lightmap: Option<MaterialTexture>,
    /// An object's lighting record; `None` is structure's NULL record.
    pub lighting: Option<Halo2RenderLighting>,
    /// An object's own state: its change colours and its functions (W9b).
    /// `None` for structure, whose passes read neither.
    pub object: Option<Arc<H2ObjectState>>,
    /// A dynamic light's receiver (W9d): the light its light passes draw.
    pub light: Option<H2DrawLight>,
    /// An effect light's receiver (H2-FX-AUDIT): the light, worked out per
    /// draw at the level's clock in place of [`Self::light`].
    pub effect_light: Option<Arc<H2LevelEffectLight>>,
    /// How much of a receiver's light its view draws; all of it for none.
    pub light_level: Option<Arc<H2LightLevel>>,
    /// A PRT model's lighting (F16 H2-MAT): `None` for anything else.
    pub prt: Option<Arc<H2PrtLighting>>,
    /// The instance's mesh has a prepared render layer 17 pass.
    pub selfibloomination: bool,
    /// The instance supplies the water edge pass (render layer 6).
    pub water_edge: bool,
}

impl H2InstanceData {
    /// A receiver's light at `time`: an effect's as it is then, else the
    /// placed one, its diffuse color as far as the view draws it
    /// (`rasterizer_light_begin`, MCC Sapien `0xAA5B40`).
    fn drawn_light(&self, time: f32) -> Option<H2DrawLight> {
        let light = match &self.effect_light {
            Some(effect) => effect.draw_light_or_out(time),
            None => self.light?,
        };
        let level = self.light_level.as_ref().map_or(1.0, |level| level.get());
        Some(H2DrawLight { diffuse: light.diffuse.map(|c| c * level), ..light })
    }
}

/// Every instance's data, set once the scene is built.
pub type H2Instances = Arc<std::sync::RwLock<Arc<HashMap<u32, H2InstanceData>>>>;

fn pixel_register(name: &str, named: &[(String, u32)]) -> Option<u32> {
    name.strip_prefix('c').and_then(|r| r.parse().ok())
        .or_else(|| named.iter().find(|(known, _)| known == name).map(|(_, register)| *register))
}

#[derive(Clone, Copy)]
struct PixelConstant {
    pass_slot: Option<usize>,
    water_register: Option<usize>,
}

impl PixelConstant {
    fn bindings(block: &UniformBlock, level_pass: &H2LevelPass) -> Vec<Option<Self>> {
        block.members.iter().map(|member| {
            let register = pixel_register(&member.name, &level_pass.named)?;
            Some(Self {
                // Duplicate registers in the reference map keep the last pass value.
                pass_slot: level_pass.pass.constants.iter().rposition(|&(known, _)| known == register),
                water_register: level_pass.carried_bumpenv.contains(&register).then_some(register as usize),
            })
        }).collect()
    }
}

/// One resolved level pass as a material (module doc).
pub struct H2LevelPassMaterial {
    entry: EntryName,
    pass: Dx9DrawPass,
    stages: H2Stages,
    pass_ref: PassRef,
    textures: Vec<MaterialTexture>,
    /// Where in [`Self::textures`] the `LIGHTMAP` extern binds.
    lightmap_place: Option<usize>,
    blend_constant: Option<[f64; 4]>,
    object_externs: Vec<(u32, usize, String)>,
    /// Constants the pixel stage names by their own name (F16 H2-MAT,
    /// `H2LevelPass::named`), filled from their register.
    named: Vec<(String, u32)>,
    /// Pixel register sources in uniform block member order.
    pixel_constants: Vec<Option<PixelConstant>>,
    specular_brightness: f32,
    placement: H2Placement,
    /// The shader's transparent sort layer (`H2LevelShader::sort_layer`).
    sort_layer: u8,
    /// The object function outputs the pass's animations read: a sky's
    /// shader functions are forced to 1 at draw (1-h2-level §4.1); none
    /// elsewhere.
    outputs: [f32; 4],
    instances: H2Instances,
    default_lightmap: MaterialTexture,
    /// The view's fog, for a planar fog pass's rows and `FOG …` externs.
    fog: Option<H2FogShared>,
    /// A light layer's pass reads the light's specular colour (layer 13)
    /// rather than its diffuse one (W9d).
    specular_light: bool,
    /// The pass's `bitmap index` flipbooks (`H2LevelFlipbook`): where in
    /// [`Self::textures`] each binds, its images, and its animation.
    flipbooks: Vec<(usize, Vec<MaterialTexture>, crate::render::render_structure_halo2::IndexAnimation)>,
    /// The registers the pass leaves to the pixel constant cache
    /// (`H2LevelPass::carried_bumpenv`) and the drawn water whose
    /// `render_water` bump turns they then hold ([`Self::with_carried_water`]).
    carried_bumpenv: Vec<u32>,
    carried_water: Option<Arc<blam_sim::render::render_water_halo2::Halo2Water>>,
}

impl H2LevelPassMaterial {

    /// The level's drawn water (`render_water` runs each frame): the pass's
    /// [`Self::carried_bumpenv`] registers then read its bump turns for the
    /// view (`water::water_pixel_constants`), as MCC's constant cache holds
    /// them when the pass draws. No effect on a pass that fills them.
    pub fn with_carried_water(mut self, water: Option<Arc<blam_sim::render::render_water_halo2::Halo2Water>>) -> Self {
        self.carried_water = water.filter(|_| !self.carried_bumpenv.is_empty());
        self
    }

    /// `Self::new` with `externs`' textures bound to the stages its pass
    /// gives those externs (the fog's gradients), and the view's `fog`.
    #[allow(clippy::too_many_arguments)]
    pub fn with_externs(
        level_pass: &H2LevelPass,
        entry: EntryName,
        specular_brightness: f32,
        sort_layer: u8,
        placement: H2Placement,
        instances: H2Instances,
        default_lightmap: MaterialTexture,
        externs: &[(&str, MaterialTexture)],
        fog: Option<H2FogShared>,
    ) -> Result<Self, String> {
        let pass = &level_pass.pass;
        let stages = level_pass_stages(pass)?;
        let (mut state, blend_constant) = h2_pass_state(pass, false);
        let sky = matches!(placement, H2Placement::Sky { .. });
        if sky {
            // `render_sky`: cull none, depth write off.
            state.cull = CullKey::NONE;
            state.depth_write = false;
        }
        let pass_ref = PassRef {
            vertex: stages.vertex.id(),
            fragment: Some(stages.fragment.id()),
            layout: h2_level_layout().id(),
            interface: Some(stages.interface.clone()),
            state,
        };
        let mut textures = pass_textures(pass, &stages.interface);
        // `pass_textures` samples each image stage with the pass's own
        // address modes (`materials::unit_address`); a flipbook's frames too.
        let addressed = stage_addresses(level_pass);
        for (slot, name) in &level_pass.extern_textures {
            let Some((_, texture)) = externs.iter().find(|(known, _)| known == name) else { continue };
            let binding = format!("s{slot}");
            if let Some(at) = stages.interface.textures.iter().position(|b| b.name == binding) {
                textures[at] = texture.clone();
            }
        }
        let flipbooks = level_pass
            .flipbooks
            .iter()
            .filter_map(|flipbook| {
                let name = format!("s{}", flipbook.slot);
                let at = stages.interface.textures.iter().position(|binding| binding.name == name)?;
                let kind = stages.interface.textures[at].kind;
                let address = addressed.iter().find(|(slot, _)| *slot == flipbook.slot).map(|(_, modes)| *modes);
                let frames = flipbook
                    .frames
                    .iter()
                    .map(|(image, mips)| {
                        let mut frame = crate::render_methods::render_method_submit_halo2::flipbook_texture(image, mips.as_ref(), kind);
                        if let Some(modes) = address {
                            frame.sampler.address = modes;
                        }
                        frame
                    })
                    .collect();
                Some((at, frames, flipbook.animation.clone()))
            })
            .collect();
        let lightmap_place = level_pass.lightmap_slot.and_then(|slot| {
            let name = format!("s{slot}");
            stages.interface.textures.iter().position(|binding| binding.name == name)
        });
        let pixel_constants = stages.interface.block.as_ref()
            .map_or_else(Vec::new, |block| PixelConstant::bindings(block, level_pass));
        Ok(Self {
            entry,
            pass: pass.clone(),
            stages,
            pass_ref,
            textures,
            lightmap_place,
            blend_constant,
            object_externs: level_pass.object_externs.clone(),
            named: level_pass.named.clone(),
            pixel_constants,
            specular_brightness,
            placement,
            sort_layer,
            outputs: if sky { [1.0; 4] } else { [0.0; 4] },
            instances,
            default_lightmap,
            fog,
            specular_light: level_pass.layer == blam_sim::render::render_layers_dx9::Dx9Layer::LightSpecular,
            flipbooks,
            carried_bumpenv: level_pass.carried_bumpenv.clone(),
            carried_water: None,
        })
    }

    /// `textures` with each flipbook's binding set to its image at `time`
    /// (the scene clock: held when the view does not animate).
    pub fn bind_flipbooks(&self, textures: &mut [MaterialTexture], time: f32) {
        for (at, frames, animation) in &self.flipbooks {
            if let (Some(slot), Some(frame)) = (textures.get_mut(*at), frames.get(animation.frame_at(time, frames.len()))) {
                *slot = frame.clone();
            }
        }
    }

    /// The level's instance table as it stands (a patch replaces it, P3-C).
    fn table(&self) -> Arc<HashMap<u32, H2InstanceData>> {
        Arc::clone(&self.instances.read().unwrap_or_else(PoisonError::into_inner))
    }

    /// The draw's placement (module doc): a moving instance's this frame.
    pub fn placement_of(&self, draw: &DrawContext<'_>) -> [f32; 12] {
        match self.placement {
            // Where the instance is this frame: a moving one (a turning
            // gear, `Scene::moving`) where its motion puts it.
            H2Placement::Instance => draw.scene.placed(draw.instance).unwrap_or(blam_tags::math::matrix_math::IDENTITY_TRANSFORM),
            H2Placement::Sky { scale, rotation, movement } => sky_transform(scale, rotation, movement, draw.view.position),
        }
    }

    /// The block past the header for one draw (module doc).
    pub fn block_for(&self, view: &View, transform: &[f32; 12], time: f32, data: Option<&H2InstanceData>) -> Vec<u8> {
        self.block_for_with_control(view, transform, time, data, frame_caches_off("campaign_h2_structure"))
    }

    fn block_for_with_control(&self, view: &View, transform: &[f32; 12], time: f32, data: Option<&H2InstanceData>, caches_off: bool) -> Vec<u8> {
        let Some(block) = self.stages.interface.block.as_ref() else { return Vec::new() };
        let object = data.and_then(|d| d.object.as_deref());
        let wanted: Vec<&str> = if object.is_some() { self.pass.function_inputs().collect() } else { Vec::new() };
        let values = object.and_then(|o| o.values(time, &wanted));
        let change_colors = object.map_or([[1.0; 3]; 4], |o| o.change_colors(values.as_deref()));
        let clock = Dx9Clock { time, values: values.as_deref() };
        let lighting = data.and_then(|d| d.lighting.as_ref());
        let light = data.and_then(|d| d.drawn_light(time));
        let rows = self.pass.texture_rows_at(clock, &self.outputs);
        let (facing, glancing) = self.pass.tints_at(clock);
        let (right, up, back) = view_axes(view);
        let bones = bone_rows(transform);
        // An object's lightmap stage lights by its record's vectors; the
        // NULL record keeps the pass's own (its colours are black).
        let (direct, indirect) = match lighting {
            Some(record) if self.pass.stage.is_lightmap() => (record.primary_direction, record.secondary_direction),
            _ => (self.pass.light_direct, self.pass.light_indirect),
        };
        let fog = self.fog.as_ref().map(|shared| shared.lock().unwrap_or_else(PoisonError::into_inner).clone());
        let turns = self.carried_water.as_ref()
            .map(|water| crate::render::render_water_halo2::water_pixel_constants(water, view.forward));
        let light_color = light.as_ref().map(|light| if self.specular_light { light.specular } else { light.diffuse });
        let update_constant = |register, mut value: [f32; 4]| {
            self.pass.animate_constant(register, &mut value, clock);
            if let Some(animation) = &self.pass.own_animation {
                animation.constant(register, &mut value, time, &change_colors, &self.outputs);
            }
            // `OBJECT change color …` (`rasterizer_get_color_extern`): the
            // object's colours as the GL preview's `PassValues` fill them.
            for (changed, component, channel) in &self.pass.change_colors {
                if *changed == register {
                    value[*component] = change_colors[*channel][*component];
                }
            }
            // A receiver's light (W9d): `LIGHT diffuse color` / `LIGHT
            // specular color` (the pass reader's `light_colors`, as the GL
            // preview's `PassValues` fill them from its `Dx9Light`).
            if let Some(color) = light_color {
                for (changed, component) in &self.pass.light_colors {
                    if *changed == register {
                        value[*component] = color[*component];
                    }
                }
            }
            for (changed, component, name) in &self.object_externs {
                if !caches_off && *changed != register {
                    continue;
                }
                let filled = match &fog {
                    Some(view) if name.starts_with("FOG ") => fog_extern_value(name, &view.fog),
                    _ => object_extern_value(name, lighting, self.specular_brightness),
                };
                if *changed == register
                    && let Some(filled) = filled
                {
                    value[*component] = filled[*component];
                }
            }
            value
        };
        let carried = |register: u32| turns.is_some() && self.carried_bumpenv.contains(&register);
        let legacy_constants = caches_off.then(|| {
            let mut constants = HashMap::with_capacity(self.pass.constants.len());
            if let Some(turns) = &turns {
                for &register in &self.carried_bumpenv {
                    if let Some(row) = turns.get(register as usize) {
                        constants.insert(register, *row);
                    }
                }
            }
            for &(register, value) in &self.pass.constants {
                if !carried(register) {
                    constants.insert(register, update_constant(register, value));
                }
            }
            constants
        });
        let has_updates = !self.pass.animated_constants.is_empty()
            || self.pass.own_animation.is_some()
            || !self.pass.change_colors.is_empty()
            || (light_color.is_some() && !self.pass.light_colors.is_empty())
            || !self.object_externs.is_empty();
        let updates = (!caches_off && has_updates).then(|| {
            // Keep pass order and update each row once, even if several members read it.
            self.pass.constants.iter().map(|&(register, value)| {
                if carried(register) { value } else { update_constant(register, value) }
            }).collect::<Vec<_>>()
        });
        let pin = if matches!(self.placement, H2Placement::Sky { .. }) { 1.0 } else { 0.0 };
        let view_size = view.size.map(|size| size as f32);
        let falloff = light.as_ref().map(|light| 0.5 / light.radius);
        let prt = data.and_then(|d| d.prt.as_deref());
        let value = |at: usize, name: &str| -> Option<&[f32]> {
            Some(match name {
                "u_animated" => &[1.0],
                "u_bones" => bones.as_flattened(),
                "u_eye" => &view.position,
                "u_view_size" => &view_size,
                "u_view_right" => &right,
                "u_view_up" => &up,
                "u_view_back" => &back,
                "u_texture_rows" => rows.as_flattened(),
                "u_tint_facing" => &facing,
                "u_tint_glancing" => &glancing,
                "u_reflection_scale" => &[DX9_REFLECTION_SCALE],
                "u_light_direct" => &direct,
                "u_light_indirect" => &indirect,
                "zwriteout" => &[1.0; 4],
                "u_fog_rows" => fog.as_ref()?.rows.as_flattened(),
                "u_h2_fog" => fog.as_ref()?.vertex.as_flattened(),
                "u_light_position" => &light.as_ref()?.position,
                "u_light_falloff" => std::slice::from_ref(falloff.as_ref()?),
                // F16 H2-MAT: a PRT object's clusters lit at its probe and
                // the probe's bump direction (`prt_setup_draw` M `0x6CC030`:
                // c70.. and c68).
                "u_prt" => prt?.clusters.as_flattened(),
                "u_prt_light" => &prt?.light,
                PIN_FAR_MEMBER => std::slice::from_ref(&pin),
                _ => {
                    if let Some(constants) = &legacy_constants {
                        constants.get(&pixel_register(name, &self.named)?)?
                    } else {
                        let binding = self.pixel_constants[at]?;
                        if let (Some(turns), Some(register)) = (&turns, binding.water_register) {
                            turns.get(register)?
                        } else {
                            let slot = binding.pass_slot?;
                            updates.as_ref().map_or(&self.pass.constants[slot].1, |values| &values[slot])
                        }
                    }
                }
            })
        };
        let mut bytes = vec![0u8; (block.size as usize).saturating_sub(HEADER_BYTES)];
        for (at, member) in block.members.iter().enumerate() {
            if member.name == "c" {
                use crate::rasterizer::rasterizer_shader_definitions_halo2::{level_bank_is_turned, turn_bank_clip};
                let turned = level_bank_is_turned(&self.pass);
                if caches_off {
                    let mut bank = engine_bank(view, &bones, &rows, back);
                    if turned { turn_bank_clip(&mut bank); }
                    write_member(&mut bytes, member, bank.as_flattened());
                } else {
                    let mut bank = [[0.0; 4]; 208];
                    fill_engine_bank(&mut bank, view, &bones, &rows, (right, up, back));
                    if turned { turn_bank_clip(&mut bank); }
                    write_member(&mut bytes, member, bank.as_flattened());
                }
            } else if let Some(found) = value(at, &member.name) {
                write_member(&mut bytes, member, found);
            }
        }
        bytes
    }
}

impl MaterialPasses for H2LevelPassMaterial {
    fn animated_images(&self, visit: &mut dyn FnMut(MaterialTexture, blam_shade::interface::TextureKind)) {
        for (at, frames, _) in &self.flipbooks {
            let kind = self.stages.interface.textures[*at].kind;
            for frame in frames {
                visit(frame.clone(), kind);
            }
        }
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let _ = vertex;
        (entry == self.entry).then(|| self.pass_ref.clone())
    }

    fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
        if entry == self.entry { self.textures.clone() } else { Vec::new() }
    }

    /// Every draw carries its own placement and lightmap.
    fn merges_instances(&self, entry: EntryName) -> bool {
        let _ = entry;
        false
    }

    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
        if entry != self.entry {
            return Vec::new();
        }
        let mut textures = self.textures.clone();
        self.bind_flipbooks(&mut textures, draw.scene.constants.view.time);
        if let Some(slot) = self.lightmap_place.and_then(|at| textures.get_mut(at)) {
            *slot = self.table().get(&draw.instance).and_then(|d| d.lightmap.clone()).unwrap_or_else(|| self.default_lightmap.clone());
        }
        textures
    }

    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry != self.entry {
            return Vec::new();
        }
        let transform = self.placement_of(draw);
        let table = self.table();
        self.block_for(draw.view, &transform, draw.scene.constants.view.time, table.get(&draw.instance))
    }

    fn uniforms(&self, entry: EntryName) -> Vec<u8> {
        let _ = entry;
        Vec::new()
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
        [&self.stages.vertex, &self.stages.fragment].into_iter().find(|stage| stage.id() == id).cloned()
    }

    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> {
        if entry == self.entry { self.blend_constant } else { None }
    }

    /// The transparent sort's layer first (`rasterizer_transparent_geometry`
    /// comparator M `0x9336F0`: sort layer ascending, then far to near).
    fn sort_layer(&self) -> SortLayer {
        SortLayer(self.sort_layer)
    }
}

#[cfg(test)]
mod block_tests;

#[cfg(test)]
mod tests {
    use super::*;

    use blam_tags::render_model::RenderVertex;

    use blam_tags::math::{RealPoint2d, RealPoint3d, RealVector3d};

    fn float(bytes: &[u8], at: usize) -> f32 {
        f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    /// F16 H2-FOG: the vertex fog constants are the game's c12..c15
    /// (`rasterizer_fog_set_vertex_constants` M `0x934BA0`): c12 the
    /// atmospheric row, c13 the depth below the plane, c14 the planar
    /// distance, c15 (clamp01(−eye distance / opaque depth), 0, the two
    /// densities). Every level pass reads them, skies too; a particle
    /// system out of the planar fog's clusters takes c15.w 0.
    #[test]
    fn the_vertex_fog_takes_the_windows_constants() {
        use blam_sim::scenario::scenario_fog_halo2::{FogLayer, PlanarView};
        use blam_tags::math::RealPlane3d;
        let fog = Halo2RenderFog {
            atmospheric: FogLayer { color: [1.0; 3], max_density: 0.5, start: 2.0, opaque: 12.0 },
            planar: PlanarView { plane: RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: -2.0 }, max_density: 1.0, max_depth: 18.0, max_distance: 0.0, eye_distance: -0.9, ..PlanarView::default() },
            ..Halo2RenderFog::default()
        };
        let (camera, forward) = ([0.0, 0.0, -2.9], [0.0, 0.0, -1.0]);
        let rows = particle_fog(&fog, camera, forward).rows;
        let at = |row: [f32; 4], p: [f32; 3]| row[0] * p[0] + row[1] * p[1] + row[2] * p[2] + row[3];
        // c12: 12 ahead is the atmospheric's opaque distance (start 2).
        assert!((at(rows[0], [0.0, 0.0, -14.9]) - 1.0).abs() < 1e-4);
        // c13: 9 below the plane (z = −11) is half the opaque depth.
        assert!((at(rows[1], [0.0, 0.0, -11.0]) - 0.5).abs() < 1e-4);
        // c14: opaque distance 0 is floored at 1e-4, past 1 a unit ahead.
        assert!(at(rows[2], [0.0, 0.0, -3.9]) > 1.0);
        assert!((rows[3][0] - 0.05).abs() < 1e-6 && rows[3][1..] == [0.0, 0.5, 1.0], "c15 {:?}", rows[3]);
        let view = H2FogView { vertex: rows, ..H2FogView::default() };
        assert_eq!(vertex_fog(&view), rows.as_flattened().to_vec());
        // A particle system out of the planar fog's clusters: c15.w 0, the
        // rest kept; in it (control), unchanged.
        let fog = crate::effects::particle_emitter::H2ParticleFog { rows };
        assert_eq!(particle_fog_in_cluster(fog, true), fog);
        let out = particle_fog_in_cluster(fog, false);
        assert_eq!(out.rows[3], [rows[3][0], 0.0, 0.5, 0.0]);
        assert_eq!(out.rows[..3], rows[..3]);
        // Below the plane, out of the fog's clusters: no planar term.
        assert!(out.transmission([0.0, 0.0, -11.0]) > fog.transmission([0.0, 0.0, -11.0]));
    }

    /// `transparent_generic_default`, `_reflection` and `_offset` (and the
    /// skies' copies) write the vertex fog to `oD1`; the stages' text does
    /// too, and a lightmap stage (control) does not.
    #[test]
    fn transparent_generic_stages_write_the_vertex_fog() {
        use crate::rasterizer::dx9::compile_vertex_shaders::vertex_stage::Dx9VertexStage;
        for stage in [Dx9VertexStage::Default, Dx9VertexStage::Reflection, Dx9VertexStage::Offset] {
            assert!(stage.source("#version 330 core").contains("v_color1 = vec4(h2_vertex_fog(position));"), "{stage:?}");
        }
        assert!(!Dx9VertexStage::Lightmap.source("#version 330 core").contains("v_color1 = vec4(h2_vertex_fog"), "control");
        for path in ["transparent_generic_default_sky", "transparent_generic_reflection", "transparent_generic_offset"] {
            assert!(Dx9VertexStage::from_path(path).is_some_and(|s| matches!(s, Dx9VertexStage::Default | Dx9VertexStage::Reflection | Dx9VertexStage::Offset)));
        }
    }

    /// The layout's offsets are the records' and the stride is what the
    /// records take; every location is its semantic's and below 16 (WebGPU's
    /// default attribute limit).
    #[test]
    fn records_follow_the_level_layout() {
        let layout = h2_level_layout();
        assert_eq!(layout.attributes.last().map(|a| a.offset + 12), Some(H2_LEVEL_STRIDE));
        assert!(layout.attributes.iter().all(|a| a.location < 16));
        let mesh = LevelMesh { mesh: blam_tags::render_model::RenderMesh { vertices: vec![RenderVertex {
            position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            lightmap_texcoord: RealPoint2d { x: 0.25, y: 0.75 },
            vert_color: RealVector3d { i: 0.0, j: 0.6, k: 0.8 },
            ..RenderVertex::default()
        }], ..Default::default() }, ..LevelMesh::default() };
        let bytes = structure_vertex_bytes(&mesh, None);
        assert_eq!(bytes.len(), H2_LEVEL_STRIDE as usize);
        assert_eq!((float(&bytes, 0), float(&bytes, 8)), (1.0, 3.0));
        assert_eq!((float(&bytes, 56), float(&bytes, 72), float(&bytes, 76)), (0.0, 1.0, 0.0), "node 0, weight 1");
        assert_eq!((float(&bytes, 88), float(&bytes, 92)), (0.25, 0.75), "the lightmap UV at TEXCOORD1");
        assert_eq!((float(&bytes, 100), float(&bytes, 104)), (0.6, 0.8), "the incident direction at TEXCOORD2");
        assert_eq!(float(&bytes, 108), 0.0, "no bucket, no colour");
    }

    /// A bucket's words decode low word first, its colour and direction
    /// replace the section's; past its end the section's stand (the
    /// control).
    #[test]
    fn bucket_vertices_decode_and_replace_the_sections() {
        let floats = [0.5f32, 0.25, 0.125, 0.0, 0.0, 1.0];
        let halves: Vec<u16> = floats.iter().flat_map(|f| [f.to_bits() as u16, (f.to_bits() >> 16) as u16]).collect();
        let block = PerVertexBlock { halves, stride: 12, has_color: true, has_incident_direction: true, ..PerVertexBlock::default() };
        assert_eq!(bucket_vertex(&block, 0), Some(([0.5, 0.25, 0.125], [0.0, 0.0, 1.0])));
        assert_eq!(bucket_vertex(&block, 1), None);
        let mesh = LevelMesh { mesh: blam_tags::render_model::RenderMesh { vertices: vec![RenderVertex { vert_color: RealVector3d { i: 1.0, j: 0.0, k: 0.0 }, ..RenderVertex::default() }], ..Default::default() }, ..LevelMesh::default() };
        let bytes = structure_vertex_bytes(&mesh, Some((&block, 0)));
        assert_eq!((float(&bytes, 96), float(&bytes, 104), float(&bytes, 108)), (0.0, 1.0, 0.5));
        let past = structure_vertex_bytes(&mesh, Some((&block, 1)));
        assert_eq!((float(&past, 96), float(&past, 108)), (1.0, 0.0));
    }

    /// Bone 0's rows place a point as the instance's transform does; the
    /// sky follows the camera at movement 1 and stays put at 0.
    #[test]
    fn placements_are_bone_rows() {
        use blam_tags::math::matrix_math::transform_point;
        let t = [0.0, 2.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 10.0, 0.0, 3.0];
        let rows = bone_rows(&t);
        let p = [1.0, 1.0, 1.0];
        let by_rows: [f32; 3] = std::array::from_fn(|r| rows[r][0] * p[0] + rows[r][1] * p[1] + rows[r][2] * p[2] + rows[r][3]);
        assert_eq!(by_rows, transform_point(&t, p));
        let camera = [100.0, -50.0, 7.0];
        assert_eq!(&sky_transform(1.0, 0.0, 1.0, camera)[9..], &camera[..]);
        assert_eq!(&sky_transform(1.0, 0.0, 0.0, camera)[9..], &[0.0; 3][..]);
        let turned = sky_transform(2.0, std::f32::consts::FRAC_PI_2, 0.0, camera);
        assert!((turned[1] - 2.0).abs() < 1e-6 && turned[0].abs() < 1e-6, "a quarter turn sends forward to +y");
    }

    /// The bank's view-projection rows put a point where the view does,
    /// the node rows are the placement's, the texture rows sit at c18 (the
    /// control: an empty bank puts every point at the origin).
    #[test]
    fn the_engine_bank_projects_as_the_view() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        let view = FlyingCamera { yaw: 0.3, pitch: -0.2, ..FlyingCamera::default() }.view([64, 64]);
        let bones = bone_rows(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 6.0, 7.0]);
        let mut rows = [[0.0; 4]; blam_sim::render::render_globals_dx9::DX9_TEXTURE_ROWS];
        rows[2] = [9.0; 4];
        let bank = engine_bank(&view, &bones, &rows, [0.0, 0.0, 1.0]);
        let p = [10.0, 2.0, 3.0, 1.0];
        let by_bank: [f32; 4] = std::array::from_fn(|r| (0..4).map(|k| bank[r][k] * p[k]).sum());
        let by_view = view.clip([10.0, 2.0, 3.0]);
        assert!(by_bank.iter().zip(by_view).all(|(a, b)| (a - b).abs() < 1e-4), "{by_bank:?} {by_view:?}");
        assert_eq!((bank[50][3], bank[52][3], bank[20]), (5.0, 7.0, [9.0; 4]));
        assert_eq!(bank.len(), 208);
        assert_ne!(engine_bank(&View::default(), &bones, &rows, [0.0; 3])[0], bank[0]);
        // F16 H2-MAT: c4/c5 the view's right and up (w 1 and ½), c6.w 2,
        // c7.w 768, as M 0x9108A0 uploads them.
        let (right, up, _) = view_axes(&view);
        assert_eq!(bank[4], [right[0], right[1], right[2], 1.0]);
        assert_eq!(bank[5], [up[0], up[1], up[2], 0.5]);
        assert_eq!((bank[6][3], bank[7][3]), (2.0, 768.0));
    }

    /// The back axis faces the viewer; right is forward × up.
    #[test]
    fn view_axes_face_the_viewer() {
        use blam_sim::camera::flying_camera::FlyingCamera;
        let view = FlyingCamera { yaw: 0.0, pitch: 0.0, ..FlyingCamera::default() }.view([64, 64]);
        let (right, up, back) = view_axes(&view);
        let f = view.forward;
        assert!((back[0] + f[0]).abs() < 1e-6);
        assert!(right[1] < -0.99 && up[2] > 0.99, "{right:?} {up:?} for forward {f:?}");
    }
}

/// One resolved pass of a level shader.
#[derive(Clone)]
pub struct H2LevelPass {
    pub layer: Dx9Layer,
    pub pass: Dx9DrawPass,
    /// The texture stage bound to extern `LIGHTMAP` (extern 11).
    pub lightmap_slot: Option<u32>,
    /// Pixel constant components filled at draw (an object's lighting
    /// record, a view's fog): register, component, the extern's name.
    pub object_externs: Vec<(u32, usize, String)>,
    /// Every texture stage bound to an extern, with the extern's name.
    pub extern_textures: Vec<(u32, String)>,
    /// The pixel shader's constants declared under their own name
    /// (`float4 distortion_scale : register(C1);`): the translated stage
    /// keeps the name, so the draw fills it from that register (F16 H2-MAT).
    pub named: Vec<(String, u32)>,
    /// Stages whose bitmap's image follows a `bitmap index` animation
    /// ([`H2LevelFlipbook`]).
    pub flipbooks: Vec<H2LevelFlipbook>,
    /// The `bumpenv1..3` registers (c0–c2) the pass declares and never
    /// fills (no parameter of its own feeds them): the draw reads what is
    /// left in the pixel constant cache (`rasterizer_dx11.h`'s shadow bank,
    /// halo2_mcc_tool `sub_8D9FF0`, which writes only what changes), by then
    /// `render_water`'s bump turns (`sub_8D9FF0(0, …, 3)`). H2-TUNNEL: the
    /// pylon pond's ripples.
    pub carried_bumpenv: Vec<u32>,
}

/// A shader parameter's `bitmap index` animation, as MCC Sapien runs it
/// (`rasterizer_dx11_shader_submit_new.cpp`):
///
/// - the value (`sub_A80370` → `sub_A7D2C0`): the property's function at
///   the time over its period, wrapped unless the function is periodic (the
///   input every shader animation takes, `Dx9Animation::input`), stored in
///   the stage's index slot (parameter struct `+824`, copied to the stage by
///   `sub_A806E0`);
/// - the image (`sub_A7F050`, line 2155): 0 below 1, else `floor(fmod(value,
///   image count))` (`sub_5E58B0` rounds down): it steps, never blends.
///
/// Only where the template's parameter lets the compiler apply it
/// ([`blam_sim::render_methods::render_method_definitions_halo2::passes::template_takes_animation`], the `index` flag).
#[derive(Clone)]
pub struct IndexAnimation {
    function: blam_tags::TagFunction,
    period: f32,
}

impl IndexAnimation {
    /// `name`'s `bitmap index` property in the shader, if the template takes
    /// it (with no template, as authored).
    pub fn read(shader: TagStruct<'_>, template: Option<TagStruct<'_>>, name: &str) -> Option<Self> {
        let parameter = shader.field("parameters").and_then(|f| f.as_block())?.iter().find(|p| p.read_string_id("name").as_deref() == Some(name))?;
        let property = parameter.field("animation properties").and_then(|f| f.as_block())?.iter().find(|p| p.read_enum_option("type").as_deref() == Some("bitmap index"))?;
        if let Some(template) = template
            && !blam_sim::render_methods::render_method_definitions_halo2::passes::template_takes_animation(blam_sim::render_methods::render_method_definitions_halo2::passes::template_parameter(template, name), "bitmap index")
        {
            return None;
        }
        let function = blam_sim::render::pass_animation_dx9::animation_function(&property)?;
        Some(Self { function, period: property.read_real("time period").unwrap_or(0.0) })
    }

    /// The value at `time` seconds.
    pub fn value(&self, time: f32) -> f32 {
        let input = if self.period > 0.0 {
            let input = time / self.period;
            if self.function.function_type() == blam_tags::tag_function::FunctionType::Periodic { input } else { input.rem_euclid(1.0) }
        } else {
            time
        };
        self.function.evaluate(input, 1.0)
    }

    /// The image of `count` bound at `time`.
    pub fn frame_at(&self, time: f32, count: usize) -> usize {
        index_frame(self.value(time), count)
    }
}

/// `sub_A7F050`'s image of `count` for an index value: 0 below 1 (and for
/// NaN), else `floor(fmod(value, count))`.
#[allow(clippy::neg_cmp_op_on_partial_ord, reason = "the negated compare is meant: NaN takes the other branch")]
pub fn index_frame(value: f32, count: usize) -> usize {
    if count == 0 || !(value >= 1.0) {
        return 0;
    }
    ((value % count as f32).floor() as usize).min(count - 1)
}

/// One stage's flipbook on the level path: every image of its bitmap (with
/// its stored levels) and the animation choosing among them.
#[derive(Clone)]
#[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
pub struct H2LevelFlipbook {
    pub slot: u32,
    pub frames: Vec<(Arc<Image>, Option<Arc<[Image]>>)>,
    pub animation: IndexAnimation,
}

/// A shader resolved for one use and lightmap mode.
#[derive(Clone, Default)]
pub struct H2LevelShader {
    /// In layer order, each layer's passes in template order. A layer whose
    /// passes did not all prepare is left out whole (`dx9_material_ready`).
    pub passes: Vec<H2LevelPass>,
    pub specular_brightness: f32,
    /// The transparent sort layer from the shader's flags (M `0x6BD3F0`):
    /// `water` + `sort first` 0, `water` 1, `sort first` 2, else 3.
    pub sort_layer: u8,
    /// Layers left out, and why.
    pub notes: Vec<String>,
}

/// The texture externs the level binds; any other draws its unit's
/// placeholder (noted).
pub const BOUND_EXTERNS: [&str; 12] = [
    "GLOBAL gradient separate",
    "GLOBAL gradient product",
    "GLOBAL vector-normalization",
    "LIGHTMAP",
    "GLOBAL target texaccum",
    "GLOBAL active camo",
    "GLOBAL water refraction",
    "GLOBAL texture camera",
    "FIRST-PERSON scope",
    "SHADER active camo bump",
    "LIGHT falloff",
    "LIGHT gel",
];

/// The externs an object's lighting record fills (2-h2-placed §2.1).
pub fn is_object_lighting_extern(name: &str) -> bool {
    name.starts_with("LIGHTMAP object") || name == "GLOBAL lightmap shadow darkening"
}

/// The value externs a level draw fills itself: an object's lighting record
/// and the view's fog (`FOG …`, `rasterizer_get_color_extern` M `0x951B00`,
/// `rasterizer_get_value_extern` M `0x9525F0`).
pub fn is_runtime_extern(name: &str) -> bool {
    is_object_lighting_extern(name) || name.starts_with("FOG ")
}

/// The per-geometry planar fog pass (1-h2-level §5.4 C, 3-h2-carryover §2.3).
pub const FOG_PLANAR_PASS: &str = "shaders\\shader_passes\\fog\\fog_planar";

/// The fog pass's vertex stage, world classification (`fog_planar.vertex_
/// shader` `[tag]`): `oT0 = (P·c12, P·c16)`, `oT1 = (P·c14, P·c13)` with
/// `P = (position, 1)`; here `u_fog_rows` = c12, c16, c14, c13, and the
/// position the draw's placement of the vertex (bone 0).
pub fn fog_planar_stage_source() -> String {
    let prelude = crate::render::render_mesh::model_vertex_prelude(PASS_GLSL_VERSION);
    let mut text = prelude;
    text.push_str("invariant gl_Position;\n");
    for name in ["v_color0", "v_color1", "v_tc0", "v_tc1", "v_tc2", "v_tc3", "v_tc4", "v_tc5", "v_tc6", "v_tc7"] {
        let _ = writeln!(text, "out vec4 {name};");
    }
    text.push_str(
        "out float v_fog;
uniform vec4 u_fog_rows[4];
void main() {
    vec3 position;
    vec3 normal_in;
    vec3 tangent;
    vec3 binormal;
    skinned_pose(position, normal_in, tangent, binormal);
    gl_Position = clip_position(position);
    vec4 p = vec4(position, 1.0);
    v_color0 = vec4(1.0);
    v_color1 = vec4(1.0);
    v_tc0 = vec4(dot(p, u_fog_rows[0]), dot(p, u_fog_rows[1]), 0.0, 1.0);
    v_tc1 = vec4(dot(p, u_fog_rows[2]), dot(p, u_fog_rows[3]), 0.0, 1.0);
    v_tc2 = vec4(0.0, 0.0, 0.0, 1.0);
    v_tc3 = v_tc2;
    v_tc4 = v_tc2;
    v_tc5 = v_tc2;
    v_tc6 = v_tc2;
    v_tc7 = v_tc2;
    v_fog = 1.0;
}
",
    );
    text
}

/// Resolves level shaders, each (path, use, mode) once.
pub struct H2LevelResolver {
    reader: TagLoader,
    /// Each pass map and its stored levels (`h2_stored_mips`), by path and shape.
    images: HashMap<(String, SamplerKind), Option<H2Map>>,
    shaders: HashMap<(String, H2LevelUse, H2LightmapMode), Arc<H2LevelShader>>,
    /// Each shader's shadow layers, by lowercase path (G-H2b).
    shadow_layers: HashMap<String, H2ShadowLayers>,
}

impl H2LevelResolver {
    pub fn new(host: &crate::host::Host, source: &blam_tags::tag_file_backends::TagSource) -> Self {
        Self { reader: crate::host::loader(host, source), images: HashMap::new(), shaders: HashMap::new(), shadow_layers: HashMap::new() }
    }

    /// `path`'s (a `shader` tag) shadow layers ([`H2ShadowLayers`]); none for
    /// a tag or template that does not read.
    pub fn shadow_layers(&mut self, path: &str) -> H2ShadowLayers {
        let key = path.to_ascii_lowercase();
        if let Some(known) = self.shadow_layers.get(&key) {
            return *known;
        }
        let layers = self.read_shadow_layers(path).unwrap_or_default();
        self.shadow_layers.insert(key, layers);
        layers
    }

    /// What `path` (a `shader` tag) adds to the depth its passes draw at; for
    /// what draws a part through a pass of its own.
    pub fn depth_bias(&self, path: &str) -> Dx9DepthBias {
        self.reader.load(path, "shader", *b"shad").map(|tag| shader_depth_bias(tag.root())).unwrap_or_default()
    }

    fn read_shadow_layers(&self, path: &str) -> Option<H2ShadowLayers> {
        let shader = self.reader.load(path, "shader", *b"shad").ok()?;
        let template_path = shader.root().read_tag_ref_path("template").filter(|p| !p.is_empty())?;
        let template = self.reader.load(&template_path, "shader_template", *b"stem").ok()?;
        let lods = template.root().field("LODs")?.as_block()?;
        let lod = lods.element(0)?;
        let passes = lod.field("pass")?.as_block()?;
        let mut out = H2ShadowLayers::default();
        for entry in passes.iter() {
            let pass = entry.read_tag_ref_path("pass").unwrap_or_default().to_ascii_lowercase();
            match entry.read_enum_option("layer").as_deref() {
                Some("shadow generate") if pass.ends_with("shadow_generate") => out.generate = true,
                Some("shadow apply") if pass.ends_with("shadow_apply_combined") => out.apply = true,
                _ => {}
            }
        }
        Some(out)
    }

    /// The reader, for a model load sharing its reads.
    pub fn reader(&self) -> &TagLoader {
        &self.reader
    }

    /// `path` (a `shader` tag) resolved for `level_use` in `mode`.
    pub fn shader(&mut self, path: &str, level_use: H2LevelUse, mode: H2LightmapMode) -> Arc<H2LevelShader> {
        let key = (path.to_ascii_lowercase(), level_use, mode);
        if let Some(known) = self.shaders.get(&key) {
            return Arc::clone(known);
        }
        let resolved = Arc::new(match self.reader.load(path, "shader", *b"shad") {
            Ok(tag) => self.resolve(path, &tag, level_use, mode),
            Err(error) => H2LevelShader { notes: vec![format!("{path}: {error}")], ..H2LevelShader::default() },
        });
        self.shaders.insert(key, Arc::clone(&resolved));
        resolved
    }

    /// The planar fog pass's `implementation` (0 atmospheric and planar, 1
    /// atmospheric only, 2 planar only) with its world stage, over parts whose
    /// shader adds `bias`.
    pub fn fog_planar(&mut self, implementation: usize, bias: Dx9DepthBias) -> Result<H2LevelPass, String> {
        let tag = self.reader.load(FOG_PLANAR_PASS, "shader_pass", *b"spas").map_err(|error| format!("{FOG_PLANAR_PASS}: {error}"))?;
        let none = blam_sim::render_methods::render_method_definitions_halo2::passes::Parameters::new();
        let mut pass = blam_sim::render_methods::render_method_definitions_halo2::passes::read_pass(FOG_PLANAR_PASS, tag.root(), implementation, &none, &none)?;
        pass.depth_bias = pass.depth_bias + bias;
        let kit = self.reader.source().loose_root().map(std::path::Path::to_path_buf).ok_or("not a loose kit: no pixel shader sources")?;
        let directory = kit.join("rasterizer").join("pixel_shaders_dx9");
        let scales = BitmapScales { authored: HashMap::new(), defaults: HashMap::new() };
        let vertex = (Dx9VertexStage::Default, Arc::<str>::from(fog_planar_stage_source()));
        self.prepare(&pass, Dx9Layer::Transparent, &directory, &HashMap::new(), 1.0, &scales, Some(vertex))
    }

    fn resolve(&mut self, path: &str, shader: &TagFile, level_use: H2LevelUse, mode: H2LightmapMode) -> H2LevelShader {
        let root = shader.root();
        let mut out = H2LevelShader {
            specular_brightness: root.read_real("lightmap specular brightness").unwrap_or(1.0),
            sort_layer: shader_sort_layer(root),
            ..H2LevelShader::default()
        };
        let Some(kit) = self.reader.source().loose_root().map(std::path::Path::to_path_buf) else {
            out.notes.push(format!("{path}: not a loose kit: no pixel shader sources"));
            return out;
        };
        let template_path = root.read_tag_ref_path("template").filter(|p| !p.is_empty());
        let template = template_path.as_deref().and_then(|t| self.reader.load(t, "shader_template", *b"stem").ok());
        let scales = BitmapScales::read(root, template.as_ref().map(|t| t.root()));
        let directory = kit.join("rasterizer").join("pixel_shaders_dx9");
        let mut cases = HashMap::from(["specular", "lightmap"].map(|name| (format!("{name}_type"), root.read_int_any(&format!("{name} type")).unwrap_or(0) as i32)));
        cases.insert("light_definition_specular_enabled".to_owned(), 1);
        let specular = out.specular_brightness;
        for &layer in level_use.layers() {
            let implementation = match layer {
                Dx9Layer::Lightmap | Dx9Layer::ObjectLightmap => mode.implementation(),
                // A sphere light's diffuse implementation (the light layers
                // are only in `H2LevelUse::Light`'s lists).
                Dx9Layer::LightDiffuse | Dx9Layer::LightDiffuseHigh | Dx9Layer::LightDiffuseLow | Dx9Layer::LightDiffuseVeryLow => layer.implementation(),
                _ => 0,
            };
            let reader = &self.reader;
            let load = |p: &str, extension: &str, group: &[u8; 4]| reader.load(p, extension, *group).ok();
            let passes = match resolve_h2_layer_passes(shader, load, layer.tag_name(), implementation) {
                Ok(passes) => passes,
                Err(why) => {
                    out.notes.push(format!("{path} {layer:?}: {why}"));
                    continue;
                }
            };
            let mut cases = cases.clone();
            cases.insert("light_diffuse_contrast".to_owned(), layer.diffuse_contrast());
            let mut prepared = Vec::with_capacity(passes.len());
            let mut failure = None;
            for pass in &passes {
                let vertex = water_pool_static_stage(&self.reader, &pass.vertex_shader);
                match self.prepare(pass, layer, &directory, &cases, specular, &scales, vertex) {
                    Ok(mut level_pass) => {
                        level_pass.flipbooks = self.flipbooks(pass, &level_pass.pass, root, template.as_ref().map(|t| t.root()));
                        prepared.push(level_pass);
                    }
                    Err(why) => {
                        failure = Some(why);
                        break;
                    }
                }
            }
            match failure {
                Some(why) => out.notes.push(format!("{path} {layer:?}: {why}")),
                None => out.passes.extend(prepared),
            }
        }
        out
    }

    /// `pass`'s stages whose bitmap parameter animates its `bitmap index`
    /// ([`IndexAnimation`]), with every image of the bitmap decoded as the
    /// stage's first is.
    fn flipbooks(&self, pass: &Dx9Pass, drawn: &Dx9DrawPass, shader: TagStruct<'_>, template: Option<TagStruct<'_>>) -> Vec<H2LevelFlipbook> {
        let mut out = Vec::new();
        for (slot, texture) in pass.textures.iter().enumerate() {
            let Dx9ParameterValue::Bitmap(path) = &texture.value else { continue };
            let Some(animation) = IndexAnimation::read(shader, template, &texture.parameter) else { continue };
            let Some(kind) = drawn.textures.iter().find(|unit| unit.slot == slot as u32).map(|unit| unit.kind) else { continue };
            let Ok(tag) = self.reader.load(path, "bitmap", *b"bitm") else { continue };
            let count = tag.root().field("bitmaps").and_then(|f| f.as_block()).map_or(0, |b| b.len());
            if count < 2 {
                continue;
            }
            #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
            let frames: Vec<(Arc<Image>, Option<Arc<[Image]>>)> = (0..count)
                .filter_map(|index| {
                    let image = Arc::new(decode_image(&self.reader, path, kind, index)?);
                    let mips = blam_sim::bitmaps::bitmap_images::bitmap_stored_mips(&self.reader, path, &tag, index, &image);
                    Some((image, Some(mips)))
                })
                .collect();
            if frames.len() == count {
                out.push(H2LevelFlipbook { slot: slot as u32, frames, animation });
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        &mut self,
        pass: &Dx9Pass,
        layer: Dx9Layer,
        directory: &std::path::Path,
        cases: &HashMap<String, i32>,
        specular_brightness: f32,
        scales: &BitmapScales,
        vertex: Option<(Dx9VertexStage, Arc<str>)>,
    ) -> Result<H2LevelPass, String> {
        let file = directory.join(pass.pixel_shader_file());
        let bytes = std::fs::read(&file).map_err(|error| format!("{}: {error}", file.display()))?;
        let psh = String::from_utf8_lossy(&bytes).into_owned();
        let vertex = vertex
            .or_else(|| world_lightmap_stage(&pass.vertex_shader).map(|(stage, source)| (stage, Arc::<str>::from(source))))
            .or_else(|| level_prt_stage(&pass.vertex_shader).map(|(stage, source)| (stage, Arc::<str>::from(source))));
        // The constants' bindings, read once more to learn which components
        // an object's record fills (`prepare_draw_pass` keeps only values).
        let options = PixelShaderOptions { cases: cases.clone(), alpha_test: pass.alpha_test };
        let bindings = translate(&psh, PASS_GLSL_VERSION, &options)?.constants;
        let mut object_externs = Vec::new();
        for binding in &bindings {
            let Some((_, Dx9ParameterValue::Extern(name))) = pass.parameters.iter().find(|(parameter, _)| *parameter == binding.source) else { continue };
            if !is_runtime_extern(name) {
                continue;
            }
            for component in binding.components.chars() {
                let index = match component {
                    'r' | 'x' => 0,
                    'g' | 'y' => 1,
                    'b' | 'z' => 2,
                    _ => 3,
                };
                object_externs.push((binding.register, index, name.clone()));
            }
        }
        let lightmap_slot = pass.textures.iter().position(|t| matches!(&t.value, Dx9ParameterValue::Extern(name) if name == "LIGHTMAP")).map(|i| i as u32);
        let extern_textures = pass
            .textures
            .iter()
            .enumerate()
            .filter_map(|(i, t)| match &t.value {
                Dx9ParameterValue::Extern(name) => Some((i as u32, name.clone())),
                _ => None,
            })
            .collect();
        if let Some(name) = pass.textures.iter().find_map(|t| match &t.value {
            Dx9ParameterValue::Extern(name) if !BOUND_EXTERNS.contains(&name.as_str()) => Some(name.clone()),
            _ => None,
        }) {
            return Err(format!("{}: texture extern {name} has no level source", pass.path));
        }
        let images = &mut self.images;
        let reader = &self.reader;
        let mut drawn = prepare_draw_pass_stored(
            pass,
            &psh,
            cases.clone(),
            specular_brightness,
            |p, kind| {
                let decode = || {
                    let image = Arc::new(decode_image(reader, p, kind, 0)?);
                    let mips = h2_stored_mips(reader, p, &image);
                    Some((image, mips))
                };
                images.entry((p.to_owned(), kind)).or_insert_with(decode).clone()
            },
            |name| scales.scale(name),
            vertex,
        )
        .map_err(|error| format!("{}: {error}", pass.path))?;
        fill_shader_value_externs(&mut drawn.constants, &bindings, &pass.parameters, specular_brightness);
        let named = named_constant_registers(&psh);
        let carried_bumpenv = named
            .iter()
            .filter(|(name, register)| {
                matches!(name.as_str(), "bumpenv1" | "bumpenv2" | "bumpenv3")
                    && *register < 3
                    && !bindings.iter().any(|binding| binding.register == *register && pass.parameters.iter().any(|(parameter, _)| *parameter == binding.source))
            })
            .map(|(_, register)| *register)
            .collect();
        Ok(H2LevelPass { layer, pass: drawn, lightmap_slot, object_externs, extern_textures, named, flipbooks: Vec::new(), carried_bumpenv })
    }
}

/// A `.psh`'s constants declared by a name other than their register's
/// (`float4 distortion_scale : register(C1);` → `("distortion_scale", 1)`;
/// `float4 c1 : register(C1);` is left out): `shader_translate::h2` keeps
/// the declared name as the uniform's, so a draw that fills registers by
/// `cN` must route these by the table (F16 H2-MAT; the parse is
/// `games::halo2::water::named_registers`').
pub fn named_constant_registers(psh: &str) -> Vec<(String, u32)> {
    let mut out: Vec<(String, u32)> = Vec::new();
    for line in psh.lines() {
        let code = line.split("//").next().unwrap_or("").trim();
        let Some((declaration, binding)) = code.split_once(':') else { continue };
        let mut words = declaration.split_whitespace();
        let (Some(kind), Some(name), None) = (words.next(), words.next(), words.next()) else { continue };
        if !matches!(kind, "float" | "float2" | "float3" | "float4") {
            continue;
        }
        let Some(register) = binding.trim().strip_prefix("register(").and_then(|rest| rest.split(')').next()) else { continue };
        let Some(index) = register.strip_prefix(['c', 'C']).and_then(|n| n.parse::<u32>().ok()) else { continue };
        if name == format!("c{index}") || out.iter().any(|(known, _)| known == name) {
            continue;
        }
        out.push((name.to_owned(), index));
    }
    out
}

/// The value extern a pass reads off its own shader (F16 H2-MAT): `SHADER
/// lightmap specular brightness` (shader-pass extern 53), the shader's
/// `lightmap specular brightness`. `c_shader_submit_update_externs` (M
/// `0x919810`) asks `rasterizer_get_value_extern` (M `0x9525F0`), whose
/// case 21 returns `dword_1B9D364`, which the pass setup (M `0x915AC0`)
/// loads from the shader's `+100` (`lightmap specular brightness`, after
/// `+94` specular type and `+96` lightmap type). The shared constants
/// (`constants::extern_value`) answer it with the unknown extern's
/// `(0, 0, 0, 1)`, so every lightmap pass's `c1.a` read 1 (ten times
/// `cliff_walls`' 0.1): the glossy blotches on 05b's stone. Filled here
/// for the level's passes only (the object preview's GL path is left as it
/// is).
pub const SHADER_LIGHTMAP_SPECULAR_BRIGHTNESS: &str = "SHADER lightmap specular brightness";

/// Writes the shader's own value externs ([`SHADER_LIGHTMAP_SPECULAR_BRIGHTNESS`])
/// into `constants` at the components `bindings` bind them to.
pub fn fill_shader_value_externs(
    constants: &mut Vec<(u32, [f32; 4])>,
    bindings: &[blam_shade::translate::translate_halo2::ConstantBinding],
    parameters: &[(String, Dx9ParameterValue)],
    specular_brightness: f32,
) {
    for binding in bindings {
        let Some((_, Dx9ParameterValue::Extern(name))) = parameters.iter().find(|(parameter, _)| *parameter == binding.source) else { continue };
        if name != SHADER_LIGHTMAP_SPECULAR_BRIGHTNESS {
            continue;
        }
        let at = match constants.iter().position(|(register, _)| *register == binding.register) {
            Some(at) => at,
            None => {
                constants.push((binding.register, [0.0, 0.0, 0.0, 1.0]));
                constants.len() - 1
            }
        };
        for component in binding.components.chars() {
            let index = match component {
                'r' | 'x' => 0,
                'g' | 'y' => 1,
                'b' | 'z' => 2,
                _ => 3,
            };
            constants[at].1[index] = specular_brightness;
        }
    }
}

/// The attributes a world stage reads beyond the object vertex: the
/// lightmap UV (`secondary texcoord`), the incident radiosity direction and
/// the per-vertex bucket colour.
pub const WORLD_ATTRIBUTES: [&str; 3] = ["a_lightmap_texcoord", "a_incident_radiosity", "a_lightmap_color"];

/// A world lightmap pass's stage (see the module doc): its dynamic twin's
/// stage and GL text with the three world outputs written last; `None` for
/// any other vertex shader.
pub fn world_lightmap_stage(vertex_shader: &str) -> Option<(Dx9VertexStage, String)> {
    let (per_vertex, twin) = world_lightmap_kind(vertex_shader)?;
    let stage = Dx9VertexStage::from_path(&twin).filter(|stage| stage.is_lightmap()).unwrap_or(Dx9VertexStage::Lightmap);
    Some((stage, world_stage_source(stage, per_vertex)))
}

/// A `water_pool` or `water_pool_static` pass's level stage (H2-TUNNEL,
/// 03b's pylon pond `park_pond` and pools `nm_nonrefrac_water`): the kit's
/// own vertex shader (classification 0, translated, reading the engine
/// bank), not the written-out [`Dx9VertexStage::Water`], which reads the
/// reflection at the screen position. Both kit shaders write `oT1 =
/// n·(n·(c7 − p))·c6.w − (c7 − p)`: the eye vector reflected about the
/// normal, in world units, so it moves with the eye, not with the view's
/// turn, and with the reflection stage clamped (its address state) reads
/// the map's edge. `water_pool`'s `oT2` is the screen projection of its
/// clip position (the frame copy, extern 20), `water_pool_static`'s the
/// mask over the surface's own texture coordinates (`c172`, `c18`). The
/// stage links turned in its bank (`shaders::level_pass_stages`). `None`
/// for any other vertex shader, or when the kit's cannot be read.
pub fn water_pool_static_stage(reader: &TagLoader, vertex_shader: &str) -> Option<(Dx9VertexStage, Arc<str>)> {
    use blam_shade::translate::decorator_vertex_shaders_halo2::decorator_vertex_source;
    use blam_sim::decorators::decorators_halo2::DecoratorSlot;
    let leaf = vertex_shader.rsplit(['\\', '/']).next()?.to_ascii_lowercase();
    if !matches!(leaf.trim_end_matches(".vertex_shader"), "water_pool" | "water_pool_static") {
        return None;
    }
    let slot = DecoratorSlot::World;
    reader
        .load(vertex_shader, "vertex_shader", *b"vrtx")
        .map_err(|error| format!("{vertex_shader}: {error}"))
        .and_then(|tag| decorator_vertex_source(&tag, vertex_shader, slot.classification(), &slot))
        .ok()
        .map(|source| (Dx9VertexStage::Water, source))
}

/// A PRT pass's level stage (F16 H2-MAT): the GL preview's `prt` /
/// `prt_lightmap` stage, its cluster and weights read from the level
/// vertex's world-lightmap slots, which an object's dynamic stages never
/// read: the cluster and the first weight in `a_lightmap_texcoord`
/// (`TEXCOORD1`), the other three in `a_incident_radiosity` (`TEXCOORD2`),
/// as `level::model_vertex_bytes` packs them. `None` for any other vertex
/// shader.
pub fn level_prt_stage(vertex_shader: &str) -> Option<(Dx9VertexStage, String)> {
    let leaf = vertex_shader.rsplit(['\\', '/']).next()?;
    let stage = Dx9VertexStage::from_path(leaf).filter(|s| matches!(s, Dx9VertexStage::Prt | Dx9VertexStage::PrtDetail))?;
    let text = stage.source(PASS_GLSL_VERSION);
    if !text.contains("in float a_prt_cluster;") || !text.contains("in vec4 a_prt_weights;") {
        return None;
    }
    let text = text
        .replacen("in float a_prt_cluster;", "in vec2 a_lightmap_texcoord;", 1)
        .replacen("in vec4 a_prt_weights;", "in vec3 a_incident_radiosity;", 1)
        .replace("a_prt_cluster", "a_lightmap_texcoord.x")
        .replace("a_prt_weights", "vec4(a_lightmap_texcoord.y, a_incident_radiosity)");
    Some((stage, text))
}

/// `stage`'s GL text with the world outputs: per-pixel (`oT3` the lightmap
/// UV, `oD1` the incident radiosity) or per-vertex (`oT3` the incident
/// radiosity, `oD1` the bucket colour); `oD0` from `c[6]` either way.
pub fn world_stage_source(stage: Dx9VertexStage, per_vertex: bool) -> String {
    let text = stage.source(PASS_GLSL_VERSION);
    let mut inputs = String::new();
    for (name, ty) in WORLD_ATTRIBUTES.iter().zip(["vec2", "vec3", "vec3"]) {
        let _ = writeln!(inputs, "in {ty} {name};");
    }
    let text = text.replacen("invariant gl_Position;", &format!("{inputs}invariant gl_Position;"), 1);
    // Classification 0 reads the vertex frame as stored, classification 1
    // through the node matrix (`skinned_pose` here, as the HLSL's `_XFORM`);
    // neither normalises it, and the incident direction is never moved.
    let world = if per_vertex {
        "    vec3 world_eye = tangent_space(u_view_back, tangent, binormal, normal_in);
    v_color0 = vec4(world_eye * 0.5 + 0.5, 1.0);
    v_tc3 = vec4(tangent_space(a_incident_radiosity, tangent, binormal, normal_in), 1.0);
    v_color1 = vec4(a_lightmap_color, length(a_incident_radiosity));
"
    } else {
        "    vec3 world_eye = tangent_space(u_view_back, tangent, binormal, normal_in);
    v_color0 = vec4(world_eye * 0.5 + 0.5, 1.0);
    vec3 world_incident = tangent_space(a_incident_radiosity, tangent, binormal, normal_in);
    float world_length = length(world_incident);
    vec3 world_unit = world_length > 0.0 ? world_incident / world_length : vec3(0.0);
    v_color1 = vec4(world_unit * 0.5 + 0.5, length(a_incident_radiosity));
    v_tc3 = vec4(a_lightmap_texcoord, 1.0, 1.0);
"
    };
    match text.rfind('}') {
        Some(end) => format!("{}{world}{}", &text[..end], &text[end..]),
        None => text,
    }
}

#[cfg(test)]
mod resolve_tests {
    use super::*;

    /// Per-pixel and per-vertex stages take their twin's stage and write
    /// their own outputs after it; any other vertex shader is not a world
    /// stage (the control).
    #[test]
    fn world_stages_follow_their_dynamic_twin() {
        let (stage, source) = world_lightmap_stage("rasterizer\\vertex_shaders_dx9\\lightmap_perpixel_tex_env").expect("a world stage");
        assert_eq!(stage, Dx9VertexStage::LightmapEnv);
        let twin = stage.source(PASS_GLSL_VERSION);
        assert!(source.contains("v_tc3 = vec4(a_lightmap_texcoord, 1.0, 1.0);"));
        assert!(source.find("v_tc3 = vec4(a_lightmap_texcoord").unwrap() > source.find("v_tc3.xyz = tangent_space(-u_light_direct").unwrap(), "written last");
        assert!(source.contains("in vec2 a_lightmap_texcoord;") && !twin.contains("a_lightmap_texcoord"));
        let (vertex_stage, per_vertex) = world_lightmap_stage("rasterizer\\vertex_shaders_dx9\\LIGHTMAP_PERVERTEX_TEX_DETAIL").unwrap();
        assert_eq!(vertex_stage, Dx9VertexStage::Lightmap);
        assert!(per_vertex.contains("v_color1 = vec4(a_lightmap_color, length(a_incident_radiosity));"));
        assert!(!per_vertex.contains("v_tc3 = vec4(a_lightmap_texcoord"));
        // `lightmap_pervertex` alone pairs with `lightmap_dynamic`.
        assert_eq!(world_lightmap_stage("lightmap_pervertex").unwrap().0, Dx9VertexStage::LightmapTargetEye);
        assert!(world_lightmap_stage("rasterizer\\vertex_shaders_dx9\\lightmap_dynamic_tex_detail").is_none());
        assert!(world_lightmap_stage("transparent_generic_default").is_none());
    }

    /// F16 H2-MAT: `SHADER lightmap specular brightness` takes the shader's
    /// value at the components bound to it; the control: a binding to any
    /// other extern keeps what the shared constants gave it.
    #[test]
    fn shader_specular_brightness_fills_its_binding() {
        use blam_shade::translate::translate_halo2::ConstantBinding;
        let bindings = [
            ConstantBinding { register: 1, components: "a".to_owned(), source: "lightmap_specular_brightness".to_owned() },
            ConstantBinding { register: 3, components: "rgb".to_owned(), source: "specular_color".to_owned() },
            ConstantBinding { register: 4, components: "rgb".to_owned(), source: "lightmap_specular_color".to_owned() },
        ];
        let parameters = vec![
            ("lightmap_specular_brightness".to_owned(), Dx9ParameterValue::Extern(SHADER_LIGHTMAP_SPECULAR_BRIGHTNESS.to_owned())),
            ("specular_color".to_owned(), Dx9ParameterValue::Color([0.38, 0.4, 0.44])),
            ("lightmap_specular_color".to_owned(), Dx9ParameterValue::Extern("LIGHTMAP object specular color".to_owned())),
        ];
        // What the shared constants give: the unknown extern's (0, 0, 0, 1).
        let mut constants = vec![(1, [0.0, 0.0, 0.0, 1.0]), (3, [0.38, 0.4, 0.44, 0.0]), (4, [0.5, 0.5, 0.5, 1.0])];
        fill_shader_value_externs(&mut constants, &bindings, &parameters, 0.1);
        assert_eq!(constants[0], (1, [0.0, 0.0, 0.0, 0.1]), "c1.a is the shader's brightness, its rgb untouched");
        assert_eq!(constants[1], (3, [0.38, 0.4, 0.44, 0.0]), "control: a colour parameter is untouched");
        assert_eq!(constants[2], (4, [0.5, 0.5, 0.5, 1.0]), "control: another extern is untouched");
    }

    /// F16 H2-MAT: constants declared by their own name route by register
    /// (each once, as every `#case` repeats them); the control: `cN`, the
    /// samplers and the textures are left out.
    #[test]
    fn named_constants_map_to_their_registers() {
        let psh = "DX11_sampler2D(0);\nfloat4 bumpenv : register(C0);    // .r=m00\nfloat4 c1 : register(C1);\nfloat4 distortion_scale : register(C1);\nfloat4 zwriteout : register(c16);\nTexture2D s0tex : register(t0);\nfloat4 bumpenv : register(C0);\n";
        assert_eq!(named_constant_registers(psh), vec![("bumpenv".to_owned(), 0), ("distortion_scale".to_owned(), 1), ("zwriteout".to_owned(), 16)]);
    }

    #[test]
    fn prt_passes_take_a_level_stage() {
        let (stage, text) = level_prt_stage("rasterizer\\vertex_shaders_dx9\\prt").expect("prt has a level stage");
        assert_eq!(stage, Dx9VertexStage::Prt);
        assert!(text.contains("in vec2 a_lightmap_texcoord;") && text.contains("in vec3 a_incident_radiosity;"));
        assert!(!text.contains("a_prt_cluster") && !text.contains("a_prt_weights"), "the GL inputs are gone");
        assert!(text.contains("int(a_lightmap_texcoord.x + 0.5)") && text.contains("vec4(a_lightmap_texcoord.y, a_incident_radiosity)"));
        assert_eq!(level_prt_stage("PRT_LIGHTMAP").map(|(s, _)| s), Some(Dx9VertexStage::PrtDetail));
        assert!(level_prt_stage("rasterizer\\vertex_shaders_dx9\\lightmap_dynamic_tex_detail").is_none());
        assert!(H2LevelUse::Object.layers().contains(&Dx9Layer::Prt) && !H2LevelUse::Structure.layers().contains(&Dx9Layer::Prt));
    }

    #[test]
    fn modes_choose_layer_three_implementations() {
        assert_eq!([0, 1, 2, 3, 7].map(|m| H2LightmapMode::from_mode(m).implementation()), [0, 1, 2, 3, 3]);
        assert!(H2LevelUse::Structure.layers().contains(&Dx9Layer::Lightmap) && !H2LevelUse::Structure.layers().contains(&Dx9Layer::ObjectLightmap));
        assert!(H2LevelUse::Object.layers().contains(&Dx9Layer::ObjectLightmap));
        assert_eq!(H2LevelUse::Sky.layers(), [Dx9Layer::Transparent]);
        // The light uses list the albedo layer (14) then their contrast's
        // diffuse layer; the control: no other use lists a light layer (the
        // GL dump's lists stay as they were).
        assert_eq!(H2LevelUse::Light { contrast: 0 }.layers(), [Dx9Layer::LightAlbedo, Dx9Layer::LightDiffuse]);
        assert_eq!(H2LevelUse::Light { contrast: 3 }.layers(), [Dx9Layer::LightAlbedo, Dx9Layer::LightDiffuseVeryLow]);
        let light_layer = |l: &Dx9Layer| matches!(l, Dx9Layer::LightDiffuse | Dx9Layer::LightDiffuseHigh | Dx9Layer::LightDiffuseLow | Dx9Layer::LightDiffuseVeryLow | Dx9Layer::LightSpecular);
        assert!(![H2LevelUse::Structure, H2LevelUse::Object, H2LevelUse::Sky].iter().any(|u| u.layers().iter().any(light_layer)));
        assert!(is_object_lighting_extern("LIGHTMAP object direct color") && !is_object_lighting_extern("LIGHTMAP"));
    }
}
