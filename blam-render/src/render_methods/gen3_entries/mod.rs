//! The passes a surface of Halo 3, ODST, Reach, Halo 4 or Halo 2 Anniversary
//! has, by the place it lies on, and the state each is drawn in.
//!
//! A list is data: one [`EntrySpec`] for every entry, with the game's entry
//! point or technique, the vertices it is drawn on, the surfaces it is for and
//! a [`StateRule`]. A
//! [`Gen3Material`](crate::render_methods::gen3_material::Gen3Material) is made
//! from the list of its place, in a level and in an object preview alike.
//!
//! - **The first row wins.** Where several rows name one entry and one vertex
//!   kind, the first whose `when` holds and whose shader exists is the entry,
//!   and the rest are not asked. A row's stand-ins therefore stand behind it:
//!   a method without `static_sh` lights by `static_per_vertex`. A shader that
//!   the tag does not have is no fault.
//! - **What only some views draw comes last**, so that it is translated last:
//!   the single pass of a far instance, the first draw of a fading part, a
//!   spotlight.
//! - **Light.** On a structure the kind says where its baked light comes from;
//!   [`LightKind::None`] is a part without one, lit by a probe. On an object
//!   [`LightKind::PerVertex`] is a mesh with painted vertex colors, and every
//!   other kind is the object's own probe. The transfer order is the mesh's.
//! - **Nearby lights.** An opaque surface is drawn again for each
//!   ([`DYNAMIC_LIGHT`]). A blended one cannot be: it takes them as constants
//!   of its lit pass, so no row names one for it.
//! - **Layout.** The id of a mesh's layout depends on the streams beside its
//!   vertices, so a row names only the kind of mesh; [`mesh_layout`] makes the
//!   id from it. Ask [`EntryForm::of`], not the row.

pub mod halo3;
pub mod halo4;
pub mod reach;
#[cfg(test)]
mod tests;

use blam_shade::engine_constants::{ConstantFamily, PassScope};
use blam_shade::shader_library::VertexType;
use blam_sim::geometry::water::{REACH_WATER_PATCH_TABLE, WATER_PATCH_TABLE, WaterPart, WaterRecords, water_records_halo3, water_records_reach};
use blam_sim::render_methods::render_method_definitions::{
    AlphaTestOption, DecalBumpMapping, DecalSpecular, RenderMethodCategory, RenderMethodOptionName,
};
use blam_sim::render_methods::render_method_forms::{DecalKind, FinishedMaterial, FinishedRenderMethod};
use blam_sim::render_methods::render_method_types::Gen3Value;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::game::GameId;
use blam_tags::render_method::AlphaBlendMode;

use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, DepthBiasKey, PassState, StencilKey, VertexLayoutId};
use crate::rasterizer::rasterizer_stencil_modes::albedo_stencil;
use crate::rasterizer::rasterizer_vertex_definitions::{LevelVertexLayout, StreamStep, VertexLayout, VertexStream, VertexTable, placeholder_layout};
use crate::render::render_mesh::{StreamDesc, layout_id_with};
use crate::render::render_object_model::PrtKind;
use crate::render::render_structure::LightKind;
pub use crate::render_methods::gen3_material::{EntryCase, EntrySpec};
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{EntryName, VertexKind};

pub use halo3::{HALO3_DECAL, HALO3_OBJECT, HALO3_OBJECT_PAGE, HALO3_STRUCTURE, HALO3_WATER, ODST_OBJECT, ODST_OBJECT_PAGE, ODST_STRUCTURE};
pub use halo4::{H2A_WATER, H4_DECAL, H4_EFFECT, H4_OBJECT, H4_SHADOW_POLICY, H4_STRUCTURE, H4_WATER, H4_WATER_WITH_RIPPLES};
pub use reach::{REACH_DECAL, REACH_OBJECT, REACH_OBJECT_PAGE, REACH_RAIN_BLOCKER, REACH_STRUCTURE, REACH_WATER};

// ------------------------------------------------------------- entry names
//
// Every game's stages ask by the same names. A blended surface, the sky's too,
// is `TRANSPARENT_ENTRY`, a caster `SHADOW_GENERATE`, a particle
// `PARTICLE_ENTRY`, Halo 3's water `WATER_ENTRY` and Reach's
// `REACH_WATER_ENTRY`; those stand with the passes that draw them.

/// An opaque surface into the albedo and normal targets, or, where it is lit in
/// the same pass, its light too.
pub const ALBEDO: EntryName = EntryName("albedo");
/// An opaque surface's light over its albedo: structure and objects.
pub const LIT: EntryName = EntryName("halo3_object_lit");
/// An object page with its PRT switch off: the light of a part whose mesh has
/// a transfer stream, by the probe alone, in place of [`LIT`].
pub const LIT_WITHOUT_TRANSFER: EntryName = EntryName("halo3_object_lit_without_transfer");
/// The same for a blended part, in place of
/// [`TRANSPARENT_ENTRY`](crate::render::render_transparents::TRANSPARENT_ENTRY).
pub const TRANSPARENT_WITHOUT_TRANSFER: EntryName = EntryName("halo3_transparent_without_transfer");
/// The same for Reach's fur coat, in place of its lit pass.
pub const FUR_LIT_WITHOUT_TRANSFER: EntryName = EntryName("reach_fur_lit_without_transfer");

/// The entry a stage asks for in place of `entry` when the transfer baked into
/// the vertices is left out ([`DrawStage::without_transfer`]). Only the parts
/// of a mesh with a transfer stream have it; the others draw `entry`.
///
/// [`DrawStage::without_transfer`]: crate::render::render_stages::DrawStage::without_transfer
pub fn without_transfer(entry: EntryName) -> Option<EntryName> {
    use crate::render::render_objects_reach::FUR_LIT;
    use crate::render::render_transparents::TRANSPARENT_ENTRY;
    [
        (LIT, LIT_WITHOUT_TRANSFER),
        (SINGLE_PASS, SINGLE_PASS_WITHOUT_TRANSFER),
        (TRANSPARENT_ENTRY, TRANSPARENT_WITHOUT_TRANSFER),
        (FUR_LIT, FUR_LIT_WITHOUT_TRANSFER),
    ]
    .into_iter()
    .find_map(|(with, without)| (with == entry).then_some(without))
}
/// A decal method on a model or a structure part, into the albedo before the
/// lights.
pub const DECAL: EntryName = EntryName("halo3_albedo_decal");
/// A nearby light, added to an opaque surface.
pub const DYNAMIC_LIGHT: EntryName = EntryName("halo3_dynamic_light");
/// An object under active camouflage, over the finished picture.
pub const CAMO: EntryName = EntryName("halo3_active_camo");
/// Reach: the same shader at full transparency, where it draws the picture
/// behind in place of the object and writes its depth.
pub const CAMO_OPAQUE: EntryName = EntryName("reach_object_camo_opaque");
/// Halo 4: the depth of a camouflaged object that nothing else draws.
pub const CAMO_DEPTH: EntryName = EntryName("halo4_camo_depth");

/// Reach: the depth of opaque structure before anything is lit.
pub const Z_PREPASS: EntryName = EntryName("reach_z_prepass");
/// Reach: albedo and light of a part in one pass.
pub const SINGLE_PASS: EntryName = EntryName("reach_single_pass");
/// Reach: the same of an object's part with transfer, for an object page's PRT
/// switch off.
pub const SINGLE_PASS_WITHOUT_TRANSFER: EntryName = EntryName("reach_single_pass_without_transfer");
/// Reach: the same for an instance past the single-pass distance, in place of
/// its two passes.
pub const SINGLE_PASS_FAR: EntryName = EntryName("reach_single_pass_far");

/// A scenario decal of Halo 3, ODST and Reach: the albedo target before the
/// lights.
pub const DECAL_ALBEDO_ENTRY: EntryName = EntryName("halo3_decal_post_albedo");
/// The same decal's bump, into the normal target.
pub const DECAL_BUMP_ENTRY: EntryName = EntryName("halo3_decal_bump");
/// A scenario decal over the static lighting.
pub const DECAL_LIT_ENTRY: EntryName = EntryName("halo3_decal_post_lighting");

/// Halo 4: a painted marking on an object (`render_albedo_decals`).
pub const ALBEDO_DECAL: EntryName = EntryName("halo4_albedo_decal");
/// Halo 4: a see-through part that lays its albedo and normal like a decal and
/// so takes the shadows (`render as decal (cheap)`).
pub const ALBEDO_AS_DECAL: EntryName = EntryName("halo4_albedo_as_decal");
/// Halo 4: a see-through part lit under the shadow mask (`render with material
/// (expensive)`).
pub const SHADOWED_TRANSPARENT: EntryName = EntryName("halo4_shadowed_transparent");
/// Halo 4: the soft edge of an `opaque_alpha_blend` surface, its parts drawn
/// again among the transparents.
pub const FRINGE: EntryName = EntryName("halo4_fringe");
/// Halo 4: a forward spotlight's draw of a surface.
pub const SPOTLIGHT: EntryName = EntryName("halo4_spotlight");
/// Halo 4: pass 0 of `RenderHolograms`.
pub const HOLOGRAM_OPAQUE: EntryName = EntryName("halo4_hologram_opaque");
/// Its pass 2, for blended holograms.
pub const HOLOGRAM_BLEND: EntryName = EntryName("halo4_hologram_blend");
/// Its pass 3, for holograms of the last sort layer.
pub const HOLOGRAM_POST_BLOOM: EntryName = EntryName("halo4_hologram_post_bloom");
/// Halo 4: the faces of a fog volume that the camera is in, counted in bit 6 of
/// the stencil.
pub const VOLUME_FOG_STENCIL: EntryName = EntryName("halo4_volume_fog_stencil");
/// The depths of a fog volume's faces, added up in the fog's own target.
pub const VOLUME_FOG_DEPTH: EntryName = EntryName("halo4_volume_fog_depth");
/// Halo 4: water over the lit scene.
pub const WATER: EntryName = EntryName("halo4_water");
/// Its depth, before what is drawn over it.
pub const WATER_DEPTH: EntryName = EntryName("halo4_water_depth");
/// [`WATER`] while ripples run on it.
pub const WATER_RIPPLES: EntryName = EntryName("halo4_water_ripples");
/// [`WATER_DEPTH`] while ripples run on it.
pub const WATER_DEPTH_RIPPLES: EntryName = EntryName("halo4_water_depth_ripples");

// ------------------------------------------------------------------- rules

/// How an entry is drawn. What it means is the game's
/// ([`Gen3Rules::states`]); a rule that no list of a game names draws there as
/// the surface itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateRule {
    /// An opaque surface: writes color and depth, under the stencil of
    /// structure and objects.
    Opaque,
    /// An opaque surface's light over its own albedo: depth tested, not written.
    Lit,
    /// The surface's own blend among the transparents.
    Blend,
    /// [`Self::Blend`] of Halo 3's structure, which writes the target's alpha
    /// in the modes that only add too.
    StructureBlend,
    /// A decal's albedo: on a surface of its own (`object`: a model's or a
    /// structure's part) or a scenario decal over whatever is there.
    Decal { object: bool },
    /// The same for a decal that modulates the specular mask, the albedo
    /// target's alpha.
    DecalSpecular { object: bool },
    /// A scenario decal's normal.
    DecalBump,
    /// A decal over the lit scene.
    DecalLit { object: bool },
    /// Depth alone, before the albedo.
    PreAlbedo,
    Camouflage,
    /// Camouflage that replaces what is behind it.
    CamouflageOpaque,
    CamouflageDepth,
    /// The shield over a drawn object: adds light.
    Shield,
    /// A caster's depth. The shadow's stage lays its bias over this.
    Shadow,
    ShadowedTransparent,
    /// Halo 4: a see-through part that draws like a decal.
    AsDecal,
    /// A light added to a surface.
    LightAdd,
    Water,
    WaterDepth,
    /// Halo 4: pass 0 of a hologram, onto its own surface.
    Hologram,
    HologramBlend,
    Fringe,
    /// Halo 4: particles, tracers, light volumes, over the lit scene.
    Effect,
    /// A pass that is told by the number of its stencil mode: ODST's mark of
    /// what a fading part keeps, Halo 4's fog volumes. Any other number is an
    /// opaque surface under that mode.
    Stencil(u8),
}

/// Which shaders read the fog, and how they say that they do not want it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FogRule {
    /// A shader's custom fog setting picks the row of the view it reads.
    Halo3,
    /// A shader can turn it off. Only a transparent entry works it out by
    /// vertex; the rest take the screen's.
    Reach,
    /// The material's no-fog flag (0x80). The blend constant is fogged too.
    Halo4,
}

/// How a self-illumination exposure becomes a factor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExposureForm {
    Halo3,
    Reach,
    Halo4,
}

/// Where a texture's level of detail bias comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LodBiasRule {
    None,
    /// From the height of the view, one number for a shader.
    ViewHeight,
    PerSampler,
}

/// Member names of the four change colors; white where no object is behind the
/// draw.
#[derive(Debug, Clone, Copy)]
pub struct ChangeColorRule {
    pub names: [&'static str; 4],
}

/// The dynamic cube a surface of Reach reflects.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeChoice {
    /// The texels along a side of a face.
    pub size: u16,
    /// The bitmap's stored byte for the sharpness offset, a signed number.
    pub sharpness: u8,
}

/// What draws an entry.
#[derive(Debug, Clone, Copy)]
pub enum ShaderEntry {
    /// An entry point of a render method (Halo 3, ODST, Reach). `own_albedo`:
    /// it works its albedo out itself, as a blended surface has none to read
    /// back.
    Method { entry: &'static str, own_albedo: bool },
    /// A technique of a material shader (Halo 4, Halo 2 Anniversary), one
    /// without a name by its place. `vertex_from`: another technique's vertex
    /// stage or, where no technique has the name, this technique's vertex pass
    /// of that name.
    Technique { name: &'static str, vertex_from: Option<&'static str> },
    /// An entry point of a render method on corners that its vertex stage
    /// reads from a buffer: a particle's.
    Effect { entry: &'static str, vertex: VertexType },
}

/// An entry of Halo 3's shaders that reads the albedo an earlier pass wrote, or
/// needs none. Reach's sources never ask, so all of its rows say this.
const fn point(entry: &'static str) -> ShaderEntry {
    ShaderEntry::Method { entry, own_albedo: false }
}

/// An entry that works out its albedo itself.
const fn whole_point(entry: &'static str) -> ShaderEntry {
    ShaderEntry::Method { entry, own_albedo: true }
}

const fn technique(name: &'static str) -> ShaderEntry {
    ShaderEntry::Technique { name, vertex_from: None }
}

// ----------------------------------------------------------------- layouts

/// The kinds of mesh a row is drawn on. The number of one stands for it in
/// [`EntrySpec::layout`] and in [`Gen3Rules::world_layout`] and its neighbors,
/// where no stream is known yet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum MeshLayout {
    /// Structure, instances and scenario decals of Halo 3, ODST.
    World = 1,
    ReachWorld,
    Halo4World,
    /// Objects of Halo 3, ODST.
    Skinned,
    ReachSkinned,
    Halo4Skinned,
    /// A patch, with a record for each triangle of the water.
    Halo3Water,
    ReachWater,
    /// Corners from a buffer: Halo 4's water and effects.
    Placeholder,
    /// Halo 4/H2A models carrying their own baked AO UVs.
    Halo4SkinnedLightmap,
    /// Those two while the face moves.
    Halo4Blendshaped,
    Halo4BlendshapedLightmap,
}

impl MeshLayout {
    const ALL: [Self; 12] = [
        Self::World,
        Self::ReachWorld,
        Self::Halo4World,
        Self::Skinned,
        Self::ReachSkinned,
        Self::Halo4Skinned,
        Self::Halo3Water,
        Self::ReachWater,
        Self::Placeholder,
        Self::Halo4SkinnedLightmap,
        Self::Halo4Blendshaped,
        Self::Halo4BlendshapedLightmap,
    ];

    const fn id(self) -> VertexLayoutId {
        VertexLayoutId(self as u32)
    }

    fn of(id: VertexLayoutId) -> Option<Self> {
        Self::ALL.into_iter().find(|layout| layout.id() == id)
    }
}

/// The layout id of the meshes that a row's `layout` stands for, or one of the
/// rules' three: vertices of that kind with the stream that `light` and `prt`
/// bring. It is what
/// [`MeshDesc::layout_id`](crate::render::render_mesh::MeshDesc::layout_id)
/// says of such a mesh. An id that is a layout already stays as it is.
///
/// Reach and Halo 4 read a structure's vertex light from a buffer, not from a
/// stream.
pub fn mesh_layout(layout: VertexLayoutId, light: LightKind, prt: PrtKind) -> VertexLayoutId {
    let Some(kind) = MeshLayout::of(layout) else { return layout };
    let (vertices, stream) = match kind {
        MeshLayout::World => (LevelVertexLayout::World, level_stream(light, prt, VertexStream::LightmapUv, Some(VertexStream::Halo3Light))),
        MeshLayout::ReachWorld => (LevelVertexLayout::ReachWorld, level_stream(light, prt, VertexStream::ReachLightmapUv, None)),
        MeshLayout::Halo4World => (LevelVertexLayout::Halo4World, level_stream(light, prt, VertexStream::LightmapUv, None)),
        MeshLayout::Skinned => (LevelVertexLayout::Skinned, object_stream(light, prt, Some(VertexStream::VertexColor))),
        MeshLayout::ReachSkinned => (LevelVertexLayout::ReachSkinned, object_stream(light, prt, Some(VertexStream::ReachVertexColor))),
        MeshLayout::Halo4Skinned => (LevelVertexLayout::Halo4Skinned, object_stream(light, prt, None)),
        MeshLayout::Halo4SkinnedLightmap => return halo4_layout(prt, &[VertexStream::LightmapUv]),
        MeshLayout::Halo4Blendshaped => return halo4_layout(prt, &[VertexStream::Blendshape]),
        MeshLayout::Halo4BlendshapedLightmap => return halo4_layout(prt, &[VertexStream::LightmapUv, VertexStream::Blendshape]),
        MeshLayout::Halo3Water => return water_layout(&WATER_PATCH_TABLE, water_records_halo3),
        MeshLayout::ReachWater => return water_layout(&REACH_WATER_PATCH_TABLE, water_records_reach),
        MeshLayout::Placeholder => return placeholder_layout().id(),
    };
    let stream = stream.map(|stream| StreamDesc::of(stream, None));
    layout_id_with(&VertexLayout::of(vertices), stream.as_ref())
}

/// A Halo 4 object's vertices with its transfer data and then `more`.
fn halo4_layout(prt: PrtKind, more: &[VertexStream]) -> VertexLayoutId {
    let streams: Vec<StreamDesc> = transfer_stream(prt).iter().chain(more).map(|stream| StreamDesc::of(*stream, None)).collect();
    layout_id_with(&VertexLayout::of(LevelVertexLayout::Halo4Skinned), &streams)
}

fn level_stream(light: LightKind, prt: PrtKind, uv: VertexStream, vertex_light: Option<VertexStream>) -> Option<VertexStream> {
    match light {
        LightKind::PerPixel => Some(uv),
        LightKind::PerVertex => vertex_light,
        LightKind::None | LightKind::Probe => transfer_stream(prt),
    }
}

fn object_stream(light: LightKind, prt: PrtKind, painted: Option<VertexStream>) -> Option<VertexStream> {
    match light {
        LightKind::PerVertex => painted,
        LightKind::None | LightKind::PerPixel | LightKind::Probe => transfer_stream(prt),
    }
}

fn transfer_stream(prt: PrtKind) -> Option<VertexStream> {
    match prt {
        PrtKind::None | PrtKind::Halo2 => None,
        PrtKind::Linear => Some(VertexStream::PrtLinear),
        PrtKind::Quadratic => Some(VertexStream::PrtQuadratic),
        PrtKind::Ambient => Some(VertexStream::PrtAmbient),
    }
}

/// Water draws one patch for every triangle of its surface: the patch is the
/// mesh, the triangles' records step by instance beside it.
fn water_layout(patch: &VertexTable, records: fn(&WaterPart) -> WaterRecords) -> VertexLayoutId {
    // Without triangles there is still the records' table.
    let empty = WaterPart {
        bsp: 0,
        mesh: 0,
        part: 0,
        cluster: None,
        instance: None,
        material: 0,
        per_vertex_light: false,
        triangles: Vec::new().into(),
        bounds: [[0.0; 3]; 2],
    };
    let record = StreamDesc::own(VertexLayout::of_table(records(&empty).table), None, StreamStep::Instance);
    layout_id_with(&VertexLayout::of_table(patch), [&record])
}

// -------------------------------------------------------------- list making

/// The meshes of a game's structure and objects.
#[derive(Clone, Copy)]
struct GameMeshes {
    level: MeshLayout,
    object: MeshLayout,
}

impl GameMeshes {
    const fn of(self, vertex: VertexKind) -> VertexLayoutId {
        match vertex {
            VertexKind::World | VertexKind::Rigid => self.level.id(),
            VertexKind::Skinned => self.object.id(),
            // Only a mesh of Halo 4 comes with it.
            VertexKind::SkinnedBlendshaped => MeshLayout::Halo4Blendshaped.id(),
        }
    }

    /// A row on this game's mesh of `vertex`.
    const fn row(self, entry: EntryName, shader: ShaderEntry, vertex: VertexKind, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
        EntrySpec { entry, shader, vertex, layout: self.of(vertex), when, state, scope: PassScope::Surface }
    }
}

/// The row as a pass of one light at a time.
const fn for_a_light(row: EntrySpec) -> EntrySpec {
    EntrySpec { scope: PassScope::LightPass, ..row }
}

/// Every row for clusters and again for instances: they share a mesh layout and
/// differ in how the vertex is placed. `N` is twice the length of `rows`.
const fn clusters_and_instances<const N: usize>(rows: &[EntrySpec]) -> [EntrySpec; N] {
    assert!(N == 2 * rows.len());
    let mut out = [rows[0]; N];
    let mut at = 0;
    while at < rows.len() {
        out[2 * at] = EntrySpec { vertex: VertexKind::World, ..rows[at] };
        out[2 * at + 1] = EntrySpec { vertex: VertexKind::Rigid, ..rows[at] };
        at += 1;
    }
    out
}

/// The rows of `parts` behind each other. `N` is their number.
const fn joined<const N: usize>(parts: &[&[EntrySpec]]) -> [EntrySpec; N] {
    let mut out = [parts[0][0]; N];
    let (mut at, mut part) = (0, 0);
    while part < parts.len() {
        let rows = parts[part];
        let mut row = 0;
        while row < rows.len() {
            out[at] = rows[row];
            at += 1;
            row += 1;
        }
        part += 1;
    }
    assert!(at == N);
    out
}

// ---------------------------------------------------------------- surfaces

fn always(_: &EntryCase<'_>) -> bool {
    true
}

fn finished_method(form: &SurfaceShader) -> Option<&FinishedRenderMethod> {
    match form {
        SurfaceShader::Method(method) => Some(method.as_ref()),
        SurfaceShader::Material(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => None,
    }
}

fn finished_material(form: &SurfaceShader) -> Option<&FinishedMaterial> {
    match form {
        SurfaceShader::Material(material) => Some(material.as_ref()),
        SurfaceShader::Method(_) | SurfaceShader::Halo1(_) | SurfaceShader::Halo2(_) | SurfaceShader::Failed { .. } => None,
    }
}

/// The option a render method chose in `category`; `None` for a method without
/// it, or one with an option of another name.
fn chosen<O: RenderMethodOptionName>(form: &SurfaceShader, category: RenderMethodCategory) -> Option<O> {
    O::named(finished_method(form)?.option(category.name())?)
}

/// Whether a render method leaves out pixels by its alpha.
fn alpha_tested(form: &SurfaceShader) -> bool {
    let Some(option) = finished_method(form).and_then(|method| method.option(RenderMethodCategory::AlphaTest.name())) else { return false };
    !matches!(AlphaTestOption::named(option), Some(AlphaTestOption::None | AlphaTestOption::Off))
}

/// Whether a render method is of the decal family.
fn is_decal(form: &SurfaceShader) -> bool {
    finished_method(form).is_some_and(|method| method.decal.is_some())
}

/// Whether a decal draws over the lit scene.
fn after_lighting(form: &SurfaceShader) -> bool {
    finished_method(form).is_some_and(|method| method.decal == Some(DecalKind::PostLighting))
}

fn modulates_specular(form: &SurfaceShader) -> bool {
    chosen(form, RenderMethodCategory::Specular) == Some(DecalSpecular::Modulate)
}

fn modulates_bump(form: &SurfaceShader) -> bool {
    chosen(form, RenderMethodCategory::BumpMapping) == Some(DecalBumpMapping::Standard)
}

fn is_opaque(case: &EntryCase<'_>) -> bool {
    case.blend == AlphaBlendMode::Opaque
}

fn is_blended(case: &EntryCase<'_>) -> bool {
    !is_opaque(case)
}

/// An opaque surface that is no decal.
fn solid(case: &EntryCase<'_>) -> bool {
    is_opaque(case) && !is_decal(case.form)
}

/// A blended surface that is no decal.
fn see_through(case: &EntryCase<'_>) -> bool {
    is_blended(case) && !is_decal(case.form)
}

fn solid_with_holes(case: &EntryCase<'_>) -> bool {
    solid(case) && alpha_tested(case.form)
}

fn early_decal(case: &EntryCase<'_>) -> bool {
    is_decal(case.form) && !after_lighting(case.form)
}

fn late_decal(case: &EntryCase<'_>) -> bool {
    is_decal(case.form) && after_lighting(case.form)
}

fn is_painted(case: &EntryCase<'_>) -> bool {
    case.light == LightKind::PerVertex
}

/// Whether the light comes from a probe alone, as an object's or an unlit
/// structure part's does.
fn is_probe_lit(case: &EntryCase<'_>) -> bool {
    match case.light {
        LightKind::None | LightKind::Probe => true,
        LightKind::PerPixel | LightKind::PerVertex => false,
    }
}

/// Whether both faces of a surface are drawn. Reach's `render_mesh_part_default`
/// (0x14084BAB0) culls by the method's mode (0x1407F1090): none for foliage,
/// the back faces for all others, decals among them (Sapien 0x140B66B60). The
/// other games cull what a row's state says.
pub fn two_sided(family: ConstantFamily, form: &SurfaceShader) -> bool {
    match family {
        ConstantFamily::Reach => reach::is_foliage(form),
        ConstantFamily::Plain | ConstantFamily::Halo3 | ConstantFamily::Halo4 | ConstantFamily::Dx9 => false,
    }
}

// ------------------------------------------------------------------- forms

/// The reference the scenario decals of every game test bit 5 with: what drew
/// the pixel under them is an object or a decorator.
const DECAL_STENCIL_REFERENCE: u32 = 0x20;
/// The reference a decal on a model tests bit 7 with (Reach mode 31, Halo 4
/// mode 29): the pixel was drawn in a single pass.
const MARKING_STENCIL_REFERENCE: u32 = 0x80;

/// Everything about a row that depends on the surface it is made for.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryForm {
    /// The vertices as the game's source declares them.
    pub vertex: VertexType,
    /// The layout id of the meshes ([`mesh_layout`]).
    pub layout: VertexLayoutId,
    pub state: PassState,
    /// `false`: the depth of the vertex stage alone. The pass has no pixel
    /// stage, whatever the shader has.
    pub pixel: bool,
    /// The stencil reference that is the entry's own. `None`: the stage's. What
    /// a fade works out goes before both.
    pub stencil_reference: Option<u32>,
    /// A blend constant that never moves. `None`: the stage's, or in Halo 4 the
    /// material's fogged one.
    pub blend_constant: Option<[f64; 4]>,
}

impl EntryForm {
    /// The row `spec` for the surface `case` in `game`, whose rules are `rules`.
    pub fn of(game: GameId, rules: &Gen3Rules, spec: &EntrySpec, case: &EntryCase<'_>) -> Self {
        let mut state = (rules.states)(spec.state, halo4::blend_of_entry(spec.entry, case.form).unwrap_or(case.blend));
        if case.two_sided {
            state.cull = CullKey::NONE;
        }
        let stencil_reference = if is_scenario_decal(spec.state) {
            Some(DECAL_STENCIL_REFERENCE)
        } else {
            match game {
                GameId::HaloReach => reach::stencil_reference(spec.state),
                GameId::Halo4 | GameId::Halo2Amp if spec.entry == ALBEDO_DECAL => Some(MARKING_STENCIL_REFERENCE),
                GameId::Halo4 | GameId::Halo2Amp => {
                    let part = halo4::part_reference(game, spec, case.form);
                    if part.is_some() {
                        state.stencil = albedo_stencil();
                    }
                    part
                }
                GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
            }
        };
        Self {
            vertex: vertex_type(rules.family, spec, case.form),
            layout: mesh_layout(spec.layout, case.light, case.prt),
            state,
            pixel: has_pixel_stage(rules.family, spec.state, case.form),
            stencil_reference,
            blend_constant: (spec.state == StateRule::DecalSpecular { object: false }).then(|| specular_multiplier(case.form)),
        }
    }
}

fn is_scenario_decal(rule: StateRule) -> bool {
    matches!(
        rule,
        StateRule::Decal { object: false } | StateRule::DecalSpecular { object: false } | StateRule::DecalBump | StateRule::DecalLit { object: false }
    )
}

fn vertex_type(family: ConstantFamily, spec: &EntrySpec, form: &SurfaceShader) -> VertexType {
    if let ShaderEntry::Effect { vertex, .. } = spec.shader {
        return vertex;
    }
    if family == ConstantFamily::Halo4 && spec.scope == PassScope::Screen {
        return VertexType::Screen;
    }
    if is_scenario_decal(spec.state) {
        // Only a decal that bends the light needs the tangent frame (Ares
        // `decals.cpp:3264`).
        let framed = if family == ConstantFamily::Halo4 { halo4::needs_tangent_frame(form) } else { modulates_bump(form) };
        return if framed { VertexType::World } else { VertexType::FlatWorld };
    }
    if family == ConstantFamily::Halo4 && matches!(spec.state, StateRule::Water | StateRule::WaterDepth) {
        return VertexType::Water;
    }
    match spec.vertex {
        VertexKind::World => VertexType::World,
        VertexKind::Rigid => VertexType::Rigid,
        // The row names the vertex pass of a moving face itself.
        VertexKind::Skinned | VertexKind::SkinnedBlendshaped => VertexType::Skinned,
    }
}

fn has_pixel_stage(family: ConstantFamily, rule: StateRule, form: &SurfaceShader) -> bool {
    match rule {
        StateRule::PreAlbedo | StateRule::WaterDepth => false,
        // The pixel stage of a caster without holes writes nothing the shadow
        // map keeps. Halo 4's techniques leave it out themselves.
        StateRule::Shadow => family == ConstantFamily::Halo4 || alpha_tested(form),
        StateRule::Opaque
        | StateRule::Lit
        | StateRule::Blend
        | StateRule::StructureBlend
        | StateRule::Decal { .. }
        | StateRule::DecalSpecular { .. }
        | StateRule::DecalBump
        | StateRule::DecalLit { .. }
        | StateRule::Camouflage
        | StateRule::CamouflageOpaque
        | StateRule::CamouflageDepth
        | StateRule::Shield
        | StateRule::ShadowedTransparent
        | StateRule::AsDecal
        | StateRule::LightAdd
        | StateRule::Water
        | StateRule::Hologram
        | StateRule::HologramBlend
        | StateRule::Fringe
        | StateRule::Effect
        | StateRule::Stencil(_) => true,
    }
}

/// The blend constant of a decal that modulates the specular mask: its
/// `specular_multiplier` as a byte (`real_alpha_to_pixel32`, halo3.dll
/// 0x1803ED1F0).
fn specular_multiplier(form: &SurfaceShader) -> [f64; 4] {
    let multiplier = finished_method(form).and_then(|method| method.parameter("specular_multiplier")).map_or(1.0, |parameter| match &parameter.value {
        Gen3Value::Floats(values) => values[0],
        Gen3Value::Integer(value) => *value as f32,
        Gen3Value::FloatArray(rows) => rows.first().map_or(1.0, |row| row[0]),
    });
    alpha_as_byte(multiplier)
}

fn alpha_as_byte(alpha: f32) -> [f64; 4] {
    [f64::from((alpha.clamp(0.0, 1.0) * 255.0) as u8) / 255.0; 4]
}

// ------------------------------------------------------------------ states

const RGBA: u8 = wgpu::ColorWrites::ALL.bits() as u8;
const RGB: u8 = wgpu::ColorWrites::COLOR.bits() as u8;

/// `_z_buffer_mode_decals`' pull toward the eye, in steps of the reversed float
/// depth: about 0.1% of the distance. The games' -0.000005 is of a fixed
/// 24-bit range and has no equal here. The engines cut a decal out of the
/// surface under it, but the pieces are not in its plane to the last bit: 100
/// steps still left most of them hidden, 8,192 show them.
pub const DECAL_FLOAT_BIAS: i32 = 8192;

/// The decals' bias; the slope is the games' -0.5, turned for the reversed
/// depth.
fn decal_bias() -> DepthBiasKey {
    DepthBiasKey::new(DECAL_FLOAT_BIAS, 0.5)
}

fn blend_factors(src_factor: wgpu::BlendFactor, dst_factor: wgpu::BlendFactor) -> wgpu::BlendComponent {
    wgpu::BlendComponent { src_factor, dst_factor, operation: wgpu::BlendOperation::Add }
}

/// Color and alpha of a surface's blend mode as `set_alpha_blend_mode` sets
/// them; `None` draws without a blend. Halo 4 maps its own modes onto these
/// first ([`halo4::surface_blend`]).
pub(crate) fn blend_state(blend: AlphaBlendMode) -> Option<wgpu::BlendState> {
    use wgpu::BlendFactor as F;
    let (color, alpha) = match blend {
        AlphaBlendMode::Opaque
        | AlphaBlendMode::MotionBlurStatic
        | AlphaBlendMode::MotionBlurInhibit
        | AlphaBlendMode::ApplyShadowIntoShadowMask
        | AlphaBlendMode::AlphaBlendConstant
        | AlphaBlendMode::OverdrawApply
        | AlphaBlendMode::WetScreenEffect
        | AlphaBlendMode::Minimum
        | AlphaBlendMode::RevSubtract
        | AlphaBlendMode::ForgeLightmap
        | AlphaBlendMode::ForgeLightmapInv
        | AlphaBlendMode::ReplaceAllChannels
        | AlphaBlendMode::AlphaBlendMax
        | AlphaBlendMode::OpaqueAlphaBlend
        | AlphaBlendMode::AlphaBlendAdditiveTransparent => return None,
        AlphaBlendMode::Additive => (blend_factors(F::One, F::One), blend_factors(F::One, F::One)),
        AlphaBlendMode::Multiply => (blend_factors(F::Dst, F::Zero), blend_factors(F::DstAlpha, F::Zero)),
        AlphaBlendMode::AlphaBlend => (blend_factors(F::SrcAlpha, F::OneMinusSrcAlpha), blend_factors(F::SrcAlpha, F::OneMinusSrcAlpha)),
        AlphaBlendMode::InvAlphaBlend => (blend_factors(F::OneMinusSrcAlpha, F::SrcAlpha), blend_factors(F::OneMinusSrcAlpha, F::SrcAlpha)),
        AlphaBlendMode::DoubleMultiply => (blend_factors(F::Dst, F::Src), blend_factors(F::DstAlpha, F::SrcAlpha)),
        AlphaBlendMode::PreMultipliedAlpha | AlphaBlendMode::MultiplyAdd => {
            (blend_factors(F::One, F::OneMinusSrcAlpha), blend_factors(F::One, F::OneMinusSrcAlpha))
        }
        AlphaBlendMode::Maximum => {
            let larger = wgpu::BlendComponent { operation: wgpu::BlendOperation::Max, ..blend_factors(F::One, F::One) };
            (larger, larger)
        }
        AlphaBlendMode::AddSrcTimesDstAlpha => (blend_factors(F::DstAlpha, F::One), blend_factors(F::DstAlpha, F::One)),
        AlphaBlendMode::AddSrcTimesSrcAlpha | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha => {
            (blend_factors(F::SrcAlpha, F::One), blend_factors(F::SrcAlpha, F::One))
        }
    };
    Some(wgpu::BlendState { color, alpha })
}

/// Whether a mode only adds light. Such a surface leaves the target's alpha
/// alone.
fn adds_light(blend: AlphaBlendMode) -> bool {
    matches!(
        blend,
        AlphaBlendMode::Additive
            | AlphaBlendMode::Maximum
            | AlphaBlendMode::AddSrcTimesDstAlpha
            | AlphaBlendMode::AddSrcTimesSrcAlpha
            | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha
    )
}

/// A surface under its own blend mode: opaque with its depth written, or
/// blended over what is there.
fn surface(blend: AlphaBlendMode) -> PassState {
    if blend == AlphaBlendMode::Opaque {
        return PassState::opaque();
    }
    let mask = if adds_light(blend) { RGB } else { RGBA };
    over(BlendKey::new(blend_state(blend)), [mask; 4])
}

/// Blended on every target over what is there: depth tested, not written, back
/// faces culled.
fn over(blend: BlendKey, write_mask: [u8; 4]) -> PassState {
    PassState { cull: CullKey::BACK, write_mask, ..PassState::blended(blend) }
}

/// An opaque surface's light over its albedo.
fn lit() -> PassState {
    PassState { depth_write: false, ..PassState::opaque() }
}

/// An object under camouflage over the finished picture.
pub(crate) fn camouflage() -> PassState {
    over(BlendKey::new(blend_state(AlphaBlendMode::AlphaBlend)), [RGBA; 4])
}

/// A decal that lies on a model or a structure part, over that part's albedo.
fn part_decal(blend: AlphaBlendMode, albedo_mask: u8) -> PassState {
    PassState {
        blend: [BlendKey::new(blend_state(blend)), BlendKey::NONE, BlendKey::NONE, BlendKey::NONE],
        cull: CullKey::BACK,
        bias: decal_bias(),
        write_mask: [albedo_mask, 0, 0, 0],
        ..PassState::default()
    }
}

/// A scenario decal: pulled toward the eye, tested against the depth, both
/// faces, only where `stencil` lets it.
fn scenario_decal(blend: [BlendKey; 4], stencil: StencilKey, write_mask: [u8; 4]) -> PassState {
    PassState { blend, stencil, cull: CullKey::NONE, bias: decal_bias(), write_mask, ..PassState::default() }
}

/// The four draws of a scenario decal in Halo 3, ODST and Reach. `None`: the
/// rule is none of them.
fn scenario_decal_state(rule: StateRule, blend: AlphaBlendMode, stencil: StencilKey) -> Option<PassState> {
    let own = blend_state(blend);
    Some(match rule {
        StateRule::Decal { object: false } => scenario_decal([BlendKey::new(own); 4], stencil, [RGB, 0, 0, 0]),
        // The alpha goes toward the decal's by the blend constant
        // (`rasterizer_states.cpp:609`, `to_constant`).
        StateRule::DecalSpecular { object: false } => {
            let modulated = wgpu::BlendState {
                color: own.map_or(wgpu::BlendComponent::REPLACE, |own| own.color),
                alpha: blend_factors(wgpu::BlendFactor::Constant, wgpu::BlendFactor::OneMinusSrcAlpha),
            };
            let key = BlendKey::new(own);
            scenario_decal([BlendKey::new(Some(modulated)), key, key, key], stencil, [RGBA, 0, 0, 0])
        }
        StateRule::DecalBump => {
            let normal = BlendKey::new(blend_state(AlphaBlendMode::AlphaBlend));
            scenario_decal([BlendKey::NONE, normal, BlendKey::NONE, BlendKey::NONE], stencil, [0, RGBA, 0, 0])
        }
        StateRule::DecalLit { object: false } => scenario_decal([BlendKey::new(own); 4], stencil, [RGB; 4]),
        StateRule::Opaque
        | StateRule::Lit
        | StateRule::Blend
        | StateRule::StructureBlend
        | StateRule::Decal { object: true }
        | StateRule::DecalSpecular { object: true }
        | StateRule::DecalLit { object: true }
        | StateRule::PreAlbedo
        | StateRule::Camouflage
        | StateRule::CamouflageOpaque
        | StateRule::CamouflageDepth
        | StateRule::Shield
        | StateRule::Shadow
        | StateRule::ShadowedTransparent
        | StateRule::AsDecal
        | StateRule::LightAdd
        | StateRule::Water
        | StateRule::WaterDepth
        | StateRule::Hologram
        | StateRule::HologramBlend
        | StateRule::Fringe
        | StateRule::Effect
        | StateRule::Stencil(_) => return None,
    })
}
