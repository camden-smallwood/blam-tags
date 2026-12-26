//! What Halo 4 and Halo 2 Anniversary draw a surface with: techniques of a
//! material's shader, chosen by its blend mode, its `Transparent Shadow
//! Policy`, its passes and, on objects, the kind of shader it is.

use blam_shade::engine_constants::ConstantFamily;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;
use blam_tags::game::GameId;
use blam_tags::material::{TransparentShadowPolicy, shader_flags};
use blam_tags::render_method::{AlphaBlendMode, GlobalSortLayer};

use super::halo3::NO_CAMOUFLAGE;
use super::{
    ALBEDO, ALBEDO_AS_DECAL, ALBEDO_DECAL, CAMO, CAMO_DEPTH, ChangeColorRule, DECAL_ALBEDO_ENTRY, DECAL_LIT_ENTRY, EntryCase, EntrySpec, ExposureForm,
    FRINGE, FogRule, GameMeshes, HOLOGRAM_BLEND, HOLOGRAM_OPAQUE, HOLOGRAM_POST_BLOOM, LIT, LodBiasRule, MeshLayout, RGB, RGBA,
    SHADOWED_TRANSPARENT, SPOTLIGHT, ShaderEntry, StateRule, VOLUME_FOG_DEPTH, VOLUME_FOG_STENCIL, WATER, WATER_DEPTH,
    WATER_DEPTH_RIPPLES, WATER_RIPPLES, always,
    blend_factors, blend_state, camouflage, finished_material, for_a_light, joined, lit, over, scenario_decal, surface, technique,
};
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_stencil_modes::{ALBEDO_STENCIL_REFERENCE, DECORATOR_STENCIL_REFERENCE, StencilMode, albedo_stencil};
use crate::render::render_shadow_pass::SHADOW_GENERATE;
use crate::render::render_structure::LightKind;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{EntryName, VertexKind};

const MESHES: GameMeshes = GameMeshes { level: MeshLayout::Halo4World, object: MeshLayout::Halo4Skinned };

const fn object(entry: EntryName, shader: ShaderEntry, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
    MESHES.row(entry, shader, VertexKind::Skinned, when, state)
}

// ---------------------------------------------------------------- surfaces

/// The mode a surface draws with (`set_alpha_blend_mode`, X360 0x82BCCEC8).
/// `opaque_alpha_blend` is opaque (`GetIsOpaque`, 0x82A9EA18), and so are the
/// modes of screens and shadow masks, which no surface's material has. The
/// larger alpha of `alpha_blend_max` is read as coverage alone; a hologram's
/// own state has it.
pub(super) fn surface_blend(mode: AlphaBlendMode) -> AlphaBlendMode {
    match mode {
        AlphaBlendMode::Additive | AlphaBlendMode::AlphaBlendAdditiveTransparent => AlphaBlendMode::Additive,
        AlphaBlendMode::AlphaBlend | AlphaBlendMode::AlphaBlendConstant | AlphaBlendMode::AlphaBlendMax => AlphaBlendMode::AlphaBlend,
        AlphaBlendMode::Multiply
        | AlphaBlendMode::DoubleMultiply
        | AlphaBlendMode::PreMultipliedAlpha
        | AlphaBlendMode::Maximum
        | AlphaBlendMode::MultiplyAdd
        | AlphaBlendMode::AddSrcTimesDstAlpha
        | AlphaBlendMode::AddSrcTimesSrcAlpha
        | AlphaBlendMode::InvAlphaBlend
        | AlphaBlendMode::MotionBlurStatic
        | AlphaBlendMode::MotionBlurInhibit
        | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha => mode,
        AlphaBlendMode::Opaque
        | AlphaBlendMode::OpaqueAlphaBlend
        | AlphaBlendMode::ApplyShadowIntoShadowMask
        | AlphaBlendMode::OverdrawApply
        | AlphaBlendMode::WetScreenEffect
        | AlphaBlendMode::Minimum
        | AlphaBlendMode::RevSubtract
        | AlphaBlendMode::ForgeLightmap
        | AlphaBlendMode::ForgeLightmapInv
        | AlphaBlendMode::ReplaceAllChannels => AlphaBlendMode::Opaque,
    }
}

/// The blend mode the game sets for an entry whatever the material says
/// (`handle_object_part`, X360 0x83B2EB80; the soft edge
/// `material_submit_volatile_per_shader`, 0x83B08008). `None`: that of the
/// surface.
pub fn blend_of_entry(entry: EntryName, form: &SurfaceShader) -> Option<AlphaBlendMode> {
    if entry == FRINGE {
        Some(AlphaBlendMode::AlphaBlend)
    } else if entry == HOLOGRAM_OPAQUE {
        Some(AlphaBlendMode::Opaque)
    } else if entry == HOLOGRAM_BLEND {
        Some(AlphaBlendMode::AlphaBlendMax)
    } else if entry == HOLOGRAM_POST_BLOOM {
        finished_material(form).map(|material| material.material.alpha_blend_mode)
    } else {
        None
    }
}

fn is_opaque(case: &EntryCase<'_>) -> bool {
    surface_blend(case.blend) == AlphaBlendMode::Opaque
}

/// Opaque and drawn by the albedo pass alone: every other pass refuses such a
/// material, the shadow pass too (`part_is_renderable_for_pass`, Halo 4 Sapien
/// 0x140C28C40, H2A 0x140C27DD0).
fn draws_albedo_only(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.submit.draws_albedo_only())
}

/// Opaque with the fog off. As an object or an instance it draws among the
/// transparents, after the screen's fog, which so never reaches it
/// (`render_object_mesh_parts`, X360 0x82A9EC88; `render_instance_part`,
/// 0x82AA0290).
fn is_opaque_without_fog(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.submit.draws_opaque_among_transparents())
}

fn is_hologram(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.submit.is_hologram())
}

fn is_decal_shader(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.shader_flags & shader_flags::IS_DECAL != 0)
}

fn is_volume_fog(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.shader_flags & shader_flags::IS_VOLUME_FOG != 0)
}

/// Whether a scenario decal's vertices need their tangent frame: its material
/// has a second bitmap (`c_decal_definition::postprocess_block_proc`, X360
/// 0x831D1DF8).
pub(super) fn needs_tangent_frame(form: &SurfaceShader) -> bool {
    finished_material(form).is_some_and(|material| material.submit.textures().len() > 1)
}

// --------------------------------------------------------------- structure

/// Clusters and instances by the kind of their light. Where the lightmap says
/// more of it than the kind, [`structure_entries`] has the list.
///
/// - What has no lightmap draws `static_probe` under the default lighting (S
///   0x140968745), and so does a shader without the technique of its light.
/// - A cluster's part goes by its blend mode alone, an instance's by the fog
///   too.
/// - A part of a volume fog shader draws in the two passes of the fog and in no
///   other; only an instance's is asked for them (`render_instance_part`, M
///   0x14088D060), so a cluster's never draws.
/// - The shader's decal and hologram flags count on objects only.
/// - Every caster draws its own `shadow_generate`, as an object's does
///   ([`H4_OBJECT`]).
pub static H4_STRUCTURE: &[EntrySpec] = &STRUCTURE;

const STRUCTURE: [EntrySpec; 20] = joined(&[&structure::<false>(), &structure::<true>(), &VOLUME_FOG]);

/// Passes 14 and 15 of a fog volume, entries 28 and 29 (M 0x14088E400).
const VOLUME_FOG: [EntrySpec; 2] = [
    part::<true>(VOLUME_FOG_STENCIL, "volume_fog_stencil", is_volume_fog, StateRule::Stencil(VOLUME_FOG_STENCIL_MODE)),
    part::<true>(VOLUME_FOG_DEPTH, "volume_fog_depth", is_volume_fog, StateRule::Stencil(VOLUME_FOG_DEPTH_MODE)),
];

/// The list for a structure part whose light has an entry of its own
/// (`halo4_instance_lighting`, M 0x14088ECB0): a light that moves over the
/// baked one, occlusion alone, and what refines them. The kind of light stays
/// the one of its coordinates; a blended part goes by it.
pub fn structure_entries(entry: Halo4Entry) -> &'static [EntrySpec] {
    match entry {
        Halo4Entry::VertexColorLighting | Halo4Entry::StaticPerPixel | Halo4Entry::StaticPerVertex | Halo4Entry::StaticProbe => H4_STRUCTURE,
        Halo4Entry::StaticPerPixelHybridRefinement => HYBRID_REFINEMENT,
        Halo4Entry::StaticPerPixelAnalytic => ANALYTIC,
        Halo4Entry::StaticPerPixelAnalyticHybridRefinement => ANALYTIC_HYBRID_REFINEMENT,
        Halo4Entry::StaticPerPixelFloatingShadow => FLOATING_SHADOW,
        Halo4Entry::StaticPerPixelFloatingShadowSimple => FLOATING_SHADOW_SIMPLE,
        Halo4Entry::StaticPerPixelSimple => SIMPLE,
        Halo4Entry::StaticPerPixelAo => PER_PIXEL_OCCLUSION,
        Halo4Entry::StaticPerVertexAo => PER_VERTEX_OCCLUSION,
    }
}

static HYBRID_REFINEMENT: &[EntrySpec] = &structure_lit_by("static_per_pixel_hybrid_refinement");
static ANALYTIC: &[EntrySpec] = &structure_lit_by("static_per_pixel_analytic");
static ANALYTIC_HYBRID_REFINEMENT: &[EntrySpec] = &structure_lit_by("static_per_pixel_analytic_hybrid_refinement");
static FLOATING_SHADOW: &[EntrySpec] = &structure_lit_by("static_per_pixel_floating_shadow");
static FLOATING_SHADOW_SIMPLE: &[EntrySpec] = &structure_lit_by("static_per_pixel_floating_shadow_simple");
static SIMPLE: &[EntrySpec] = &structure_lit_by("static_per_pixel_simple");
static PER_PIXEL_OCCLUSION: &[EntrySpec] = &structure_lit_by("static_per_pixel_ao");
static PER_VERTEX_OCCLUSION: &[EntrySpec] = &structure_lit_by("static_per_vertex_ao");

/// [`H4_STRUCTURE`] with `lit`, or `static_probe`, before every other lit
/// entry.
const fn structure_lit_by(lit: &'static str) -> [EntrySpec; 24] {
    joined(&[
        &[
            part::<false>(LIT, lit, two_pass::<false>, StateRule::Lit),
            part::<false>(LIT, "static_probe", two_pass::<false>, StateRule::Lit),
            part::<true>(LIT, lit, two_pass::<true>, StateRule::Lit),
            part::<true>(LIT, "static_probe", two_pass::<true>, StateRule::Lit),
        ],
        &STRUCTURE,
    ])
}

/// The rows of a cluster's part, or of an instance's.
const fn structure<const INSTANCE: bool>() -> [EntrySpec; 9] {
    [
        part::<INSTANCE>(ALBEDO, "albedo", draws_albedo::<INSTANCE>, StateRule::Opaque),
        part::<INSTANCE>(LIT, "static_per_pixel", two_pass_per_pixel::<INSTANCE>, StateRule::Lit),
        part::<INSTANCE>(LIT, "static_per_vertex", two_pass_per_vertex::<INSTANCE>, StateRule::Lit),
        part::<INSTANCE>(LIT, "static_probe", two_pass::<INSTANCE>, StateRule::Lit),
        part::<INSTANCE>(TRANSPARENT_ENTRY, "single_pass_per_pixel", sorted_per_pixel::<INSTANCE>, StateRule::Blend),
        part::<INSTANCE>(TRANSPARENT_ENTRY, "single_pass_per_vertex", sorted_per_vertex::<INSTANCE>, StateRule::Blend),
        part::<INSTANCE>(TRANSPARENT_ENTRY, "single_pass_single_probe", sorted::<INSTANCE>, StateRule::Blend),
        part::<INSTANCE>(SHADOW_GENERATE, "shadow_generate", casts, StateRule::Shadow),
        for_a_light(part::<INSTANCE>(SPOTLIGHT, "midnight_spotlight", two_pass::<INSTANCE>, StateRule::LightAdd)),
    ]
}

const fn part<const INSTANCE: bool>(entry: EntryName, name: &'static str, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
    let vertex = if INSTANCE { VertexKind::Rigid } else { VertexKind::World };
    MESHES.row(entry, technique(name), vertex, when, state)
}

/// Whether a part draws among the transparents.
fn sorted<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    !is_volume_fog(case) && (!is_opaque(case) || (INSTANCE && is_opaque_without_fog(case)))
}

fn sorted_per_pixel<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    sorted::<INSTANCE>(case) && case.light == LightKind::PerPixel
}

fn sorted_per_vertex<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    sorted::<INSTANCE>(case) && case.light == LightKind::PerVertex
}

fn draws_albedo<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    !is_volume_fog(case) && !sorted::<INSTANCE>(case)
}

/// Whether a structure's part is drawn into a light's shadow map.
fn casts(case: &EntryCase<'_>) -> bool {
    !is_volume_fog(case) && is_opaque(case) && !draws_albedo_only(case)
}

/// Whether a part is lit in a pass after its albedo.
fn two_pass<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    draws_albedo::<INSTANCE>(case) && !draws_albedo_only(case)
}

fn two_pass_per_pixel<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    two_pass::<INSTANCE>(case) && case.light == LightKind::PerPixel
}

fn two_pass_per_vertex<const INSTANCE: bool>(case: &EntryCase<'_>) -> bool {
    two_pass::<INSTANCE>(case) && case.light == LightKind::PerVertex
}

// ----------------------------------------------------------------- objects

/// Objects and skies, in levels and in previews. The shader's flags come before
/// everything else:
///
/// - A **hologram** draws in `RenderHolograms` alone (`handle_object_part`,
///   Halo 4 Sapien 0x140C7D150, 0x140C891A0; X360 0x829B63C8, 0x83B2EB80). One
///   of the last sort layer has pass 3 alone, any other pass 0, and a blended
///   one pass 2 over it.
/// - A **decal** is a painted marking and draws in `render_albedo_decals`
///   alone, whatever its material says of the lighting.
/// - Any other goes by its blend mode, its passes and its fog. The soft edge of
///   an `opaque_alpha_blend` surface, which the opaque draw clips away, is its
///   own row ([`FRINGE`]; Sapien 0x140C28130).
///
/// Only instances have fog volumes: a part of such a shader draws nowhere here.
///
/// Every caster draws its own `shadow_generate` (MCC 0x140896780: pass 3,
/// entry 13 by 0x1408CE100).
pub static H4_OBJECT: &[EntrySpec] = &OBJECT;

const OBJECT: [EntrySpec; 14] = [
    object(ALBEDO, technique("albedo"), object_draws_albedo, StateRule::Opaque),
    object(LIT, technique("static_probe"), object_two_pass, StateRule::Lit),
    // Lit whole, and so with its depth.
    object(LIT, technique("single_pass_single_probe"), object_two_pass, StateRule::Blend),
    object(TRANSPARENT_ENTRY, technique("single_pass_single_probe"), object_sorted, StateRule::Blend),
    object(TRANSPARENT_ENTRY, technique("albedo"), object_blended, StateRule::Blend),
    object(FRINGE, technique("single_pass_single_probe"), has_a_soft_edge, StateRule::Fringe),
    object(ALBEDO_DECAL, technique("_default"), is_marking, StateRule::Decal { object: true }),
    object(HOLOGRAM_OPAQUE, technique("single_pass_single_probe"), hologram_opaque, StateRule::Hologram),
    object(HOLOGRAM_BLEND, technique("single_pass_single_probe"), hologram_blend, StateRule::HologramBlend),
    object(HOLOGRAM_POST_BLOOM, technique("single_pass_single_probe"), hologram_post_bloom, StateRule::Blend),
    object(SHADOW_GENERATE, technique("shadow_generate"), object_casts, StateRule::Shadow),
    for_a_light(object(SPOTLIGHT, technique("midnight_spotlight"), object_two_pass, StateRule::LightAdd)),
    CAMOUFLAGED,
    CAMOUFLAGED_DEPTH,
];

static OBJECT_WITH_UV: &[EntrySpec] = &object_uv(OBJECT);
const PIXEL_AO: [EntrySpec; 15] = joined(&[&[object(LIT, technique("static_per_pixel_ao"), object_two_pass, StateRule::Lit)], &OBJECT]);
const VERTEX_AO: [EntrySpec; 15] = joined(&[&[object(LIT, technique("static_per_vertex_ao"), object_two_pass, StateRule::Lit)], &OBJECT]);
static OBJECT_PIXEL_AO: &[EntrySpec] = &object_uv(PIXEL_AO);
static OBJECT_VERTEX_AO: &[EntrySpec] = &VERTEX_AO;

static FACE: &[EntrySpec] = &with_moving_face::<14, 28>(OBJECT);
static FACE_WITH_UV: &[EntrySpec] = &with_moving_face::<14, 28>(object_uv(OBJECT));
static FACE_PIXEL_AO: &[EntrySpec] = &with_moving_face::<15, 30>(object_uv(PIXEL_AO));
static FACE_VERTEX_AO: &[EntrySpec] = &with_moving_face::<15, 30>(VERTEX_AO);

/// MCC H4 0x140C2A7F0 / H2A 0x140C29980: only static lighting keeps the AO
/// entry. The sorted and shadowed transparent passes map it to their
/// single-probe variants. All passes use the same layout for the mesh.
///
/// `moves`: the mesh is a face that an animation can move. It has every row
/// twice ([`with_moving_face`]).
pub(crate) fn object_entries(ao: Option<Halo4Entry>, uv: bool, moves: bool) -> &'static [EntrySpec] {
    match (ao, moves) {
        (Some(Halo4Entry::StaticPerPixelAo), false) => OBJECT_PIXEL_AO,
        (Some(Halo4Entry::StaticPerPixelAo), true) => FACE_PIXEL_AO,
        (Some(Halo4Entry::StaticPerVertexAo), false) => OBJECT_VERTEX_AO,
        (Some(Halo4Entry::StaticPerVertexAo), true) => FACE_VERTEX_AO,
        (_, false) if uv => OBJECT_WITH_UV,
        (_, true) if uv => FACE_WITH_UV,
        (_, false) => H4_OBJECT,
        (_, true) => FACE,
    }
}

/// The vertex pass that every technique has for a skinned mesh whose shapes the
/// game has worked out for the frame (vertex type 36, Halo 4 Sapien
/// 0x140C7A060).
const BLENDSHAPED: &str = "skinned_blendshaped";

/// `rows`, and behind them each row of a skinned mesh again for the frames in
/// which its face moves. The game takes the other vertex type for whatever
/// entry it draws, so no row may be left out: the light finds the depth of the
/// albedo. `M` is `N` and the number of those rows.
const fn with_moving_face<const N: usize, const M: usize>(rows: [EntrySpec; N]) -> [EntrySpec; M] {
    let mut out = [rows[0]; M];
    let (mut from, mut at) = (0, N);
    while from < N {
        let row = rows[from];
        out[from] = row;
        if matches!(row.vertex, VertexKind::Skinned) {
            let ShaderEntry::Technique { name, vertex_from: None } = row.shader else { panic!("a row of an object has its own technique") };
            let with_uv = row.layout.0 == MeshLayout::Halo4SkinnedLightmap.id().0;
            let layout = if with_uv { MeshLayout::Halo4BlendshapedLightmap } else { MeshLayout::Halo4Blendshaped };
            out[at] = EntrySpec {
                shader: ShaderEntry::Technique { name, vertex_from: Some(BLENDSHAPED) },
                vertex: VertexKind::SkinnedBlendshaped,
                layout: layout.id(),
                ..row
            };
            at += 1;
        }
        from += 1;
    }
    assert!(at == M);
    out
}

const fn object_uv<const N: usize>(mut rows: [EntrySpec; N]) -> [EntrySpec; N] {
    let mut index = 0;
    while index < N {
        if matches!(rows[index].vertex, VertexKind::Skinned) {
            rows[index].layout = MeshLayout::Halo4SkinnedLightmap.id();
        }
        index += 1;
    }
    rows
}

/// `render_object_callback` (MCC 0x140914160) asks for `active_camo` on the
/// object's surfaces. Decal markings and fog volumes have dedicated passes.
const CAMOUFLAGED: EntrySpec = object(CAMO, technique("active_camo"), takes_camouflage, StateRule::Camouflage);
const CAMOUFLAGED_DEPTH: EntrySpec = object(CAMO_DEPTH, technique("active_camo"), takes_camouflage, StateRule::CamouflageDepth);

fn takes_camouflage(case: &EntryCase<'_>) -> bool {
    !is_decal_shader(case) && !is_volume_fog(case)
}

fn is_plain(case: &EntryCase<'_>) -> bool {
    !is_hologram(case) && !is_decal_shader(case) && !is_volume_fog(case)
}

fn object_draws_albedo(case: &EntryCase<'_>) -> bool {
    is_plain(case) && is_opaque(case) && !is_opaque_without_fog(case)
}

fn object_two_pass(case: &EntryCase<'_>) -> bool {
    object_draws_albedo(case) && !draws_albedo_only(case)
}

fn object_blended(case: &EntryCase<'_>) -> bool {
    is_plain(case) && !is_opaque(case)
}

fn object_sorted(case: &EntryCase<'_>) -> bool {
    object_blended(case) || (is_plain(case) && is_opaque_without_fog(case))
}

fn object_casts(case: &EntryCase<'_>) -> bool {
    is_plain(case) && is_opaque(case) && !draws_albedo_only(case)
}

fn has_a_soft_edge(case: &EntryCase<'_>) -> bool {
    object_two_pass(case) && case.blend == AlphaBlendMode::OpaqueAlphaBlend
}

fn is_marking(case: &EntryCase<'_>) -> bool {
    is_decal_shader(case) && !is_hologram(case)
}

/// Whether a hologram draws in pass 3, after the bloom.
fn is_last_layer(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.material.sort_layer == GlobalSortLayer::PostPass)
}

/// Whether a hologram has a blend of its own, without which passes 2 and 3
/// leave it out.
fn hologram_blends(case: &EntryCase<'_>) -> bool {
    finished_material(case.form).is_some_and(|material| material.submit.hologram_blend().is_some())
}

fn hologram_opaque(case: &EntryCase<'_>) -> bool {
    is_hologram(case) && !is_last_layer(case)
}

fn hologram_blend(case: &EntryCase<'_>) -> bool {
    hologram_opaque(case) && hologram_blends(case) && finished_material(case.form).is_some_and(|material| material.submit.is_blended_hologram())
}

fn hologram_post_bloom(case: &EntryCase<'_>) -> bool {
    is_hologram(case) && is_last_layer(case) && hologram_blends(case)
}

// ------------------------------------------------- queues that shadows fall on

/// The see-through parts of instances and objects that a material's
/// `Transparent Shadow Policy` takes out of the sorted transparents. The policy
/// alone decides (instances M 0x140897800, objects M 0x1408F1B90); a shader
/// without the technique then draws nothing (M 0x1408CA2E0).
///
/// - `render as decal (cheap)`: pass 21, entry 24, before the lights
///   (`render_transparent_instance_mesh_part_as_decal`, M 0x140899070).
/// - `render with material (expensive)`: pass 20, entries 31 to 33 by the light
///   (`select_mesh_entry_point_for_pass`, M 0x1408CB840), under the shadow
///   mask.
///
/// An object's part has its camouflage here too.
pub static H4_SHADOW_POLICY: &[EntrySpec] = &SHADOW_POLICY;
const SHADOW_POLICY: [EntrySpec; 10] =
    joined(&[&shadow_policy(VertexKind::Rigid), &shadow_policy(VertexKind::Skinned), &[CAMOUFLAGED, CAMOUFLAGED_DEPTH]]);
static OBJECT_SHADOW_POLICY_WITH_UV: &[EntrySpec] = &object_uv(SHADOW_POLICY);
static FACE_SHADOW_POLICY: &[EntrySpec] = &with_moving_face::<10, 16>(SHADOW_POLICY);
static FACE_SHADOW_POLICY_WITH_UV: &[EntrySpec] = &with_moving_face::<10, 16>(object_uv(SHADOW_POLICY));

/// `moves` as in [`object_entries`].
pub(crate) fn object_shadow_policy(uv: bool, moves: bool) -> &'static [EntrySpec] {
    match (uv, moves) {
        (false, false) => H4_SHADOW_POLICY,
        (true, false) => OBJECT_SHADOW_POLICY_WITH_UV,
        (false, true) => FACE_SHADOW_POLICY,
        (true, true) => FACE_SHADOW_POLICY_WITH_UV,
    }
}

const fn shadow_policy(vertex: VertexKind) -> [EntrySpec; 4] {
    [
        MESHES.row(ALBEDO_AS_DECAL, technique("single_pass_as_decal"), vertex, renders_as_decal, StateRule::AsDecal),
        MESHES.row(SHADOWED_TRANSPARENT, technique("single_pass_shadowed_no_fog_per_pixel"), vertex, shadowed_per_pixel, StateRule::ShadowedTransparent),
        MESHES.row(SHADOWED_TRANSPARENT, technique("single_pass_shadowed_no_fog_per_vertex"), vertex, shadowed_per_vertex, StateRule::ShadowedTransparent),
        MESHES.row(SHADOWED_TRANSPARENT, technique("single_pass_shadowed_no_fog_single_probe"), vertex, shadowed_by_probe, StateRule::ShadowedTransparent),
    ]
}

fn has_policy(case: &EntryCase<'_>, policy: TransparentShadowPolicy) -> bool {
    finished_material(case.form).is_some_and(|material| material.material.transparent_shadow_policy == policy)
}

fn renders_as_decal(case: &EntryCase<'_>) -> bool {
    has_policy(case, TransparentShadowPolicy::RenderAsDecal)
}

fn shadowed_per_pixel(case: &EntryCase<'_>) -> bool {
    has_policy(case, TransparentShadowPolicy::RenderWithMaterial) && case.light == LightKind::PerPixel
}

fn shadowed_per_vertex(case: &EntryCase<'_>) -> bool {
    has_policy(case, TransparentShadowPolicy::RenderWithMaterial) && case.light == LightKind::PerVertex
}

fn shadowed_by_probe(case: &EntryCase<'_>) -> bool {
    has_policy(case, TransparentShadowPolicy::RenderWithMaterial) && super::is_probe_lit(case)
}

// ------------------------------------------------------ decals, water, effects

/// Scenario decals (`DecalManager::RenderDecals`, M 0x14025EC50): over the
/// albedo and the normal, or once over the lit scene. The decal's definition
/// says which (`render in transparents pass`, M 0x14025E860), not its material,
/// so every material has both.
pub static H4_DECAL: &[EntrySpec] = &[
    part::<false>(DECAL_ALBEDO_ENTRY, "_default", always, StateRule::Decal { object: false }),
    part::<false>(DECAL_LIT_ENTRY, "_default", always, StateRule::DecalLit { object: false }),
];

/// Halo 4's water: entry point 2 of its shaders, whose techniques have no
/// names: the tessellation's vertex and compute stages at 0 and 1, which the
/// engine's own shader 239 runs in their place, then the
/// water refractive, blended, and both again with ripples. Sapien 0x140C41FF0
/// asks for `2 + 2 * interactive`, interactive only for 10 seconds after a
/// ripple (0x140C421B0). The corners come from the buffer that the tessellation
/// fills.
pub static H4_WATER: &[EntrySpec] = &water("2");

/// [`H4_WATER`] in a level whose effects make ripples.
pub static H4_WATER_WITH_RIPPLES: &[EntrySpec] = &{
    let ([color, depth], ripples) = (water("2"), technique("4"));
    [color, depth, from_a_buffer(WATER_RIPPLES, ripples, StateRule::Water), from_a_buffer(WATER_DEPTH_RIPPLES, ripples, StateRule::WaterDepth)]
};

/// Halo 2 Anniversary's: always entry point 2 (Sapien 0x140C414E0), which its
/// shaders name. No material shader of its kit has the flag `is_water`: its
/// levels draw their water as ordinary surfaces.
pub static H2A_WATER: &[EntrySpec] = &water("static_per_pixel");

const fn water(name: &'static str) -> [EntrySpec; 2] {
    [from_a_buffer(WATER, technique(name), StateRule::Water), from_a_buffer(WATER_DEPTH, technique(name), StateRule::WaterDepth)]
}

/// The entry point particle materials answer.
pub const PARTICLE_ENTRY: EntryName = EntryName("fx_particles");

/// A particle's billboard. Its corners come from the system's buffer, in the
/// vertex pass that the technique has for them.
pub static H4_EFFECT: &[EntrySpec] =
    &[from_a_buffer(PARTICLE_ENTRY, ShaderEntry::Technique { name: "_default", vertex_from: Some("particle") }, StateRule::Effect)];

const fn from_a_buffer(entry: EntryName, shader: ShaderEntry, state: StateRule) -> EntrySpec {
    EntrySpec { layout: MeshLayout::Placeholder.id(), ..MESHES.row(entry, shader, VertexKind::World, always, state) }
}

// ----------------------------------------------------------------- stencil

/// The stencil mode of the painted markings, which draws off what a single pass
/// drew (`set_stencil_mode`, H2A M 0x1408557A0; set by `render_albedo_decals`,
/// S 0x140C7C430).
const MARKING_MODE: u8 = 29;
/// The mode of the scenario decals, which draws off what a queued object, an
/// imposter or a decorator drew.
const SCENARIO_DECAL_MODE: u8 = 10;
/// The high bits of an object's part among the transparents, which the scenario
/// decals leave out.
const QUEUED_OBJECT_REFERENCE: u32 = 0x2F;

/// The reference of a whole part where the game gives it another than its pass
/// (`set_fade_byte`, Halo 4 Sapien 0x140C96220, H2A 0x140C9A8B0: mode 16 at the
/// high bits and a fade of 15).
///
/// - In the albedo pass only an instance's single-pass part has the high bits
///   0xA0, which move it into the light (Halo 4 Sapien 0x140C31D40, H2A
///   0x140C3AA40). A cluster's part has the 0 set before its loop, and an
///   object's a 0 of its own (0x140C7D150, 0x140C7B7C0), which it keeps under
///   the lights.
/// - A queued part, sorted, as a decal or under the shadow mask, has 0x20 from
///   an object in both games (0x140C7E500, 0x140C7CB70). An instance's sets
///   nothing in Halo 4 (0x140C31D40 skips it); in H2A it has 0xA0 when it is
///   sorted, under the shadow mask or of a single-pass material, else 0.
///
/// A pass with a reference of its part draws in mode 16.
pub(super) fn part_reference(game: GameId, spec: &EntrySpec, form: &SurfaceShader) -> Option<u32> {
    let queued = [TRANSPARENT_ENTRY, FRINGE, ALBEDO_AS_DECAL, SHADOWED_TRANSPARENT].contains(&spec.entry);
    let single_pass = || finished_material(form).is_some_and(|material| material.submit.is_single_pass());
    match spec.vertex {
        VertexKind::Skinned | VertexKind::SkinnedBlendshaped if queued => Some(QUEUED_OBJECT_REFERENCE),
        VertexKind::Skinned | VertexKind::SkinnedBlendshaped if spec.entry == LIT || spec.entry == SPOTLIGHT => Some(ALBEDO_STENCIL_REFERENCE),
        VertexKind::Rigid if spec.entry == ALBEDO && single_pass() => Some(DECORATOR_STENCIL_REFERENCE),
        VertexKind::Rigid if queued && game == GameId::Halo2Amp => {
            Some(if single_pass() || spec.entry != ALBEDO_AS_DECAL { DECORATOR_STENCIL_REFERENCE } else { ALBEDO_STENCIL_REFERENCE })
        }
        VertexKind::World | VertexKind::Rigid | VertexKind::Skinned | VertexKind::SkinnedBlendshaped => None,
    }
}

// ------------------------------------------------------------------ states

/// The stencil modes of a fog volume's passes (`set_stencil_mode`, M
/// 0x140857E90). Both turn bit 6 over at every face they draw.
const VOLUME_FOG_STENCIL_MODE: u8 = 0x24;
const VOLUME_FOG_DEPTH_MODE: u8 = 0x25;
const VOLUME_FOG_BIT: u32 = 0x40;

const RG: u8 = (wgpu::ColorWrites::RED.bits() | wgpu::ColorWrites::GREEN.bits()) as u8;

fn states(rule: StateRule, blend: AlphaBlendMode) -> PassState {
    let own = surface_blend(blend);
    let key = BlendKey::new(blend_state(own));
    match rule {
        StateRule::Opaque => PassState { stencil: albedo_stencil(), ..PassState::opaque() },
        StateRule::Lit => lit(),
        StateRule::Blend | StateRule::StructureBlend => surface(own),
        // The caller gives colors and normals back their alpha afterwards
        // (`c_player_view::render_albedo`, Halo 4 M 0x1408B7900, H2A
        // 0x1408B4780): a marking writes neither.
        StateRule::Decal { object: true } | StateRule::DecalSpecular { object: true } => {
            PassState { stencil: StencilMode::Halo4(MARKING_MODE).key(), ..over(key, [RGB, RGB, 0, 0]) }
        }
        StateRule::DecalLit { object: true } => surface(own),
        // `RenderDecals` writes red and green alone of the normal target, the
        // encoded normal.
        StateRule::Decal { object: false } | StateRule::DecalSpecular { object: false } | StateRule::DecalBump => {
            scenario_decal([key; 4], StencilMode::Halo4(SCENARIO_DECAL_MODE).key(), [RGB, RG, 0, 0])
        }
        StateRule::DecalLit { object: false } => scenario_decal([key; 4], StencilMode::Halo4(SCENARIO_DECAL_MODE).key(), [RGB, 0, 0, 0]),
        StateRule::PreAlbedo | StateRule::Shadow | StateRule::CamouflageDepth => PassState::depth_only(),
        // MCC 0x140914160.
        StateRule::Camouflage => camouflage(),
        StateRule::CamouflageOpaque => PassState::opaque(),
        // `RenderSpotlightInternal`, X360 0x83AE0488.
        StateRule::Shield | StateRule::LightAdd => over(BlendKey::new(blend_state(AlphaBlendMode::Additive)), [RGB; 4]),
        // `RenderShadowedTransparents`, X360 0x82B1E248, M 0x1408EDB80.
        StateRule::ShadowedTransparent => over(key, [RGB, 0, 0, 0]),
        StateRule::AsDecal => over(key, [RGB, RG, 0, 0]),
        StateRule::Water => PassState { cull: CullKey::NONE, write_mask: [RGB; 4], ..PassState::default() },
        StateRule::WaterDepth => PassState { cull: CullKey::NONE, ..PassState::depth_only() },
        StateRule::Hologram => PassState::opaque(),
        StateRule::HologramBlend => over(hologram_over_itself(), [RGBA; 4]),
        StateRule::Fringe => surface(AlphaBlendMode::AlphaBlend),
        StateRule::Effect => PassState { write_mask: [RGB; 4], ..PassState::blended(BlendKey::new(effect_blend(blend))) },
        // Every face counts, also one behind the scene.
        StateRule::Stencil(VOLUME_FOG_STENCIL_MODE) => PassState {
            depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
            stencil: volume_fog_stencil(),
            cull: CullKey::NONE,
            ..PassState::default()
        },
        // Both faces in front of the scene add their depths.
        StateRule::Stencil(VOLUME_FOG_DEPTH_MODE) => PassState {
            stencil: volume_fog_stencil(),
            write_mask: [RGB; 4],
            ..PassState::blended(BlendKey::new(blend_state(AlphaBlendMode::Additive)))
        },
        StateRule::Stencil(mode) => PassState { stencil: StencilMode::Halo4(mode).key(), ..PassState::opaque() },
    }
}

fn volume_fog_stencil() -> StencilKey {
    let face = wgpu::StencilFaceState {
        compare: wgpu::CompareFunction::Always,
        fail_op: wgpu::StencilOperation::Keep,
        depth_fail_op: wgpu::StencilOperation::Keep,
        pass_op: wgpu::StencilOperation::Invert,
    };
    StencilKey::new(&wgpu::StencilState { front: face, back: face, read_mask: VOLUME_FOG_BIT, write_mask: VOLUME_FOG_BIT })
}

/// `alpha_blend_max`: the color over what is there, and the larger alpha.
fn hologram_over_itself() -> BlendKey {
    let color = blend_factors(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha);
    let alpha = wgpu::BlendComponent { operation: wgpu::BlendOperation::Max, ..blend_factors(wgpu::BlendFactor::One, wgpu::BlendFactor::One) };
    BlendKey::new(Some(wgpu::BlendState { color, alpha }))
}

/// `set_alpha_blend_mode_custom_device_no_cache` (X360 0x82BCCEC8), by which
/// every effect blends: more modes than a surface has, and the color's factors
/// for the alpha too.
fn effect_blend(mode: AlphaBlendMode) -> Option<wgpu::BlendState> {
    use wgpu::{BlendFactor as F, BlendOperation as O};
    let (src_factor, dst_factor, operation) = match mode {
        AlphaBlendMode::Opaque | AlphaBlendMode::OpaqueAlphaBlend => return None,
        AlphaBlendMode::Additive | AlphaBlendMode::AlphaBlendAdditiveTransparent => (F::One, F::One, O::Add),
        AlphaBlendMode::Multiply => (F::Dst, F::Zero, O::Add),
        AlphaBlendMode::DoubleMultiply => (F::Dst, F::Src, O::Add),
        AlphaBlendMode::PreMultipliedAlpha | AlphaBlendMode::MultiplyAdd => (F::One, F::OneMinusSrcAlpha, O::Add),
        AlphaBlendMode::Maximum => (F::One, F::One, O::Max),
        AlphaBlendMode::AddSrcTimesDstAlpha => (F::DstAlpha, F::One, O::Add),
        AlphaBlendMode::AddSrcTimesSrcAlpha | AlphaBlendMode::AddSrcTimesSrcAlphaAccumAlpha => (F::SrcAlpha, F::One, O::Add),
        AlphaBlendMode::InvAlphaBlend => (F::OneMinusSrcAlpha, F::SrcAlpha, O::Add),
        AlphaBlendMode::Minimum => (F::One, F::One, O::Min),
        AlphaBlendMode::RevSubtract => (F::One, F::One, O::ReverseSubtract),
        AlphaBlendMode::AlphaBlend
        | AlphaBlendMode::MotionBlurStatic
        | AlphaBlendMode::MotionBlurInhibit
        | AlphaBlendMode::ApplyShadowIntoShadowMask
        | AlphaBlendMode::AlphaBlendConstant
        | AlphaBlendMode::OverdrawApply
        | AlphaBlendMode::WetScreenEffect
        | AlphaBlendMode::ForgeLightmap
        | AlphaBlendMode::ForgeLightmapInv
        | AlphaBlendMode::ReplaceAllChannels
        | AlphaBlendMode::AlphaBlendMax => (F::SrcAlpha, F::OneMinusSrcAlpha, O::Add),
    };
    let both = wgpu::BlendComponent { src_factor, dst_factor, operation };
    Some(wgpu::BlendState { color: both, alpha: both })
}

// ------------------------------------------------------------------- rules

impl Gen3Rules {
    pub const HALO4: Self = Self {
        family: ConstantFamily::Halo4,
        fog: FogRule::Halo4,
        exposure: ExposureForm::Halo4,
        // One member holds all four.
        change_colors: ChangeColorRule { names: ["ps_material_object_parameters"; 4] },
        lod_bias: LodBiasRule::PerSampler,
        camo_factor: NO_CAMOUFLAGE,
        // Its trees sway by functions of their materials, and its cubes carry
        // their own levels.
        tree_timer: |_| [0.0; 4],
        environment_blend: |_, _| [0.0; 4],
        skinned_layout: MESHES.of(VertexKind::Skinned),
        rigid_layout: MESHES.of(VertexKind::Rigid),
        world_layout: MESHES.of(VertexKind::World),
        states,
    };
    pub const H2A: Self = Self::HALO4;
}
