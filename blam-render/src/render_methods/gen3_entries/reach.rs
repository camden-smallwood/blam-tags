//! What Reach draws a surface with. Beside the two passes of Halo 3 a structure
//! part has a single pass of its own, for foliage and for far instances.

use blam_shade::engine_constants::ConstantFamily;
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::render_method::AlphaBlendMode;

use super::halo3::{CHANGE_COLORS, NO_CAMOUFLAGE, after_the_lights, before_the_lights, bump_decal, specular_decal};
use super::{
    ALBEDO, CAMO, CAMO_OPAQUE, CubeChoice, DECAL, DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY, DYNAMIC_LIGHT, EntryCase, EntrySpec,
    ExposureForm, FogRule, GameMeshes, LIT, LIT_WITHOUT_TRANSFER, LodBiasRule, MARKING_STENCIL_REFERENCE, MeshLayout, RGB, RGBA, SINGLE_PASS, SINGLE_PASS_FAR, SINGLE_PASS_WITHOUT_TRANSFER, TRANSPARENT_WITHOUT_TRANSFER,
    ShaderEntry, StateRule, Z_PREPASS, alpha_tested, always, blend_state, camouflage, clusters_and_instances, decal_bias, early_decal, finished_method,
    for_a_light, is_blended, is_opaque, is_painted, is_probe_lit, joined, late_decal, lit, modulates_specular, over, part_decal, point,
    scenario_decal_state, see_through, solid, solid_with_holes, specular_multiplier, surface,
};
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::StencilMode;
use crate::render::render_object_model::PrtKind;
use crate::render::render_shadow_pass::SHADOW_GENERATE;
use crate::render::render_structure::LightKind;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_water_reach::REACH_WATER_ENTRY;
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{EntryName, VertexKind};

const MESHES: GameMeshes = GameMeshes { level: MeshLayout::ReachWorld, object: MeshLayout::ReachSkinned };

const fn level(entry: EntryName, shader: ShaderEntry, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
    MESHES.row(entry, shader, VertexKind::World, when, state)
}

const fn object(entry: EntryName, shader: ShaderEntry, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
    MESHES.row(entry, shader, VertexKind::Skinned, when, state)
}

const fn on_an_instance(row: EntrySpec) -> EntrySpec {
    EntrySpec { vertex: VertexKind::Rigid, ..row }
}

const SHADER: u32 = u32::from_be_bytes(*b"rmsh");
const SHADER_TERRAIN: u32 = u32::from_be_bytes(*b"rmtr");
const SHADER_MUX: u32 = u32::from_be_bytes(*b"rmmx");
const SHADER_FOLIAGE: u32 = u32::from_be_bytes(*b"rmfl");

fn group(form: &SurfaceShader) -> Option<u32> {
    finished_method(form).map(|method| method.method.group_tag)
}

pub(super) fn is_foliage(form: &SurfaceShader) -> bool {
    group(form) == Some(SHADER_FOLIAGE)
}

// --------------------------------------------------------------- structure

/// Clusters and instances (`c_structure_renderer`).
///
/// - **Foliage** `cannot render two pass`. The game sets the flag by the
///   shader's group when the structure is loaded, whatever the tag says (X
///   0x82FEA690), and such a part draws in the single pass at any distance (M
///   0x140809DC0).
/// - **Shadows.** Every caster draws its `shadow_generate` (0x14080B9B0,
///   entry 10 by 0x14084C910). One without holes lays its albedo's depth, so
///   it asks for that shader and drops the pixel stage.
/// - **Lights.** `dynamic_light_hq_shadows` where the shader has it.
const STRUCTURE: &[EntrySpec] = &[
    level(ALBEDO, point("albedo"), two_pass, StateRule::Opaque),
    level(LIT, point("static_per_pixel"), two_pass_per_pixel, StateRule::Lit),
    level(LIT, point("static_per_vertex"), two_pass_per_vertex, StateRule::Lit),
    level(LIT, point("static_sh"), two_pass_probe, StateRule::Lit),
    level(SINGLE_PASS, point("single_pass_per_pixel"), foliage_per_pixel, StateRule::Opaque),
    level(SINGLE_PASS, point("single_pass_per_vertex"), foliage_per_vertex, StateRule::Opaque),
    level(SINGLE_PASS, point("single_pass_single_probe"), foliage_probe, StateRule::Opaque),
    level(TRANSPARENT_ENTRY, point("static_per_pixel"), see_through_per_pixel, StateRule::Blend),
    level(TRANSPARENT_ENTRY, point("static_per_vertex"), see_through_per_vertex, StateRule::Blend),
    level(TRANSPARENT_ENTRY, point("static_sh"), see_through_probe, StateRule::Blend),
    level(DECAL, point("default"), early_specular_decal, StateRule::DecalSpecular { object: true }),
    level(DECAL, point("default"), early_decal, StateRule::Decal { object: true }),
    level(LIT, point("default"), opaque_late_decal, StateRule::DecalLit { object: true }),
    level(TRANSPARENT_ENTRY, point("default"), blended_late_decal, StateRule::DecalLit { object: true }),
    level(SHADOW_GENERATE, point("shadow_generate"), solid_with_holes, StateRule::Shadow),
    level(SHADOW_GENERATE, point("albedo"), solid, StateRule::Shadow),
    for_a_light(level(DYNAMIC_LIGHT, point("dynamic_light_hq_shadows"), solid, StateRule::LightAdd)),
    for_a_light(level(DYNAMIC_LIGHT, point("dynamic_light"), solid, StateRule::LightAdd)),
];

/// The rows that clusters and instances do not share.
///
/// - The depth before the albedo (`render_z_prepass` 0x14080CBA0, its walk
///   0x14080BF10) goes by the shader's group, and an instance's list of groups
///   is shorter. The walk also leaves out an instance's parts of 4,000 indices
///   and more; whoever asks for the entry says that.
/// - The single pass of an instance past the single-pass distance, in place of
///   its other two.
const STRUCTURE_BY_KIND: &[EntrySpec] = &[
    level(Z_PREPASS, point("albedo"), hides_as_a_cluster, StateRule::PreAlbedo),
    on_an_instance(level(Z_PREPASS, point("albedo"), hides_as_an_instance, StateRule::PreAlbedo)),
    on_an_instance(level(SINGLE_PASS_FAR, point("single_pass_per_pixel"), two_pass_per_pixel, StateRule::Opaque)),
    on_an_instance(level(SINGLE_PASS_FAR, point("single_pass_per_vertex"), two_pass_per_vertex, StateRule::Opaque)),
    on_an_instance(level(SINGLE_PASS_FAR, point("single_pass_single_probe"), two_pass_probe, StateRule::Opaque)),
];

pub static REACH_STRUCTURE: &[EntrySpec] = &joined::<{ 2 * STRUCTURE.len() + STRUCTURE_BY_KIND.len() }>(&[
    &clusters_and_instances::<{ 2 * STRUCTURE.len() }>(STRUCTURE),
    STRUCTURE_BY_KIND,
]);

/// A rain blocker in the shelter map. The walk (0x140BB39D0) asks for entry 10
/// whatever the blend is (0x140B9DE90), and `invis`, the shader of invisible
/// blockers, adds: a blended surface casts here, and in no other map.
pub static REACH_RAIN_BLOCKER: &[EntrySpec] = &[
    on_an_instance(level(SHADOW_GENERATE, point("shadow_generate"), with_holes, StateRule::Shadow)),
    on_an_instance(level(SHADOW_GENERATE, point("albedo"), always, StateRule::Shadow)),
];

fn with_holes(case: &EntryCase<'_>) -> bool {
    alpha_tested(case.form)
}

fn two_pass(case: &EntryCase<'_>) -> bool {
    solid(case) && !is_foliage(case.form)
}

fn two_pass_per_pixel(case: &EntryCase<'_>) -> bool {
    two_pass(case) && case.light == LightKind::PerPixel
}

fn two_pass_per_vertex(case: &EntryCase<'_>) -> bool {
    two_pass(case) && case.light == LightKind::PerVertex
}

fn two_pass_probe(case: &EntryCase<'_>) -> bool {
    two_pass(case) && is_probe_lit(case)
}

fn solid_foliage(case: &EntryCase<'_>) -> bool {
    solid(case) && is_foliage(case.form)
}

fn foliage_per_pixel(case: &EntryCase<'_>) -> bool {
    solid_foliage(case) && case.light == LightKind::PerPixel
}

fn foliage_per_vertex(case: &EntryCase<'_>) -> bool {
    solid_foliage(case) && case.light == LightKind::PerVertex
}

fn foliage_probe(case: &EntryCase<'_>) -> bool {
    solid_foliage(case) && is_probe_lit(case)
}

fn see_through_per_pixel(case: &EntryCase<'_>) -> bool {
    see_through(case) && case.light == LightKind::PerPixel
}

fn see_through_per_vertex(case: &EntryCase<'_>) -> bool {
    see_through(case) && case.light == LightKind::PerVertex
}

fn see_through_probe(case: &EntryCase<'_>) -> bool {
    see_through(case) && is_probe_lit(case)
}

fn hides_as_a_cluster(case: &EntryCase<'_>) -> bool {
    solid(case) && !alpha_tested(case.form) && matches!(group(case.form), Some(SHADER | SHADER_TERRAIN | SHADER_MUX))
}

/// The game's list says `rmmm` where a cluster's says `rmmx`. No shader of
/// Reach has that group, so an instance's mux part never hides.
fn hides_as_an_instance(case: &EntryCase<'_>) -> bool {
    solid(case) && !alpha_tested(case.form) && matches!(group(case.form), Some(SHADER | SHADER_TERRAIN))
}

fn early_specular_decal(case: &EntryCase<'_>) -> bool {
    early_decal(case) && modulates_specular(case.form)
}

fn opaque_late_decal(case: &EntryCase<'_>) -> bool {
    late_decal(case) && is_opaque(case)
}

fn blended_late_decal(case: &EntryCase<'_>) -> bool {
    late_decal(case) && is_blended(case)
}

// ----------------------------------------------------------------- objects

/// Objects and skies (`c_object_renderer`). The mesh picks the lit entry: the
/// colors painted on its vertices, as the skies have them, in the passes 2 and
/// 6 alike; a transfer stream of one term a vertex (policy 2, M 0x140809EA0,
/// Sapien 0x140B9DE90); else the object's probe. The other transfer orders are
/// lit by the probe alone.
///
/// **Foliage** `cannot render two pass` here as on the structure: the game sets
/// the flag when it loads the model (Sapien 0x14062BBF0), the passes 1 and 2
/// leave such a part out and pass 6 takes it (0x140BAEDC0).
///
/// **No depth before the albedo.** The game lays that of whole objects' parts
/// without an alpha test (Sapien 0x140BB2380). The same parts then draw opaque
/// at that depth and write every flag of the stencil, so no picture shows it.
const OBJECT: &[EntrySpec] = &[
    object(ALBEDO, point("albedo"), two_pass, StateRule::Opaque),
    object(LIT, point("static_per_vertex_color"), two_pass_painted, StateRule::Lit),
    object(LIT, point("static_prt_ambient"), two_pass_ambient, StateRule::Lit),
    object(LIT, point("static_sh"), two_pass, StateRule::Lit),
    object(LIT, point("static_per_vertex"), two_pass, StateRule::Lit),
    object(LIT, point("default"), two_pass, StateRule::Lit),
    object(LIT, point("albedo"), two_pass, StateRule::Lit),
    object(SINGLE_PASS, point("static_per_vertex_color"), foliage_painted, StateRule::Opaque),
    object(SINGLE_PASS, point("single_pass_single_probe_ambient"), foliage_ambient, StateRule::Opaque),
    object(SINGLE_PASS, point("single_pass_single_probe"), foliage_by_the_probe, StateRule::Opaque),
    object(TRANSPARENT_ENTRY, point("static_per_vertex_color"), see_through_painted, StateRule::Blend),
    object(TRANSPARENT_ENTRY, point("single_pass_single_probe_ambient"), see_through_ambient, StateRule::Blend),
    object(TRANSPARENT_ENTRY, point("single_pass_single_probe"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, point("static_sh"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, point("static_per_vertex"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, point("default"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, point("albedo"), see_through, StateRule::Blend),
    object(DECAL, point("default"), early_specular_decal, StateRule::DecalSpecular { object: true }),
    object(DECAL, point("default"), early_decal, StateRule::Decal { object: true }),
    object(LIT, point("default"), opaque_late_decal, StateRule::DecalLit { object: true }),
    object(TRANSPARENT_ENTRY, point("default"), blended_late_decal, StateRule::DecalLit { object: true }),
    // `render_shadows_generate` 0x140883CF0.
    object(SHADOW_GENERATE, point("shadow_generate"), solid_with_holes, StateRule::Shadow),
    object(SHADOW_GENERATE, point("albedo"), solid, StateRule::Shadow),
    for_a_light(object(DYNAMIC_LIGHT, point("dynamic_light_hq_shadows"), solid, StateRule::LightAdd)),
    for_a_light(object(DYNAMIC_LIGHT, point("dynamic_light"), solid, StateRule::LightAdd)),
    object(CAMO, point("active_camo"), always, StateRule::Camouflage),
    object(CAMO_OPAQUE, point("active_camo"), always, StateRule::CamouflageOpaque),
];

/// The PRT switch of an object page off: a part with transfer is lit as one
/// without it. No level draws these, so only an object page's list has them.
const WITHOUT_TRANSFER: &[EntrySpec] = &[
    object(LIT_WITHOUT_TRANSFER, point("static_sh"), two_pass_ambient, StateRule::Lit),
    object(LIT_WITHOUT_TRANSFER, point("static_per_vertex"), two_pass_ambient, StateRule::Lit),
    object(LIT_WITHOUT_TRANSFER, point("default"), two_pass_ambient, StateRule::Lit),
    object(LIT_WITHOUT_TRANSFER, point("albedo"), two_pass_ambient, StateRule::Lit),
    object(SINGLE_PASS_WITHOUT_TRANSFER, point("single_pass_single_probe"), foliage_ambient, StateRule::Opaque),
    object(TRANSPARENT_WITHOUT_TRANSFER, point("single_pass_single_probe"), see_through_ambient, StateRule::Blend),
    object(TRANSPARENT_WITHOUT_TRANSFER, point("static_sh"), see_through_ambient, StateRule::Blend),
    object(TRANSPARENT_WITHOUT_TRANSFER, point("static_per_vertex"), see_through_ambient, StateRule::Blend),
    object(TRANSPARENT_WITHOUT_TRANSFER, point("default"), see_through_ambient, StateRule::Blend),
    object(TRANSPARENT_WITHOUT_TRANSFER, point("albedo"), see_through_ambient, StateRule::Blend),
];

/// A level's objects and skies.
pub static REACH_OBJECT: &[EntrySpec] = OBJECT;
/// An object page's: [`REACH_OBJECT`] and the parts lit without transfer.
pub static REACH_OBJECT_PAGE: &[EntrySpec] = &joined::<{ OBJECT.len() + WITHOUT_TRANSFER.len() }>(&[OBJECT, WITHOUT_TRANSFER]);

fn two_pass_painted(case: &EntryCase<'_>) -> bool {
    two_pass(case) && is_painted(case)
}

fn has_ambient_transfer(case: &EntryCase<'_>) -> bool {
    !is_painted(case) && case.prt == PrtKind::Ambient
}

fn two_pass_ambient(case: &EntryCase<'_>) -> bool {
    two_pass(case) && has_ambient_transfer(case)
}

fn foliage_painted(case: &EntryCase<'_>) -> bool {
    solid_foliage(case) && is_painted(case)
}

fn foliage_ambient(case: &EntryCase<'_>) -> bool {
    solid_foliage(case) && has_ambient_transfer(case)
}

fn foliage_by_the_probe(case: &EntryCase<'_>) -> bool {
    solid_foliage(case) && !is_painted(case) && !has_ambient_transfer(case)
}

fn see_through_painted(case: &EntryCase<'_>) -> bool {
    see_through(case) && is_painted(case)
}

fn see_through_ambient(case: &EntryCase<'_>) -> bool {
    see_through(case) && has_ambient_transfer(case)
}

// ----------------------------------------------------------- decals, water

/// Scenario decals, in the same passes as Halo 3's
/// ([`HALO3_DECAL`](super::HALO3_DECAL)).
pub static REACH_DECAL: &[EntrySpec] = &[
    level(DECAL_ALBEDO_ENTRY, point("default"), writes_scenario_decal_specular, StateRule::DecalSpecular { object: false }),
    level(DECAL_ALBEDO_ENTRY, point("default"), before_the_lights, StateRule::Decal { object: false }),
    level(DECAL_BUMP_ENTRY, point("default"), bump_decal, StateRule::DecalBump),
    level(DECAL_LIT_ENTRY, point("default"), after_the_lights, StateRule::DecalLit { object: false }),
];

fn writes_scenario_decal_specular(case: &EntryCase<'_>) -> bool {
    // Reach MCC's c_decal::render_core (0x18022CFB8) writes RGB alone when
    // the packed specular multiplier is 0xFF000000. That includes m10's
    // multiply scorch decals even though they select the modulate option.
    specular_decal(case) && specular_multiplier(case.form)[0] != 1.0
}

/// Water (M 0x140811200): opaque, with what is behind it from a copy of the
/// picture. The two blended entries for a view without that copy, `albedo` and
/// `static_default`, are never drawn: a visible water part makes the copy.
pub static REACH_WATER: &[EntrySpec] = &[
    water("single_pass_per_vertex", is_painted),
    water("single_pass_per_pixel", always),
];

const fn water(entry: &'static str, when: fn(&EntryCase<'_>) -> bool) -> EntrySpec {
    EntrySpec { layout: MeshLayout::ReachWater.id(), ..level(REACH_WATER_ENTRY, point(entry), when, StateRule::Water) }
}

// ------------------------------------------------------------------ states

/// The mode of structure and objects, whole or fading.
const FADE_MODE: u8 = 16;
const SCENARIO_DECAL_MODE: u8 = 10;
/// The mode of an object's albedo decals.
const PART_DECAL_MODE: u8 = 31;

/// The reference that is an entry's own: a decal on a part tests bit 7.
pub(super) fn stencil_reference(rule: StateRule) -> Option<u32> {
    matches!(rule, StateRule::Decal { object: true } | StateRule::DecalSpecular { object: true }).then_some(MARKING_STENCIL_REFERENCE)
}

fn states(rule: StateRule, blend: AlphaBlendMode) -> PassState {
    let under = |mode: u8, state: PassState| PassState { stencil: StencilMode::Reach(mode).key(), ..state };
    match rule {
        StateRule::Opaque => under(FADE_MODE, PassState::opaque()),
        StateRule::Lit => under(FADE_MODE, lit()),
        // Only a decal that modulates the specular mask writes the albedo's
        // alpha (X 0x826754D8).
        StateRule::Decal { object: true } => under(PART_DECAL_MODE, part_decal(blend, RGB)),
        StateRule::DecalSpecular { object: true } => under(PART_DECAL_MODE, part_decal(blend, RGBA)),
        StateRule::DecalLit { object: true } => PassState { depth_write: false, bias: decal_bias(), ..surface(blend) },
        StateRule::Decal { object: false } | StateRule::DecalSpecular { object: false } | StateRule::DecalBump | StateRule::DecalLit { object: false } => {
            scenario_decal_state(rule, blend, StencilMode::Reach(SCENARIO_DECAL_MODE).key()).unwrap_or_else(|| surface(blend))
        }
        StateRule::PreAlbedo | StateRule::Shadow | StateRule::CamouflageDepth | StateRule::WaterDepth => PassState::depth_only(),
        StateRule::Camouflage => camouflage(),
        StateRule::CamouflageOpaque => PassState::opaque(),
        StateRule::Shield | StateRule::LightAdd => over(BlendKey::new(blend_state(AlphaBlendMode::Additive)), [RGB; 4]),
        // The depth is written only where the water reads a copy of it, which
        // the water's own stage knows.
        StateRule::Water => PassState { cull: CullKey::BACK, write_mask: [RGB; 4], ..PassState::default() },
        StateRule::Blend
        | StateRule::StructureBlend
        | StateRule::ShadowedTransparent
        | StateRule::AsDecal
        | StateRule::Hologram
        | StateRule::HologramBlend
        | StateRule::Fringe
        | StateRule::Effect => surface(blend),
        StateRule::Stencil(mode) => under(mode, PassState::opaque()),
    }
}

// ------------------------------------------------------------------- rules

impl Gen3Rules {
    pub const REACH: Self = Self {
        family: ConstantFamily::Reach,
        fog: FogRule::Reach,
        exposure: ExposureForm::Reach,
        change_colors: CHANGE_COLORS,
        lod_bias: LodBiasRule::ViewHeight,
        camo_factor: NO_CAMOUFLAGE,
        tree_timer,
        environment_blend,
        skinned_layout: MESHES.of(VertexKind::Skinned),
        rigid_layout: MESHES.of(VertexKind::Rigid),
        world_layout: MESHES.of(VertexKind::World),
        states,
    };
}

/// The row that sways trees: 0.625 of a period a second, counted in 1/65,536 s
/// in 32 bits (haloreach.dll 0x18026268A; Sapien 0x140B593D0, case 29).
fn tree_timer(time: f32) -> [f32; 4] {
    const PERIOD: u32 = 0x19999;
    let steps = (f64::from(time) * 65536.0).floor() as i64 as u32;
    [(steps % PERIOD) as f32 / 65536.0 * 0.625, 0.0, 0.0, 0.0]
}

/// Sapien 0x140B5A0E0 computes this offset in scratch storage. Whether
/// 0x140B5A710 submits it to 0x570001 for ordinary draws still needs a
/// capture. Use the signed stored byte, without the Xbox size adjustment.
/// `templated\environment_mapping` reads x, y and w.
fn environment_blend(cubes: [Option<CubeChoice>; 2], blend: f32) -> [f32; 4] {
    let [first, second] = cubes.map(|cube| cube.map_or(0.0, |cube| f32::from(cube.sharpness as i8) * 0.25 - 6.0));
    [first, second, 0.0, blend]
}
