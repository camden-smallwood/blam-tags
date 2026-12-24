//! What Halo 3 and ODST draw a surface with. ODST's shaders and lists are
//! Halo 3's; it draws a fading part twice where Halo 3 lays a pattern over the
//! screen, so it has one entry more.

use blam_shade::engine_constants::ConstantFamily;
use blam_tags::render_method::AlphaBlendMode;

use super::{
    ALBEDO, CAMO, ChangeColorRule, DECAL, DECAL_ALBEDO_ENTRY, DECAL_BUMP_ENTRY, DECAL_LIT_ENTRY, DYNAMIC_LIGHT, EntryCase, EntrySpec, ExposureForm,
    FogRule, GameMeshes, LIT, LIT_WITHOUT_TRANSFER, LodBiasRule, MeshLayout, RGBA, SamplerSlots, ShaderEntry, StateRule, after_lighting, always, blend_state, camouflage,
    clusters_and_instances, decal_bias, early_decal, for_a_light, is_blended, is_opaque, is_painted, is_probe_lit, joined, late_decal, lit,
    modulates_bump, modulates_specular, over, part_decal, point, scenario_decal_state, see_through, solid, solid_with_holes, surface, whole_point,
};
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState, StencilKey};
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, StencilMode, stipple_state};
use crate::rasterizer::rasterizer_stipple_odst::STIPPLE;
use crate::render::render_object_model::PrtKind;
use crate::render::render_shadow_pass::SHADOW_GENERATE;
use crate::render::render_structure::LightKind;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_water::WATER_ENTRY;
use crate::render_methods::material_pass_rules::Gen3Rules;
use crate::render_methods::render_method_submit::{EntryName, VertexKind};

const MESHES: GameMeshes = GameMeshes { level: MeshLayout::World, object: MeshLayout::Skinned };

const fn level(entry: EntryName, shader: ShaderEntry, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
    MESHES.row(entry, shader, VertexKind::World, when, state)
}

const fn object(entry: EntryName, shader: ShaderEntry, when: fn(&EntryCase<'_>) -> bool, state: StateRule) -> EntrySpec {
    MESHES.row(entry, shader, VertexKind::Skinned, when, state)
}

// --------------------------------------------------------------- structure

/// Clusters and instances (`c_structure_renderer`). An opaque part draws its
/// albedo, then the entry of its baked light; a blended one that entry alone.
///
/// A part on one probe takes the entry of its mesh's transfer order over
/// `static_sh` (`select_mesh_entry_point_for_pass`, Halo 3 0x1407F5BE0,
/// 0x14082DCC0 and its table 0x141047CD8; ODST 0x14087FAF0, 0x1408BA930,
/// 0x1410F87B8).
///
/// A part with holes casts them through its own `shadow_generate`
/// (`render_shadows_generate`, halo3.dll 0x180280054; ODST 0x140940AA0). One
/// without lays the same depth as the shared caster and has no row.
const STRUCTURE: &[EntrySpec] = &[
    level(ALBEDO, point("albedo"), is_opaque, StateRule::Opaque),
    level(LIT, point("static_per_pixel"), opaque_per_pixel, StateRule::Lit),
    level(LIT, point("static_per_vertex"), opaque_per_vertex, StateRule::Lit),
    level(LIT, point("static_prt_ambient"), opaque_ambient, StateRule::Lit),
    level(LIT, point("static_prt_linear"), opaque_linear, StateRule::Lit),
    level(LIT, point("static_prt_quadratic"), opaque_quadratic, StateRule::Lit),
    level(LIT, point("static_sh"), opaque_probe, StateRule::Lit),
    level(TRANSPARENT_ENTRY, whole_point("static_per_pixel"), blended_per_pixel, StateRule::StructureBlend),
    level(TRANSPARENT_ENTRY, whole_point("static_per_vertex"), blended_per_vertex, StateRule::StructureBlend),
    level(TRANSPARENT_ENTRY, whole_point("static_prt_ambient"), blended_ambient, StateRule::StructureBlend),
    level(TRANSPARENT_ENTRY, whole_point("static_prt_linear"), blended_linear, StateRule::StructureBlend),
    level(TRANSPARENT_ENTRY, whole_point("static_prt_quadratic"), blended_quadratic, StateRule::StructureBlend),
    level(TRANSPARENT_ENTRY, whole_point("static_sh"), blended_probe, StateRule::StructureBlend),
    level(SHADOW_GENERATE, point("shadow_generate"), solid_with_holes, StateRule::Shadow),
    for_a_light(level(DYNAMIC_LIGHT, point("dynamic_light"), is_opaque, StateRule::LightAdd)),
];

pub static HALO3_STRUCTURE: &[EntrySpec] = &clusters_and_instances::<{ 2 * STRUCTURE.len() }>(STRUCTURE);

/// ODST marks the pixels an instance keeps while it fades. A cluster never
/// fades.
pub static ODST_STRUCTURE: &[EntrySpec] = &joined::<{ 2 * STRUCTURE.len() + 1 }>(&[
    &clusters_and_instances::<{ 2 * STRUCTURE.len() }>(STRUCTURE),
    &[EntrySpec { vertex: VertexKind::Rigid, ..level(STIPPLE, point("stipple"), solid, StateRule::Stencil(STIPPLE_PRE_PASS)) }],
]);

fn opaque_per_pixel(case: &EntryCase<'_>) -> bool {
    is_opaque(case) && case.light == LightKind::PerPixel
}

fn opaque_per_vertex(case: &EntryCase<'_>) -> bool {
    is_opaque(case) && case.light == LightKind::PerVertex
}

fn opaque_probe(case: &EntryCase<'_>) -> bool {
    is_opaque(case) && is_probe_lit(case)
}

fn opaque_ambient(case: &EntryCase<'_>) -> bool {
    opaque_probe(case) && case.prt == PrtKind::Ambient
}

fn opaque_linear(case: &EntryCase<'_>) -> bool {
    opaque_probe(case) && case.prt == PrtKind::Linear
}

fn opaque_quadratic(case: &EntryCase<'_>) -> bool {
    opaque_probe(case) && case.prt == PrtKind::Quadratic
}

fn blended_per_pixel(case: &EntryCase<'_>) -> bool {
    is_blended(case) && case.light == LightKind::PerPixel
}

fn blended_per_vertex(case: &EntryCase<'_>) -> bool {
    is_blended(case) && case.light == LightKind::PerVertex
}

fn blended_probe(case: &EntryCase<'_>) -> bool {
    is_blended(case) && is_probe_lit(case)
}

fn blended_ambient(case: &EntryCase<'_>) -> bool {
    blended_probe(case) && case.prt == PrtKind::Ambient
}

fn blended_linear(case: &EntryCase<'_>) -> bool {
    blended_probe(case) && case.prt == PrtKind::Linear
}

fn blended_quadratic(case: &EntryCase<'_>) -> bool {
    blended_probe(case) && case.prt == PrtKind::Quadratic
}

// ----------------------------------------------------------------- objects

/// Objects and skies (`c_object_renderer`). The mesh picks the lit entry
/// (Halo 3 0x14085ECB0, ODST 0x1408D4040): entry 14 for painted vertex colors,
/// the entry of its transfer order, else entry 8, `static_sh`. A method
/// without it lights by the next one it has. One with no lit entry at all
/// (ODST's `black`: `albedo` and `stipple` alone) is not drawn again here: the
/// game skips a part whose template lacks the entry (ODST Sapien `0x1408A6D29`),
/// and its albedo, drawn as light, would leave its packed normal in the bloom.
const OBJECT: &[EntrySpec] = &[
    object(ALBEDO, point("albedo"), solid, StateRule::Opaque),
    object(LIT, point("static_per_vertex_color"), solid_painted, StateRule::Lit),
    object(LIT, point("static_prt_ambient"), solid_ambient, StateRule::Lit),
    object(LIT, point("static_prt_linear"), solid_linear, StateRule::Lit),
    object(LIT, point("static_prt_quadratic"), solid_quadratic, StateRule::Lit),
    object(LIT, point("static_sh"), solid, StateRule::Lit),
    object(LIT, point("static_per_vertex"), solid, StateRule::Lit),
    object(LIT, point("default"), solid, StateRule::Lit),
    object(TRANSPARENT_ENTRY, whole_point("static_per_vertex_color"), see_through_painted, StateRule::Blend),
    object(TRANSPARENT_ENTRY, whole_point("static_sh"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, whole_point("static_per_vertex"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, whole_point("default"), see_through, StateRule::Blend),
    object(TRANSPARENT_ENTRY, whole_point("albedo"), see_through, StateRule::Blend),
    object(DECAL, point("default"), opaque_early_decal, StateRule::Decal { object: true }),
    object(DECAL, whole_point("default"), early_decal, StateRule::Decal { object: true }),
    object(LIT, point("default"), opaque_late_decal, StateRule::DecalLit { object: true }),
    object(TRANSPARENT_ENTRY, whole_point("default"), blended_late_decal, StateRule::DecalLit { object: true }),
    object(SHADOW_GENERATE, point("shadow_generate"), solid_with_holes, StateRule::Shadow),
    for_a_light(object(DYNAMIC_LIGHT, point("dynamic_light"), solid, StateRule::LightAdd)),
    object(CAMO, point("active_camo"), always, StateRule::Camouflage),
];

/// The PRT switch of an object page off: a part with transfer is lit as one
/// without it. No level draws these, so only an object page's lists have them.
const WITHOUT_TRANSFER: &[EntrySpec] = &[
    object(LIT_WITHOUT_TRANSFER, point("static_sh"), solid_with_transfer, StateRule::Lit),
    object(LIT_WITHOUT_TRANSFER, point("static_per_vertex"), solid_with_transfer, StateRule::Lit),
    object(LIT_WITHOUT_TRANSFER, point("default"), solid_with_transfer, StateRule::Lit),
];

/// ODST draws a fading part's `stipple` first (0x1408D2880). A decal has none.
const STIPPLE_FIRST: &[EntrySpec] = &[object(STIPPLE, point("stipple"), solid, StateRule::Stencil(STIPPLE_PRE_PASS))];

/// A level's objects and skies.
pub static HALO3_OBJECT: &[EntrySpec] = OBJECT;
/// An object page's: [`HALO3_OBJECT`] and the parts lit without transfer.
pub static HALO3_OBJECT_PAGE: &[EntrySpec] = &joined::<{ OBJECT.len() + WITHOUT_TRANSFER.len() }>(&[OBJECT, WITHOUT_TRANSFER]);

/// ODST's level objects: Halo 3's and the stipple.
pub static ODST_OBJECT: &[EntrySpec] = &joined::<{ OBJECT.len() + STIPPLE_FIRST.len() }>(&[OBJECT, STIPPLE_FIRST]);
/// ODST's object page: [`ODST_OBJECT`] and the parts lit without transfer.
pub static ODST_OBJECT_PAGE: &[EntrySpec] =
    &joined::<{ OBJECT.len() + STIPPLE_FIRST.len() + WITHOUT_TRANSFER.len() }>(&[OBJECT, STIPPLE_FIRST, WITHOUT_TRANSFER]);

fn solid_painted(case: &EntryCase<'_>) -> bool {
    solid(case) && is_painted(case)
}

fn solid_ambient(case: &EntryCase<'_>) -> bool {
    solid(case) && !is_painted(case) && case.prt == PrtKind::Ambient
}

fn solid_linear(case: &EntryCase<'_>) -> bool {
    solid(case) && !is_painted(case) && case.prt == PrtKind::Linear
}

fn solid_quadratic(case: &EntryCase<'_>) -> bool {
    solid(case) && !is_painted(case) && case.prt == PrtKind::Quadratic
}

fn solid_with_transfer(case: &EntryCase<'_>) -> bool {
    solid_ambient(case) || solid_linear(case) || solid_quadratic(case)
}

fn see_through_painted(case: &EntryCase<'_>) -> bool {
    see_through(case) && is_painted(case)
}

fn opaque_early_decal(case: &EntryCase<'_>) -> bool {
    early_decal(case) && is_opaque(case)
}

fn opaque_late_decal(case: &EntryCase<'_>) -> bool {
    late_decal(case) && is_opaque(case)
}

fn blended_late_decal(case: &EntryCase<'_>) -> bool {
    late_decal(case) && is_blended(case)
}

// ------------------------------------------------------ decals, water, effects

/// Scenario decals of Halo 3 and ODST (`c_decal::render`, Ares
/// `decals.cpp:3244-3343`). One before the lights draws into the albedo and,
/// if it modulates the bump, again into the normal; one after them once, over
/// the lit scene.
pub static HALO3_DECAL: &[EntrySpec] = &[
    level(DECAL_ALBEDO_ENTRY, point("default"), opaque_specular_decal, StateRule::DecalSpecular { object: false }),
    level(DECAL_ALBEDO_ENTRY, whole_point("default"), specular_decal, StateRule::DecalSpecular { object: false }),
    level(DECAL_ALBEDO_ENTRY, point("default"), opaque_before_the_lights, StateRule::Decal { object: false }),
    level(DECAL_ALBEDO_ENTRY, whole_point("default"), before_the_lights, StateRule::Decal { object: false }),
    level(DECAL_BUMP_ENTRY, point("default"), opaque_bump_decal, StateRule::DecalBump),
    level(DECAL_BUMP_ENTRY, whole_point("default"), bump_decal, StateRule::DecalBump),
    level(DECAL_LIT_ENTRY, point("default"), opaque_after_the_lights, StateRule::DecalLit { object: false }),
    level(DECAL_LIT_ENTRY, whole_point("default"), after_the_lights, StateRule::DecalLit { object: false }),
];

/// Whatever a decal system names is drawn as a decal; only the option says
/// when.
pub(super) fn before_the_lights(case: &EntryCase<'_>) -> bool {
    !after_the_lights(case)
}

pub(super) fn after_the_lights(case: &EntryCase<'_>) -> bool {
    after_lighting(case.form)
}

pub(super) fn specular_decal(case: &EntryCase<'_>) -> bool {
    before_the_lights(case) && modulates_specular(case.form)
}

pub(super) fn bump_decal(case: &EntryCase<'_>) -> bool {
    before_the_lights(case) && modulates_bump(case.form)
}

fn opaque_before_the_lights(case: &EntryCase<'_>) -> bool {
    before_the_lights(case) && is_opaque(case)
}

fn opaque_after_the_lights(case: &EntryCase<'_>) -> bool {
    after_the_lights(case) && is_opaque(case)
}

fn opaque_specular_decal(case: &EntryCase<'_>) -> bool {
    specular_decal(case) && is_opaque(case)
}

fn opaque_bump_decal(case: &EntryCase<'_>) -> bool {
    bump_decal(case) && is_opaque(case)
}

/// Water of Halo 3 and ODST: entry 4 of `shader_water` over the opaque world.
pub static HALO3_WATER: &[EntrySpec] = &[EntrySpec {
    layout: MeshLayout::Halo3Water.id(),
    ..level(WATER_ENTRY, point("static_per_vertex"), always, StateRule::Water)
}];

/// The entry point an ODST particle draws: one that `uses cheap shader`
/// (0x1408BE350) `static_default`, any other `default`.
pub fn odst_particle_entry(cheap: bool) -> &'static str {
    if cheap { "static_default" } else { "default" }
}

// ------------------------------------------------------------------ states

/// ODST's stencil mode of the draw that marks what a fading part keeps.
const STIPPLE_PRE_PASS: u8 = 21;

/// Halo 3 draws every structure and object part, whole or fading, in mode 16
/// (`_stencil_mode_object_rendering`; clusters halo3.dll 0x1802801F8,
/// instances 0x180280A4A, objects 0x14085DD90, 0x14085E7A0). It clears bit 5
/// where the ground covers a decorator, so decals show there again.
fn halo3_states(rule: StateRule, blend: AlphaBlendMode) -> PassState {
    // Halo 3 has no numbered mode of its own here.
    states(rule, blend, StencilMode::Halo3.key(), |_, whole| PassState { stencil: whole, ..PassState::opaque() })
}

/// ODST draws a whole part in mode 23, which tests nothing and writes the same
/// bits (0x1408E4CB0). The `stipple` draw before a fading part keeps the part's
/// own cull and depth: `0x1408E4B20` sets only the color writes (`0x1408936E0`), the
/// threshold and stencil mode 21 (`0x1408947D0`) before the part is drawn.
fn odst_states(rule: StateRule, blend: AlphaBlendMode) -> PassState {
    states(rule, blend, StencilMode::Odst(OdstStencilMode::ObjectNoStipple).key(), |mode, whole| match mode {
        STIPPLE_PRE_PASS => PassState { cull: CullKey::BACK, ..stipple_state() },
        _ => PassState { stencil: whole, ..PassState::opaque() },
    })
}

/// `whole` is the stencil of a structure or object part, `numbered` an opaque
/// surface under the game's mode of a number.
fn states(rule: StateRule, blend: AlphaBlendMode, whole: StencilKey, numbered: fn(u8, StencilKey) -> PassState) -> PassState {
    let part = |state: PassState| PassState { stencil: whole, ..state };
    match rule {
        StateRule::Opaque => part(PassState::opaque()),
        StateRule::Lit => part(lit()),
        StateRule::Blend => part(surface(blend)),
        // Both faces of glass are in its mesh, one behind the other
        // (`c_transparency_renderer::render`, halo3.dll 0x1802A92EC, culls), so
        // the back one must not show through.
        StateRule::StructureBlend => part(over(BlendKey::new(blend_state(blend)), [RGBA; 4])),
        StateRule::Decal { object: true } | StateRule::DecalSpecular { object: true } => part(part_decal(blend, RGBA)),
        StateRule::DecalLit { object: true } if blend == AlphaBlendMode::Opaque => part(PassState::opaque()),
        StateRule::DecalLit { object: true } => part(PassState { bias: decal_bias(), ..surface(blend) }),
        StateRule::Decal { object: false } | StateRule::DecalSpecular { object: false } | StateRule::DecalBump | StateRule::DecalLit { object: false } => {
            // Mode 10, `_stencil_mode_decals`, which both games share: off what
            // set bit 5.
            scenario_decal_state(rule, blend, StencilMode::Odst(OdstStencilMode::Decals).key()).unwrap_or_else(|| surface(blend))
        }
        StateRule::PreAlbedo | StateRule::Shadow | StateRule::CamouflageDepth | StateRule::WaterDepth => PassState::depth_only(),
        // MCC 0x1806E4150.
        StateRule::Camouflage => camouflage(),
        StateRule::CamouflageOpaque => PassState::opaque(),
        StateRule::Shield => surface(AlphaBlendMode::Additive),
        StateRule::LightAdd => over(BlendKey::new(blend_state(AlphaBlendMode::Additive)), [RGBA; 4]),
        StateRule::Water => PassState { cull: CullKey::BACK, write_mask: [RGBA; 4], ..PassState::default() },
        StateRule::ShadowedTransparent | StateRule::AsDecal | StateRule::Hologram | StateRule::HologramBlend | StateRule::Fringe | StateRule::Effect => {
            surface(blend)
        }
        StateRule::Stencil(mode) => numbered(mode, whole),
    }
}

// ------------------------------------------------------------------- rules

/// The names Halo 3, ODST and Reach give an object's change colors.
pub(super) const CHANGE_COLORS: ChangeColorRule = ChangeColorRule {
    names: [
        "UserParameter_primary_change_color",
        "UserParameter_secondary_change_color",
        "UserParameter_tertiary_change_color",
        "UserParameter_quaternary_change_color",
    ],
};

/// The factor that leaves an object as it is.
pub(super) const NO_CAMOUFLAGE: [f32; 4] = [1.0, 1.0, 1.0, 0.0];

impl Gen3Rules {
    pub const HALO3: Self = Self {
        family: ConstantFamily::Halo3,
        fog: FogRule::Halo3,
        exposure: ExposureForm::Halo3,
        change_colors: CHANGE_COLORS,
        lod_bias: LodBiasRule::None,
        samplers: SamplerSlots::PerTexture,
        camo_factor: NO_CAMOUFLAGE,
        tree_timer,
        environment_blend: |_| [1.0, 0.0, 0.0, 0.0],
        skinned_layout: MESHES.of(VertexKind::Skinned),
        rigid_layout: MESHES.of(VertexKind::Rigid),
        world_layout: MESHES.of(VertexKind::World),
        states: halo3_states,
    };
    pub const ODST: Self = Self { states: odst_states, ..Self::HALO3 };
}

/// The row that sways trees: whole game ticks, 0.6 of a period a second
/// (Halo 3 0x14081BA07, case 49; ODST 0x1408A5433, case 48).
fn tree_timer(time: f32) -> [f32; 4] {
    let ticks = (f64::from(time) * 60.0).floor() as f32;
    let periods = ticks * (1.0 / 60.0) * 0.6;
    [periods - periods.floor(), 0.0, 0.0, 0.0]
}
