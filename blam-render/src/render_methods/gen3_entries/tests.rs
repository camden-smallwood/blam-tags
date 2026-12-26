//! What each game draws a surface with, and in which state.

use std::path::Path;
use std::sync::Arc;

use blam_sim::render_methods::material_submit_halo4::{H4Submit, HologramKind};
use blam_sim::render_methods::render_method_forms::FinishedParameter;
use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;
use blam_tags::material::postprocess_flags::{DISABLE_ATMOSPHERE_FOG, FORCE_SINGLE_PASS};
use blam_tags::material::{BakedMaterial, Material, TransparentShadowPolicy, shader_flags};
use blam_tags::render_method::{GlobalSortLayer, RenderMethod};
use blam_tags::{StoreId, TagKey};

use super::*;
use crate::rasterizer::rasterizer_stencil_modes::{ALBEDO_STENCIL_REFERENCE, DECORATOR_STENCIL_REFERENCE, StencilMode};
use crate::rasterizer::rasterizer_stipple_odst::STIPPLE;
use crate::render::render_shadow_pass::SHADOW_GENERATE;
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_water_reach::REACH_WATER_ENTRY;

const OPAQUE: AlphaBlendMode = AlphaBlendMode::Opaque;
const BLENDED: AlphaBlendMode = AlphaBlendMode::AlphaBlend;

fn key(name: &str) -> TagKey {
    TagKey::kit_file(StoreId::of(Path::new("gen3 entries"), None, None), name)
}

fn method(group: [u8; 4], decal: Option<DecalKind>, options: &[(&str, &str)]) -> SurfaceShader {
    SurfaceShader::Method(Arc::new(FinishedRenderMethod {
        method: RenderMethod { group_tag: u32::from_be_bytes(group), ..RenderMethod::default() },
        definition: key("a definition"),
        options: options.iter().map(|(category, option)| (Box::from(*category), Box::from(*option))).collect(),
        parameters: Box::default(),
        blend: OPAQUE,
        sort_layer: GlobalSortLayer::Normal,
        decal,
        missing: Box::default(),
    }))
}

/// What the lists of Halo 4 look at.
#[derive(Clone, Copy, Default)]
struct Look {
    blend: AlphaBlendMode,
    flags: u16,
    hologram: Option<HologramKind>,
    shader_flags: u32,
    policy: TransparentShadowPolicy,
    sort_layer: GlobalSortLayer,
}

fn material(look: Look) -> SurfaceShader {
    let baked = BakedMaterial { alpha_blend_mode: look.blend, flags: look.flags, sort_layer: look.sort_layer, ..BakedMaterial::default() };
    SurfaceShader::Material(Arc::new(FinishedMaterial {
        material: Material {
            alpha_blend_mode: look.blend,
            sort_layer: look.sort_layer,
            transparent_shadow_policy: look.policy,
            ..Material::default()
        },
        shader: key("a shader"),
        shader_flags: look.shader_flags,
        submit: H4Submit::new(baked, look.hologram, 0.0),
        parameters: Box::default(),
        missing: Box::default(),
    }))
}

fn case(form: &SurfaceShader, light: LightKind, prt: PrtKind, blend: AlphaBlendMode) -> EntryCase<'_> {
    EntryCase { form, light, prt, two_sided: false, blend }
}

fn shader_name(spec: &EntrySpec) -> &'static str {
    match spec.shader {
        ShaderEntry::Method { entry, .. } | ShaderEntry::Effect { entry, .. } => entry,
        ShaderEntry::Technique { name, .. } => name,
    }
}

/// The entries of `list` on `vertex`, each with the shader of its first row: a
/// shader that has them all.
fn drawn(list: &[EntrySpec], vertex: VertexKind, case: &EntryCase<'_>) -> Vec<(EntryName, &'static str)> {
    let mut out: Vec<(EntryName, &'static str)> = Vec::new();
    for spec in list.iter().filter(|spec| spec.vertex == vertex && (spec.when)(case)) {
        if !out.iter().any(|(entry, _)| *entry == spec.entry) {
            out.push((spec.entry, shader_name(spec)));
        }
    }
    out
}

fn shader_of(list: &[EntrySpec], vertex: VertexKind, entry: EntryName, case: &EntryCase<'_>) -> Option<&'static str> {
    drawn(list, vertex, case).into_iter().find(|(known, _)| *known == entry).map(|(_, shader)| shader)
}

fn every_list() -> [&'static [EntrySpec]; 22] {
    [
        HALO3_STRUCTURE, HALO3_OBJECT, HALO3_OBJECT_PAGE, HALO3_DECAL, HALO3_WATER, ODST_STRUCTURE, ODST_OBJECT, ODST_OBJECT_PAGE, REACH_STRUCTURE,
        REACH_OBJECT, REACH_OBJECT_PAGE, REACH_DECAL, REACH_WATER, REACH_RAIN_BLOCKER,
        H4_STRUCTURE, H4_OBJECT, H4_DECAL, H4_WATER, H4_WATER_WITH_RIPPLES, H2A_WATER, H4_SHADOW_POLICY, H4_EFFECT,
    ]
}

// ------------------------------------------------------------------- lists

#[test]
fn a_row_of_one_light_is_a_light_pass_and_no_other() {
    for spec in every_list().into_iter().flatten() {
        let of_a_light = spec.entry == DYNAMIC_LIGHT || spec.entry == SPOTLIGHT;
        assert_eq!(spec.scope == PassScope::LightPass, of_a_light, "{}", spec.entry.0);
        assert_eq!(spec.state == StateRule::LightAdd, of_a_light, "{}", spec.entry.0);
    }
}

#[test]
fn halo4_screen_techniques_keep_world_mesh_selection() {
    let form = material(Look::default());
    let surface = H4_STRUCTURE.iter().find(|row| row.vertex == VertexKind::World).expect("a world row");
    let screen = EntrySpec { scope: PassScope::Screen, ..*surface };
    let case = case(&form, LightKind::None, PrtKind::None, OPAQUE);
    for (game, rules) in [(GameId::Halo4, &Gen3Rules::HALO4), (GameId::Halo2Amp, &Gen3Rules::H2A)] {
        assert_eq!(EntryForm::of(game, rules, surface, &case).vertex, VertexType::World);
        assert_eq!(EntryForm::of(game, rules, &screen, &case).vertex, VertexType::Screen);
        assert_eq!(screen.vertex, VertexKind::World);
    }
}

#[test]
fn halo3_structure_draws_by_its_light() {
    let form = method(*b"rmsh", None, &[]);
    for vertex in [VertexKind::World, VertexKind::Rigid] {
        for list in [HALO3_STRUCTURE, ODST_STRUCTURE] {
            let light = |blend| shader_of(list, vertex, DYNAMIC_LIGHT, &case(&form, LightKind::PerPixel, PrtKind::None, blend));
            assert_eq!(light(OPAQUE), Some("dynamic_light"));
            assert_eq!(light(BLENDED), None);
        }
        let lit = |light, prt| shader_of(HALO3_STRUCTURE, vertex, LIT, &case(&form, light, prt, OPAQUE));
        assert_eq!(lit(LightKind::PerPixel, PrtKind::Ambient), Some("static_per_pixel"));
        assert_eq!(lit(LightKind::PerVertex, PrtKind::None), Some("static_per_vertex"));
        assert_eq!(lit(LightKind::None, PrtKind::None), Some("static_sh"));
        assert_eq!(lit(LightKind::Probe, PrtKind::Ambient), Some("static_prt_ambient"));
        assert_eq!(lit(LightKind::Probe, PrtKind::Linear), Some("static_prt_linear"));
        assert_eq!(lit(LightKind::Probe, PrtKind::Quadratic), Some("static_prt_quadratic"));
        let glass = drawn(HALO3_STRUCTURE, vertex, &case(&form, LightKind::PerPixel, PrtKind::None, BLENDED));
        assert_eq!(glass, [(TRANSPARENT_ENTRY, "static_per_pixel")], "a blended part has one pass");
    }
}

/// The colors painted on a mesh go before its transfer data. Halo 3 reads that
/// in opaque parts alone, Reach only the ambient kind.
#[test]
fn an_object_is_lit_by_what_its_mesh_has() {
    let form = method(*b"rmsh", None, &[]);
    let of = |list, entry, light, prt, blend| shader_of(list, VertexKind::Skinned, entry, &case(&form, light, prt, blend));
    for list in [HALO3_OBJECT, ODST_OBJECT, REACH_OBJECT] {
        assert_eq!(of(list, LIT, LightKind::PerVertex, PrtKind::Ambient, OPAQUE), Some("static_per_vertex_color"));
        assert_eq!(of(list, TRANSPARENT_ENTRY, LightKind::PerVertex, PrtKind::None, BLENDED), Some("static_per_vertex_color"));
        assert_eq!(of(list, LIT, LightKind::Probe, PrtKind::Ambient, OPAQUE), Some("static_prt_ambient"));
        assert_eq!(of(list, LIT, LightKind::Probe, PrtKind::None, OPAQUE), Some("static_sh"));
        assert_eq!(of(list, DYNAMIC_LIGHT, LightKind::Probe, PrtKind::None, BLENDED), None, "its light is in its constants");
        assert_eq!(of(list, CAMO, LightKind::Probe, PrtKind::None, BLENDED), Some("active_camo"));
    }
    assert_eq!(of(HALO3_OBJECT, LIT, LightKind::Probe, PrtKind::Quadratic, OPAQUE), Some("static_prt_quadratic"));
    assert_eq!(of(REACH_OBJECT, LIT, LightKind::Probe, PrtKind::Quadratic, OPAQUE), Some("static_sh"));
    assert_eq!(of(HALO3_OBJECT, TRANSPARENT_ENTRY, LightKind::Probe, PrtKind::Ambient, BLENDED), Some("static_sh"));
    assert_eq!(of(REACH_OBJECT, TRANSPARENT_ENTRY, LightKind::Probe, PrtKind::Ambient, BLENDED), Some("single_pass_single_probe_ambient"));
    assert_eq!(of(REACH_OBJECT, TRANSPARENT_ENTRY, LightKind::Probe, PrtKind::None, BLENDED), Some("single_pass_single_probe"));
}

/// The game draws a part in the lighting pass only by a lit entry of its shader
/// (ODST Sapien `0x1408A6D29`): `black`, which has none, keeps its albedo.
#[test]
fn an_object_is_never_lit_by_its_albedo() {
    for list in [HALO3_OBJECT, HALO3_OBJECT_PAGE, ODST_OBJECT, ODST_OBJECT_PAGE] {
        let lit_by_albedo = list.iter().any(|spec| {
            [LIT, LIT_WITHOUT_TRANSFER].contains(&spec.entry) && matches!(spec.shader, ShaderEntry::Method { entry: "albedo", .. })
        });
        assert!(!lit_by_albedo);
    }
}

/// An object page's PRT switch off: a part whose mesh has transfer has an entry
/// lit by the probe alone, as the same part without transfer is; others have
/// none and draw their own.
#[test]
fn a_part_with_transfer_can_be_lit_without_it() {
    let form = method(*b"rmsh", None, &[]);
    let of = |list, entry, light, prt, blend| shader_of(list, VertexKind::Skinned, entry, &case(&form, light, prt, blend));
    assert_eq!(without_transfer(LIT), Some(LIT_WITHOUT_TRANSFER));
    assert_eq!(without_transfer(TRANSPARENT_ENTRY), Some(TRANSPARENT_WITHOUT_TRANSFER));
    assert_eq!(without_transfer(crate::render::render_objects_reach::FUR_LIT), Some(FUR_LIT_WITHOUT_TRANSFER));
    assert_eq!(without_transfer(ALBEDO), None, "the albedo reads no transfer");
    // A level never draws them, so its lists build none.
    for list in [HALO3_OBJECT, ODST_OBJECT, REACH_OBJECT] {
        assert_eq!(of(list, LIT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Ambient, OPAQUE), None);
    }
    assert_eq!(of(REACH_OBJECT, TRANSPARENT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Ambient, BLENDED), None);
    for list in [HALO3_OBJECT_PAGE, ODST_OBJECT_PAGE, REACH_OBJECT_PAGE] {
        assert_eq!(of(list, LIT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Ambient, OPAQUE), Some("static_sh"));
        assert_eq!(of(list, LIT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::None, OPAQUE), None);
        assert_eq!(of(list, LIT_WITHOUT_TRANSFER, LightKind::PerVertex, PrtKind::Ambient, OPAQUE), None, "painted colors go before transfer");
    }
    for list in [HALO3_OBJECT_PAGE, ODST_OBJECT_PAGE] {
        assert_eq!(of(list, LIT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Linear, OPAQUE), Some("static_sh"));
        assert_eq!(of(list, LIT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Quadratic, OPAQUE), Some("static_sh"));
    }
    assert_eq!(of(REACH_OBJECT_PAGE, LIT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Quadratic, OPAQUE), None, "Reach lights it by the probe already");
    assert_eq!(of(REACH_OBJECT_PAGE, TRANSPARENT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::Ambient, BLENDED), Some("single_pass_single_probe"));
    assert_eq!(of(REACH_OBJECT_PAGE, TRANSPARENT_WITHOUT_TRANSFER, LightKind::Probe, PrtKind::None, BLENDED), None);
    // The same as the part without transfer draws.
    assert_eq!(of(REACH_OBJECT, TRANSPARENT_ENTRY, LightKind::Probe, PrtKind::None, BLENDED), Some("single_pass_single_probe"));
    assert_eq!(of(HALO3_OBJECT, LIT, LightKind::Probe, PrtKind::None, OPAQUE), Some("static_sh"));
}

#[test]
fn every_caster_has_its_own_shadow_pass() {
    let solid = method(*b"rmsh", None, &[("alpha_test", "none")]);
    let holes = method(*b"rmsh", None, &[("alpha_test", "simple")]);
    let shadow = |list, form| shader_of(list, VertexKind::Skinned, SHADOW_GENERATE, &case(form, LightKind::Probe, PrtKind::None, OPAQUE));
    for list in [HALO3_OBJECT, ODST_OBJECT] {
        assert_eq!((shadow(list, &solid), shadow(list, &holes)), (Some("shadow_generate"), Some("shadow_generate")));
    }
    for list in [HALO3_STRUCTURE, ODST_STRUCTURE] {
        for vertex in [VertexKind::World, VertexKind::Rigid] {
            let caster = shader_of(list, vertex, SHADOW_GENERATE, &case(&solid, LightKind::PerPixel, PrtKind::None, OPAQUE));
            assert_eq!(caster, Some("shadow_generate"), "{vertex:?}");
        }
    }
    assert_eq!((shadow(REACH_OBJECT, &solid), shadow(REACH_OBJECT, &holes)), (Some("albedo"), Some("shadow_generate")));
    for family in [ConstantFamily::Halo3, ConstantFamily::Reach] {
        assert!(!has_pixel_stage(family, StateRule::Shadow, &solid));
        assert!(has_pixel_stage(family, StateRule::Shadow, &holes));
    }
    assert_eq!(shader_of(HALO3_OBJECT, VertexKind::Skinned, SHADOW_GENERATE, &case(&holes, LightKind::Probe, PrtKind::None, BLENDED)), None);
    // A rain blocker casts whatever its blend is.
    let blocker = |form, blend| shader_of(REACH_RAIN_BLOCKER, VertexKind::Rigid, SHADOW_GENERATE, &case(form, LightKind::None, PrtKind::None, blend));
    for blend in [OPAQUE, BLENDED] {
        assert_eq!((blocker(&solid, blend), blocker(&holes, blend)), (Some("albedo"), Some("shadow_generate")));
    }
}

#[test]
fn a_decal_draws_before_the_lights_or_after_them() {
    let early = method(*b"rmd ", Some(DecalKind::PreLighting), &[("bump_mapping", "standard"), ("specular", "modulate")]);
    let late = method(*b"rmd ", Some(DecalKind::PostLighting), &[("bump_mapping", "standard")]);
    for list in [HALO3_DECAL, REACH_DECAL] {
        let of = |form| drawn(list, VertexKind::World, &case(form, LightKind::None, PrtKind::None, BLENDED));
        assert_eq!(of(&early), [(DECAL_ALBEDO_ENTRY, "default"), (DECAL_BUMP_ENTRY, "default")]);
        assert_eq!(of(&late), [(DECAL_LIT_ENTRY, "default")]);
    }
    for list in [HALO3_OBJECT, REACH_OBJECT] {
        let of = |form, blend| drawn(list, VertexKind::Skinned, &case(form, LightKind::Probe, PrtKind::None, blend));
        assert_eq!(of(&early, BLENDED)[0], (DECAL, "default"));
        assert_eq!(of(&late, OPAQUE)[0], (LIT, "default"));
        assert_eq!(of(&late, BLENDED)[0], (TRANSPARENT_ENTRY, "default"));
    }
}

/// `cannot render two pass` holds for every foliage part, near or far.
#[test]
fn reach_foliage_draws_in_one_pass_and_other_parts_in_two() {
    let of = |group, vertex| {
        let form = method(group, None, &[]);
        let case = case(&form, LightKind::Probe, PrtKind::None, OPAQUE);
        [ALBEDO, LIT, SINGLE_PASS, SINGLE_PASS_FAR, Z_PREPASS].map(|entry| shader_of(REACH_STRUCTURE, vertex, entry, &case))
    };
    let twin = Some("single_pass_single_probe");
    assert_eq!(of(*b"rmfl", VertexKind::Rigid), [None, None, twin, None, None]);
    assert_eq!(of(*b"rmfl", VertexKind::World), [None, None, twin, None, None]);
    assert_eq!(of(*b"rmsh", VertexKind::Rigid), [Some("albedo"), Some("static_sh"), None, twin, Some("albedo")]);
    assert_eq!(of(*b"rmmx", VertexKind::World), [Some("albedo"), Some("static_sh"), None, None, Some("albedo")]);
    assert_eq!(of(*b"rmmx", VertexKind::Rigid)[4], None, "the instances' list of groups is shorter");
    assert!(two_sided(ConstantFamily::Reach, &method(*b"rmfl", None, &[])));
    assert!(!two_sided(ConstantFamily::Reach, &method(*b"rmd ", Some(DecalKind::PreLighting), &[])));
}

/// The same flag on a model: neither the albedo nor the static lighting takes
/// its foliage, on a level's object and on an object page alike.
#[test]
fn reach_foliage_on_an_object_draws_in_one_pass() {
    for list in [REACH_OBJECT, REACH_OBJECT_PAGE] {
        let of = |group, light, prt| {
            let form = method(group, None, &[]);
            let case = case(&form, light, prt, OPAQUE);
            [ALBEDO, LIT, SINGLE_PASS].map(|entry| shader_of(list, VertexKind::Skinned, entry, &case))
        };
        assert_eq!(of(*b"rmfl", LightKind::Probe, PrtKind::None), [None, None, Some("single_pass_single_probe")]);
        assert_eq!(of(*b"rmfl", LightKind::Probe, PrtKind::Quadratic), [None, None, Some("single_pass_single_probe")]);
        assert_eq!(of(*b"rmfl", LightKind::Probe, PrtKind::Ambient), [None, None, Some("single_pass_single_probe_ambient")]);
        assert_eq!(of(*b"rmfl", LightKind::PerVertex, PrtKind::None), [None, None, Some("static_per_vertex_color")]);
        assert_eq!(of(*b"rmsh", LightKind::Probe, PrtKind::None), [Some("albedo"), Some("static_sh"), None]);
    }
    let form = method(*b"rmfl", None, &[]);
    let ambient = case(&form, LightKind::Probe, PrtKind::Ambient, OPAQUE);
    let of = |list, entry| shader_of(list, VertexKind::Skinned, entry, &ambient);
    assert_eq!(without_transfer(SINGLE_PASS), Some(SINGLE_PASS_WITHOUT_TRANSFER));
    assert_eq!(of(REACH_OBJECT, SINGLE_PASS_WITHOUT_TRANSFER), None, "a level has no such switch");
    assert_eq!(of(REACH_OBJECT_PAGE, SINGLE_PASS_WITHOUT_TRANSFER), Some("single_pass_single_probe"));
    assert_eq!(of(REACH_OBJECT_PAGE, LIT_WITHOUT_TRANSFER), None);
}

#[test]
fn reach_water_goes_by_its_light() {
    let form = method(*b"rmw ", None, &[]);
    let of = |light| drawn(REACH_WATER, VertexKind::World, &case(&form, light, PrtKind::None, OPAQUE));
    assert_eq!(of(LightKind::PerVertex), [(REACH_WATER_ENTRY, "single_pass_per_vertex")]);
    assert_eq!(of(LightKind::PerPixel), [(REACH_WATER_ENTRY, "single_pass_per_pixel")]);
}

#[test]
fn only_odst_marks_what_a_fading_part_keeps() {
    let (part, decal) = (method(*b"rmsh", None, &[]), method(*b"rmd ", Some(DecalKind::PreLighting), &[]));
    let of = |list, vertex, form, blend| shader_of(list, vertex, STIPPLE, &case(form, LightKind::Probe, PrtKind::None, blend));
    assert_eq!(of(ODST_OBJECT, VertexKind::Skinned, &part, OPAQUE), Some("stipple"));
    assert_eq!(of(ODST_STRUCTURE, VertexKind::Rigid, &part, OPAQUE), Some("stipple"));
    assert_eq!(of(ODST_STRUCTURE, VertexKind::World, &part, OPAQUE), None, "a cluster never fades");
    assert_eq!(of(ODST_OBJECT, VertexKind::Skinned, &part, BLENDED), None);
    assert_eq!(of(ODST_OBJECT, VertexKind::Skinned, &decal, OPAQUE), None);
    assert_eq!(of(HALO3_OBJECT, VertexKind::Skinned, &part, OPAQUE), None);
    let state = (Gen3Rules::ODST.states)(StateRule::Stencil(21), OPAQUE);
    assert_eq!((state.write_mask, state.cull), ([0; 4], CullKey::BACK));
    // ODST Sapien 0x1408E4B20 leaves the cull and depth of the part's own
    // draw in place.
    let own = (Gen3Rules::ODST.states)(StateRule::Opaque, OPAQUE);
    assert_eq!(state.cull, own.cull);
    assert_eq!((state.depth_write, state.depth_compare), (own.depth_write, own.depth_compare));
}

fn halo4_object(look: Look) -> Vec<(EntryName, &'static str)> {
    let form = material(look);
    let mut out = drawn(H4_OBJECT, VertexKind::Skinned, &case(&form, LightKind::Probe, PrtKind::None, look.blend));
    out.retain(|(entry, _)| *entry != CAMO && *entry != CAMO_DEPTH);
    out
}

#[test]
fn a_halo4_object_draws_where_its_material_says() {
    let probe = "single_pass_single_probe";
    let two_passes = [(ALBEDO, "albedo"), (LIT, "static_probe"), (SHADOW_GENERATE, "shadow_generate"), (SPOTLIGHT, "midnight_spotlight")];
    assert_eq!(halo4_object(Look::default()), two_passes);
    assert_eq!(halo4_object(Look { flags: FORCE_SINGLE_PASS, ..Look::default() }), [(ALBEDO, "albedo")]);
    let hair = halo4_object(Look { blend: AlphaBlendMode::OpaqueAlphaBlend, ..Look::default() });
    assert!(two_passes.iter().all(|entry| hair.contains(entry)) && hair.contains(&(FRINGE, probe)) && hair.len() == 5);
    assert_eq!(halo4_object(Look { blend: BLENDED, ..Look::default() }), [(TRANSPARENT_ENTRY, probe)]);
    let sky = halo4_object(Look { flags: DISABLE_ATMOSPHERE_FOG, ..Look::default() });
    assert_eq!(sky, [(TRANSPARENT_ENTRY, probe), (SHADOW_GENERATE, "shadow_generate")]);
    let marking = Look { blend: BLENDED, shader_flags: shader_flags::IS_DECAL, ..Look::default() };
    let form = material(marking);
    assert_eq!(
        drawn(H4_OBJECT, VertexKind::Skinned, &case(&form, LightKind::Probe, PrtKind::None, BLENDED)),
        [(ALBEDO_DECAL, "_default")]
    );
}

#[test]
fn halo4_model_ao_is_a_skinned_static_lighting_pass() {
    let opaque = material(Look::default());
    let blended = material(Look { blend: BLENDED, ..Look::default() });
    let opaque = case(&opaque, LightKind::Probe, PrtKind::Ambient, OPAQUE);
    let blended = case(&blended, LightKind::Probe, PrtKind::Ambient, BLENDED);
    for (entry, uv, technique) in [
        (Halo4Entry::StaticPerPixelAo, true, "static_per_pixel_ao"),
        (Halo4Entry::StaticPerVertexAo, false, "static_per_vertex_ao"),
    ] {
        let rows = halo4::object_entries(Some(entry), uv, false);
        assert_eq!(shader_of(rows, VertexKind::Skinned, LIT, &opaque), Some(technique));
        assert_eq!(shader_of(rows, VertexKind::Rigid, LIT, &opaque), None);
        assert_eq!(shader_of(rows, VertexKind::Skinned, TRANSPARENT_ENTRY, &blended), Some("single_pass_single_probe"));
        let fallback = halo4::object_entries(None, uv, false);
        assert_eq!(shader_of(fallback, VertexKind::Skinned, LIT, &opaque), Some("static_probe"));
        let layout = |rows: &[EntrySpec]| {
            let spec = rows.iter().find(|spec| spec.entry == LIT).unwrap();
            mesh_layout(spec.layout, opaque.light, opaque.prt)
        };
        assert_eq!(layout(rows), layout(fallback), "an excluded part has the same buffers");
    }
}

#[test]
fn a_hologram_draws_in_its_own_passes_alone() {
    let probe = "single_pass_single_probe";
    let hologram = |hologram, blend, sort_layer| halo4_object(Look { blend, hologram: Some(hologram), sort_layer, ..Look::default() });
    let normal = GlobalSortLayer::Normal;
    assert_eq!(hologram(HologramKind::Plain, BLENDED, normal), [(HOLOGRAM_OPAQUE, probe)]);
    assert_eq!(hologram(HologramKind::Blended, BLENDED, normal), [(HOLOGRAM_OPAQUE, probe), (HOLOGRAM_BLEND, probe)]);
    assert_eq!(hologram(HologramKind::Blended, OPAQUE, normal), [(HOLOGRAM_OPAQUE, probe)]);
    assert_eq!(hologram(HologramKind::Blended, BLENDED, GlobalSortLayer::PostPass), [(HOLOGRAM_POST_BLOOM, probe)]);
    assert!(hologram(HologramKind::Plain, OPAQUE, GlobalSortLayer::PostPass).is_empty(), "its own blend draws nothing");
}

#[test]
fn halo4_structure_draws_by_its_light_and_its_fog() {
    let form = material(Look { flags: DISABLE_ATMOSPHERE_FOG, ..Look::default() });
    let of = |vertex, entry| shader_of(H4_STRUCTURE, vertex, entry, &case(&form, LightKind::PerPixel, PrtKind::None, OPAQUE));
    assert_eq!([ALBEDO, LIT, TRANSPARENT_ENTRY].map(|entry| of(VertexKind::World, entry)), [Some("albedo"), Some("static_per_pixel"), None]);
    assert_eq!([ALBEDO, LIT, TRANSPARENT_ENTRY].map(|entry| of(VertexKind::Rigid, entry)), [None, None, Some("single_pass_per_pixel")]);
    assert_eq!([VertexKind::World, VertexKind::Rigid].map(|vertex| of(vertex, SHADOW_GENERATE)), [Some("shadow_generate"); 2], "the fog does not matter to a map");

    let form = material(Look::default());
    let lit = |list, light| shader_of(list, VertexKind::Rigid, LIT, &case(&form, light, PrtKind::None, OPAQUE));
    assert_eq!(lit(H4_STRUCTURE, LightKind::None), Some("static_probe"));
    assert_eq!(lit(H4_STRUCTURE, LightKind::PerVertex), Some("static_per_vertex"));
    let of_entry = |entry, light| lit(halo4::structure_entries(entry), light);
    assert_eq!(of_entry(Halo4Entry::StaticPerPixelFloatingShadow, LightKind::PerPixel), Some("static_per_pixel_floating_shadow"));
    assert_eq!(of_entry(Halo4Entry::StaticPerVertexAo, LightKind::PerVertex), Some("static_per_vertex_ao"));
    assert_eq!(of_entry(Halo4Entry::VertexColorLighting, LightKind::None), Some("static_probe"));
}

/// A fog volume is an additive surface, and no pass of such a one takes it.
#[test]
fn a_fog_volume_draws_in_the_passes_of_the_fog_alone() {
    let form = material(Look { blend: AlphaBlendMode::Additive, shader_flags: shader_flags::IS_VOLUME_FOG, ..Look::default() });
    let fog = case(&form, LightKind::PerPixel, PrtKind::None, AlphaBlendMode::Additive);
    let passes = [(VOLUME_FOG_STENCIL, "volume_fog_stencil"), (VOLUME_FOG_DEPTH, "volume_fog_depth")];
    for list in [H4_STRUCTURE, halo4::structure_entries(Halo4Entry::StaticPerPixelAnalytic)] {
        assert_eq!(drawn(list, VertexKind::Rigid, &fog), passes);
        assert!(drawn(list, VertexKind::World, &fog).is_empty());
    }
    let states = passes.map(|(entry, _)| {
        let spec = H4_STRUCTURE.iter().find(|spec| spec.entry == entry).expect("a row");
        EntryForm::of(GameId::Halo4, &Gen3Rules::HALO4, spec, &fog)
    });
    assert!(states.iter().all(|form| form.state.cull == CullKey::NONE && !form.state.depth_write && form.stencil_reference.is_none()));
    let [faces, depths] = states.map(|form| form.state);
    assert_eq!((faces.write_mask, depths.write_mask, faces.stencil), ([0; 4], [RGB; 4], depths.stencil));
    assert!(faces.depth_compare != depths.depth_compare && depths.depth_compare == PassState::default().depth_compare);
}

#[test]
fn a_shadow_policy_names_one_pass() {
    let of = |policy, light| {
        let form = material(Look { blend: BLENDED, policy, ..Look::default() });
        drawn(H4_SHADOW_POLICY, VertexKind::Rigid, &case(&form, light, PrtKind::None, BLENDED))
    };
    assert!(of(TransparentShadowPolicy::None, LightKind::PerPixel).is_empty());
    assert_eq!(of(TransparentShadowPolicy::RenderAsDecal, LightKind::PerPixel), [(ALBEDO_AS_DECAL, "single_pass_as_decal")]);
    let shadowed = |light| of(TransparentShadowPolicy::RenderWithMaterial, light);
    assert_eq!(shadowed(LightKind::PerPixel), [(SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_per_pixel")]);
    assert_eq!(shadowed(LightKind::PerVertex), [(SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_per_vertex")]);
    assert_eq!(shadowed(LightKind::Probe), [(SHADOWED_TRANSPARENT, "single_pass_shadowed_no_fog_single_probe")]);

    let form = material(Look { blend: BLENDED, policy: TransparentShadowPolicy::RenderAsDecal, ..Look::default() });
    let of_an_object = drawn(H4_SHADOW_POLICY, VertexKind::Skinned, &case(&form, LightKind::Probe, PrtKind::None, BLENDED));
    assert_eq!(of_an_object, [(ALBEDO_AS_DECAL, "single_pass_as_decal"), (CAMO, "active_camo"), (CAMO_DEPTH, "active_camo")]);
}

// ------------------------------------------------------------------- forms

/// The game takes the vertex type of a moving face for every entry it draws, so
/// that the light finds the depth of the albedo: no row of a skinned mesh is
/// without its double, and nothing but the vertices differs.
#[test]
fn a_face_that_can_move_has_every_row_of_an_object_twice() {
    let entries = |moves| {
        let ao = [(None, false), (None, true), (Some(Halo4Entry::StaticPerPixelAo), true), (Some(Halo4Entry::StaticPerVertexAo), false)];
        let objects = ao.map(|(ao, uv)| (halo4::object_entries(ao, uv, moves), uv)).into_iter();
        objects.chain([false, true].map(|uv| (halo4::object_shadow_policy(uv, moves), uv))).collect::<Vec<_>>()
    };
    let form = material(Look::default());
    for ((still, uv), (face, _)) in entries(false).into_iter().zip(entries(true)) {
        assert!(still.iter().all(|row| row.vertex != VertexKind::SkinnedBlendshaped), "a mesh that never moves has no such pass");
        let (kept, doubles) = face.split_at(still.len());
        assert!(kept.iter().zip(still).all(|(row, own)| (row.entry, row.vertex, row.layout) == (own.entry, own.vertex, own.layout)));
        let skinned: Vec<_> = still.iter().filter(|row| row.vertex == VertexKind::Skinned).collect();
        assert_eq!(doubles.len(), skinned.len());
        for (double, row) in doubles.iter().zip(skinned) {
            assert_eq!((double.entry, double.state, double.scope), (row.entry, row.state, row.scope));
            assert_eq!((double.vertex, shader_name(double)), (VertexKind::SkinnedBlendshaped, shader_name(row)));
            assert!(matches!(double.shader, ShaderEntry::Technique { vertex_from: Some("skinned_blendshaped"), .. }), "{}", row.entry.0);
            for game in [GameId::Halo4, GameId::Halo2Amp] {
                assert_eq!(halo4::part_reference(game, double, &form), halo4::part_reference(game, row, &form), "{}", row.entry.0);
            }
            for prt in [PrtKind::None, PrtKind::Ambient] {
                let streams = [transfer_stream(prt), uv.then_some(VertexStream::LightmapUv), Some(VertexStream::Blendshape)];
                let streams: Vec<_> = streams.into_iter().flatten().map(|stream| StreamDesc::of(stream, None)).collect();
                let layout = layout_id_with(&VertexLayout::of(LevelVertexLayout::Halo4Skinned), &streams);
                assert_eq!(mesh_layout(double.layout, LightKind::Probe, prt), layout, "{}", row.entry.0);
            }
        }
    }
}

/// Whole parts keep the high bits of their queue, which the scenario decals and
/// the single-pass composite read.
#[test]
fn a_halo4_part_has_the_stencil_reference_of_its_place() {
    let (two_pass, single_pass) = (material(Look::default()), material(Look { flags: FORCE_SINGLE_PASS, ..Look::default() }));
    let of = |game, list: &'static [EntrySpec], vertex, entry, form| {
        let spec = list.iter().find(|spec| spec.entry == entry && spec.vertex == vertex).expect("a row");
        halo4::part_reference(game, spec, form)
    };
    let (halo4, h2a) = (GameId::Halo4, GameId::Halo2Amp);
    for game in [halo4, h2a] {
        for entry in [TRANSPARENT_ENTRY, FRINGE] {
            assert_eq!(of(game, H4_OBJECT, VertexKind::Skinned, entry, &two_pass), Some(0x2F));
        }
        assert_eq!(of(game, H4_SHADOW_POLICY, VertexKind::Skinned, ALBEDO_AS_DECAL, &two_pass), Some(0x2F));
        assert_eq!(of(game, H4_OBJECT, VertexKind::Skinned, LIT, &two_pass), Some(ALBEDO_STENCIL_REFERENCE));
        assert_eq!(of(game, H4_OBJECT, VertexKind::Skinned, ALBEDO, &two_pass), None);
        assert_eq!(of(game, H4_STRUCTURE, VertexKind::Rigid, ALBEDO, &single_pass), Some(DECORATOR_STENCIL_REFERENCE));
        assert_eq!(of(game, H4_STRUCTURE, VertexKind::World, ALBEDO, &single_pass), None);
        assert_eq!(of(game, H4_STRUCTURE, VertexKind::Rigid, LIT, &two_pass), None);
    }
    assert_eq!(of(halo4, H4_STRUCTURE, VertexKind::Rigid, TRANSPARENT_ENTRY, &two_pass), None);
    assert_eq!(of(h2a, H4_STRUCTURE, VertexKind::Rigid, TRANSPARENT_ENTRY, &two_pass), Some(DECORATOR_STENCIL_REFERENCE));
    assert_eq!(of(h2a, H4_SHADOW_POLICY, VertexKind::Rigid, ALBEDO_AS_DECAL, &two_pass), Some(ALBEDO_STENCIL_REFERENCE));
    assert_eq!(of(h2a, H4_SHADOW_POLICY, VertexKind::Rigid, ALBEDO_AS_DECAL, &single_pass), Some(DECORATOR_STENCIL_REFERENCE));
}

#[test]
fn a_form_has_everything_that_depends_on_the_surface() {
    let form = method(*b"rmd ", Some(DecalKind::PreLighting), &[("bump_mapping", "standard"), ("specular", "modulate")]);
    let case = case(&form, LightKind::None, PrtKind::None, BLENDED);
    let row = HALO3_DECAL.iter().find(|spec| (spec.when)(&case)).expect("a row");
    let made = EntryForm::of(GameId::Halo3, &Gen3Rules::HALO3, row, &case);
    assert_eq!((made.vertex, made.stencil_reference, made.pixel), (VertexType::World, Some(0x20), true));
    assert_eq!(made.blend_constant, Some([1.0; 4]), "without a `specular_multiplier`");
    assert_eq!(made.layout, VertexLayout::of(LevelVertexLayout::World).id());
    assert_eq!(made.state.bias, DepthBiasKey::new(DECAL_FLOAT_BIAS, 0.5));

    let foliage = method(*b"rmfl", None, &[]);
    let case = EntryCase { two_sided: true, ..self::case(&foliage, LightKind::Probe, PrtKind::None, OPAQUE) };
    let row = REACH_STRUCTURE.iter().find(|spec| (spec.when)(&case)).expect("a row");
    assert_eq!(EntryForm::of(GameId::HaloReach, &Gen3Rules::REACH, row, &case).state.cull, CullKey::NONE);
}

/// A `specular_multiplier` goes to the blend unit as a byte.
#[test]
fn a_specular_multiplier_is_a_byte() {
    assert_eq!(alpha_as_byte(0.5), [127.0 / 255.0; 4]);
    assert_eq!((alpha_as_byte(-1.0), alpha_as_byte(4.0)), ([0.0; 4], [1.0; 4]));
    let SurfaceShader::Method(plain) = method(*b"rmd ", Some(DecalKind::PreLighting), &[]) else { panic!("a method") };
    let parameter = FinishedParameter { name: "specular_multiplier".into(), value: Gen3Value::Floats([0.2; 4]), bitmap: None, animations: Box::default() };
    let dim = SurfaceShader::Method(Arc::new(FinishedRenderMethod { parameters: Box::new([parameter]), ..(*plain).clone() }));
    assert_eq!(specular_multiplier(&dim), [51.0 / 255.0; 4]);
}

#[test]
fn a_layout_is_that_of_the_mesh_with_its_streams() {
    let with = |layout, stream: VertexStream| layout_id_with(&VertexLayout::of(layout), [&StreamDesc::of(stream, None)]);
    let alone = |layout| VertexLayout::of(layout).id();
    let of = |layout: MeshLayout, light, prt| mesh_layout(layout.id(), light, prt);
    assert_eq!(of(MeshLayout::World, LightKind::PerPixel, PrtKind::Ambient), with(LevelVertexLayout::World, VertexStream::LightmapUv));
    assert_eq!(of(MeshLayout::World, LightKind::PerVertex, PrtKind::None), with(LevelVertexLayout::World, VertexStream::Halo3Light));
    assert_eq!(of(MeshLayout::World, LightKind::Probe, PrtKind::Linear), with(LevelVertexLayout::World, VertexStream::PrtLinear));
    assert_eq!(of(MeshLayout::ReachWorld, LightKind::PerPixel, PrtKind::None), with(LevelVertexLayout::ReachWorld, VertexStream::ReachLightmapUv));
    assert_eq!(of(MeshLayout::ReachWorld, LightKind::PerVertex, PrtKind::None), alone(LevelVertexLayout::ReachWorld));
    assert_eq!(of(MeshLayout::Skinned, LightKind::PerVertex, PrtKind::Ambient), with(LevelVertexLayout::Skinned, VertexStream::VertexColor));
    assert_eq!(of(MeshLayout::ReachSkinned, LightKind::Probe, PrtKind::Ambient), with(LevelVertexLayout::ReachSkinned, VertexStream::PrtAmbient));
    assert_eq!(of(MeshLayout::Halo4Skinned, LightKind::Probe, PrtKind::None), alone(LevelVertexLayout::Halo4Skinned));
    assert_eq!(of(MeshLayout::Placeholder, LightKind::None, PrtKind::None), placeholder_layout().id());
    assert_ne!(of(MeshLayout::Halo3Water, LightKind::None, PrtKind::None), of(MeshLayout::ReachWater, LightKind::None, PrtKind::None));
    let known = alone(LevelVertexLayout::Skinned);
    assert_eq!(mesh_layout(known, LightKind::PerVertex, PrtKind::None), known, "a layout already");
    assert!(every_list().into_iter().flatten().all(|spec| MeshLayout::of(spec.layout).is_some()));
}

// ------------------------------------------------------------------ states

#[test]
fn a_mode_that_only_adds_leaves_the_alpha_alone() {
    for rules in [Gen3Rules::HALO3, Gen3Rules::ODST, Gen3Rules::REACH, Gen3Rules::HALO4, Gen3Rules::H2A] {
        let mask = |blend| (rules.states)(StateRule::Blend, blend).write_mask;
        assert_eq!((mask(AlphaBlendMode::Additive), mask(AlphaBlendMode::Maximum)), ([RGB; 4], [RGB; 4]));
        assert_eq!((mask(BLENDED), mask(AlphaBlendMode::Multiply)), ([RGBA; 4], [RGBA; 4]));
        let opaque = (rules.states)(StateRule::Opaque, OPAQUE);
        assert!(opaque.depth_write && opaque.stencil != StencilKey::NONE);
        assert!(!(rules.states)(StateRule::Lit, OPAQUE).depth_write && !(rules.states)(StateRule::Blend, BLENDED).depth_write);
        let depth = (rules.states)(StateRule::PreAlbedo, OPAQUE);
        assert!(depth.depth_write && depth.write_mask == [0; 4]);
    }
    let structure = (Gen3Rules::HALO3.states)(StateRule::StructureBlend, AlphaBlendMode::Additive);
    assert_eq!(structure.write_mask, [RGBA; 4], "but Halo 3's structure writes it");
}

#[test]
fn a_scenario_decal_writes_only_its_targets() {
    let decals = StencilMode::Halo4(10).key();
    for rules in [Gen3Rules::HALO3, Gen3Rules::ODST, Gen3Rules::REACH, Gen3Rules::HALO4] {
        for rule in [StateRule::Decal { object: false }, StateRule::DecalSpecular { object: false }, StateRule::DecalLit { object: false }] {
            let state = (rules.states)(rule, BLENDED);
            assert_eq!((state.stencil, state.cull, state.bias), (decals, CullKey::NONE, decal_bias()));
            assert!(!state.depth_write);
        }
    }
    let mask = |rules: Gen3Rules, rule| (rules.states)(rule, BLENDED).write_mask;
    assert_eq!(mask(Gen3Rules::HALO3, StateRule::Decal { object: false }), [RGB, 0, 0, 0]);
    assert_eq!(mask(Gen3Rules::REACH, StateRule::DecalSpecular { object: false }), [RGBA, 0, 0, 0]);
    assert_eq!(mask(Gen3Rules::REACH, StateRule::DecalBump), [0, RGBA, 0, 0]);
    assert_eq!(mask(Gen3Rules::HALO4, StateRule::Decal { object: false }), [RGB, 0b0011, 0, 0]);
    assert_eq!(mask(Gen3Rules::HALO4, StateRule::DecalLit { object: false }), [RGB, 0, 0, 0]);
    let modulated = (Gen3Rules::HALO3.states)(StateRule::DecalSpecular { object: false }, BLENDED).blend.map(|key| key.state().expect("a blend"));
    assert_eq!(modulated[0].alpha, blend_factors(wgpu::BlendFactor::Constant, wgpu::BlendFactor::OneMinusSrcAlpha));
    assert_eq!(modulated[0].color, modulated[1].color, "the color blends as the decal says");
}

/// Reach culls a decal on a part (0x14084BAB0) and keeps it off what a single
/// pass drew.
#[test]
fn a_decal_on_a_part_is_culled() {
    let states = Gen3Rules::REACH.states;
    let leave = states(StateRule::Decal { object: true }, BLENDED);
    assert_eq!((leave.cull, leave.write_mask, leave.stencil), (CullKey::BACK, [RGB, 0, 0, 0], StencilMode::Reach(31).key()));
    assert_eq!(states(StateRule::DecalSpecular { object: true }, BLENDED).write_mask, [RGBA, 0, 0, 0]);
    assert_eq!(reach::stencil_reference(StateRule::Decal { object: true }), Some(0x80));
    let marking = (Gen3Rules::HALO4.states)(StateRule::Decal { object: true }, BLENDED);
    assert_eq!((marking.cull, marking.write_mask, marking.stencil), (CullKey::BACK, [RGB, RGB, 0, 0], StencilMode::Halo4(29).key()));
}

#[test]
fn halo4_maps_every_mode_onto_one_that_a_surface_has() {
    use AlphaBlendMode as Mode;
    for (mode, drawn) in [
        (Mode::OpaqueAlphaBlend, Mode::Opaque),
        (Mode::AlphaBlendMax, Mode::AlphaBlend),
        (Mode::AlphaBlendConstant, Mode::AlphaBlend),
        (Mode::AlphaBlendAdditiveTransparent, Mode::Additive),
        (Mode::Multiply, Mode::Multiply),
        (Mode::Minimum, Mode::Opaque),
    ] {
        assert_eq!((halo4::surface_blend(mode), halo4::surface_blend(drawn)), (drawn, drawn));
    }
    let effect = |mode| (Gen3Rules::HALO4.states)(StateRule::Effect, mode).blend[0].state();
    assert_eq!(effect(Mode::OpaqueAlphaBlend), None);
    assert_eq!(effect(Mode::Minimum).map(|blend| blend.color.operation), Some(wgpu::BlendOperation::Min), "an effect has more modes");
    assert_eq!(effect(Mode::AlphaBlendMax), effect(Mode::AlphaBlend));
    let form = material(Look { blend: Mode::Additive, hologram: Some(HologramKind::Blended), ..Look::default() });
    assert_eq!(halo4::blend_of_entry(HOLOGRAM_BLEND, &form), Some(Mode::AlphaBlendMax));
    assert_eq!(halo4::blend_of_entry(HOLOGRAM_POST_BLOOM, &form), Some(Mode::Additive));
    assert_eq!(halo4::blend_of_entry(halo4::PARTICLE_ENTRY, &form), None);
}

// ------------------------------------------------------------------- rules

#[test]
fn trees_sway_at_the_pace_of_their_game() {
    let (halo3, reach) = (Gen3Rules::HALO3.tree_timer, Gen3Rules::REACH.tree_timer);
    assert_eq!((halo3(0.0), reach(0.0)), ([0.0; 4], [0.0; 4]));
    assert!((halo3(1.0)[0] - 0.6).abs() < 1e-5 && (halo3(2.0)[0] - 0.2).abs() < 1e-5);
    assert!((reach(1.0)[0] - 0.625).abs() < 1e-4 && (reach(0.8)[0] - 0.5).abs() < 1e-4);
    assert!(reach(1.61)[0] < 0.02, "a period of 1.6 seconds");
    assert_eq!((Gen3Rules::HALO4.tree_timer)(3.0), [0.0; 4]);
}

/// The stored byte is signed; the weight is where each game's shader reads it.
#[test]
fn a_reach_cube_is_read_at_its_sharpness() {
    let blend = Gen3Rules::REACH.environment_blend;
    let cube = |sharpness| Some(CubeChoice { size: 128, sharpness });
    assert_eq!(blend([None; 2], 1.0), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(blend([cube(0), cube(8)], 0.25), [-6.0, -4.0, 0.0, 0.25]);
    assert_eq!(blend([cube(0xFC), None], 1.0), [-7.0, 0.0, 0.0, 1.0]);
    assert_eq!((Gen3Rules::HALO3.environment_blend)([cube(8); 2], 0.25), [0.25; 4]);
}

// ------------------------------------------------------------ ported rules

/// The depth before the albedo leaves out every shader that cuts holes by its
/// alpha, whatever option of `alpha_test` does it; `none` and `off` hide, and
/// so does a method without the category.
#[test]
fn reach_z_prepass_leaves_out_every_alpha_tested_shader() {
    let hides = |vertex, group, options: &[(&str, &str)]| {
        let form = method(group, None, options);
        shader_of(REACH_STRUCTURE, vertex, Z_PREPASS, &case(&form, LightKind::PerPixel, PrtKind::None, OPAQUE)).is_some()
    };
    for vertex in [VertexKind::World, VertexKind::Rigid] {
        for group in [*b"rmsh", *b"rmtr"] {
            assert!(hides(vertex, group, &[]), "{group:?}: no alpha_test category");
            for (option, hidden) in [("none", true), ("off", true), ("simple", false), ("on", false), ("multiply_map", false), ("from_albedo_alpha", false), ("from_texture", false)] {
                assert_eq!(hides(vertex, group, &[("alpha_test", option)]), hidden, "{group:?} {vertex:?}, alpha_test {option}");
            }
        }
    }
}

/// Reach draws a light with `dynamic_light_hq_shadows` where the shader has
/// that entry, else with `dynamic_light`: the rows are tried in this order.
#[test]
fn reach_lights_take_the_hq_shadows_entry_first() {
    let form = method(*b"rmsh", None, &[]);
    let in_order = |list: &[EntrySpec], vertex, light| {
        let case = case(&form, light, PrtKind::None, OPAQUE);
        list.iter().filter(|spec| spec.vertex == vertex && spec.entry == DYNAMIC_LIGHT && (spec.when)(&case)).map(shader_name).collect::<Vec<_>>()
    };
    let both = ["dynamic_light_hq_shadows", "dynamic_light"];
    for vertex in [VertexKind::World, VertexKind::Rigid] {
        assert_eq!(in_order(REACH_STRUCTURE, vertex, LightKind::PerPixel), both, "{vertex:?}");
    }
    assert_eq!(in_order(REACH_OBJECT, VertexKind::Skinned, LightKind::Probe), both);
}

/// `generate_holograms`: pass 0 opaque, writing its depth; pass 2 the color
/// over what is there and the larger alpha (`alpha_blend_max`, both factors
/// one), its depth not written; pass 3 the material's own blend, which leaves
/// the alpha alone where it only adds. Back faces are culled unless the part is
/// two-sided.
#[test]
fn the_hologram_states_follow_generate_holograms() {
    let state = |entry, blend, two_sided| {
        let form = material(Look { blend, hologram: Some(HologramKind::Blended), ..Look::default() });
        let spec = H4_OBJECT.iter().find(|spec| spec.entry == entry).expect("a row");
        let case = EntryCase { two_sided, ..case(&form, LightKind::Probe, PrtKind::None, blend) };
        EntryForm::of(GameId::Halo4, &Gen3Rules::HALO4, spec, &case).state
    };
    let opaque = state(HOLOGRAM_OPAQUE, AlphaBlendMode::Additive, false);
    assert!(opaque.depth_write && opaque.blend[0].state().is_none());
    assert_eq!(opaque.cull, CullKey::BACK);

    let max = state(HOLOGRAM_BLEND, BLENDED, false);
    let blend = max.blend[0].state().expect("alpha_blend_max blends");
    assert_eq!(blend.alpha, wgpu::BlendComponent { operation: wgpu::BlendOperation::Max, ..blend_factors(wgpu::BlendFactor::One, wgpu::BlendFactor::One) });
    assert_eq!(blend.color, blend_factors(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha));
    assert!(!max.depth_write);
    assert_eq!((max.write_mask[0], max.cull), (RGBA, CullKey::BACK));
    assert_eq!(state(HOLOGRAM_BLEND, BLENDED, true).cull, CullKey::NONE);

    let additive = state(HOLOGRAM_POST_BLOOM, AlphaBlendMode::Additive, false);
    let alpha = state(HOLOGRAM_POST_BLOOM, BLENDED, false);
    assert!(!additive.depth_write && !alpha.depth_write && additive.blend[0].state().is_some());
    assert_eq!((additive.write_mask[0], alpha.write_mask[0]), (RGB, RGBA));
    assert_ne!(additive.blend, alpha.blend);
}

/// `draw_camo`: the color and the alpha both blend by the source's alpha (not
/// wgpu's `ALPHA_BLENDING`, which keeps one on the alpha), and the depth is not
/// written; the camouflage's depth draw writes depth and no color. Its pull
/// toward the eye over a lit base is FINDINGS row 40, tested with its fix.
#[test]
fn the_camo_states_follow_draw_camo() {
    let camo = (Gen3Rules::HALO4.states)(StateRule::Camouflage, BLENDED);
    let blend = camo.blend[0].state().expect("a blend");
    assert_eq!(blend.color, blend.alpha);
    assert_eq!(blend.alpha, blend_factors(wgpu::BlendFactor::SrcAlpha, wgpu::BlendFactor::OneMinusSrcAlpha));
    assert_ne!(blend, wgpu::BlendState::ALPHA_BLENDING);
    assert!(!camo.depth_write);
    let depth = (Gen3Rules::HALO4.states)(StateRule::CamouflageDepth, BLENDED);
    assert!(depth.depth_write && depth.write_mask == [0; 4]);
    for list in [H4_OBJECT, H4_SHADOW_POLICY] {
        let rule = |entry| list.iter().find(|spec| spec.entry == entry).map(|spec| spec.state);
        assert_eq!((rule(CAMO), rule(CAMO_DEPTH)), (Some(StateRule::Camouflage), Some(StateRule::CamouflageDepth)));
    }
}

/// The stencil after a draw of `reference` under `key` over `stored`, the
/// depth test passing; `None`: the pixel is not drawn.
fn stencil_after(key: StencilKey, reference: u32, stored: u32) -> Option<u32> {
    use wgpu::{CompareFunction as C, StencilOperation as O};
    let state = key.state();
    let (asked, there) = (reference & state.read_mask, stored & state.read_mask);
    let passes = match state.front.compare {
        C::Never => false,
        C::Less => asked < there,
        C::Equal => asked == there,
        C::LessEqual => asked <= there,
        C::Greater => asked > there,
        C::NotEqual => asked != there,
        C::GreaterEqual => asked >= there,
        C::Always => true,
    };
    let written = match state.front.pass_op {
        O::Replace => reference,
        O::Zero => 0,
        _ => stored,
    };
    passes.then_some((stored & !state.write_mask) | (written & state.write_mask))
}

/// Halo 3: a decorator stamps bit 5 (its stage's reference 0x20, Sapien
/// 0x1407EB7E0). A floor drawn over it in mode 16 with the level's reference
/// (0, whole: fade step 31) clears the bit again, so a scenario decal (mode
/// 10, reference 0x20) covers the floor whole, whatever the dither under it.
/// The control: the floor in a state without stencil keeps the bit, and the
/// decal leaves a hole in the decorator's shape.
#[test]
fn a_floor_over_a_hidden_decorator_keeps_the_decal_whole() {
    use crate::rasterizer::rasterizer_stencil_modes::fade_reference;
    use crate::render::render_stages::StippleMode;
    let floor = (Gen3Rules::HALO3.states)(StateRule::Opaque, OPAQUE).stencil;
    let decal = (Gen3Rules::HALO3.states)(StateRule::Decal { object: false }, BLENDED).stencil;
    let level = fade_reference(StippleMode::Halo3, 255, 0).expect("a whole part draws");
    for dither in 0..32 {
        let stamped = 0x20 | dither;
        let covered = stencil_after(floor, level, stamped).expect("the whole floor draws over any dither");
        assert_eq!(covered & 0x20, 0, "the floor clears the decorator's bit");
        assert!(stencil_after(decal, DECAL_STENCIL_REFERENCE, covered).is_some(), "the decal covers the floor");
        let control = stencil_after(StencilKey::NONE, level, stamped).unwrap();
        assert!(stencil_after(decal, DECAL_STENCIL_REFERENCE, control).is_none(), "control: the decal stays off the kept bit");
    }
}

/// Halo 3: an object draws in mode 16 with its stage's reference (bit 5,
/// 0x20), so a scenario decal over it (mode 10) stays off it, as the game
/// keeps decals off objects. The control: the level's reference (0) leaves
/// bit 5 clear and the decal covers it.
#[test]
fn decals_skip_objects() {
    use crate::rasterizer::rasterizer_stencil_modes::fade_reference;
    use crate::render::render_stages::StippleMode;
    let object = (Gen3Rules::HALO3.states)(StateRule::Opaque, OPAQUE).stencil;
    let decal = (Gen3Rules::HALO3.states)(StateRule::Decal { object: false }, BLENDED).stencil;
    for dither in 0..32 {
        let as_object = stencil_after(object, fade_reference(StippleMode::Halo3, 255, 0x20).unwrap(), dither).expect("a whole object draws");
        assert!(stencil_after(decal, DECAL_STENCIL_REFERENCE, as_object).is_none(), "the decal skips the object");
        let as_level = stencil_after(object, fade_reference(StippleMode::Halo3, 255, 0).unwrap(), dither).unwrap();
        assert!(stencil_after(decal, DECAL_STENCIL_REFERENCE, as_level).is_some(), "control: with bit 5 clear the decal covers it");
    }
}
