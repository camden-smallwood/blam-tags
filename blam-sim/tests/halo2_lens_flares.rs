//! Halo 2's lens flare runtime form and render inputs.

mod visibility_common;

use blam_sim::effects::lens_flares::{CoronaRotation, FlareInput, FlareRules, LensFlareDefinition, OcclusionSize};
use blam_sim::objects::object_functions::FunctionsAt;
use blam_sim::render::render_lens_flares::FlareListing;
use blam_sim::render::render_lens_flares_halo2::Halo2LevelFlares;
use blam_sim::render::render_view::{View, look_along, reversed_projection};
use blam_sim::tag_files::TagKit;
use blam_tags::game::GameId;
use blam_sim::scenario::scenario_layers::{Category, LayerKind};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_tags::{TagFieldData, TagReferenceData};
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};
use visibility_common::Documents;

const SUN: &str = r"scenarios\skies\solo\earthcity\sun_earthcity";
const MIDSHIP: &str = r"scenarios\multi\midship\midship";
/// midship's one palette light with a lens flare (`emerg_flare`). Its colors
/// are too dark for the light to count: diffuse 0.114 gray, specular black,
/// a squared length of 0.039.
const DIM_FLARED_LIGHT: &str = r"scenarios\objects\lights\generic\frustum_red";
/// A kit light with a lens flare (`small_white`) whose colors count: diffuse
/// and specular (0.925, 0.922, 0.824). 01a's palette names it.
const FLARED_LIGHT: &str = r"scenarios\objects\lights\human\military\octangonal_small_spot\octangonal_small_spot";

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-3 * b.abs().max(1.0)
}

#[test]
fn kit_sun_flare_reads_and_draws() {
    let Some(root) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions_root = definitions_root();
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo2), definitions_root: definitions_root.clone() };
    let tags = TagKit::of_source(&source, &definitions_root).tags();
    let Ok(flare) = tags.runtime::<LensFlareDefinition>((b"lens", SUN), &()) else { panic!("could not load {SUN}") };
    assert_eq!(flare.reflections.len(), 11);
    assert!(flare.reflections.iter().all(|reflection| reflection.image.is_some_and(|image| image < 7)));
    assert_eq!(flare.reflections.iter().filter_map(|reflection| reflection.image).max(), Some(6));
    assert_eq!(flare.cones[0], 0.0);
    assert!(close(flare.cones[1], 20f32.to_radians()));
    assert!(close(flare.cones_cos[1], 20f32.to_radians().cos()));
    assert_eq!((flare.rotation, flare.occlusion.size), (CoronaRotation::RotationTranslation, OcclusionSize::Radius(50.0)));
    assert!(close(flare.rotation_scale, 60f32.to_radians()));
    assert!(flare.flags.sun);
    assert_eq!(flare.corona_scale, [1.0; 2]);
    let reflection = &flare.reflections[1];
    assert_eq!(reflection.image, Some(1));
    assert!(reflection.flags.radius_by_distance);
    assert!(close(reflection.position, 0.15) && close(reflection.radius.evaluate(0.0, 0.0), 0.025));
    assert!(close(reflection.brightness.evaluate(0.0, 0.0), 0.8));
    assert_eq!(reflection.modulation, 1.0);
    assert!(tags.runtime::<LensFlareDefinition>((b"lens", r"scenarios\skies\solo\earthcity\no_such_flare"), &()).is_err());

    let forward = [1.0, 0.0, 0.0];
    let up = [0.0, 0.0, 1.0];
    let view = View {
        forward,
        view: look_along([0.0; 3], forward, up),
        projection: reversed_projection(1.2, 4.0 / 3.0, 0.06, Some(1024.0)),
        size: [640, 480],
        ..View::default()
    };
    let input = FlareInput {
        position: [1023.875, 0.0, 0.0], forward: [-1.0, 0.0, 0.0], up, color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0,
    };
    assert!(flare.accepts(&input, &view));
    let [Some(outer), _] = flare.patches(&input, &view) else { panic!("missing sun square") };
    assert_eq!((outer.center, outer.radius, outer.offset), (input.position, 50.0, 0.0));
    let mut sprites = Vec::new();
    flare.sprites(&input, FunctionsAt::EMPTY, &view, 0.0, 0.0, &mut sprites);
    assert!(sprites.is_empty());
    flare.sprites(&input, FunctionsAt::EMPTY, &view, 0.0, 1.0, &mut sprites);
    assert!(!sprites.is_empty());
    assert!(sprites.iter().all(|sprite| sprite.center == input.position));
    assert!(!flare.accepts(&FlareInput { age: 1.0, ..input }, &view));
}

#[test]
fn halo2_puts_the_picture_top_below_the_sprite_center() {
    let corner = |turn| {
        let [right, top] = FlareRules::HALO2.quad.axes([2.0, 1.0], turn);
        [right[0] + top[0], right[1] + top[1]]
    };
    assert_eq!(corner(0.0), [2.0, -1.0]);
    let turned = corner(std::f32::consts::FRAC_PI_2);
    assert!(close(turned[0], -1.0) && close(turned[1], -2.0));
}

/// No scenario of the kit places a light whose tag names a `lens flare`: every
/// light row of every Halo 2 scenario names a light without one. midship's
/// palette has one, `frustum_red` (`emerg_flare`), which none of its 13 rows
/// picks (they are `sphere_blue` and `sphere_white`, all `lightmaps only`).
/// This is midship with every row pointed at that palette entry, as a designer
/// picks one, and the entry naming `light`; Sapien makes such a `lightmaps
/// only` light for its flare alone (`0x9F6E20`: the tag's flare index at +0xA4
/// is not NONE). The rows are those of the layer the level reads its lights
/// from: midship names a `scenario_lights_resource` (`lights`, `light
/// palette`), so the scenario's own `light volumes` are stale and the edit goes
/// into the resource.
fn midship_with_flared_lights(light: &str) -> Option<(Documents, LoadedLevel)> {
    let documents = Documents::over_kit(GameId::Halo2)?;
    let stored = visibility_common::loaded_level(&documents.kit.tags(), MIDSHIP, None);
    let layer = stored.scenario.layers.iter().find(|layer| layer.categories.contains(&Category::LightVolumes)).expect("midship reads its lights from a layer");
    let (block, palette) = match layer.kind {
        LayerKind::Scenario | LayerKind::Child => ("light volumes", "light volumes palette"),
        LayerKind::Resource | LayerKind::BspLayer(_) => ("lights", "light palette"),
    };
    let key = layer.key.clone();
    documents.edit(&key, |tag| {
        let (flared, rows) = {
            let root = tag.root();
            let entries = root.elements(palette);
            let flared = entries.iter().position(|entry| entry.reference("name").is_some_and(|named| named.name.eq_ignore_ascii_case(DIM_FLARED_LIGHT)));
            (flared, root.elements(block).len())
        };
        let flared = flared.expect("midship's light palette has frustum_red");
        let name = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"ligh"), light.to_owned())) };
        tag.root_mut().field_path_mut(&format!("{palette}[{flared}]/name")).expect("a palette entry's light").set(TagFieldData::TagReference(name)).expect("a light reference");
        let flared = i16::try_from(flared).expect("a short index");
        assert!(rows > 0, "midship places lights");
        for row in 0..rows {
            let path = format!("{block}[{row}]/type");
            tag.root_mut().field_path_mut(&path).expect("a light's palette index").set(TagFieldData::ShortBlockIndex(flared)).expect("a palette index");
        }
    });
    let level = visibility_common::loaded_level(&documents.kit.tags(), MIDSHIP, None);
    assert!(
        level.scenario.light_volumes.iter().all(|placed| placed.definition.as_ref().is_some_and(|tag| tag.path.eq_ignore_ascii_case(light))),
        "the load reads the edited rows"
    );
    Some((documents, level))
}

/// A placed light's flare is given while its light still counts at the eye's
/// distance and none once that distance has faded the light out (M `0x9F7580`
/// asks `0x9F94D0`), whatever clusters the view reached. On midship with its
/// lights pointed at `octangonal_small_spot` ([`midship_with_flared_lights`]).
#[test]
fn a_light_faded_out_by_its_distance_submits_no_flare() {
    let Some((documents, level)) = midship_with_flared_lights(FLARED_LIGHT) else { return };
    let tags = documents.kit.tags();
    let flares = Halo2LevelFlares::load(&level, &tags, &mut Vec::new());
    let lights: Vec<usize> = (0..flares.flares.len()).filter(|&at| matches!(flares.flares[at].listing, FlareListing::Light(_))).collect();
    assert!(!lights.is_empty(), "midship's lights have lens flares");
    let mut shown = 0;
    for at in lights {
        let [x, y, z] = flares.flares[at].flare.input.position;
        for time in [0.0, 0.5, 1.0, 2.0, 4.0] {
            assert!(flares.input(at, [x + 10_000.0, y, z], time).is_none(), "the flare of light {at} 10000 units away at {time} s");
        }
        shown += usize::from([0.0, 0.5, 1.0, 2.0, 4.0].into_iter().any(|time| flares.input(at, [x, y, z], time).is_some()));
    }
    assert!(shown > 0, "a light gives its flare to an eye where it stands");
}

/// A light whose colors are too dark gives no flare anywhere: Sapien counts a
/// light (`0x9F7580`) only while the squared length of its diffuse (+0xD4) or
/// its specular (+0xE0) is over 0.05 (`0xC4AB54`), and a placed light takes
/// those as its tag's upper bounds, before its brightness (`0x9F8ACA`).
/// `frustum_red`'s are 0.114 gray and black, 0.039: midship with its lights
/// pointed at it lists their flares, and none is ever given.
#[test]
fn a_light_too_dark_to_count_gives_no_flare() {
    let Some((documents, level)) = midship_with_flared_lights(DIM_FLARED_LIGHT) else { return };
    let tags = documents.kit.tags();
    let flares = Halo2LevelFlares::load(&level, &tags, &mut Vec::new());
    let lights: Vec<usize> = (0..flares.flares.len()).filter(|&at| matches!(flares.flares[at].listing, FlareListing::Light(_))).collect();
    assert!(!lights.is_empty(), "frustum_red's lights list their lens flares");
    for at in lights {
        let [x, y, z] = flares.flares[at].flare.input.position;
        for time in [0.0, 0.5, 1.0, 2.0, 4.0] {
            assert!(flares.input(at, [x, y, z], time).is_none(), "the flare of too dark a light {at} at {time} s");
        }
    }
}

/// A view from `eye` looking at `target`.
fn looking_at(eye: [f32; 3], target: [f32; 3]) -> View {
    let delta: [f32; 3] = std::array::from_fn(|axis| target[axis] - eye[axis]);
    let length = delta.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
    let forward = delta.map(|axis| axis / length);
    let up = if forward[2].abs() > 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 0.0, 1.0] };
    View {
        position: eye,
        forward,
        view: look_along(eye, forward, up),
        projection: reversed_projection(1.2, 4.0 / 3.0, 0.06, Some(1024.0)),
        size: [640, 480],
        ..View::default()
    }
}

/// A level's sky gives its sun's flare: looking along the sky light's
/// direction from the level's start, the flare is submitted and draws its
/// sprites; looking away, it is not. (Ported from Baboon
/// `next/level/halo2_compose.rs`, whose GPU picture stays with the host.)
fn sun_flare_shows(scenario: &str) {
    let Some(kit) = visibility_common::kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let level = visibility_common::loaded_level(&tags, scenario, None);
    let flares = Halo2LevelFlares::load(&level, &tags, &mut Vec::new());
    let skies: Vec<usize> = (0..flares.flares.len()).filter(|&at| matches!(flares.flares[at].listing, FlareListing::Sky(_))).collect();
    eprintln!("{scenario}: {} flares, {} of skies", flares.flares.len(), skies.len());
    assert!(!skies.is_empty(), "{scenario}: its sky has no lens flare");
    let eye = level.start.as_ref().map_or([0.0; 3], |start| start.position);
    let mut shown = 0;
    for at in skies {
        let definition = &flares.flares[at].flare.definition;
        let input = flares.input(at, eye, 0.0).expect("a sky's flare is always given");
        let toward = looking_at(eye, input.position);
        let away = looking_at(eye, std::array::from_fn(|axis| 2.0 * eye[axis] - input.position[axis]));
        assert!(!definition.accepts(&input, &away), "{scenario}: a sun behind the eye is submitted");
        if definition.accepts(&input, &toward) {
            let mut sprites = Vec::new();
            definition.sprites(&input, FunctionsAt::EMPTY, &toward, 0.0, 1.0, &mut sprites);
            shown += usize::from(!sprites.is_empty());
        }
    }
    assert!(shown > 0, "{scenario}: no sun flare draws when looked at");
}

#[test]
fn headlong_draws_its_sun_flare() {
    sun_flare_shows(r"scenarios\multi\headlong\headlong");
}

#[test]
fn waterworks_draws_its_sun_flare() {
    sun_flare_shows(r"scenarios\multi\waterworks\waterworks");
}

/// Every placed light with a flare gives it to an eye a few units in front of
/// it, where it is submitted and draws its sprites; the kit's levels place none,
/// so this is midship with its lights pointed at `octangonal_small_spot`
/// ([`midship_with_flared_lights`]). The control: the kit's midship as stored
/// has no light flare at all. (Ported from Baboon `next/level/halo2_compose.rs`,
/// whose GPU picture and the wall that hides a flare stay with the host.)
#[test]
fn scenario_lights_draw_their_flares() {
    let Some((documents, level)) = midship_with_flared_lights(FLARED_LIGHT) else { return };
    let tags = documents.kit.tags();
    let of_lights = |flares: &Halo2LevelFlares| -> Vec<usize> {
        (0..flares.flares.len()).filter(|&at| matches!(flares.flares[at].listing, FlareListing::Light(_))).collect()
    };
    let Some(kit) = visibility_common::kit(GameId::Halo2) else { return };
    let stored = visibility_common::loaded_level(&kit.tags(), MIDSHIP, None);
    assert!(of_lights(&Halo2LevelFlares::load(&stored, &kit.tags(), &mut Vec::new())).is_empty(), "the control: midship as stored places no light with a flare");
    let flares = Halo2LevelFlares::load(&level, &tags, &mut Vec::new());
    let lights = of_lights(&flares);
    let mut drawn = 0;
    for at in &lights {
        let running = &flares.flares[*at].flare;
        let [x, y, z] = running.input.position;
        let forward = running.input.forward;
        let eye = [x + 2.0 * forward[0], y + 2.0 * forward[1], z + 2.0 * forward[2]];
        let Some(input) = (0..8).find_map(|step| flares.input(*at, eye, f64::from(step) * 0.5)) else { continue };
        let view = looking_at(eye, input.position);
        if !running.definition.accepts(&input, &view) {
            continue;
        }
        let mut sprites = Vec::new();
        running.definition.sprites(&input, FunctionsAt::EMPTY, &view, 0.0, 1.0, &mut sprites);
        drawn += usize::from(!sprites.is_empty());
    }
    eprintln!("{MIDSHIP}: {} lights with a flare, {drawn} drawn from in front", lights.len());
    assert!(drawn > 0, "no placed light's flare draws");
}
