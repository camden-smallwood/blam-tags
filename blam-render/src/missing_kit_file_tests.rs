//! A kit that lacks a shader's source: the pass that needs it is left out, one
//! note names the file or folder, and the rest of the level draws.

use blam_sim::game::game_rules::GameRules;
use blam_sim::tag_files::kit_files::DRAWN_PLAINLY;
use blam_tags::game::GameId;

use crate::harness::world_shot::{Picture, WorldShot};
use crate::render::render_frame_ids::StageId;

const SIZE: [u32; 2] = [640, 360];
const A30: &str = r"levels\a30\a30";
const OLD_MOMBASA: &str = r"scenarios\solo\03a_oldmombasa\03a_oldmombasa";
const GUARDIAN: &str = r"levels\multi\guardian\guardian";

/// The stages that draw a level's surfaces and objects, whatever the game.
const SURFACES: [StageId; 8] = [
    StageId::Sky, StageId::Lightmap, StageId::StructureDiffuse, StageId::Environment, StageId::Objects, StageId::Albedo, StageId::StaticLighting,
    StageId::SinglePass,
];

/// What is left of a level without a file.
enum Rest {
    /// Every surface and object, as with the whole kit.
    Surfaces,
    /// The surfaces, in a plain look: the folder held their shaders too.
    Plain,
}

fn drawn(shot: &mut WorldShot, case: &str) -> Picture {
    let rules = GameRules::of(shot.preview.world.assets.game).camera;
    let input = shot.input(shot.opening_camera().view(rules, SIZE));
    let picture = shot.draw(&input);
    assert!(!picture.stats.picture_held && picture.stats.draws_waiting == 0, "{case}: picture held: {:?}", picture.stats);
    assert_eq!(picture.stats.pipelines_failed, 0, "{case}: failed draws: {:?}", picture.stats.errors);
    assert!(picture.stats.errors.is_empty(), "{case}: {:?}", picture.stats.errors);
    picture
}

fn has(picture: &Picture, id: StageId) -> bool {
    picture.frame.stages.stages.iter().any(|stage| stage.id == id)
}

/// The notes of `shot` that name `thing`.
fn naming<'a>(shot: &'a WorldShot, thing: &str) -> Vec<&'a str> {
    shot.preview.notes.iter().map(|note| &**note).filter(|note| note.contains(thing)).collect()
}

/// The opening view of `scenario` without the file or folder `missing` of the
/// kit, which the note calls `named`.
fn draws_without(game: GameId, scenario: &str, missing: &str, named: &str, rest: &Rest) {
    let Some(mut whole) = WorldShot::level(game, scenario, None) else { return };
    let Some(mut less) = WorldShot::level_missing(game, scenario, &[missing]) else { return };
    let case = format!("{game} without {missing}");
    assert_eq!(naming(&whole, named), [""; 0], "{game}: the whole kit");
    let notes = naming(&less, named);
    assert_eq!(notes.len(), 1, "{case}: {notes:#?}");
    if matches!(rest, Rest::Plain) {
        // Not one more for each surface, model and sky that wanted a file of it.
        let new: Vec<&str> = less.preview.notes.iter().filter(|note| !whole.preview.notes.contains(note)).map(|note| &**note).collect();
        assert_eq!(new, notes, "{case}");
        assert!(notes[0].contains(DRAWN_PLAINLY), "{case}: {}", notes[0]);
    }

    let whole = drawn(&mut whole, game.as_str());
    let less = drawn(&mut less, &case);
    assert!(less.ldr.as_chunks::<4>().0.iter().any(|texel| texel[..3] != less.ldr[..3]), "{case}: the picture is one color");
    let covered = whole.depth.iter().filter(|&&depth| depth > 0.0).count();
    assert!(covered > 0, "{game}: the opening view sees no geometry");
    match rest {
        Rest::Surfaces => {
            for id in SURFACES {
                assert_eq!(has(&less, id), has(&whole, id), "{case}: {}", id.name());
            }
            let same = whole.depth.iter().zip(&less.depth).filter(|(whole, less)| **whole > 0.0 && (*whole - *less).abs() <= 1.0e-6).count();
            assert!(same * 100 >= covered * 99, "{case}: {same} of {covered} pixels show the same surface");
        }
        Rest::Plain => {
            let still = whole.depth.iter().zip(&less.depth).filter(|(whole, less)| **whole > 0.0 && **less > 0.0).count();
            assert!(still * 100 >= covered * 90, "{case}: {still} of {covered} pixels still show a surface");
        }
    }
}

#[test]
fn halo_ce_without_its_pixel_shaders() {
    draws_without(GameId::HaloCe, A30, r"shaders\fx", r"shaders\fx", &Rest::Plain);
}

#[test]
fn halo_ce_without_its_vertex_shaders() {
    draws_without(GameId::HaloCe, A30, r"shaders\vsh", r"shaders\vsh", &Rest::Plain);
}

#[test]
fn halo_ce_without_the_shader_of_its_flares() {
    draws_without(GameId::HaloCe, A30, r"shaders\fx\widget_sprite.psh", r"shaders\fx\widget_sprite.psh", &Rest::Surfaces);
}

#[test]
fn halo_2_without_the_program_that_holds_shaders() {
    draws_without(GameId::Halo2, OLD_MOMBASA, "halo2_tag_test.exe", "halo2_tag_test.exe", &Rest::Surfaces);
}

#[test]
fn halo_3_without_its_final_composite() {
    draws_without(GameId::Halo3, GUARDIAN, r"tags\shaders\final_composite_hlsl.hlsl_include", r"shaders\final_composite_hlsl", &Rest::Surfaces);
}

/// The four filters and the soft shadow all include this one.
#[test]
fn halo_3_without_its_shadow_shader() {
    draws_without(GameId::Halo3, GUARDIAN, r"tags\shaders\shadow_apply_hlsl.hlsl_include", r"shaders\shadow_apply_hlsl", &Rest::Surfaces);
}
