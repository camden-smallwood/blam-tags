//! What placed Halo 2 objects play at rest (`rest_animation`), on the kit:
//!
//! - a living marine idles and a dead one lies in `landing_dead`, four frames
//!   before its end;
//! - the hunter's particle cannon has the class and label its graph is
//!   searched by;
//! - a scorpion stands on the last frame of `opening`, and of `closing` when
//!   it is placed closed, with its eight treads over it;
//! - a warthog lays its steering and its ground speeds before its wheels.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use std::sync::Arc;

use blam_sim::animations::clip_poses::ObjectClips;
use blam_sim::animations::model_animations::AnimationGraphChain;
use blam_sim::objects::object_definitions::{ObjectDefinition, ObjectRole};
use blam_sim::objects::object_rest_pose::{HeldFrame, OverlayDrive, RestBase, armed_rest_animation, rest_animation};
use blam_sim::objects::placed_state::{Life, Opening, PlacedState};
use blam_sim::tag_files::{TagKit, Tags};
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::test_kits::{definitions_root, kit_tags};

const ALIVE: PlacedState = PlacedState { life: Life::Alive, opening: Opening::AsDefined };

fn halo2_tags() -> Option<Tags> {
    let root = kit_tags("BLAM_TEST_H2EK")?;
    let source = TagSource::LooseFolder { root, game: Some(GameId::Halo2), definitions_root: definitions_root() };
    Some(TagKit::of_source(&source, &definitions_root()).tags())
}

fn animated(tags: &Tags, group: [u8; 4], path: &str) -> (Arc<ObjectDefinition>, Arc<AnimationGraphChain>) {
    let definition = tags.runtime::<ObjectDefinition>((&group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    let chain = ObjectClips::new(tags).chain(&definition).unwrap_or_else(|| panic!("{path} has no animation graph"));
    (definition, chain)
}

#[test]
fn units_idle_and_the_dead_lie() {
    let Some(tags) = halo2_tags() else { return };
    let (marine, chain) = animated(&tags, *b"bipd", "objects\\characters\\marine\\marine");
    let idle = chain.find_action("combat", "unarmed", "any", "idle").expect("the marine's idle");
    assert_eq!(rest_animation(&marine, Some(&chain), ALIVE).base, RestBase::Idle(idle));
    let death = chain.find_action("combat", "unarmed", "any", "landing_dead").expect("the marine's death");
    let dead = rest_animation(&marine, Some(&chain), PlacedState { life: Life::PlacedDead, ..ALIVE });
    assert_eq!(dead.base, RestBase::Held { clip: death, frame: HeldFrame::FromEnd(4) });
    assert_eq!(rest_animation(&marine, None, ALIVE).base, RestBase::Default, "nothing to play");
}

#[test]
fn a_unit_idles_by_its_weapon() {
    let Some(tags) = halo2_tags() else { return };
    let cannon = "objects\\characters\\hunter\\hunter_particle_cannon\\hunter_particle_cannon";
    let cannon = tags.runtime::<ObjectDefinition>((b"weap", cannon), &()).unwrap_or_else(|error| panic!("{cannon}: {error}"));
    let ObjectRole::Weapon(cannon) = &cannon.role else { panic!("the cannon is a weapon") };
    assert_eq!((cannon.class.as_str(), cannon.label.as_str()), ("unarmed", "hfr"));
    let (hunter, chain) = animated(&tags, *b"bipd", "objects\\characters\\hunter\\hunter");
    let idle = chain.find_action("combat", "unarmed", "hfr", "idle").expect("the hunter's idle");
    assert_eq!(armed_rest_animation(&hunter, Some(&chain), ALIVE, Some(cannon)).base, RestBase::Idle(idle));
}

#[test]
fn parked_vehicles_stand_open_on_their_suspension() {
    let Some(tags) = halo2_tags() else { return };
    let (scorpion, chain) = animated(&tags, *b"vehi", "objects\\vehicles\\scorpion\\scorpion");
    for (opening, action) in [(Opening::AsDefined, "opening"), (Opening::Closed, "closing")] {
        let clip = chain.find_action("combat", "unarmed", "any", action).unwrap_or_else(|| panic!("the scorpion's {action}"));
        let rest = rest_animation(&scorpion, Some(&chain), PlacedState { opening, ..ALIVE });
        assert_eq!(rest.base, RestBase::Held { clip, frame: HeldFrame::Last }, "{action}");
        assert_eq!(rest.overlays.len(), 8, "{action}: {:?}", rest.overlays);
        assert!(rest.overlays.iter().all(|overlay| overlay.drive == OverlayDrive::Fixed(0.0)), "{action}: {:?}", rest.overlays);
    }

    let (warthog, chain) = animated(&tags, *b"vehi", "objects\\vehicles\\warthog\\warthog");
    let overlays = rest_animation(&warthog, Some(&chain), ALIVE).overlays;
    let names: Vec<&str> = overlays.iter().map(|overlay| chain.clip(overlay.clip).name.as_str()).collect();
    eprintln!("the warthog's overlays: {names:?}");
    assert!(overlays.len() > 3, "three for its motion, then its wheels: {names:?}");
    assert!(names[0].contains("steering") && names[1].contains("ground_speed") && names[2].contains("ground_speed_rear"), "{names:?}");
}
