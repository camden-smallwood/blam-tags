//! G-H2c's rest pose gates (`object_rest_pose_halo2`) on the kit:
//!
//! - the hunter's definition arms it with `hunter_particle_cannon`, whose
//!   class and type are read (`unarmed`, `hfr`); the marine has no initial
//!   weapon (the control), nor does a definition that will not read;
//! - the rest pose of each follows: both idle in `combat:unarmed`, the
//!   hunter's type its weapon's, the marine's `any`.
//!
//! Kit from `BLAM_TEST_H2EK` (root) through `blam_tags::test_kits`. Release
//! only.

use blam_sim::objects::object_placement::ObjectType;
use blam_sim::objects::object_rest_pose_halo2::{Halo2RestClip, halo2_initial_weapon, halo2_rest_pose};
use blam_sim::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::game::GameId;
use blam_tags::test_kits::{definitions_root, kit_tags};

fn biped(path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(*b"bipd")), path: path.to_owned() }
}

#[test]
fn units_take_their_initial_weapon() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let kit = BackendTags::kit_folder(GameId::Halo2, tags, definitions_root());
    let mut warnings = Vec::new();
    let hunter = halo2_initial_weapon(&kit, &biped("objects\\characters\\hunter\\hunter"), &mut warnings);
    let marine = halo2_initial_weapon(&kit, &biped("objects\\characters\\marine\\marine"), &mut warnings);
    eprintln!("hunter {hunter:?}, marine {marine:?}, warnings {warnings:?}");
    let hunter = hunter.expect("the hunter's particle cannon");
    assert_eq!(hunter.class, "unarmed");
    assert_eq!(hunter.kind, "hfr");
    assert!(marine.is_none(), "the marine holds nothing at creation");
    assert!(halo2_initial_weapon(&kit, &biped("objects\\characters\\marine\\no_such"), &mut warnings).is_none());

    let posed = halo2_rest_pose(ObjectType::Biped, false, None, Some(&hunter)).expect("a unit rests in a pose");
    let Halo2RestClip::UnitAction { mode, class, kind, action } = &posed.clip else { panic!("{posed:?}") };
    assert_eq!((mode.as_str(), class.as_str(), kind.as_str(), *action), ("combat", "unarmed", "hfr", "idle"));
    let bare = halo2_rest_pose(ObjectType::Biped, false, None, None).expect("a unit rests in a pose");
    assert_ne!(bare.key(), posed.key(), "the weapon's type reaches the search");
}
