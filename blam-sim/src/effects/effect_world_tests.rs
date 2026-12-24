//! Tests of [`EffectWorld`]: what objects hang on their markers follows the
//! permutations they draw, as the game finds a marker under the object's
//! current permutations each time it asks (Halo 3 Sapien 0x14085F990 by
//! 0x140944640), and has `object_model_state_changed` give the effects of its
//! attachments their locations anew (0x14094EA00 to `effect_refresh_locations`
//! 0x1404FA190).
//!
//! Kits from `BLAM_TEST_HREK`, `BLAM_TEST_HCEEK` and `BLAM_TEST_H4EK`; each
//! test passes over without its own.

use crate::effects::effect_world::EffectWorld;
use crate::effects::particles::collision_heap::ParticleHeap;
use crate::effects::surroundings::GridSurroundings;
use crate::game::world_clock::WorldClock;
use crate::objects::object_definitions::ObjectModel;
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::{ObjectMoment, ObjectStates};
use crate::objects::object_attachments::CarriedThings;
use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
use crate::tag_files::test_kits;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

const ROOT: ObjectIndex = ObjectIndex(0);

/// One object opened alone with Game Shaders on, and its running world.
struct Opened {
    model: Arc<ObjectModel>,
    states: ObjectStates,
    world: EffectWorld,
    clock: WorldClock,
    heap: ParticleHeap,
}

impl Opened {
    fn new(game: GameId, group: [u8; 4], path: &str) -> Option<Self> {
        let group = &group;
        let kit = test_kits::kit(game)?;
        let tags = kit.tags();
        let tag = TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
        let settings = ObjectLoadSettings { game_shaders: true, ..ObjectLoadSettings::default() };
        let loaded = load_object(&tag, &settings, &tags).unwrap_or_else(|error| panic!("{path}: {error}"));
        let objects = Arc::clone(&loaded.objects);
        let model = Arc::clone(objects.model_of(ROOT).unwrap_or_else(|| panic!("{path} has a model")));
        let states = ObjectStates::new(Arc::clone(&objects), &loaded.clips);
        let world = EffectWorld::new(&objects, CarriedThings::clone(&loaded.carried), &[], Arc::new(GridSurroundings::default()), &tags);
        let mut opened = Self { model, states, world, clock: WorldClock::for_game(game), heap: ParticleHeap::default() };
        opened.step();
        Some(opened)
    }

    fn step(&mut self) {
        let step = self.clock.advance_ticks(1);
        let moment = ObjectMoment { time: self.clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
        self.states.step(&moment);
        self.world.step(&self.states, &mut self.heap, &moment);
    }

    /// As the page picks: the variant, then each region's permutation (`None`:
    /// the region off); then a step.
    fn pick(&mut self, variant: Option<&str>, regions: &[(&str, Option<&str>)]) {
        let regions: Vec<(Arc<str>, Option<Arc<str>>)> = regions.iter().map(|(region, permutation)| (Arc::from(*region), permutation.map(Arc::from))).collect();
        self.states.set_variant(ROOT, variant, &regions);
        self.step();
    }

    /// The region and the permutation a marker of the model belongs to, by
    /// name; `None` for a marker of every permutation.
    fn owner_of(&self, marker: Option<u16>) -> Option<(&str, &str)> {
        let marker = self.model.markers.get(usize::from(marker?))?;
        let region = self.model.regions.get(usize::from(marker.region?))?;
        let permutation = region.permutations.get(usize::from(marker.permutation?))?;
        Some((region.name.as_str(), permutation.name.as_str()))
    }

    /// The region that has a permutation of `name`.
    fn region_with(&self, name: &str) -> Option<String> {
        let mut regions = self.model.regions.iter();
        regions.find(|region| region.permutations.iter().any(|permutation| permutation.name == name)).map(|region| region.name.clone())
    }
}

/// Reach's marine (port of the old preview's
/// `kit_reach_antenna_shows_only_with_its_permutation`): its radio antenna
/// hangs on a marker of the `flair_backpack` region's `trooper_radio`, and so
/// is there while that permutation is picked and gone while `trooper` is.
#[test]
fn kit_reach_antenna_follows_its_permutation() {
    let Some(mut marine) = Opened::new(GameId::HaloReach, *b"bipd", r"objects\characters\marine\marine") else { return };
    let antennas = |marine: &Opened| marine.world.carried().antennas.iter().filter(|antenna| antenna.at.object == ROOT).count();
    marine.pick(None, &[("flair_backpack", Some("trooper_radio"))]);
    assert_eq!(antennas(&marine), 1, "the radio's antenna hangs with its backpack");
    marine.pick(None, &[("flair_backpack", Some("trooper"))]);
    assert_eq!(antennas(&marine), 0, "and is gone with it");
    marine.pick(None, &[("flair_backpack", Some("trooper_radio"))]);
    assert_eq!(antennas(&marine), 1, "and back again");
}

/// Halo CE's Banshee (port of the old preview's
/// `a_contrail_hangs_on_the_shown_permutations_markers`): its `wingtip`
/// contrail hangs on the markers of the permutation its body draws, the
/// damaged pair once `~damaged` is picked.
#[test]
fn kit_halo1_contrail_hangs_on_the_drawn_permutations_markers() {
    let Some(mut banshee) = Opened::new(GameId::HaloCe, *b"vehi", r"vehicles\banshee\banshee") else { return };
    let region = banshee.region_with("~damaged").expect("the banshee has a damaged permutation");
    let wingtips = |banshee: &Opened| -> Vec<String> {
        let trails = banshee.world.carried().trails.iter().filter(|trail| trail.at.object == ROOT);
        let on_wingtips = trails.filter(|trail| {
            let marker = trail.at.marker.and_then(|marker| banshee.model.markers.get(usize::from(marker)));
            marker.is_some_and(|marker| marker.group == "wingtip")
        });
        on_wingtips.map(|trail| banshee.owner_of(trail.at.marker).map_or_else(String::new, |(_, permutation)| permutation.to_owned())).collect()
    };
    banshee.pick(None, &[(region.as_str(), Some("__base"))]);
    let base = wingtips(&banshee);
    assert_eq!(base, ["__base", "__base"], "the shown permutation's pair alone");
    banshee.pick(None, &[(region.as_str(), Some("~damaged"))]);
    assert_eq!(wingtips(&banshee), ["~damaged", "~damaged"], "the damaged pair once it is picked");
}

/// Halo 4's Spartan: the `alive`-scaled armor effect has its locations on
/// the `armor_fx_0n` markers of the `armor_fx` region's permutation of that
/// name. The `chief` variant draws none of them, so the running effect has no
/// place there; picking `armor_fx_00` gives it that permutation's markers and
/// no other's, while it runs on.
#[test]
fn kit_halo4_armor_effect_follows_its_picked_permutation() {
    const ARMOR: &str = r"objects\characters\storm_masterchief\fx\armor_fx\armor_fx";
    let Some(mut chief) = Opened::new(GameId::Halo4, *b"bipd", r"objects\characters\storm_masterchief\storm_masterchief") else { return };
    chief.pick(Some("chief"), &[]);
    let armor_places = |chief: &Opened| -> (u32, Vec<String>) {
        let run = chief.world.started.iter().find(|run| run.definition.tag.path.eq_ignore_ascii_case(ARMOR) && run.ended.is_none());
        let run = run.expect("the armor effect runs on the living Spartan");
        let locations = (0..run.definition.locations.len()).filter_map(|location| u16::try_from(location).ok());
        let places = locations.flat_map(|location| chief.world.started.places(run.id, location).iter().filter_map(|place| place.marker()));
        let owners = places.filter_map(|at| chief.owner_of(at.marker)).filter(|(region, _)| *region == "armor_fx");
        (run.id.0, owners.map(|(_, permutation)| permutation.to_owned()).collect())
    };
    let (before, at_rest) = armor_places(&chief);
    assert!(at_rest.is_empty(), "the chief variant draws no armor_fx permutation: {at_rest:?}");
    chief.pick(Some("chief"), &[("armor_fx", Some("armor_fx_00"))]);
    let (after, picked) = armor_places(&chief);
    assert!(!picked.is_empty(), "armor_fx_00's markers are the effect's places once it is picked");
    assert!(picked.iter().all(|permutation| permutation == "armor_fx_00"), "and no other permutation's: {picked:?}");
    assert_eq!(before, after, "the effect runs on: it finds its places again, and is not started anew");
}

const KIT_FLAG: &str = r"objects\weapons\multiplayer\flag\flag";

/// Halo 3's flag: a pick never makes or drops a sheet (Halo 3 Sapien
/// `object_model_state_changed` 0x14094EA00 refreshes the attachments'
/// effects alone; the sheet is made with the object, 0x1409EF6D0). With the
/// flag's drawn region off, the sheet runs on, its pins found again under
/// what is drawn (0x1409E2C90); back on, it is the same one sheet.
///
/// No kit's cloth hangs on markers owned by a region: every `flag_attach`
/// marker of the Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary flags is
/// of every permutation (region and permutation index -1, read from each
/// kit's `flag.render_model`). So the pick turns off the region the flag
/// draws, the pole, which its sheet's markers outlive.
#[test]
fn kit_halo3_flag_sheet_runs_on_through_a_pick() {
    let Some(mut flag) = Opened::new(GameId::Halo3, *b"weap", KIT_FLAG) else { return };
    let sheets = |flag: &Opened| flag.world.cloths.parts().map(|part| part.key).collect::<Vec<_>>();
    let made = sheets(&flag);
    assert_eq!(made.len(), 1, "the flag's one sheet runs");
    let cloth = Arc::clone(&flag.world.carried().cloths[0].definition);
    let mut markers = flag.model.markers.iter().enumerate().filter(|(_, marker)| marker.group.eq_ignore_ascii_case(&cloth.attach_marker));
    assert!(markers.all(|(at, _)| flag.owner_of(u16::try_from(at).ok()).is_none()), "the kit's sheet hangs on markers of every permutation");
    let region = flag.model.regions.first().expect("the flag draws a region");
    let (region, permutation) = (region.name.clone(), region.permutations.first().expect("with a permutation").name.clone());
    flag.pick(None, &[(region.as_str(), None)]);
    for _ in 0..30 {
        flag.step();
    }
    assert_eq!(sheets(&flag), made, "the sheet runs on with the flag's region off");
    flag.pick(None, &[(region.as_str(), Some(permutation.as_str()))]);
    assert_eq!(sheets(&flag), made, "and is the same one sheet once it is back");
}

/// The Permutations card's switch for one sheet: the world stops running it
/// and lists it no more, and runs it again once it is shown.
#[test]
fn kit_reach_flag_sheet_hides_by_its_switch() {
    let Some(mut flag) = Opened::new(GameId::HaloReach, *b"weap", KIT_FLAG) else { return };
    assert_eq!(flag.world.cloths.parts().count(), 1);
    flag.states.set_sheet_shown(ROOT, 0, false);
    flag.step();
    assert_eq!(flag.world.cloths.parts().count(), 0, "hidden");
    assert!(!flag.world.cloths.moves(), "a hidden sheet asks for no step");
    flag.states.set_sheet_shown(ROOT, 0, true);
    flag.step();
    assert_eq!(flag.world.cloths.parts().count(), 1, "shown again");
}

/// Without game shaders an opened flag carries its sheets alone, and a world
/// of them alone runs the sheet.
#[test]
fn kit_halo3_flag_without_game_shaders_runs_its_sheet_alone() {
    let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
    let tags = kit.tags();
    let tag = TagReference { group: Some(u32::from_be_bytes(*b"weap")), path: KIT_FLAG.to_owned() };
    let settings = ObjectLoadSettings { game_shaders: false, ..ObjectLoadSettings::default() };
    let loaded = load_object(&tag, &settings, &tags).unwrap_or_else(|error| panic!("{KIT_FLAG}: {error}"));
    assert_eq!(loaded.carried.cloths.len(), 1, "the sheet is carried");
    assert!(loaded.carried.lights.is_empty() && loaded.carried.effects.is_empty() && loaded.carried.sounds.is_empty(), "and nothing else");
    let objects = Arc::clone(&loaded.objects);
    let mut states = ObjectStates::new(Arc::clone(&objects), &loaded.clips);
    let mut world = EffectWorld::cloth_only(CarriedThings::clone(&loaded.carried), Arc::new(GridSurroundings::default()));
    let (mut clock, mut heap) = (WorldClock::for_game(GameId::Halo3), ParticleHeap::default());
    for _ in 0..3 {
        let step = clock.advance_ticks(1);
        let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
        states.step(&moment);
        world.step(&states, &mut heap, &moment);
    }
    assert_eq!(world.cloths.parts().count(), 1, "the sheet runs");
    assert_eq!(world.started.iter().count(), 0, "no effect starts");
}
