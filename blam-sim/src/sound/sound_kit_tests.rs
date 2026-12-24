//! Kit fixtures for the sound engine: the composed-owner inventories and a
//! saved audibility row, measured on real levels (Baboon
//! `docs/preview-audio-research/composed-owners.md`, `readiness-ce-h2.md`
//! #2, `readiness-h3-odst.md` #1, `acoustic-dsp.md` #3).
//!
//! Each test reads its game's editing kit through
//! [`crate::tag_files::test_kits::kit`]; with the kit variable unset, or the
//! level missing from the kit, it prints a line and passes.
//!
//! What the report counts, and what the engine counts for it:
//!
//! - **Created sound scenery**: [`Level::objects`] whose placement is a
//!   `sound_scenery` (the report's probe walks the same load, initial
//!   selection, default creation options). The plan prepares one owner per
//!   such object ([`ObjectOrigin::Placed`], kind sound scenery), so both are
//!   asserted.
//! - **Loop slots**: `lsnd` attachments with a non-empty path, across every
//!   created object of any kind, plus (H3 on) the selected variant's children
//!   through four levels. The plan's [`PlannedOwner::attachments`] are
//!   exactly those rows, so the sum over the plan's owners is the count:
//!   placed owners for the roots, [`ObjectOrigin::VariantChild`] owners for
//!   the variant children. The weapons units hold are not in the report, so
//!   the levels are made without them. The probe did not expand CE or Halo 2
//!   variant children; the engine expands Halo 2's, so for Halo 2 the root
//!   count is the report's number and the children's slots are printed, not
//!   asserted.
//!
//! [`PlannedOwner::attachments`]: crate::sound::sound_scene::PlannedOwner::attachments

use std::sync::Arc;

use blam_tags::TagName;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_placement::{CreationOptions, LevelObjects, ObjectInputs, ObjectOrigin, ObjectType, level_objects};
use crate::scenario::scenario_zone_state::{Level, LevelInputs};
use crate::sound::looping_sound_definitions::LoopingSoundDefinition;
use crate::sound::sound_classes::SoundTables;
use crate::sound::sound_commands::SoundSettings;
use crate::sound::sound_definitions::{SoundDefinition, SoundParams};
use crate::sound::sound_obstruction::AudibilityRow;
use crate::sound::sound_scene::{SceneInput, SoundPlan, SourceOwner, prepare_sound_scene};
use crate::tag_files::Tags;
use crate::tag_files::test_kits::kit;

/// `game`'s kit, or `None` (with a line) when it is not set up or has no tag
/// `path` of `group`.
fn kit_with(game: GameId, group: [u8; 4], path: &str) -> Option<Tags> {
    let tags = kit(game)?.tags();
    if !tags.exists((&group, path)) {
        eprintln!("skip: {path} is not in the {game:?} kit");
        return None;
    }
    Some(tags)
}

/// A level of a kit with the objects the game makes for it, but for the
/// weapons its units hold.
struct KitLevel {
    tags: Tags,
    level: Level,
    objects: LevelObjects,
}

impl KitLevel {
    /// The level at `path` with the zone set Sapien opens it with, or `None`
    /// as [`kit_with`].
    fn load(game: GameId, path: &str) -> Option<KitLevel> {
        let tags = kit_with(game, *b"scnr", path)?;
        let inputs = LevelInputs { scenario: path, selection: None, creation: CreationOptions::default(), previous: None, threads: 4 };
        let level = Level::load(&tags, &inputs).unwrap_or_else(|error| panic!("{path} loads: {error:?}"));
        let objects = level_objects(&level, &ObjectInputs { cubemaps: &[], held_weapons: false }, &tags);
        Some(KitLevel { tags, level, objects })
    }

    fn plan(&self) -> Arc<SoundPlan> {
        let input = SceneInput { lineage: 1, objects: &self.objects, placed: &[], level: Some(&self.level), water: None };
        prepare_sound_scene(&self.tags, &input, &SoundSettings::default(), None).expect("the game has a sound engine")
    }
}

/// What the kit's globals say about sound; `h2_remastered` for Halo 2's
/// remastered edition.
fn sound_tables(tags: &Tags, h2_remastered: bool) -> Arc<SoundTables> {
    tags.runtime::<SoundTables>((b"matg", "globals\\globals"), &h2_remastered).expect("the globals read")
}

/// The tag `path` of `group`, as a definition names it.
fn reference(group: [u8; 4], path: &str) -> TagReference {
    TagReference { group: Some(u32::from_be_bytes(group)), path: path.to_owned() }
}

/// The composed-owner inventory of one level.
#[derive(Debug, Default, PartialEq, Eq)]
struct Inventory {
    /// Rows in the scenario tag's own `sound scenery` block.
    inline_sound_scenery: usize,
    /// Sound scenery placements after the resource / child merge.
    merged_sound_scenery: usize,
    /// Created objects that are sound scenery.
    created_sound_scenery: usize,
    /// Plan owners at a placement that are sound scenery.
    planned_sound_scenery: usize,
    /// `lsnd` attachments on placed owners.
    root_slots: usize,
    /// `lsnd` attachments on their variant children.
    child_slots: usize,
}

fn inventory(loaded: &KitLevel, path: &str) -> (Inventory, Arc<SoundPlan>) {
    let KitLevel { tags, level, objects } = loaded;
    let scenario = tags.tag((b"scnr", path)).unwrap_or_else(|error| panic!("{path} reads: {error:?}"));
    let inline_sound_scenery = scenario.root().elements("sound scenery").len();
    let placements = &level.scenario.placements;
    let merged_sound_scenery = placements.living().filter(|(_, placement)| placement.kind == ObjectType::SoundScenery).count();
    let created_sound_scenery = level.objects.iter().filter(|o| placements.get(o.placement as usize).is_some_and(|p| p.kind == ObjectType::SoundScenery)).count();
    let plan = loaded.plan();
    let mut counted = Inventory { inline_sound_scenery, merged_sound_scenery, created_sound_scenery, ..Inventory::default() };
    for owner in &plan.owners {
        let SourceOwner::Object(index) = owner.owner else { continue };
        match owner.origin {
            Some(ObjectOrigin::Placed { .. }) => {
                counted.root_slots += owner.attachments.len();
                if owner.kind == Some(ObjectType::SoundScenery) {
                    counted.planned_sound_scenery += 1;
                }
            }
            // Not what a sky carries: the report walks placed objects.
            Some(ObjectOrigin::VariantChild { .. }) if objects.created_with(index).is_some() => counted.child_slots += owner.attachments.len(),
            Some(ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened) | None => {}
        }
    }
    eprintln!("{path}: {counted:?}");
    (counted, plan)
}

/// CE `a10`: 39 → 39 → 39 sound scenery, 188 loop slots; Halo CE has no
/// variant children (composed-owners.md table; readiness-ce-h2.md #2).
#[test]
fn kit_halo1_a10_composed_owner_inventory() {
    let path = "levels\\a10\\a10";
    let Some(loaded) = KitLevel::load(GameId::HaloCe, path) else { return };
    let (counted, _) = inventory(&loaded, path);
    assert_eq!(
        counted,
        Inventory { inline_sound_scenery: 39, merged_sound_scenery: 39, created_sound_scenery: 39, planned_sound_scenery: 39, root_slots: 188, child_slots: 0 }
    );
}

/// H2 `elongation`: the sound-scenery resource **replaces** the 118 inline
/// rows (126, not 244), 126 created, 128 loop slots on the created roots
/// (composed-owners.md; readiness-ce-h2.md #2; audit group 0
/// composed-owners #2). The probe did not expand Halo 2 variant children,
/// so their slots are printed only.
#[test]
fn kit_halo2_elongation_resource_replaces_the_inline_sound_scenery() {
    let path = "scenarios\\multi\\elongation\\elongation";
    let Some(loaded) = KitLevel::load(GameId::Halo2, path) else { return };
    let (counted, _) = inventory(&loaded, path);
    assert_eq!(counted.inline_sound_scenery, 118, "the scenario's own block");
    assert_eq!(counted.merged_sound_scenery, 126, "the resource replaces the inline rows; appending would give 244");
    assert_eq!(counted.created_sound_scenery, 126);
    assert_eq!(counted.planned_sound_scenery, 126);
    assert_eq!(counted.root_slots, 128);
    eprintln!("elongation variant-child slots (not in the report's count): {}", counted.child_slots);
}

/// H3 `bunkerworld`: 30 → 30 → 30 sound scenery, 81 loop slots of which
/// the two variant-child candidates add 2 (composed-owners.md;
/// readiness-h3-odst.md #1).
#[test]
fn kit_halo3_bunkerworld_composed_owner_inventory() {
    let path = "levels\\dlc\\bunkerworld\\bunkerworld";
    let Some(loaded) = KitLevel::load(GameId::Halo3, path) else { return };
    let (counted, _) = inventory(&loaded, path);
    assert_eq!(counted.inline_sound_scenery, 30);
    assert_eq!(counted.merged_sound_scenery, 30);
    assert_eq!(counted.created_sound_scenery, 30);
    assert_eq!(counted.planned_sound_scenery, 30);
    assert_eq!(counted.root_slots + counted.child_slots, 81, "{counted:?}");
    assert_eq!(counted.child_slots, 2, "the two variant-child candidates add two slots");
}

/// The eight slots measured in `composed-owners.md` used Halo 3's
/// location gate. ODST Sapien 0x1409FA3D0 tests the attachment mask
/// (+80) at zone creation. The extra location check at 0x1409FE5B0 is
/// for editor refresh. The ARG devices use manual placement across ten
/// BSPs; their device and ARG constructors both succeed outside the
/// initial area (0x1409FF6C0 dispatches 0x140A7F0B0 and 0x140040F10).
#[test]
fn kit_odst_h100_composed_owner_inventory() {
    use crate::objects::object_placement::objects_create_from_scenario;
    use crate::scenario::scenario::BspPolicy;

    let path = "levels\\atlas\\h100\\h100";
    let Some(loaded) = KitLevel::load(GameId::Halo3Odst, path) else { return };
    let (counted, plan) = inventory(&loaded, path);
    let level = &loaded.level;
    assert_eq!(counted.inline_sound_scenery, 13);
    assert_eq!(counted.merged_sound_scenery, 13);
    assert_eq!(counted.created_sound_scenery, 3);
    assert_eq!(counted.planned_sound_scenery, 3);
    assert_eq!(counted.child_slots, 0);
    let active: Vec<_> = level.active.iter().map(|bsp| {
        level.scenario.bsps[usize::from(bsp)].structure.as_ref().unwrap().path.as_str()
    }).collect();
    assert_eq!(active, [r"levels\atlas\h100\h100_050", r"levels\atlas\h100\h100_shared"]);

    // Change only the creation rule, keeping the ODST resource rows,
    // collision and attachment masks. Reproduce the original eight
    // on the same roster and account for every additional attachment.
    let mut legacy = (*level.scenario).clone();
    legacy.game = GameId::Halo3;
    let old = objects_create_from_scenario(&legacy, level.active, &CreationOptions::default(), &*level.collision);
    let mut old_slots = 0;
    let mut phones = Vec::new();
    let mut kiosks = Vec::new();
    let mut other = Vec::new();
    for owner in &plan.owners {
        let Some(ObjectOrigin::Placed { created, .. }) = owner.origin else { continue };
        if owner.attachments.is_empty() { continue }
        let created = &level.objects[created as usize];
        let placement = &level.scenario.placements[created.placement as usize];
        let existed = old.iter().any(|o| o.placement == created.placement);
        if existed {
            old_slots += owner.attachments.len();
        }
        assert_eq!(level.scenario.layer(placement.source).key.name.as_str(), r"levels\atlas\h100\resources\h100");
        assert_eq!(owner.kind, Some(placement.kind));
        let block_index = placement.block_index;
        let [slot] = owner.attachments.as_slice() else { panic!("expected one loop on {:?}", owner.owner) };
        if placement.kind != ObjectType::ArgDevice {
            assert!(existed);
            other.push((placement.kind, block_index));
            continue;
        }
        assert_eq!(placement.bsp_policy, BspPolicy::ManualBspPlacement);
        assert!(!placement.flags.startup && !placement.flags.not_automatically && !placement.flags.never_placed);
        assert_eq!(placement.manual_bsps.iter().count(), 10);
        assert!(level.active.iter().all(|bsp| placement.manual_bsps.contains(bsp)));
        assert_eq!(created.bsps, level.active);
        assert_eq!(existed, block_index == 0, "only the first phone met the old location gate");
        assert_eq!(slot.ordinal, 1, "the effect in slot zero is separate");
        let marker = slot.marker.map(|at| &*owner.markers[usize::from(at)].name);
        match TagName::new(&slot.looping.path).as_str() {
            r"sound\device_machines\atlas\arg_nav_objects\arg_phone\arg_phone" => {
                assert_eq!(marker, None);
                phones.push(block_index);
            }
            r"sound\device_machines\atlas\arg_nav_objects\arg_ticket_kiosk\arg_ticket_kiosk" => {
                assert_eq!(marker, Some("marker"));
                kiosks.push(block_index);
            }
            name => panic!("unexpected ARG loop {name}"),
        }
    }
    phones.sort_unstable();
    kiosks.sort_unstable();
    other.sort_unstable();
    assert_eq!(phones, [0, 2, 5, 6, 8, 10, 14, 19, 27]);
    assert_eq!(kiosks, [3, 9, 13, 15, 21, 23, 26]);
    use ObjectType::{SoundScenery, Vehicle};
    assert_eq!(other, [(Vehicle, 5), (Vehicle, 6), (Vehicle, 26), (Vehicle, 36), (SoundScenery, 0), (SoundScenery, 1), (SoundScenery, 12)]);
    assert_eq!(old_slots, 8);
    assert_eq!(counted.root_slots + counted.child_slots, 23, "{counted:?}");
}

/// H3 `030_outskirts`: zone sets `ab, bc, cd, de, ef` select audibility
/// rows 0, 3, 1, 2, 4 (not their ordinals); row `ab` decodes `(0,1)` to the
/// 256 sentinel, `(1,2)` ≈ 138.0976, `(2,3)` to 0 (distinct rooms) and
/// `(5,6)` ≈ 26.0449 under bounds 26.044945 … 166.38818; its one door has
/// masks `[124, 0]` and no game-portal mapping (acoustic-dsp.md #1, #3 and
/// "Real negative control").
#[test]
fn kit_halo3_outskirts_saved_audibility_row_decodes() {
    let path = "levels\\solo\\030_outskirts\\030_outskirts";
    let Some(tags) = kit_with(GameId::Halo3, *b"scnr", path) else { return };
    let scenario = tags.tag((b"scnr", path)).unwrap_or_else(|error| panic!("{path} reads: {error:?}"));
    let root = scenario.root();
    let zone_sets = root.elements("zone sets");
    let index_of = |name: &str| {
        zone_sets
            .iter()
            .find(|z| z.read_string_id("name").or_else(|| z.read_string("name")).as_deref() == Some(name))
            .and_then(|z| z.read_int_any("audibility index"))
    };
    for (name, row) in [("ab", 0), ("bc", 3), ("cd", 1), ("de", 2), ("ef", 4)] {
        assert_eq!(index_of(name), Some(row), "zone set `{name}`'s audibility index");
    }
    let rows = root.elements("zone set audibility");
    let row = AudibilityRow::read(rows.first().expect("row 0"));
    assert_eq!(row.room_count, 7);
    assert_eq!(row.distances.len(), 7 * 6 / 2, "one code per unordered pair, diagonal not stored");
    assert!((row.distance_bounds.0 - 26.044945).abs() < 1e-4 && (row.distance_bounds.1 - 166.38818).abs() < 1e-3, "{:?}", row.distance_bounds);
    let near = |a: usize, b: usize, want: f32| {
        let got = row.distance(a, b).expect("in range");
        assert!((got - want).abs() < 1e-3, "({a},{b}) = {got}, want {want}");
        assert_eq!(row.distance(b, a), Some(got), "reversed inputs swap");
    };
    near(0, 1, 256.0);
    near(1, 2, 138.0976);
    near(2, 3, 0.0);
    near(5, 6, 26.0449);
    assert_eq!(row.door_count, 1);
    assert_eq!(row.door_pas, vec![124, 0]);
    assert!(row.door_spans.is_empty(), "no game portal maps to the door");
}

/// The class LFE flags read from the kits' `sound_classes` (Halo 2: `send
/// (mono) to lfe` and `bypass lfe`; Reach: `send (mono) to lfe` and its
/// `send to lfe gain`), as the speaker router consumes them.
#[test]
fn kit_class_lfe_flags_are_read() {
    for game in [GameId::Halo2, GameId::HaloReach] {
        let Some(kit) = kit(game) else { continue };
        let tags = kit.tags();
        let classes = Arc::clone(&sound_tables(&tags, false).classes);
        let rows: Vec<_> = classes.classes.iter().map(|c| (c.index, c.send_to_lfe, c.bypass_lfe, c.send_to_lfe_gain_db)).filter(|r| r.1 || r.2 || r.3 != 0.0).collect();
        eprintln!("{game:?}: {} classes, LFE rows {rows:?}", classes.classes.len());
        assert!(!classes.classes.is_empty(), "{game:?}: no classes");
        assert!(rows.iter().all(|r| r.3.is_finite()), "{game:?}: {rows:?}");
        if game == GameId::HaloReach {
            assert!(rows.iter().all(|r| !r.2), "Reach has no bypass lfe flag: {rows:?}");
            // `send to lfe gain` −12 dB on the classes that send.
            assert!(rows.iter().any(|r| r.1 && r.3 == -12.0), "{rows:?}");
        } else {
            // Halo 2: the classic classes set no LFE flag; the remastered
            // edition's class 17 has `send (mono) to lfe`.
            assert!(rows.is_empty(), "{rows:?}");
            let remastered = sound_tables(&tags, true);
            assert!(remastered.classes.class(Some(17)).is_some_and(|c| c.send_to_lfe && !c.bypass_lfe), "remastered class 17");
        }
    }
}

/// Reach `cex_beaver_creek`: 73 → 73 → 71 sound scenery (the sound scenery
/// resource), 92 loop slots across every created object and the selected
/// variant children (composed-owners.md table; readiness-reach.md "Owners,
/// edits and focus").
#[test]
fn kit_reach_beaver_creek_composed_owner_inventory() {
    let path = "levels\\dlc\\cex_beaver_creek\\cex_beaver_creek";
    let Some(loaded) = KitLevel::load(GameId::HaloReach, path) else { return };
    let (counted, _) = inventory(&loaded, path);
    assert_eq!(counted.inline_sound_scenery, 73);
    assert_eq!(counted.merged_sound_scenery, 73);
    assert_eq!(counted.created_sound_scenery, 71);
    assert_eq!(counted.planned_sound_scenery, 71);
    assert_eq!(counted.root_slots + counted.child_slots, 92, "{counted:?}");
}

/// H4 `ff92_valhalla`: no sound scenery in the root; the
/// `ff92_valhalla_audio` child brings 101, 100 created; 106 loop slots
/// (composed-owners.md table; readiness-wwise.md "composed and independent
/// owners": 0 → 101 → 100, 106).
#[test]
fn kit_halo4_valhalla_composed_owner_inventory() {
    let path = "levels\\firefight\\ff92_valhalla\\ff92_valhalla";
    let Some(loaded) = KitLevel::load(GameId::Halo4, path) else { return };
    let (counted, _) = inventory(&loaded, path);
    assert_eq!(counted.inline_sound_scenery, 0, "the root scenario has none");
    assert_eq!(counted.merged_sound_scenery, 101, "the audio child's rows");
    assert_eq!(counted.created_sound_scenery, 100);
    assert_eq!(counted.planned_sound_scenery, 100);
    assert_eq!(counted.root_slots + counted.child_slots, 106, "{counted:?}");
}

/// H2AMP `ca_coagulation`: 0 → 26 → 26 sound scenery from the
/// `ca_coagulation_audio` child; 229 loop slots, of which the variant
/// children add six (composed-owners.md table and "Children and markers";
/// readiness-wwise.md).
#[test]
fn kit_h2amp_coagulation_composed_owner_inventory() {
    let path = "levels\\sway\\ca_coagulation\\ca_coagulation";
    let Some(loaded) = KitLevel::load(GameId::Halo2Amp, path) else { return };
    let (counted, _) = inventory(&loaded, path);
    assert_eq!(counted.inline_sound_scenery, 0, "the root scenario has none");
    assert_eq!(counted.merged_sound_scenery, 26);
    assert_eq!(counted.created_sound_scenery, 26);
    assert_eq!(counted.planned_sound_scenery, 26);
    assert_eq!(counted.root_slots + counted.child_slots, 229, "{counted:?}");
    assert_eq!(counted.child_slots, 6, "the variant children add six slots");
}

/// Reach M30 (reach-timing.md "M30"): `m30_music01.sound_looping` has one
/// detail, `spooky1a\details\detailtrack`, timed relative to the end of
/// playback with a 20–40 s period. The scheduling arithmetic on these
/// values is `looping_sound_manager` tests
/// `reach_m30_detail_deadlines_match_the_native_table`.
#[test]
fn kit_reach_m30_detail_is_relative_to_the_end() {
    use crate::sound::looping_sound_definitions::DetailPeriod;
    let path = "levels\\solo\\m30\\music\\m30_music01";
    let Some(tags) = kit_with(GameId::HaloReach, *b"lsnd", path) else { return };
    let read = tags.runtime::<LoopingSoundDefinition>((b"lsnd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    let detail = read.details.iter().find(|d| d.sound.as_deref().is_some_and(|s| s.to_ascii_lowercase().ends_with("spooky1a\\details\\detailtrack"))).unwrap_or_else(|| panic!("the detail track: {:?}", read.details));
    assert_eq!(detail.period_bounds, (20.0, 40.0));
    assert_eq!(detail.period, DetailPeriod::FromEndOfPlayback);
}

#[test]
fn kit_halo2_warthog_unnamed_inline_samples() {
    let path = r"sound\vehicles\warthog\new_warthog_left\track1\loop";
    let Some(tags) = kit_with(GameId::Halo2, *b"snd!", path) else { return };
    let tag = tags.tag((b"snd!", path)).unwrap();
    let range = tag.root().block_containing("pitch range").unwrap().element(0).unwrap();
    let perm = range.block_containing("permutation").unwrap().element(0).unwrap();
    let data: Vec<_> = perm.fields_all().filter_map(|field| Some((field.data_definition_name()?,field.as_data()?.len()))).collect();
    eprintln!("H2 Warthog hi: {data:?}");
    assert!(perm.field_ci("samples").is_none());
    assert!(data.iter().any(|&(name, size)| name == "large_permutation_sound_samples" && size > 0));
    let sound = tags.runtime::<SoundDefinition>((b"snd!", path), &SoundParams::default()).unwrap();
    assert_eq!(sound.pitch_ranges.len(), 4);
    assert_eq!(sound.pitch_ranges.iter().map(|r| r.actual_permutation_count).collect::<Vec<_>>(), [1,3,3,3]);
    assert_eq!(sound.media.len(), 10, "{:?}", sound.notes);
    assert!(sound.pitch_ranges.iter().flat_map(|r| &r.permutations).all(|p| p.media.is_some()));
}

/// Reach Sword Base (reach-unequal.md "Fixture and clock"):
/// `sword_base_int_small_half_ext.sound_looping` sets `synchronize tracks`,
/// has two primary loops with no intros and no layers; the interior's
/// runtime order is `_01`, `_02`, `_03` and the exterior's `lp1` … `lp5`
/// (`0x140269be0`); both are 48 kHz `ambient_nature` with no skip
/// fraction. The wrap frames at seeds 23, 12,345 and 703,710 run on these
/// rows in `looping_sound_manager` tests
/// `reach_sword_base_wraps_follow_the_native_frames` and
/// `reach_sword_base_rejoins_keep_the_exterior_state` (with the research's
/// served frames; the kit's scheduling counts are printed here, since the
/// research measured served PCM, which can differ by a frame, reach-rows.md).
#[test]
fn kit_reach_sword_base_half_exterior_has_two_unequal_synchronized_tracks() {
    use crate::sound::sound_definitions::SkipFraction;
    let path = "sound\\levels\\solo\\m60\\sword_base_int_small\\sword_base_int_small_half_ext";
    let Some(tags) = kit_with(GameId::HaloReach, *b"lsnd", path) else { return };
    let read = tags.runtime::<LoopingSoundDefinition>((b"lsnd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
    assert!(read.flags.synchronize_tracks, "`synchronize tracks` is set");
    assert_eq!(read.tracks.len(), 2, "two primary loops");
    for track in &read.tracks {
        assert!(track.r#in.is_none(), "track `{}` has no intro", track.name);
        assert!(track.layer.is_none(), "track `{}` is on layer zero", track.name);
    }
    let expected: [(&str, Vec<String>); 2] = [("interior", (1..=3).map(|i| format!("_{i:02}")).collect()), ("exterior", (1..=5).map(|i| format!("lp{i}")).collect())];
    for (track, (lane, suffixes)) in read.tracks.iter().zip(expected) {
        let body = track.r#loop.as_deref().unwrap_or_else(|| panic!("the {lane} track has a loop"));
        let sound = tags.runtime::<SoundDefinition>((b"snd!", body), &SoundParams::default()).unwrap_or_else(|error| panic!("{body}: {error}"));
        let range = sound.pitch_ranges.first().unwrap_or_else(|| panic!("{body}: a pitch range"));
        let names: Vec<String> = range.permutations.iter().map(|p| p.name.to_ascii_lowercase()).collect();
        assert_eq!(names.len(), suffixes.len(), "{lane} `{body}`: {names:?}");
        for (name, suffix) in names.iter().zip(&suffixes) {
            assert!(name.ends_with(suffix.as_str()), "{lane} runtime order: {names:?}");
        }
        assert!(range.permutations.iter().all(|p| p.skip == SkipFraction::Fixed(0.0)), "{lane}: no skip fraction");
        assert_eq!(sound.sample_rate, Some(48_000), "{lane}: 48 kHz");
        assert_eq!(sound.class_name.as_deref().map(str::to_ascii_lowercase).as_deref(), Some("ambient_nature"), "{lane}: {:?}", sound.class);
        let frames: Vec<Option<u64>> = range.permutations.iter().map(|p| p.sample_count).collect();
        eprintln!("{lane} `{body}`: scheduling frames {frames:?}");
        // reach-unequal.md "Fixture and clock": the served frames in runtime
        // order. The kit's scheduling count may differ from the served PCM
        // by one frame (reach-rows.md), so each is held to ±1.
        let served: &[u64] = if lane == "interior" { &[207_307, 230_713, 205_078] } else { &[373_024, 720_766, 648_320, 332_900, 466_647] };
        assert_eq!(frames.len(), served.len(), "{lane}: {frames:?}");
        for (frame, want) in frames.iter().zip(served) {
            let frame = frame.unwrap_or_else(|| panic!("{lane}: a scheduling frame count: {frames:?}"));
            assert!(frame.abs_diff(*want) <= 1, "{lane}: {frame} against the served {want} ({frames:?})");
        }
    }
}

/// Reach M60 `water_light_lapping` (reach-competition.md): placements
/// `2, 3, 4, 7, 8, 9, 12, 13` of `m60.scenario_sound_scenery_resource` all
/// reference palette 1, `water_light_lapping`, whose loop's primary
/// component resolves to `ambient_nature` (33, `0x14026bb90`), whose class
/// row allows 4 sounds per tag. Ranked by 3D listener distance with the
/// cutoff the first excluded distance and a loop at or beyond it culled
/// (`0x140272c61`, [`reach_loop_cutoff`]):
///
/// | Per-tag limit | A `(51, −75, 3)` | B `(52, −77, 3)` | Return to A |
/// |---|---|---|---|
/// | 4 authored | 3, 7, 8, 12 | 3, 4, 7, 8 | 3, 7, 8, 12 |
/// | 2 control | 7, 8 | 3, 8 | 7, 8 |
/// | 8 control | All eight | All eight | All eight |
///
/// At 4 the cutoff moves from 6.646655 to 6.203616; either traversal order
/// gives the same sets. Tie control: 13 moved onto 3's position equals the
/// 6.476683 cutoff at A, both lose, only 7, 8 and 12 survive.
///
/// [`reach_loop_cutoff`]: crate::sound::sound_admission::reach_loop_cutoff
#[test]
fn kit_reach_m60_water_four_per_tag_admission() {
    use crate::sound::sound_admission::reach_loop_cutoff;
    const PLACEMENTS: [usize; 8] = [2, 3, 4, 7, 8, 9, 12, 13];
    const A: [f32; 3] = [51.0, -75.0, 3.0];
    const B: [f32; 3] = [52.0, -77.0, 3.0];
    /// The group of a `scenario_sound_scenery_resource`.
    const RESOURCE: [u8; 4] = *b"*sce";
    let path = "levels\\solo\\m60\\resources\\m60";
    let Some(tags) = kit_with(GameId::HaloReach, RESOURCE, path) else { return };
    let resource = tags.tag((&RESOURCE, path)).unwrap_or_else(|error| panic!("{path} reads: {error:?}"));
    let root = resource.root();
    let palette = root.elements("sound_scenery palette");
    let rows = root.elements("sound_scenerys");
    let mut positions: Vec<(usize, [f32; 3])> = Vec::new();
    for &index in &PLACEMENTS {
        let row = rows.get(index).unwrap_or_else(|| panic!("placement {index}"));
        assert_eq!(row.read_int_any("type"), Some(1), "placement {index} references palette 1");
        let object = row.field("object data").and_then(|f| f.as_struct()).unwrap_or_else(|| panic!("placement {index}: object data"));
        let p = object.read_point3d("position");
        positions.push((index, [p.x, p.y, p.z]));
    }
    let scenery = palette.get(1).and_then(|e| e.reference("name")).expect("palette 1 names a sound scenery");
    assert!(scenery.name.to_ascii_lowercase().ends_with("water_light_lapping"), "palette 1 is `{}`", scenery.name);

    // The scenery's loop, its primary component and that component's class.
    let tag = tags.tag(scenery).unwrap_or_else(|error| panic!("{}: {error:?}", scenery.name));
    let object = tag.root().holder_of("attachments").unwrap_or_else(|| panic!("{} is an object", scenery.name));
    let looping = object
        .elements("attachments")
        .iter()
        .find_map(|e| e.reference("type").filter(|sound| &sound.group.to_be_bytes() == b"lsnd"))
        .unwrap_or_else(|| panic!("{} attaches a loop", scenery.name));
    let read = tags.runtime::<LoopingSoundDefinition>(looping, &()).unwrap_or_else(|error| panic!("{}: {error}", looping.name));
    let primary = read.tracks.first().and_then(|t| t.r#loop.as_deref()).unwrap_or_else(|| panic!("{}: a primary loop", looping.name));
    let sound = tags.runtime::<SoundDefinition>((b"snd!", primary), &SoundParams::default()).unwrap_or_else(|error| panic!("{primary}: {error}"));
    assert_eq!(sound.class, Some(33), "{primary} resolves to `ambient_nature` ({:?})", sound.class_name);
    let tables = sound_tables(&tags, false);
    let class = tables.classes.class(sound.class).expect("class 33 in the kit's sound_classes");
    assert_eq!(class.max_sounds_per_tag, 4, "`max sounds per tag` of `ambient_nature`");

    let distance = |p: [f32; 3], l: [f32; 3]| ((p[0] - l[0]).powi(2) + (p[1] - l[1]).powi(2) + (p[2] - l[2]).powi(2)).sqrt();
    // The placements admitted at `listener` with `limit`, and the cutoff,
    // walking the population forwards or backwards.
    let admit = |population: &[(usize, [f32; 3])], listener: [f32; 3], limit: usize, reversed: bool| {
        let mut walk: Vec<(usize, f32)> = population.iter().map(|&(i, p)| (i, distance(p, listener))).collect();
        if reversed {
            walk.reverse();
        }
        let distances: Vec<f32> = walk.iter().map(|w| w.1).collect();
        let cutoff = reach_loop_cutoff(&distances, limit);
        let mut admitted: Vec<usize> = walk.iter().filter(|w| cutoff.is_none_or(|c| w.1 < c)).map(|w| w.0).collect();
        admitted.sort_unstable();
        (admitted, cutoff)
    };
    let all = PLACEMENTS.to_vec();
    for reversed in [false, true] {
        for (limit, at_a, at_b) in [(4usize, vec![3, 7, 8, 12], vec![3, 4, 7, 8]), (2, vec![7, 8], vec![3, 8]), (8, all.clone(), all.clone())] {
            for (listener, want, label) in [(A, &at_a, "A"), (B, &at_b, "B"), (A, &at_a, "return to A")] {
                let (admitted, cutoff) = admit(positions.as_slice(), listener, limit, reversed);
                assert_eq!(&admitted, want, "limit {limit} at {label} (reversed {reversed}), cutoff {cutoff:?}");
            }
        }
        let cutoff_at = |listener| admit(positions.as_slice(), listener, 4, reversed).1.expect("eight loops over four");
        assert!((cutoff_at(A) - 6.646_655).abs() < 1e-5, "cutoff at A: {}", cutoff_at(A));
        assert!((cutoff_at(B) - 6.203_616).abs() < 1e-5, "cutoff at B: {}", cutoff_at(B));
        assert_eq!(admit(positions.as_slice(), A, 8, reversed).1, None, "eight loops under eight: no cut");

        // The tie control: 13 on 3's position, distinct owners.
        let three = positions.iter().find(|p| p.0 == 3).expect("3").1;
        let tied: Vec<(usize, [f32; 3])> = positions.iter().map(|&(i, p)| (i, if i == 13 { three } else { p })).collect();
        let (admitted, cutoff) = admit(tied.as_slice(), A, 4, reversed);
        let cutoff = cutoff.expect("a cut");
        assert!((cutoff - 6.476_683).abs() < 1e-5, "tie cutoff {cutoff}");
        assert_eq!(cutoff.to_bits(), distance(three, A).to_bits(), "3 and 13 equal the cutoff");
        assert_eq!(admitted, vec![7, 8, 12], "both tied loops lose; the slot stays empty");
    }
}

/// The effect reader keeps a sound part's `A scales values` /
/// `B scales values` `type-specific scale` bits (`EffectSound::type_scales`,
/// by option name): Halo 3's sniper rifle `firing.effect` has A scale its
/// `sniper_fire_h3` part and B scale none.
#[test]
fn kit_halo3_effect_parts_keep_their_type_specific_scale_bits() {
    use crate::sound::game_sound::effect_sounds;
    let path = "objects\\weapons\\rifle\\sniper_rifle\\fx\\firing";
    let Some(tags) = kit_with(GameId::Halo3, *b"effe", path) else { return };
    let (sounds, notes) = effect_sounds(&reference(*b"effe", path), &tags);
    let fire = sounds.iter().find(|s| s.sound.path.to_ascii_lowercase().ends_with("sniper_fire_h3")).unwrap_or_else(|| panic!("the fire part: {sounds:?} {notes:?}"));
    assert_eq!(fire.type_scales, [true, false]);
}

/// Halo 2's `scenarios\solo\01b_spacestation` at the camera of the
/// banging-fire report (76.59, −38.54, 3.69): the level places dozens of
/// `sound\visual_effects\gasoline_fire\gasoline_fire` loops, flagged
/// `combine all 3d playback`, over their class's `max sounds per tag` of 4.
/// The game shares one loop among them (`halo2_tag_test` `0x4F3B30`), so
/// over 30 s its track starts once and is never stopped and restarted;
/// its voice carries the instances' summed speaker levels.
///
/// The computer loops there (`computer1\scmp1`, `computer5\scmp5`, not
/// combined, `ambient_machinery` 4 per tag, 100 ms preemption) keep being
/// replaced by age, as Halo 2's channel rules replace any sound
/// (`0x42F400` → `0x42F800`); their counts are printed, not asserted.
#[test]
fn kit_halo2_01b_spacestation_fires_share_one_voice() {
    use std::collections::HashMap;

    use crate::game::world_clock::{StepEvents, WorldClock};
    use crate::sound::looping_sound_manager::SoundLookup;
    use crate::sound::sound_commands::{ListenerState, SoundOp};
    use crate::sound::sound_environment_definitions::listener_cluster;
    use crate::sound::sound_ids::WorldId;
    use crate::sound::sound_world::{SoundStep, SoundWorld};
    let game = GameId::Halo2;
    let path = "scenarios\\solo\\01b_spacestation\\01b_spacestation";
    let Some(loaded) = KitLevel::load(game, path) else { return };
    let plan = loaded.plan();
    let fire = "sound\\visual_effects\\gasoline_fire\\gasoline_fire";
    let instances = plan.owners.iter().filter(|o| o.attachments.iter().any(|a| a.looping.path.eq_ignore_ascii_case(fire))).count();
    assert!(instances > 4, "the level places more fires than the class allows per tag: {instances}");
    assert!(plan.looping(fire).is_some_and(|l| l.flags.combine_all_3d_playback), "{fire} is flagged `combine all 3d playback`");
    let at = [76.59f32, -38.54, 3.69];
    let listener = ListenerState { position: at, ..ListenerState::default() };
    let cluster = listener_cluster(&loaded.level, at);
    let mut world = SoundWorld::new(WorldId { slot: 1, generation: 0 }, Arc::clone(&plan));
    let mut clock = WorldClock::for_game(game);
    let events = StepEvents::default();
    // The track sound each request plays, and every start and cancel of a
    // loop's track by sound.
    let mut sound_of: HashMap<u64, String> = HashMap::new();
    let mut starts: HashMap<String, usize> = HashMap::new();
    let mut cancels: HashMap<String, usize> = HashMap::new();
    let mut fire_speakers = None;
    let updates = (30.0 * clock.tick_rate()).round() as usize;
    for _ in 0..updates {
        let step = clock.advance_ticks(1);
        let input = SoundStep {
            plan: plan.id,
            step,
            listener,
            listener_teleported: false,
            listener_cluster: cluster,
            owners: &[],
            absent: &[],
            skipped: &[],
            events: &events,
            colliders: None,
            rain: 0.0,
            raining: None,
            underwater: None,
        };
        let batch = world.advance(&input);
        for op in &batch.ops {
            match op {
                SoundOp::Start { request, voice, pieces, .. } if voice.persistent => {
                    let label = plan.media.iter().find(|m| pieces.first().is_some_and(|p| p.media == m.media.id)).map(|m| m.media.stamp.tag.to_string()).unwrap_or_default();
                    *starts.entry(label.clone()).or_default() += 1;
                    sound_of.insert(request.serial, label);
                }
                SoundOp::Cancel { request, .. } => {
                    if let Some(label) = sound_of.get(&request.serial) {
                        *cancels.entry(label.clone()).or_default() += 1;
                    }
                }
                SoundOp::SetSpatial { request, spatial } if sound_of.get(&request.serial).is_some_and(|l| l.contains("gasoline_fire")) => fire_speakers = spatial.speakers,
                _ => {}
            }
        }
    }
    let mut rows: Vec<_> = starts.iter().collect();
    rows.sort();
    for (label, n) in rows {
        eprintln!("{n:5} starts {:5} cancels  {label}", cancels.get(label).copied().unwrap_or(0));
    }
    let fire_track = "sound\\visual_effects\\gasoline_fire\\gas_fire\\loop";
    assert_eq!(starts.get(fire_track).copied(), Some(1), "one fire voice over 30 s ({instances} instances)");
    assert_eq!(cancels.get(fire_track).copied().unwrap_or(0), 0, "the fire voice is never stopped");
    let speakers = fire_speakers.expect("the fire voice carries the instances' speaker levels");
    assert!(speakers.iter().any(|&g| g > 0.5), "the nearby fires are heard: {speakers:?}");
    // The computer loops placed here are all beyond their track sounds'
    // maximum distance: Halo 2 creates no track sound for them
    // (`0x4F2010` → `0x433370`), so none takes a channel or is preempted.
    for (looping, track) in [("sound\\ambience\\sound_scenery\\computer1\\computer1", "sound\\ambience\\sound_scenery\\computer1\\scmp1\\loop"), ("sound\\ambience\\sound_scenery\\computer5\\computer5", "sound\\ambience\\sound_scenery\\computer5\\scmp5\\loop")] {
        let sound = plan.sound(track).unwrap_or_else(|| panic!("{track} reads"));
        let maximum = crate::sound::game_sound_spatialization::sound_distance_bounds(game, &sound, plan.class_of(&sound), None).maximum;
        let owners: Vec<f32> = plan
            .owners
            .iter()
            .filter(|o| o.attachments.iter().any(|a| a.looping.path.eq_ignore_ascii_case(looping)))
            .map(|o| {
                let p = [o.transform[9], o.transform[10], o.transform[11]];
                ((p[0] - at[0]).powi(2) + (p[1] - at[1]).powi(2) + (p[2] - at[2]).powi(2)).sqrt()
            })
            .collect();
        assert!(!owners.is_empty() && owners.iter().all(|&d| d > maximum), "{looping}: every owner beyond {maximum}: {owners:?}");
        assert_eq!(starts.get(track).copied().unwrap_or(0), 0, "{track}: no track sound is created beyond its maximum distance");
        assert_eq!(cancels.get(track).copied().unwrap_or(0), 0, "{track}: nothing to cancel");
    }
}

/// Halo 2's class `inner_silence_distance` (class +92, the fallback of a
/// sound's own in `halo2_tag_test` `0x4E8030`) is read by name from the
/// kit's `sound_classes`.
#[test]
fn kit_halo2_class_inner_silence_distances_are_read() {
    let Some(kit) = kit(GameId::Halo2) else { return };
    let tags = kit.tags();
    let classes = Arc::clone(&sound_tables(&tags, false).classes);
    let rows: Vec<(u16, f32)> = classes.classes.iter().map(|c| (c.index, c.inner_silence_distance)).filter(|r| r.1 != 0.0).collect();
    eprintln!("Halo 2: {} classes, nonzero inner silence {rows:?}", classes.classes.len());
    assert!(!classes.classes.is_empty());
    assert!(classes.classes.iter().all(|c| c.inner_silence_distance.is_finite() && c.inner_silence_distance >= 0.0));
    // The field resolves by its name on every class (a zero is stored, not
    // a missing field).
    let tag = tags.tag((b"sncl", classes.source.as_str())).expect("sound_classes");
    let block = tag.root().block_containing("sound classes").expect("sound classes");
    assert!((0..block.len()).filter_map(|i| block.element(i)).all(|c| crate::sound::sound_definitions::number(&c, "inner_silence_distance").is_some()));
}

/// Reach `cex_beaver_creek` (a multiplayer map, which Sapien still runs in
/// campaign mode): the objects Sapien's camera leaves unrefreshed
/// (`sound_world::ReachSapienActivation`). With the camera in a sound
/// scenery's own cluster that object is refreshed; every placed root with no
/// rule of its own (a machine has its door's portals, a sound scenery its
/// sphere's clusters) is refreshed exactly when its cluster is in the
/// camera's PVS row; a camera outside every cluster refreshes nothing; an
/// unresolved camera decides nothing. Moving that sound scenery into a
/// cluster the camera cannot see stops its refresh.
#[test]
fn kit_reach_beaver_creek_sapien_camera_gates_object_refresh() {
    use crate::objects::object_placement::{LevelObject, ObjectIndex};
    use crate::sound::sound_environment_definitions::ListenerCluster;
    use crate::sound::sound_world::ReachSapienActivation;
    let path = "levels\\dlc\\cex_beaver_creek\\cex_beaver_creek";
    let Some(KitLevel { level, objects, .. }) = KitLevel::load(GameId::HaloReach, path) else { return };
    let rows = level.portals.zone_set_pvs.clone().expect("beaver creek stores its zone set's PVS");
    let activation = ReachSapienActivation::build(&level, &objects);
    let placed: Vec<(ObjectIndex, &LevelObject)> = objects.iter().filter(|(_, o)| matches!(o.origin, ObjectOrigin::Placed { .. })).collect();
    // A sound scenery whose sphere center is in a cluster.
    let (scenery, location) = placed
        .iter()
        .filter(|(_, o)| o.kind == ObjectType::SoundScenery)
        .find_map(|(index, o)| Some((*index, o.cluster?)))
        .expect("a sound scenery in a cluster");
    let camera = ListenerCluster { bsp_cluster: Some((u16::from(location.bsp), location.cluster)), resolved: true };
    let seen = |o: &LevelObject| o.cluster.is_some_and(|cluster| rows.test(location, cluster, false).unwrap_or(false));
    let skipped = activation.unrefreshed(&level, camera, &[]).expect("the gate applies");
    assert!(!skipped.contains(&scenery), "the camera's own cluster is refreshed");
    let mut checked = (0, 0);
    for (index, o) in placed.iter().filter(|(_, o)| o.parent.is_none() && !matches!(o.kind, ObjectType::Machine | ObjectType::SoundScenery)) {
        assert_eq!(skipped.contains(index), !seen(o), "object {index:?} in {:?}", o.cluster);
        if seen(o) { checked.0 += 1 } else { checked.1 += 1 }
    }
    assert!(checked.0 > 0 && checked.1 > 0, "both outcomes occur: {checked:?}");
    // Moved into a cluster the camera cannot see, it is no longer refreshed.
    let hidden = placed.iter().map(|(_, o)| *o).find(|o| o.parent.is_none() && o.cluster.is_some() && !seen(o)).expect("an object the camera cannot see");
    let rest = objects.get(scenery).expect("the sound scenery");
    let mut now = rest.transform;
    for axis in 0..3 {
        now[9 + axis] += hidden.sphere.center[axis] - rest.sphere.center[axis];
    }
    let moved = activation.unrefreshed(&level, camera, &[(scenery, now)]).expect("the gate applies");
    assert!(moved.contains(&scenery), "moved out of the camera's sight");
    let outside = activation.unrefreshed(&level, ListenerCluster { bsp_cluster: None, resolved: true }, &[]).expect("the gate applies");
    assert!(placed.iter().all(|(index, _)| outside.contains(index)));
    assert!(activation.unrefreshed(&level, ListenerCluster::default(), &[]).is_none());
}

/// Halo 3 MCC `halo3.dll` `0x180171FB8`, multiplayer half, on the kit: a
/// multiplayer scenario moves the melee sound of `player representation`
/// rows 2 and 3 (`chief_multiplayer`, `elite_multiplayer`, both
/// `sound\materials\soft\organic_flesh\melee_impact`, class `no_pad` in the
/// tag) to `unused1_impacts!`, and the prepared plan's class 16 is class
/// 42's copy at 3–15; a solo scenario changes nothing.
#[test]
fn kit_halo3_multiplayer_cache_load_moves_the_melee_sound() {
    use crate::sound::sound_classes::Halo3MultiplayerMix;
    let path = "levels\\multi\\guardian\\guardian";
    let Some(loaded) = KitLevel::load(GameId::Halo3, path) else { return };
    let tags = &loaded.tags;
    let melee = reference(*b"snd!", "sound\\materials\\soft\\organic_flesh\\melee_impact");
    let mix = Halo3MultiplayerMix::read(tags, path).expect("guardian is a multiplayer scenario");
    assert_eq!(mix.melee_sounds, vec![melee.path.clone()]);
    assert_eq!(Halo3MultiplayerMix::read(tags, "levels\\solo\\010_jungle\\010_jungle"), None, "a solo scenario");
    let class = |params: &SoundParams| tags.runtime::<SoundDefinition>(&melee, params).expect("the melee sound reads").class;
    assert_eq!(class(&SoundParams::default()), Some(42), "the tag's own class: no_pad");
    assert_eq!(class(&SoundParams { class: mix.moved_class(&melee), ..SoundParams::default() }), Some(16), "moved to unused1_impacts!");
    let plan = loaded.plan();
    let read = Arc::clone(&sound_tables(tags, false).classes);
    let (copy, source) = (plan.tables.classes.class(Some(16)).expect("class 16"), read.class(Some(42)).expect("class 42"));
    assert_eq!((copy.default_minimum_distance, copy.default_maximum_distance), (3.0, 15.0));
    assert_eq!((copy.index, copy.gain_db, copy.priority, copy.max_sounds_per_tag), (16, source.gain_db, source.priority, source.max_sounds_per_tag));
    assert_ne!(read.class(Some(16)), Some(copy), "the plain table keeps the tag's class 16");
}

/// CE `b30`: the Pelican's engine (attachment 2) is a mono loop heard from
/// 15 to 75 units. Positional, it falls off with the inverse distance as
/// DirectSound has it (the manager hands the device `FLT_MAX`, 0x886E60) and
/// stops being audible past its maximum, here as the camera climbs above the
/// craft. Its wind (attachment 3) is stereo, so CE plays it on the 2D
/// channels with the linear scalar of 0x8875E0, 0 at its maximum of 30.
#[test]
fn kit_halo1_b30_pelican_fades_with_altitude_and_cuts_out_beyond_range() {
    use crate::sound::game_sound_spatialization::{Emitter, SpatialInputs, sound_distance_bounds, spatialize};
    use crate::sound::sound_commands::ListenerState;
    const PELICAN: &str = r"vehicles\pelican\pelican";
    const ENGINE: &str = r"sound\sfx\vehicles\pelican_engine";
    let game = GameId::HaloCe;
    let Some(loaded) = KitLevel::load(game, r"levels\b30\b30") else { return };
    let plan = loaded.plan();
    let owner = plan
        .owners
        .iter()
        .find(|owner| {
            matches!(owner.origin, Some(ObjectOrigin::Placed { .. }))
                && owner.definition.as_ref().is_some_and(|definition| definition.path.eq_ignore_ascii_case(PELICAN))
        })
        .expect("b30 places a Pelican");
    let looping = |ordinal: u16| {
        let attachment = owner.attachments.iter().find(|attachment| attachment.ordinal == ordinal).unwrap_or_else(|| panic!("the Pelican has attachment {ordinal}"));
        Arc::clone(plan.loops.of(&attachment.looping).expect("the attachment's loop is in the plan"))
    };
    let sound = |path: &str| Arc::clone(plan.sounds.of(&reference(*b"snd!", path)).unwrap_or_else(|| panic!("{path} is in the plan")));
    let classes = &plan.tables.classes;
    let heard = |sound: &SoundDefinition, distance: f32| {
        let listener = ListenerState { position: [0.0, 0.0, distance], ..ListenerState::default() };
        spatialize(game, sound, classes.class(sound.class), &Emitter::default(), &listener, &SpatialInputs::default())
    };

    let engine_loop = looping(2);
    assert!(
        engine_loop.tracks.iter().any(|track| track.r#loop.as_deref().is_some_and(|path| path.eq_ignore_ascii_case(ENGINE))),
        "attachment 2 loops {ENGINE}"
    );
    let engine = sound(ENGINE);
    assert_eq!(engine.encoding, Some(0), "the engine recording is mono");
    let bounds = sound_distance_bounds(game, &engine, classes.class(engine.class), None);
    assert_eq!((bounds.minimum, bounds.maximum), (15.0, 75.0));
    let (near, near_audible) = heard(&engine, 45.0);
    assert!(near_audible && near.spatialized && near.gain > 0.0, "{near:?}");
    assert!(heard(&engine, 75.0).1, "audible at its maximum");
    let (outside, outside_audible) = heard(&engine, 76.0);
    let (farther, _) = heard(&engine, 90.0);
    let (high, high_audible) = heard(&engine, 528.0);
    assert!(!outside_audible && !high_audible, "past 75 units the engine is out of range");
    // DirectSound's levels are quantised to tenths of a dB, about 1.2 percent.
    assert!((outside.gain / farther.gain - 90.0 / 76.0).abs() < 0.03, "{outside:?} {farther:?}");
    assert!((near.gain / high.gain - 528.0 / 45.0).abs() / (528.0 / 45.0) < 0.03, "{near:?} {high:?}");

    let wind_loop = looping(3);
    let wind = sound(wind_loop.tracks[0].r#loop.as_deref().expect("the wind loop has a body"));
    assert_eq!(wind.encoding, Some(1), "the wind recording is stereo");
    let bounds = sound_distance_bounds(game, &wind, classes.class(wind.class), None);
    assert_eq!((bounds.minimum, bounds.maximum), (3.0, 30.0));
    let (full, _) = heard(&wind, 3.0);
    assert!(!full.spatialized, "a stereo sample keeps its own image");
    assert!(full.gain > 0.0 && (heard(&wind, 16.5).0.gain - full.gain * 0.5).abs() < 1e-6);
    let at = |distance| {
        let (voice, audible) = heard(&wind, distance);
        (voice.gain, audible)
    };
    assert_eq!(at(30.0), (0.0, true));
    assert_eq!(at(31.0), (0.0, false));
}
