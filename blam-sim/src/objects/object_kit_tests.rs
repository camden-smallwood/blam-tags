//! Kit tests of objects as the games make them: an object opened alone, what
//! it carries and what its variants make; devices at rest and gears turning;
//! level objects and one placement built again alone. Each reads a game's kit
//! by its `BLAM_TEST_*` variable and passes over without it.

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::game::GameId;
    use blam_tags::math::real_math::{BoundingSphere, length, minus};
    use blam_tags_definitions::runtime::TagReference;

    use crate::animations::clip_poses::ObjectClips;
    use crate::game::world_clock::WorldClock;
    use crate::objects::carried::carried;
    use crate::objects::object_definitions::{ObjectDefinition, ObjectRole};
    use crate::objects::object_functions::names::FunctionName;
    use crate::objects::object_placement::{
        LevelObject, LevelObjects, ObjectIndex, ObjectInputs, ObjectOrigin, ObjectPicks, ObjectType, ObjectsLevel, SingleObjectRefusal,
        level_objects, opened_object, single_object,
    };
    use crate::objects::object_states::{ObjectMoment, ObjectStates};
    use crate::scenario::scenario_constants::PlacementSlot;
    use crate::scenario::scenario_zone_state::{Level, LevelInputs};
    use crate::tag_files::Tags;
    use crate::tag_files::test_kits::kit;

    fn named(group: [u8; 4], path: &str) -> TagReference {
        let group = &group;
        TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() }
    }

    fn definition(tags: &Tags, group: [u8; 4], path: &str) -> Arc<ObjectDefinition> {
        let group = &group;
        tags.runtime::<ObjectDefinition>((group, path), &()).unwrap_or_else(|error| panic!("{path}: {error}"))
    }

    /// `path` opened alone, as the editor opens it.
    fn opened(tags: &Tags, group: [u8; 4], path: &str) -> Arc<LevelObjects> {
        let group = &group;
        Arc::new(opened_object(&named(*group, path), &ObjectPicks::default(), tags).unwrap_or_else(|error| panic!("{path}: {error}")))
    }

    fn path_of(objects: &LevelObjects, object: ObjectIndex) -> String {
        objects.definition_of(object).map(|definition| definition.tag.path.to_ascii_lowercase()).unwrap_or_default()
    }

    fn level(tags: &Tags, scenario: &str, selection: Option<crate::scenario::scenario_zone_sets::BspSelection>) -> Level {
        let inputs = LevelInputs { scenario, selection, creation: Default::default(), previous: None, threads: 1 };
        Level::load(tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error:?}"))
    }

    const INPUTS: ObjectInputs<'static> = ObjectInputs { cubemaps: &[], held_weapons: true };

    /// One tick of the world, at `time`.
    fn step(states: &mut ObjectStates, clock: &mut WorldClock, time: f64) {
        let step = clock.advance_ticks(1);
        states.step(&ObjectMoment { time, dt: step.seconds() as f32, step, eyes: &[] });
    }

    // --- Variants --------------------------------------------------------

    /// With `BLAM_TEST_H4EK`: the Pelican's `m70_gunship_opaque_cockpit` holds
    /// its cockpit, bay door, caches and props still; `default` holds none.
    #[test]
    fn halo_4_pelican_variant_reads_its_muted_nodes() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let pelican = definition(&kit.tags(), *b"hlmt", r"objects\vehicles\human\storm_pelican\storm_pelican");
        let variant = |name: &str| pelican.variants.iter().find(|variant| variant.name == name).unwrap_or_else(|| panic!("{name}"));
        let cockpit = variant("m70_gunship_opaque_cockpit");
        assert_eq!(cockpit.muted_nodes.len(), 10, "{:?}", cockpit.muted_nodes);
        assert!(cockpit.muted_nodes.iter().any(|name| name == "b_bay_door"));
        assert!(variant("default").muted_nodes.is_empty());
    }

    /// With `BLAM_TEST_H2EK`: the elite's `ultra_scl` names the base helmet,
    /// and a permutation called `ultra` that no variant uses does not take its
    /// place. Its honor armor is named by an empty entry on every other
    /// variant, inherited through `parent variant` on the `_dog` ones.
    #[test]
    fn a_variant_shows_the_permutation_it_names() {
        use crate::models::models::VariantRoll;
        let Some(kit) = kit(GameId::Halo2) else { return };
        let elite = definition(&kit.tags(), *b"hlmt", r"objects\characters\elite\elite");
        let model = elite.model.as_deref().expect("the elite's render model");
        let drawn = |variant: &str, region: &str| -> Option<String> {
            let variant = elite.variant(variant).unwrap_or_else(|| panic!("{variant}"));
            let at = model.regions.iter().position(|own| own.name == region).unwrap_or_else(|| panic!("{region}"));
            let permutation = model.region_permutations(Some(variant), VariantRoll::Likeliest)[at]?;
            Some(model.regions[at].permutations[usize::from(permutation)].name.clone())
        };
        assert_eq!(drawn("ultra_scl", "helmet").as_deref(), Some("base"));
        assert_eq!(drawn("council_scl", "helmet").as_deref(), Some("council"));
        assert!(drawn("honor_scl", "hg").is_some());
        assert!(drawn("minor_scl", "hg").is_none());
        assert!(drawn("minor_dog", "hg").is_none());
    }

    /// `object_lookup_variant_index_from_name` (Halo 2 Sapien 0x9C76D0,
    /// `model_find_variant_by_name` 0x61E300; Reach 0x140D44CD0): the asked
    /// name, else the object's default, found with letter case ignored; no
    /// name at all, the first variant, never one merely called `default`. A
    /// name the model lacks is none in Halo 2, the default from Reach on.
    /// Variants of a kit definition, renamed.
    #[test]
    fn a_placed_variant_is_found_as_sapien_finds_it() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let mut warthog = (*definition(&kit.tags(), *b"vehi", r"objects\vehicles\warthog\warthog")).clone();
        let model_variant = warthog.variants.first().cloned().expect("a variant");
        warthog.variants = ["first", "default", "chosen"].map(|name| crate::models::models::ModelVariant { name: name.to_owned(), ..model_variant.clone() }).into();
        warthog.default_variant = String::new();
        assert!(!warthog.unknown_variant_takes_default, "Halo 2");
        assert_eq!(warthog.variant_index(""), Some(0), "no name: the first variant, not `default`");
        assert_eq!(warthog.variant_index("CHOSEN"), Some(2));
        assert_eq!(warthog.variant_index("missing"), None, "an unknown name is none in Halo 2");
        warthog.default_variant = "Chosen".to_owned();
        assert_eq!(warthog.variant_index(""), Some(2), "the object's default, letter case ignored");
        assert_eq!(warthog.variant_index("first"), Some(0), "the placement's name over the object's default");
        warthog.default_variant = "gone".to_owned();
        assert_eq!(warthog.variant_index(""), None, "a default the model lacks finds none");
        let reach = crate::objects::object_definitions::ObjectDefinition { unknown_variant_takes_default: true, default_variant: "chosen".to_owned(), ..warthog.clone() };
        assert_eq!(reach.variant_index("missing"), Some(2), "Reach on: an unknown name takes the default");
        warthog.variants.clear();
        warthog.default_variant = String::new();
        assert_eq!(warthog.variant_index(""), None, "no variants, none");
    }

    /// With `BLAM_TEST_H2EK`: a placed object takes only its own variant's
    /// children (`object_create_children`, H2 MCC Sapien 0x9CB360). 05a's
    /// projector names no variant, so it takes the first, `default`, which
    /// has none; `texture_camera` has its `holo_cam`. The warthog's default
    /// variant makes the chaingun turret, `troop` nothing.
    #[test]
    fn a_placed_object_takes_only_its_variants_children() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let projector = definition(&tags, *b"scen", r"objects\gear\covenant\military\holo_generator\holo_gen_static\holo_gen_static");
        assert!(projector.variant_children("").is_empty(), "the default variant's object alone");
        assert_eq!(projector.variant_children("texture_camera").len(), 1, "the control: its variant's holo_cam");
        let warthog = definition(&tags, *b"vehi", r"objects\vehicles\warthog\warthog");
        assert_eq!(warthog.variant_children("").len(), 1, "the control: the default variant's chaingun");
        assert!(warthog.variant_children("troop").is_empty(), "troop names none");
    }

    /// A `.model` opened on its own shows what its variant attaches, as its
    /// object does: the warthog's turret and the rest, in Halo 3 and Halo 4.
    #[test]
    fn a_model_opened_alone_brings_its_variants_children() {
        for (game, path) in [(GameId::Halo3, r"objects\vehicles\warthog\warthog"), (GameId::Halo4, r"objects\vehicles\human\storm_warthog\storm_warthog")] {
            let Some(kit) = kit(game) else { continue };
            let tags = kit.tags();
            let children = |objects: &LevelObjects| {
                let made = objects.iter().filter(|(_, object)| matches!(object.origin, ObjectOrigin::VariantChild { .. }));
                made.map(|(index, _)| path_of(objects, index)).collect::<Vec<_>>()
            };
            let model = children(&opened(&tags, *b"hlmt", path));
            assert!(!model.is_empty(), "{path}: the model's children");
            assert_eq!(model, children(&opened(&tags, *b"vehi", path)), "{path}: the same children, once each");
        }
    }

    // --- What an object carries -------------------------------------------

    /// With `BLAM_TEST_H4EK`: the Warthog's antenna sways and the CTF flag
    /// hangs as cloth. Lasky names a sensor-pack antenna, but his model has no
    /// `antenna` marker for it, so he has none, nor has the Chief either.
    #[test]
    fn halo_4_objects_bring_their_antennas_and_cloth() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let things = |group: &[u8; 4], path: &str| carried(&opened(&tags, *group, path), &tags);
        assert!(!things(b"vehi", r"objects\vehicles\human\storm_warthog\storm_warthog").antennas.is_empty());
        assert!(things(b"bipd", r"objects\characters\storm_lasky\storm_lasky").antennas.is_empty());
        assert!(!things(b"weap", r"objects\weapons\multiplayer\flag\flag").cloths.is_empty());
        let chief = things(b"bipd", r"objects\characters\storm_masterchief\storm_masterchief");
        assert!(chief.antennas.is_empty() && chief.cloths.is_empty());
    }

    /// With `BLAM_TEST_HCEEK`: change colors are the object's, so a gbxmodel
    /// opened beside one has none.
    #[test]
    fn only_a_halo_ce_object_has_change_colors() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let path = r"characters\cyborg\cyborg";
        assert!(!definition(&tags, *b"bipd", path).change_colors.initial.is_empty());
        let model = crate::tag_files::object_load::load_object(&named(*b"mod2", path), &Default::default(), &tags).expect("the gbxmodel opens");
        assert!(model.objects.iter().all(|(index, object)| model.objects.definition_of(index).is_none() && object.change_colors == [[1.0; 3]; 4]));
    }

    /// With `BLAM_TEST_H2EK`: the same for a `.model`, which is no object.
    #[test]
    fn only_a_halo_2_object_has_change_colors() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let path = r"objects\characters\brute\brute";
        assert!(!definition(&tags, *b"bipd", path).change_colors.initial.is_empty());
        assert!(definition(&tags, *b"hlmt", path).change_colors.initial.is_empty());
    }

    /// With `BLAM_TEST_H3EK`: a vehicle's built-in gun is an `extension of
    /// parent`, so the game plays its attachments at the vehicle's markers;
    /// the machine-gun turret's is its firing light, scaled by
    /// `illumination`. The vehicle has none of its own.
    #[test]
    fn a_halo_3_vehicle_brings_in_its_extension_weapons_attachments() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let things = carried(&opened(&tags, *b"vehi", r"objects\weapons\turret\machinegun_turret\machinegun_turret"), &tags);
        let firing = things.lights.iter().filter(|light| light.scales.primary == FunctionName::of("illumination"));
        assert_eq!(firing.count(), 1, "the gun's firing light");
    }

    /// With `BLAM_TEST_HREK`: the warthog's one widget is its antenna, sprung
    /// and weighted by its steel, ten vertices long.
    #[test]
    fn kit_reach_warthog_hangs_its_antenna_straight() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let things = carried(&opened(&tags, *b"vehi", r"objects\vehicles\human\warthog\warthog"), &tags);
        assert_eq!(things.antennas.len(), 1);
        let antenna = &things.antennas[0].definition;
        let spring = antenna.spring.as_ref().expect("sprung");
        assert_eq!(spring.strength, 0.1);
        assert!((spring.length - 0.4).abs() < 1e-6);
        assert!(spring.physics.is_some(), "warthog_antenna_steel");
        assert!(antenna.bitmap.is_some());
        assert_eq!(antenna.vertices.len(), 10, "a sprite a vertex");
    }

    /// With `BLAM_TEST_HREK`: the scorpion's antennas hang on its cannon, a
    /// child object, so they come in through it.
    #[test]
    fn kit_reach_scorpion_brings_its_cannons_antennas() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let objects = opened(&tags, *b"vehi", r"objects\vehicles\human\scorpion\scorpion");
        let things = carried(&objects, &tags);
        assert_eq!(things.antennas.len(), 2, "short_antenna and medium_antenna");
        assert!(things.antennas.iter().all(|antenna| antenna.at.object != ObjectIndex(0)), "on the cannon");
        let mut lengths: Vec<f32> = things.antennas.iter().map(|antenna| antenna.definition.spring.as_ref().expect("sprung").length).collect();
        lengths.sort_by(f32::total_cmp);
        assert!((lengths[0] - 0.25).abs() < 1e-5 && (lengths[1] - 0.45).abs() < 1e-5, "{lengths:?}");
    }

    /// With `BLAM_TEST_H3EK`: Halo 3's scorpion names no antenna itself; both
    /// hang on its cannon, a child object, whose own widgets the game makes
    /// and draws (`object_create_attachments`).
    #[test]
    fn kit_h3_scorpion_brings_its_cannons_antennas() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let objects = opened(&tags, *b"vehi", r"objects\vehicles\scorpion\scorpion");
        assert!(definition(&tags, *b"vehi", r"objects\vehicles\scorpion\scorpion").antennas.is_empty());
        let things = carried(&objects, &tags);
        assert!(!things.antennas.is_empty(), "scorpion_antenna_short and scorpion_antenna_long, through the cannon");
        assert!(things.antennas.iter().all(|antenna| antenna.at.object != ObjectIndex(0)));
    }

    /// With `BLAM_TEST_HREK`: the marine's radio antenna hangs on a marker of
    /// its `trooper_radio` backpack alone, and goes with it. The `antenna`
    /// marker stands on `flair_backpack`'s `trooper_radio` permutation, which
    /// the `trooper_radio` variant draws; the default `trooper_light` draws
    /// another backpack, so the marker, and the antenna, are not there.
    #[test]
    fn kit_reach_marine_antenna_goes_with_its_backpack() {
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let path = r"objects\characters\marine\marine";
        let light = opened(&tags, *b"bipd", path);
        assert!(carried(&light, &tags).antennas.is_empty(), "the default variant's backpack has no antenna marker");
        let picks = ObjectPicks { variant: Some("trooper_radio".to_owned()), ..ObjectPicks::default() };
        let objects = Arc::new(opened_object(&named(*b"bipd", path), &picks, &tags).unwrap_or_else(|error| panic!("{path}: {error}")));
        let things = carried(&objects, &tags);
        assert_eq!(things.antennas.len(), 1);
        let at = things.antennas[0].at;
        let model = objects.model_of(at.object).expect("the marine's model");
        let marker = &model.markers[usize::from(at.marker.expect("a marker"))];
        let region = marker.region.map(|region| &model.regions[usize::from(region)]);
        let under = region.zip(marker.permutation).map(|(region, permutation)| (region.name.as_str(), region.permutations[usize::from(permutation)].name.as_str()));
        assert_eq!(under, Some(("flair_backpack", "trooper_radio")));
    }

    /// `object_set_initial_change_colors` colors every object from its own
    /// tag: the scorpion's turret is not white, and not the hull's colors.
    #[test]
    fn a_halo_3_child_object_has_its_own_change_colors() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let objects = opened(&tags, *b"vehi", r"objects\vehicles\scorpion\scorpion");
        let hull = objects.objects[0].change_colors;
        let colored = objects.iter().skip(1).find(|(_, object)| object.change_colors != [[1.0; 3]; 4]);
        let (child, colored) = colored.expect("a child with change colors");
        assert_ne!(colored.change_colors, hull, "{}", path_of(&objects, child));
        assert!(!objects.definition_of(child).expect("its definition").change_colors.initial.is_empty(), "from its own tag");
    }

    /// With `BLAM_TEST_H3EK`: an attached object answers every name its own
    /// lights and effects read: the warthog's chaingun turret weapon carries
    /// a firing light scaled by `warthog_chaingun_illumination`, a name the
    /// hull's functions never make. The weapon is an `extension of parent`,
    /// so what it carries hangs on, and reads the functions of, the turret
    /// that holds it (`wearer_of`: Halo 3 0x180343CCC): the name is read on
    /// the chaingun turret, not on the hull. (No kit object's functions make
    /// the name: the light reads it on its wearer, whatever that object has.)
    #[test]
    fn an_attached_object_answers_the_names_its_effects_read() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let objects = opened(&tags, *b"vehi", r"objects\vehicles\warthog\warthog");
        let name = FunctionName::of("warthog_chaingun_illumination");
        let makes = |object: ObjectIndex| objects.definition_of(object).and_then(|definition| definition.functions.as_deref()).is_some_and(|functions| functions.makes(name));
        assert!(!makes(ObjectIndex(0)), "the hull never makes it");
        let readers: Vec<ObjectIndex> = carried(&objects, &tags).function_names().filter(|(_, read)| *read == name).map(|(object, _)| object).collect();
        assert!(!readers.is_empty(), "something carried reads {name:?}");
        let turret = r"objects\vehicles\warthog\turrets\chaingun\chaingun";
        let weapon = r"objects\vehicles\warthog\turrets\chaingun\weapon\chaingun_turret";
        let held = objects.iter().find(|(object, _)| path_of(&objects, *object) == weapon).map(|(object, _)| object).expect("the turret holds its chaingun");
        let extends = objects.definition_of(held).is_some_and(|definition| matches!(&definition.role, ObjectRole::Weapon(gun) if gun.extension_of_parent));
        assert!(extends, "the chaingun is an extension of its turret");
        assert!(readers.iter().all(|&object| object != ObjectIndex(0) && path_of(&objects, object) == turret), "read on the chaingun turret: {:?}", readers.iter().map(|&object| path_of(&objects, object)).collect::<Vec<_>>());
    }

    // --- Devices ----------------------------------------------------------

    /// With `game`'s kit: the gear machine `path` is a gear at `1 / seconds` a
    /// second, and opened alone it turns: a quarter of a turn on, its position
    /// is a quarter and its pose has moved.
    fn a_kit_gear_turns(game: GameId, path: &str, seconds: f32) {
        let Some(kit) = kit(game) else { return };
        let tags = kit.tags();
        let machine = definition(&tags, *b"mach", path);
        let ObjectRole::Device(device) = &machine.role else { panic!("{path}: no device") };
        let gear = device.gear.expect("a gear");
        assert!((gear.powered - 1.0 / seconds).abs() < 1e-6, "{gear:?}");
        let mut states = ObjectStates::new(opened(&tags, *b"mach", path), &ObjectClips::new(&tags));
        let mut clock = WorldClock::for_game(game);
        step(&mut states, &mut clock, 0.001);
        let rest = states.row(ObjectIndex(0)).pose.clone();
        step(&mut states, &mut clock, f64::from(seconds) * 0.25);
        let position = states.function(ObjectIndex(0), FunctionName::POSITION).value;
        assert!((position - 0.25).abs() < 1e-3, "{position}");
        assert!(rest.is_some() && states.row(ObjectIndex(0)).pose != rest, "it turns");
    }

    /// Reach (Sapien 0x141158650, 0x1411337C0): the small wind turbine, a
    /// gear at 3 s a turn.
    #[test]
    fn a_reach_gear_turns() {
        a_kit_gear_turns(GameId::HaloReach, r"objects\props\human\pioneer\farm\wind_turbine_small\wind_turbine_small", 3.0);
    }

    /// Halo 4 (Sapien 0x1412F2B40, 0x1412D7100): deadlycrossing's spinning
    /// asteroid, a gear at 350 s a turn.
    #[test]
    fn a_halo4_gear_turns() {
        a_kit_gear_turns(GameId::Halo4, r"levels\dlc\ca_deadlycrossing\objects\ca_deadlycrossing_asteroidspin_a\ca_deadlycrossing_asteroidspin_a", 350.0);
    }

    /// With `BLAM_TEST_H2EK`: zanzibar's big wheel is a gear at 30 s a turn
    /// that slows to nothing unpowered; the control: the house gate is no
    /// gear.
    #[test]
    fn zanzibar_big_wheel_is_a_one_node_gear() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        let gear = |path: &str| match &definition(&tags, *b"mach", path).role {
            ObjectRole::Device(device) => device.gear,
            _ => panic!("{path}: no device"),
        };
        let wheel = gear(r"scenarios\objects\multi\zanzibar\big_wheel\big_wheel").expect("a gear");
        assert!((wheel.powered - 1.0 / 30.0).abs() < 1e-6 && wheel.depowered == 0.0 && !wheel.drops_last_frame, "{wheel:?}");
        assert!(gear(r"scenarios\objects\multi\zanzibar\house_gate\house_gate").is_none(), "control: the gate is no gear");
    }

    /// With `BLAM_TEST_H3EK`: a door (`waste_door_small`) rests at its
    /// position's frame: placed open its pose differs from placed closed (the
    /// control), and open but reversed rests as closed does.
    #[test]
    fn a_door_rests_open_or_closed_by_its_placement() {
        use crate::devices::devices::DeviceRest;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let door = opened(&tags, *b"mach", r"objects\levels\solo\070_waste\waste_door_small\waste_door_small");
        let clips = ObjectClips::new(&tags);
        let rest = |position: f32, reversed: bool| {
            let mut objects = (*door).clone();
            objects.objects[0].device = Some(DeviceRest { position, power: 1.0, reversed, machine: None });
            ObjectStates::new(Arc::new(objects), &clips).row(ObjectIndex(0)).pose.clone().expect("a pose")
        };
        let (closed, open) = (rest(0.0, false), rest(1.0, false));
        assert_ne!(closed, open, "control: open and closed rest apart");
        assert_eq!(rest(1.0, true), closed, "open but reversed rests as closed");
        assert_eq!(rest(0.0, true), open);
    }

    /// `device`, a device opened alone, placed at `power` instead.
    fn placed_at_power(device: &Arc<LevelObjects>, power: f32) -> Arc<LevelObjects> {
        let mut objects = (**device).clone();
        let rest = objects.objects[0].device.as_mut().expect("a device");
        rest.power = power;
        Arc::new(objects)
    }

    /// Whether `path`'s graphs have a `device:power` clip.
    fn has_power_clip(tags: &Tags, path: &str) -> bool {
        let machine = definition(tags, *b"mach", path);
        ObjectClips::new(tags).chain(&machine).is_some_and(|chain| chain.find("device:power").is_some())
    }

    /// With `BLAM_TEST_H3EK`: the bfg's `device:power` is laid at its first
    /// frame while the power has not moved (`device_update`, Halo 3 Sapien
    /// 0x1409DA0CD), so placed at power 0 and at power 1 it rests alike; once
    /// its power moves from 0 to 1 the clip follows it and the pose changes
    /// (the control).
    #[test]
    fn a_bfg_rests_at_its_power_clips_first_frame() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let path = r"objects\levels\shared\bfg\bfg";
        assert!(has_power_clip(&tags, path), "the bfg has a power clip");
        let bfg = opened(&tags, *b"mach", path);
        let clips = ObjectClips::new(&tags);
        let rest = |power: f32| ObjectStates::new(placed_at_power(&bfg, power), &clips).row(ObjectIndex(0)).pose.clone().expect("a pose");
        let off = rest(0.0);
        assert_eq!(rest(1.0), off, "placed on, it rests at the power clip's first frame too");
        let mut states = ObjectStates::new(placed_at_power(&bfg, 0.0), &clips);
        let mut clock = WorldClock::for_game(GameId::Halo3);
        step(&mut states, &mut clock, 0.0);
        states.set_device(ObjectIndex(0), None, Some(1.0));
        for tick in 1..=1200 {
            step(&mut states, &mut clock, f64::from(tick) / 60.0);
        }
        assert_eq!(states.function(ObjectIndex(0), FunctionName::POWER).value, 1.0, "the power has moved to 1");
        assert_ne!(states.row(ObjectIndex(0)).pose.as_ref(), Some(&off), "control: moved, the power clip follows the power");
    }

    /// With `BLAM_TEST_H4EK`: ff82_scurve's control panel has a base
    /// `device:power`; Halo 4 lays it at its first frame until the power
    /// moves (`device_update`, Sapien 0x1412BB502), so the panel rests alike
    /// placed off and placed on.
    #[test]
    fn a_halo4_control_panel_rests_at_its_base_power_frame() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let path = r"levels\firefight\ff82_scurve\device_machines\dm_scurve_controlpanel\dm_scurve_controlpanel";
        assert!(has_power_clip(&tags, path), "the panel has a power clip");
        let panel = opened(&tags, *b"mach", path);
        let clips = ObjectClips::new(&tags);
        let rest = |power: f32| ObjectStates::new(placed_at_power(&panel, power), &clips).row(ObjectIndex(0)).pose.clone().expect("a pose");
        assert_eq!(rest(1.0), rest(0.0), "placed on, it rests at the power clip's first frame too");
    }

    /// With `BLAM_TEST_H4EK`, in the level (placements `not automatically`
    /// created, as Sapien's option): ff82_scurve's control panels read their
    /// placed power, and rest as they would at any other placed power: at the
    /// power clip's first frame.
    #[test]
    fn ff82_control_panels_rest_posed_by_power_in_the_level() {
        use crate::objects::object_placement::CreationOptions;
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let creation = CreationOptions { not_automatically: true, ..Default::default() };
        let inputs = LevelInputs { scenario: r"levels\firefight\ff82_scurve\ff82_scurve", selection: None, creation, previous: None, threads: 1 };
        let level = Level::load(&tags, &inputs).unwrap_or_else(|error| panic!("ff82_scurve: {error:?}"));
        let objects = Arc::new(level_objects(&level, &INPUTS, &tags));
        let panels: Vec<ObjectIndex> = objects.iter().filter(|(index, _)| path_of(&objects, *index).ends_with("dm_scurve_controlpanel")).map(|(index, _)| index).collect();
        assert!(!panels.is_empty(), "ff82_scurve places its control panels");
        let clips = ObjectClips::new(&tags);
        let states = ObjectStates::new(Arc::clone(&objects), &clips);
        let mut flipped = (*objects).clone();
        for &panel in &panels {
            let rest = flipped.objects[panel.at()].device.as_mut().expect("a device");
            rest.power = 1.0 - rest.power;
        }
        let flipped = ObjectStates::new(Arc::new(flipped), &clips);
        for &panel in &panels {
            let placed = objects.objects[panel.at()].device.expect("a device").power;
            assert_eq!(states.function(panel, FunctionName::POWER).value, placed, "panel {panel:?} reads its placed power");
            assert!(states.row(panel).pose.is_some(), "panel {panel:?} has a rest pose");
            assert_eq!(states.row(panel).pose, flipped.row(panel).pose, "panel {panel:?} rests at the power clip's first frame");
        }
    }

    /// With `BLAM_TEST_H3EK`: cyberdyne's two jump fans turn, gear machines at
    /// 5/3 a second: a fifth of a turn after 0.12 s. The control: a brute
    /// target, a machine of another type, is no gear.
    #[test]
    fn cyberdyne_jump_fans_turn() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let level = level(&tags, r"levels\multi\cyberdyne\cyberdyne", None);
        let objects = Arc::new(level_objects(&level, &INPUTS, &tags));
        let of = |end: &str| objects.iter().filter(|(index, _)| path_of(&objects, *index).ends_with(end)).map(|(index, _)| index).collect::<Vec<_>>();
        let fans = of("jump_fan");
        assert_eq!(fans.len(), 2, "two jump fans");
        let mut states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
        let mut clock = WorldClock::for_game(GameId::Halo3);
        step(&mut states, &mut clock, 0.12);
        for &fan in &fans {
            let position = states.function(fan, FunctionName::POSITION).value;
            assert!((position - 0.2).abs() < 1e-4, "{position}");
        }
        let targets = of("brute_target");
        let is_gear = |object: ObjectIndex| matches!(&objects.definition_of(object).map(|definition| &definition.role), Some(ObjectRole::Device(device)) if device.gear.is_some());
        assert!(!targets.is_empty() && targets.iter().all(|&target| !is_gear(target)), "control: not a gear");
    }

    // --- Level objects ------------------------------------------------------

    /// H3-TOWERSHADOW: a crate storing no radius whose Havok component holds
    /// more than one rigid body takes the physics bounding sphere. 010_jungle's
    /// palms placed `create at rest` (nine bodies) no longer have the model's
    /// sphere; it holds the palm's origin and stays within the tree's size.
    /// Control: riverworld's antennae mast (one body) keeps the model's sphere
    /// (radius 2.042).
    #[test]
    fn a_multi_body_crate_takes_the_physics_bounding_sphere() {
        use crate::scenario::scenario_zone_sets::BspSelection;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        // 010_jungle's palms stand in BSPs its first zone set leaves out: zone
        // set 24, `all`.
        let jungle = level(&tags, r"levels\solo\010_jungle\010_jungle", Some(BspSelection::ZoneSet(24)));
        let objects = level_objects(&jungle, &INPUTS, &tags);
        let at_rest = |object: &LevelObject| match object.origin {
            ObjectOrigin::Placed { placement, .. } => jungle.scenario.placements.get(placement as usize).is_some_and(|placement| placement.flags.create_at_rest),
            _ => false,
        };
        let palms: Vec<ObjectIndex> = objects
            .iter()
            .filter(|(index, object)| object.kind == ObjectType::Crate && object.parent.is_none() && at_rest(object) && path_of(&objects, *index).ends_with("plant_tree_palm"))
            .map(|(index, _)| index)
            .collect();
        assert!(!palms.is_empty(), "010_jungle places palms at rest");
        for palm in palms {
            let object = objects.get(palm).expect("the palm");
            let model_sphere = objects.definition_of(palm).expect("its definition").bounds.world(&object.transform);
            assert_ne!(object.sphere, model_sphere, "the physics sphere replaced the model's");
            let origin = [object.transform[9], object.transform[10], object.transform[11]];
            assert!(length(minus(origin, object.sphere.center)) < object.sphere.radius, "the sphere holds the palm's origin");
            assert!(object.sphere.radius > 0.5 && object.sphere.radius < 4.0 * model_sphere.radius.max(1.0), "radius {} within the tree's size", object.sphere.radius);
        }
        let river = level(&tags, r"levels\multi\riverworld\riverworld", None);
        let objects = level_objects(&river, &INPUTS, &tags);
        let (mast, object) = objects
            .iter()
            .find(|(index, object)| object.parent.is_none() && path_of(&objects, *index).ends_with("antennae_mast"))
            .expect("riverworld places the antennae mast");
        let model_sphere: BoundingSphere = objects.definition_of(mast).expect("its definition").bounds.world(&object.transform);
        assert_eq!(object.sphere, model_sphere);
        assert!((object.sphere.radius - 2.0424).abs() < 1e-3, "{:?}", object.sphere);
    }

    /// Riverworld: each warthog makes the turret its variant names, hung on
    /// it as its child; a parked banshee's antigrav scale reads 0 and off, so
    /// its light gives none; the man cannon's effect scale is on (control).
    #[test]
    fn riverworld_warthogs_carry_their_turrets_and_banshees_rest_dark() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let river = level(&tags, r"levels\multi\riverworld\riverworld", None);
        let objects = level_objects(&river, &INPUTS, &tags);
        let hogs: Vec<ObjectIndex> = objects.iter().filter(|(index, _)| path_of(&objects, *index) == r"objects\vehicles\warthog\warthog").map(|(index, _)| index).collect();
        assert!(!hogs.is_empty(), "riverworld places warthogs");
        let mut turrets = 0;
        for &hog in &hogs {
            let parent = objects.get(hog).expect("the warthog");
            let wants = objects.definition_of(hog).map_or(0, |definition| definition.variant_children(&parent.variant).len());
            let made: Vec<(ObjectIndex, &LevelObject)> =
                objects.iter().filter(|(_, object)| object.parent == Some(hog) && matches!(object.origin, ObjectOrigin::VariantChild { .. })).collect();
            assert_eq!(made.len(), wants, "warthog {hog:?} (variant {:?})", parent.variant);
            for (child, object) in made {
                turrets += 1;
                assert!(path_of(&objects, child).starts_with(r"objects\vehicles\warthog\turrets\"), "{}", path_of(&objects, child));
                assert_eq!((object.kind, object.root), (ObjectType::Vehicle, hog));
                assert!(object.attach.is_some(), "hung at its marker");
                assert!(length(minus([object.transform[9], object.transform[10], object.transform[11]], [parent.transform[9], parent.transform[10], parent.transform[11]])) > 0.1, "off the warthog's origin");
            }
        }
        assert!(turrets > 0, "some warthog makes its turret");

        let banshees: Vec<ObjectIndex> = objects.iter().filter(|(index, _)| path_of(&objects, *index) == r"objects\vehicles\banshee\banshee").map(|(index, _)| index).collect();
        assert!(!banshees.is_empty());
        let antigrav = FunctionName::of("driver_seat_power");
        let banshee = objects.definition_of(banshees[0]).expect("a definition");
        assert!(banshee.attachments.iter().any(|attachment| attachment.primary_scale == antigrav), "the antigrav light's scale");
        for &banshee in &banshees {
            let value = objects.function_at(banshee, antigrav, 0.0);
            assert!(value.value == 0.0 && !value.on, "a parked banshee's antigrav reads 0: {value:?}");
            assert!(objects.function_at(banshee, FunctionName::ALIVE, 0.0).on, "control: it is alive");
        }
        let (cannon, _) = objects.iter().find(|(index, _)| path_of(&objects, *index).ends_with(r"fx\man_cannon\man_cannon")).expect("riverworld places man cannons");
        let effect = objects.definition_of(cannon).and_then(|definition| definition.attachments.iter().find(|attachment| attachment.tag.group == Some(u32::from_be_bytes(*b"effe"))).cloned());
        let effect = effect.expect("the man cannon attaches its effect");
        assert!(objects.function_at(cannon, effect.primary_scale, 0.0).on, "control: the man cannon's effect is on");
        let things = carried(&objects, &tags);
        let banshee_lights = things.lights.iter().filter(|light| banshees.contains(&light.at.object)).count();
        assert!(banshee_lights > 0, "the banshee hangs its antigrav light, which its scale keeps dark");
    }

    /// Standoff (`bunkerworld`) parents its three satellite dishes to the sky
    /// by name, each at its own marker (the game attaches each object at its
    /// own `parent marker`, Ares `object_placement.cpp:798`): three places in
    /// the distance.
    #[test]
    fn standoffs_dishes_stand_at_their_own_sky_markers() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let standoff = level(&tags, r"levels\dlc\bunkerworld\bunkerworld", None);
        let objects = level_objects(&standoff, &INPUTS, &tags);
        let at: Vec<[f32; 3]> = objects
            .objects
            .iter()
            .filter(|object| match object.origin {
                ObjectOrigin::Placed { placement, .. } => standoff.scenario.placements.get(placement as usize).and_then(|placement| placement.definition.as_ref()).is_some_and(|definition| definition.path.contains(r"bunkerworld\sky\dish\")),
                _ => false,
            })
            .map(|object| [object.transform[9], object.transform[10], object.transform[11]])
            .collect();
        assert_eq!(at.len(), 3, "three dishes");
        for i in 0..3 {
            for j in i + 1..3 {
                let apart = ((at[i][0] - at[j][0]).powi(2) + (at[i][1] - at[j][1]).powi(2)).sqrt();
                assert!(apart > 100.0, "dishes {i} and {j} stand apart: {at:?}");
            }
        }
    }

    // --- One placement built again -------------------------------------------

    /// A row as a table has it, its definition and model by tag rather than by
    /// the table's index.
    fn by_tag(objects: &LevelObjects, object: ObjectIndex) -> String {
        let row = objects.get(object).expect("a row");
        let model = objects.model_of(object).map(|model| model.render_model.path.clone());
        format!("{:?} {:?} {model:?}", path_of(objects, object), LevelObject { definition: None, model: None, ..row.clone() })
    }

    /// Riverworld's first warthog with a turret, by its placement.
    fn warthog(objects: &LevelObjects) -> (ObjectIndex, u32) {
        objects
            .iter()
            .find_map(|(index, object)| {
                let ObjectOrigin::Placed { placement, .. } = object.origin else { return None };
                let hog = path_of(objects, index) == r"objects\vehicles\warthog\warthog";
                let turret = objects.iter().any(|(_, other)| other.parent == Some(index) && matches!(other.origin, ObjectOrigin::VariantChild { .. }));
                (hog && turret).then_some((index, placement))
            })
            .expect("riverworld places a warthog with its turret")
    }

    /// Every family row of `single` is the full build's.
    fn agrees(single: &crate::objects::object_placement::SingleObject, full: &LevelObjects) {
        for &row in &single.family {
            assert_eq!(by_tag(&single.objects, row), by_tag(full, row), "object {row:?}");
        }
    }

    /// A warthog moved 2 wu built alone is the edited level's full build, its
    /// turret moved with it; the loaded table, spliced, is the edited level's
    /// whole table.
    #[test]
    fn a_moved_warthog_builds_alone_with_its_turret_and_splices() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let mut river = level(&tags, r"levels\multi\riverworld\riverworld", None);
        let seed = level_objects(&river, &INPUTS, &tags);
        let (hog, placement) = warthog(&seed);
        Arc::make_mut(&mut river.scenario).placements.edit(PlacementSlot(placement)).position.x += 2.0;
        let edited = level_objects(&river, &INPUTS, &tags);
        let single = single_object(ObjectsLevel::of(&river), &INPUTS, placement, &seed, &tags).expect("builds");
        let (turret, _) = seed.iter().find(|(_, object)| object.parent == Some(hog)).expect("a turret");
        assert!(single.family.contains(&turret), "the turret is in the warthog's family");
        agrees(&single, &edited);
        let moved = single.objects.objects[turret.at()].transform[9] - seed.objects[turret.at()].transform[9];
        assert!((moved - 2.0).abs() < 1e-3, "the turret moved with its warthog: {moved}");
        assert_ne!(by_tag(&single.objects, hog), by_tag(&seed, hog), "the build is not the loaded record");
        let mut spliced = seed;
        spliced.splice(&single.objects, &single.family);
        assert_eq!(spliced.objects.len(), edited.objects.len());
        for (index, _) in edited.iter() {
            assert_eq!(by_tag(&spliced, index), by_tag(&edited, index), "object {index:?} after the splice");
        }
    }

    /// A child given a parent joins the parent's family and moves onto it;
    /// built alone, the child takes the parent as an ancestor, not family; the
    /// link undone, the parent's build takes the former child back to its own
    /// placement.
    #[test]
    fn a_new_parent_link_brings_the_child_into_the_family() {
        use crate::scenario::scenario::ParentRef;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let mut river = level(&tags, r"levels\multi\riverworld\riverworld", None);
        let original = level_objects(&river, &INPUTS, &tags);
        // Two drawn placed roots without children, apart.
        let roots: Vec<(ObjectIndex, u32)> = original
            .iter()
            .filter_map(|(index, object)| {
                let ObjectOrigin::Placed { placement, .. } = object.origin else { return None };
                (object.parent.is_none() && object.model.is_some() && original.family(index).len() == 1).then_some((index, placement))
            })
            .collect();
        let (a, pa) = roots[0];
        let (b, pb) = *roots.iter().find(|(b, _)| original.objects[b.at()].transform[9..] != original.objects[a.at()].transform[9..]).expect("two roots apart");
        let name = u16::MAX - 7;
        let (old_name, old_parent) = (river.scenario.placements[pa as usize].name, river.scenario.placements[pb as usize].parent.clone());
        {
            let scenario = Arc::make_mut(&mut river.scenario);
            scenario.placements.edit(PlacementSlot(pa)).name = Some(name);
            scenario.placements.edit(PlacementSlot(pb)).parent = Some(ParentRef { name, parent_marker: String::new(), connection_marker: String::new() });
        }
        let linked = level_objects(&river, &INPUTS, &tags);
        assert_eq!(linked.objects[b.at()].parent, Some(a), "the full build links them");
        let single = single_object(ObjectsLevel::of(&river), &INPUTS, pa, &original, &tags).expect("builds");
        let mut family = vec![a, b];
        family.sort_unstable();
        assert_eq!(single.family, family, "the new child joins the family");
        agrees(&single, &linked);
        assert_ne!(single.objects.objects[b.at()].transform, original.objects[b.at()].transform, "the child moved onto its parent");
        let child = single_object(ObjectsLevel::of(&river), &INPUTS, pb, &original, &tags).expect("builds");
        assert_eq!(child.family, vec![b], "the parent is an ancestor, not family");
        agrees(&child, &linked);
        {
            let scenario = Arc::make_mut(&mut river.scenario);
            scenario.placements.edit(PlacementSlot(pa)).name = old_name;
            scenario.placements.edit(PlacementSlot(pb)).parent = old_parent;
        }
        let back = single_object(ObjectsLevel::of(&river), &INPUTS, pa, &linked, &tags).expect("builds");
        assert!(back.family.contains(&b), "the former child rebuilds with its former parent");
        agrees(&back, &original);
    }

    /// A created object removed is refused by name; a warthog's variant that
    /// makes no turret builds, the turret's row left inert in the family. Halo 3
    /// Sapien does the same with a name the model lacks: `0x14046FD20` gives
    /// -1, `0x14095F890` makes the object again, and `0x14094A1A9` makes no
    /// child object for it.
    #[test]
    fn index_moving_edits_are_refused_and_rebuild_through_the_cache() {
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let mut river = level(&tags, r"levels\multi\riverworld\riverworld", None);
        let seed = level_objects(&river, &INPUTS, &tags);
        let (hog, placement) = warthog(&seed);
        assert!(single_object(ObjectsLevel::of(&river), &INPUTS, placement, &seed, &tags).is_ok(), "control: unedited, it builds");

        let (turret, _) = seed.iter().find(|(_, object)| object.parent == Some(hog)).expect("a turret");
        let seed_variant = river.scenario.placements[placement as usize].variant.clone();
        Arc::make_mut(&mut river.scenario).placements.edit(PlacementSlot(placement)).variant = Some("no such variant".into());
        let single = single_object(ObjectsLevel::of(&river), &INPUTS, placement, &seed, &tags).expect("a variant edit builds");
        assert!(single.family.contains(&turret), "the turret's row is the family's");
        let gone = &single.objects.objects[turret.at()];
        assert!(gone.definition.is_none() && gone.model.is_none(), "and draws nothing");
        let stands = &single.objects.objects[hog.at()];
        assert!(stands.definition.is_some() && stands.model.is_some(), "the warthog itself stands without a variant");

        let removed = Arc::make_mut(&mut river.objects).pop().expect("riverworld creates objects");
        let other = seed.iter().find_map(|(_, object)| match object.origin {
            ObjectOrigin::Placed { placement: other, .. } if other != placement => Some(other),
            _ => None,
        });
        assert_eq!(
            single_object(ObjectsLevel::of(&river), &INPUTS, other.expect("another object"), &seed, &tags).err(),
            Some(SingleObjectRefusal::CreatedSetChanged)
        );
        Arc::make_mut(&mut river.objects).push(removed);
        Arc::make_mut(&mut river.scenario).placements.edit(PlacementSlot(placement)).variant = seed_variant;
        assert!(single_object(ObjectsLevel::of(&river), &INPUTS, placement, &seed, &tags).is_ok(), "control: restored, it builds");
    }

    // --- Halo CE's flag -------------------------------------------------------

    /// The CE flag weapon opened alone, its world and a view that sees it.
    struct FlagWorld {
        states: ObjectStates,
        world: crate::effects::effect_world::EffectWorld,
        heap: crate::effects::particles::collision_heap::ParticleHeap,
        clock: WorldClock,
        eye: crate::render::render_view::View,
    }

    impl FlagWorld {
        fn new(tags: &Tags) -> Self {
            use crate::render::render_view::{View, look_along, reversed_projection};
            let objects = opened(tags, *b"weap", r"weapons\flag\flag");
            let things = carried(&objects, tags);
            assert!(things.cloths.iter().any(|cloth| cloth.definition.flag.is_some()), "the flag weapon's flag");
            let around: Arc<dyn crate::effects::surroundings::Surroundings> = Arc::new(crate::effects::surroundings::GridSurroundings::default());
            let world = crate::effects::effect_world::EffectWorld::new(&objects, things, &[], around, tags);
            let (position, forward) = ([4.0, 0.0, 0.5], [-1.0, 0.0, 0.0]);
            let eye = View {
                position,
                view: look_along(position, forward, [0.0, 0.0, 1.0]),
                projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.01, None),
                size: [200, 200],
                forward,
                ..View::default()
            };
            Self { states: ObjectStates::new(objects, &ObjectClips::new(tags)), world, heap: Default::default(), clock: WorldClock::for_game(GameId::HaloCe), eye, }
        }

        /// A frame at `time` over `ticks` ticks: the sheet's revision and points.
        fn frame(&mut self, time: f64, ticks: u64) -> (u64, Vec<[f32; 3]>) {
            let step = self.clock.advance_ticks(ticks);
            let eyes = [self.eye];
            let moment = ObjectMoment { time, dt: step.seconds() as f32, step, eyes: &eyes };
            self.states.step(&moment);
            self.world.step(&self.states, &mut self.heap, &moment);
            let key = self.world.cloths.parts().next().expect("the flag is drawn").key;
            let (revision, points) = self.world.cloths.moved(key, u64::MAX).expect("its sheet");
            (revision, points.iter().map(|vertex| vertex.position).collect())
        }
    }

    /// With `BLAM_TEST_HCEEK`: a flag starts settled whenever it starts
    /// (`flag_new` settles a new sheet at once): one started a minute in hangs
    /// as one started at the open.
    #[test]
    fn a_flag_restarted_late_starts_settled() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let at_open = FlagWorld::new(&tags).frame(0.0, 1).1;
        let a_minute_in = FlagWorld::new(&tags).frame(60.0, 1).1;
        assert_eq!(at_open, a_minute_in);
    }

    /// With `BLAM_TEST_HCEEK`: `game_frame` runs `widgets_update`, and so
    /// `flags_update`, only on a frame ticks ran: a frame without a tick leaves
    /// the sheet as it was.
    #[test]
    fn a_flag_moves_only_on_frames_a_tick_runs() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let mut flag = FlagWorld::new(&tags);
        let (mut last, _) = flag.frame(10.0, 1);
        let mut moved = Vec::new();
        for frame in 1..=12u64 {
            let ticks = u64::from(frame % 4 == 0);
            let (revision, _) = flag.frame(10.0 + frame as f64 / 120.0, ticks);
            moved.push(revision != last);
            last = revision;
        }
        assert_eq!(moved, [false, false, false, true].repeat(3));
    }

    /// With `BLAM_TEST_H4EK`: Cortana's hologram colors come from her
    /// `function switches`, each read with its switch, its export and the
    /// functions of its cases, and each export made by her functions.
    #[test]
    fn halo_4_cortana_reads_her_function_switches() {
        use crate::objects::object_functions::read::ObjectFunctions;
        let Some(kit) = kit(GameId::Halo4) else { return };
        let cortana = definition(&kit.tags(), *b"bipd", r"objects\characters\storm_cortana\storm_cortana");
        let Some(ObjectFunctions::Named(functions)) = cortana.functions.as_deref() else { panic!("her functions") };
        assert!(!functions.switches.is_empty());
        for switch in &functions.switches {
            assert!(!switch.export.is_none() && !switch.switch.is_none(), "{switch:?}");
            assert!(switch.cases.iter().all(|(_, function)| !function.is_none()), "{switch:?}");
            assert!(cortana.functions.as_deref().is_some_and(|all| all.makes(switch.export)), "{:?}", switch.export);
        }
    }

    // --- Stored poses -----------------------------------------------------------

    /// The placement an object was made by, for a root.
    fn placement_of<'a>(level: &'a Level, object: &LevelObject) -> Option<&'a crate::scenario::scenario::Placement> {
        match object.origin {
            ObjectOrigin::Placed { placement, .. } => level.scenario.placements.get(placement as usize).map(|placement| &**placement),
            _ => None,
        }
    }

    /// With `BLAM_TEST_H3EK`: Citadel's beach (`100_citadel`, BSP 0, the
    /// user's corpse is biped 33) poses each placed-dead biped that stores its
    /// orientations, and the running state keeps that pose rather than the
    /// idle a corpse without one rests in; the controls: a live biped and a
    /// dead one that stores nothing are not posed by the placement.
    #[test]
    fn citadels_placed_dead_bipeds_take_their_stored_poses() {
        use crate::objects::placed_state::Life;
        use crate::scenario::scenario_zone_sets::BspSelection;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let citadel = level(&tags, r"levels\solo\100_citadel\100_citadel", Some(BspSelection::SingleBsp(0)));
        let objects = Arc::new(level_objects(&citadel, &INPUTS, &tags));
        let states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
        let (mut posed, mut users) = (0, false);
        for (index, object) in objects.iter() {
            let Some(placement) = placement_of(&citadel, object).filter(|placement| placement.kind == ObjectType::Biped) else { continue };
            if object.model.is_none() || object.parent.is_some() {
                continue;
            }
            let dead = object.placed.life == Life::PlacedDead;
            assert_eq!(object.pose.is_some(), dead && placement.stored_pose.is_some(), "biped {} (dead {dead})", placement.block_index);
            let Some(rows) = &object.pose else { continue };
            posed += 1;
            users |= placement.block_index == 33;
            let moved = rows.iter().enumerate().any(|(i, row)| (0..4).any(|c| (row[c] - if c == i % 3 { 1.0 } else { 0.0 }).abs() > 0.05));
            assert!(moved, "biped {}'s stored pose is not the default", placement.block_index);
            assert_eq!(states.row(index).pose.as_ref(), Some(rows), "biped {} keeps its stored pose", placement.block_index);
        }
        assert!(posed > 0, "the beach creates some placed corpses");
        assert!(users, "the user's corpse (biped 33) is created and posed");
    }

    /// With `BLAM_TEST_H3EK`: The Ark (`040_voi`, its first selection) stores
    /// poses on hundreds of crates; each created one keeps it. A vehicle or a
    /// live biped is never posed by its placement.
    #[test]
    fn the_arks_crates_keep_their_stored_poses() {
        use crate::objects::placed_state::Life;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let ark = level(&tags, r"levels\solo\040_voi\040_voi", None);
        let objects = level_objects(&ark, &INPUTS, &tags);
        let mut crates = 0;
        for (_, object) in objects.iter() {
            let Some(placement) = placement_of(&ark, object) else { continue };
            if object.kind == ObjectType::Crate && object.model.is_some() && object.parent.is_none() && placement.stored_pose.is_some() {
                assert!(object.pose.is_some(), "crate {} keeps its stored pose", placement.block_index);
                crates += 1;
            }
            if object.kind == ObjectType::Vehicle || (object.kind == ObjectType::Biped && object.placed.life != Life::PlacedDead) {
                assert!(object.pose.is_none(), "a live unit keeps no stored pose");
            }
        }
        assert!(crates > 0, "its crates keep their stored poses");
    }

    /// Which games keep which types' stored poses: from Halo 3 on a dead
    /// biped's, a crate's, a weapon's, and still scenery's and equipment's;
    /// never a vehicle's, a device's or a live biped's; Halo 2 none at all.
    /// One level of each game's kit.
    #[test]
    fn each_game_keeps_the_stored_poses_it_does() {
        use crate::objects::placed_state::Life;
        let levels = [
            (GameId::Halo2, r"scenarios\multi\zanzibar\zanzibar"),
            (GameId::Halo3, r"levels\solo\040_voi\040_voi"),
            (GameId::Halo3Odst, r"levels\atlas\sc100\sc100"),
            (GameId::HaloReach, r"levels\multi\35_island\35_island"),
            (GameId::Halo4, r"levels\multi\ca_warhouse\ca_warhouse"),
        ];
        for (game, scenario) in levels {
            let Some(kit) = kit(game) else { continue };
            let tags = kit.tags();
            let loaded = level(&tags, scenario, None);
            let objects = level_objects(&loaded, &INPUTS, &tags);
            for (_, object) in objects.iter().filter(|(_, object)| object.pose.is_some() && object.parent.is_none()) {
                assert!(game != GameId::Halo2, "{scenario}: Halo 2 keeps no stored pose");
                let keeps = match object.kind {
                    ObjectType::Biped => object.placed.life == Life::PlacedDead,
                    ObjectType::Crate | ObjectType::Weapon | ObjectType::Scenery | ObjectType::Equipment => true,
                    _ => false,
                };
                let placed = placement_of(&loaded, object).is_some_and(|placement| placement.stored_pose.is_some());
                assert!(keeps && placed, "{scenario}: a {:?} (life {:?}) is posed", object.kind, object.placed.life);
            }
        }
    }

    /// With `BLAM_TEST_H4EK`: ca_blood_crash's storm warthogs make what their
    /// variant lists (gun and nav point), and parked nothing shines: every
    /// attached light reads a scale that is 0 at rest (`driver_seat_power`,
    /// the damaged dashboard, the brake lights). The outside cannons' one
    /// unscaled light sits on `fx_gravlift`, a marker their model lacks:
    /// Halo 4 gives no marker then, so no light is made. The control gives
    /// the cannons that marker: one light each.
    #[test]
    fn blood_crash_vehicles_carry_their_turrets_and_rest_dark() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let crash = level(&tags, r"levels\multi\ca_blood_crash\ca_blood_crash", None);
        let objects = level_objects(&crash, &INPUTS, &tags);
        let of = |objects: &LevelObjects, path: &str| objects.iter().filter(|(index, _)| path_of(objects, *index) == path).map(|(index, _)| index).collect::<Vec<_>>();
        let hogs = of(&objects, r"objects\vehicles\human\storm_warthog\storm_warthog");
        assert!(!hogs.is_empty(), "ca_blood_crash places storm warthogs");
        for &hog in &hogs {
            let parent = objects.get(hog).expect("the warthog");
            let wants = objects.definition_of(hog).map_or(0, |definition| definition.variant_children(&parent.variant).len());
            let made = objects.iter().filter(|(_, object)| object.parent == Some(hog) && matches!(object.origin, ObjectOrigin::VariantChild { .. })).count();
            assert!(wants >= 2, "a storm warthog's variant lists its gun and nav point (variant {:?})", parent.variant);
            assert_eq!(made, wants, "warthog {hog:?}");
        }
        let lights = carried(&objects, &tags).lights;
        assert!(lights.iter().any(|light| light.scales.primary == FunctionName::of("driver_seat_power")), "parked vehicles' driver lights are placed");
        for light in &lights {
            assert!(!light.scales.primary.is_none(), "the cannons' unscaled light is not placed at a marker they lack");
            let scale = objects.function_at(light.at.object, light.scales.primary, 0.0);
            assert!(!scale.on || scale.value <= 0.0, "{:?} is off at rest: {scale:?}", light.scales.primary);
        }
        let cannons = of(&objects, r"objects\ca\levels\ca_crash\outsidecannon\outsidecannon");
        assert!(!cannons.is_empty(), "ca_blood_crash places the outside cannons");
        let mut marked = objects;
        let models: Vec<u32> = cannons.iter().filter_map(|&cannon| marked.get(cannon).and_then(|object| object.model)).collect();
        for &model in &models {
            let model = Arc::make_mut(&mut marked.models[model as usize]);
            if model.markers.iter().any(|marker| marker.group.eq_ignore_ascii_case("fx_gravlift")) {
                continue;
            }
            let up = model.markers.iter().find(|marker| marker.group.eq_ignore_ascii_case("up")).cloned().expect("the cannon's `up` marker");
            model.markers.push(crate::objects::object_definitions::ModelMarker { group: "fx_gravlift".to_owned(), ..up });
        }
        let unscaled = carried(&marked, &tags).lights.iter().filter(|light| light.scales.primary.is_none()).count();
        assert_eq!(unscaled, cannons.len(), "the control: each cannon's grav-lift light is made at a marker it has");
    }

    /// With `BLAM_TEST_HCEEK`: the Warthog's chaingun has no model, so it
    /// stays hidden. Its animations hold it by a `gun` marker the Warthog
    /// lacks, so `object_attach_to_marker` hangs it at the Warthog's origin,
    /// and its muzzle flash lights at its own origin, where it hangs: its own
    /// `primary trigger` finds nothing, and the light reads the first slot.
    #[test]
    fn a_hidden_gun_lights_where_it_is_held() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let objects = opened(&tags, *b"vehi", r"vehicles\warthog\warthog");
        let warthog = objects.model_of(ObjectIndex(0)).expect("the warthog's model");
        assert!(!warthog.markers.iter().any(|marker| marker.group == "gun"), "the hand marker is missing");
        let (gun, _) = objects.iter().find(|(index, _)| path_of(&objects, *index) == r"vehicles\warthog\warthog gun").expect("the chaingun");
        assert!(objects.model_of(gun).is_none(), "the gun has no model");
        let states = ObjectStates::new(Arc::clone(&objects), &ObjectClips::new(&tags));
        let flashes: Vec<[f32; 12]> = carried(&objects, &tags).lights.iter().filter(|light| light.at.object == gun).map(|light| states.marker(&light.at)).collect();
        assert_eq!(flashes.len(), 1, "the muzzle flash, once");
        let place = [flashes[0][9], flashes[0][10], flashes[0][11]];
        assert!(length(place) < 1e-4, "at the Warthog's origin: {place:?}");
    }

    // --- Engine sound ----------------------------------------------------

    /// The kit Warthog's engine: the `Sound RTPCs` rows on its engine loop
    /// (attachment 12), its gears, and the `fake_audio_speed` its rows read:
    /// the speed of the tick before, 0 included. Halo 4 Sapien's
    /// `VehicleInstance::Update` (0x14124C030) sends the rows (0x14124BC80,
    /// at 0x14124C3DA, each value through `object_get_function_value`, whose
    /// jeep export 0x14124D030 reads the speed as it stands) before it writes
    /// the new speed (0x14124C5D8); Halo 2 Anniversary's (0x14123C880) sends
    /// them at 0x14123CC2C and writes at 0x14123CE2A. (Ported from Baboon's
    /// `audio/scene/wwise_vehicle_tests.rs`.)
    fn a_kit_warthog_sends_the_audio_speed_of_the_tick_before(game: GameId, path: &str) {
        use crate::objects::object_functions::FunctionInputs;
        use crate::sound::sound_object_rtpcs::read_object_rtpc_rows;
        use crate::sound::sound_rules::SoundRules;
        use crate::units::vehicle_type_human_jeep::{JeepDrive, JeepEngine};
        const ENGINE_RTPCS: [(u16, &str, &str); 6] = [
            (0, "engine_rpm", "veh_warthog_rpm"),
            (1, "veh_warthog_transmission", "veh_warthog_power"),
            (2, "abs_throttle", "abs_throttle"),
            (3, "in_reverse", "veh_engine_reverse"),
            (5, "fake_audio_speed", "veh_fake_audio_speed"),
            (6, "engine_cruising", "veh_boost"),
        ];
        let Some(kit) = kit(game) else { return };
        let tags = kit.tags();
        let tag = tags.tag((b"vehi", path)).unwrap_or_else(|error| panic!("{path}: {error}"));
        let root = tag.root();
        let object = root.holder_of("attachments").unwrap_or(root);
        let rows = read_object_rtpc_rows(&root, &object, SoundRules::of(game));
        let engine: Vec<(u16, &str, &str)> =
            rows.rows.iter().filter(|row| row.attachment == 12).map(|row| (row.row, row.function.as_str(), row.name.as_str())).collect();
        assert_eq!(engine, ENGINE_RTPCS, "{game:?}");
        let jeep = JeepEngine::read(&tag).expect("a jeep");
        assert_eq!(jeep.gear_ratios, [-0.5, 0.75, 1.0, 1.2], "{game:?}");
        let speed = jeep.audio_speed.expect("a fake audio speed");
        let states = ObjectStates::new(opened(&tags, *b"vehi", path), &ObjectClips::new(&tags));
        let functions = states.function_state(ObjectIndex(0)).expect("the Warthog's functions");
        let rate = WorldClock::for_game(game).tick_rate();
        let mut drive = JeepDrive { controlled: true, seat_power: 1.0, velocity: [3.0, 0.0, 4.0], ..Default::default() };
        for tick in 1..=5 {
            let before = drive.fake_audio_speed;
            speed.advance(&mut drive, 1);
            assert!(drive.fake_audio_speed > before, "{game:?} tick {tick}: the speed rises");
            let mut inputs: FunctionInputs = functions.inputs().clone();
            inputs.set_jeep(Some(&jeep.sample(drive, rate)));
            let now = functions.with_inputs(inputs, 0.0);
            assert_eq!(now.inputs().get(FunctionName::FAKE_AUDIO_SPEED), Some(drive.fake_audio_speed), "{game:?} tick {tick}: the export");
            assert_eq!(now.sound_value(FunctionName::FAKE_AUDIO_SPEED, 0.0), before, "{game:?} tick {tick}: the row reads the tick before, 0 too");
        }
    }

    #[test]
    fn a_halo_4_warthog_sends_the_audio_speed_of_the_tick_before() {
        a_kit_warthog_sends_the_audio_speed_of_the_tick_before(GameId::Halo4, r"objects\vehicles\human\storm_warthog\storm_warthog");
    }

    #[test]
    fn a_halo_2_anniversary_warthog_sends_the_audio_speed_of_the_tick_before() {
        a_kit_warthog_sends_the_audio_speed_of_the_tick_before(GameId::Halo2Amp, r"objects\vehicles\h2a_warthog\h2a_warthog");
    }

    // --- Flag names ------------------------------------------------------

    /// Every flag name the loaders ask a field for, over a biped, weapons
    /// and vehicles of each game whose kit is set (with Game Shaders on, so
    /// shaders, effects and lights are read too), is in that field's option
    /// list in at least one of them. A misspelt or stale name reads unset
    /// forever without an error. Halo 4's fuel rod bolt carries a tracer
    /// saved after `tracerAppearanceFlags` gained `can render low res`;
    /// Turf's hornet is the only Halo 3 object with a flare saved after its
    /// reflections' `flags` gained `use legacy H3 flares system` (its
    /// thrusters flare, which names no bitmap); ODST's super laser scanner
    /// carries `laser_stripe`, a light saved after the light's `flags` gained
    /// `only affects objects (shadow/gel light only)`, which no biped, weapon
    /// or vehicle of the set carries. (Ported from Baboon's `gates/load.rs`.)
    #[test]
    fn every_flag_name_the_preview_reads_resolves_in_some_loaded_object() {
        use std::collections::{BTreeMap, BTreeSet};

        use blam_tags::tag_files::tag_groups::flag_reads::recording;

        use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
        type Named = (&'static [u8; 4], &'static str);
        const SET: &[(GameId, &[Named])] = &[
            (
                GameId::HaloCe,
                &[
                    (b"bipd", r"characters\cyborg\cyborg"),
                    (b"vehi", r"vehicles\warthog\warthog"),
                    (b"vehi", r"vehicles\banshee\banshee"),
                    (b"weap", r"weapons\plasma rifle\plasma rifle"),
                    (b"weap", r"weapons\assault rifle\assault rifle"),
                ],
            ),
            (
                GameId::Halo2,
                &[
                    (b"bipd", r"objects\characters\masterchief\masterchief"),
                    (b"bipd", r"objects\characters\elite\elite"),
                    (b"weap", r"objects\weapons\rifle\plasma_rifle\plasma_rifle"),
                    (b"vehi", r"objects\vehicles\warthog\warthog"),
                    (b"vehi", r"objects\vehicles\banshee\banshee"),
                ],
            ),
            (
                GameId::Halo3,
                &[
                    (b"bipd", r"objects\characters\masterchief\masterchief"),
                    (b"bipd", r"objects\characters\cortana\cortana"),
                    (b"weap", r"objects\weapons\rifle\assault_rifle\assault_rifle"),
                    (b"weap", r"objects\weapons\pistol\plasma_pistol\plasma_pistol"),
                    (b"vehi", r"objects\vehicles\warthog\warthog"),
                    (b"vehi", r"objects\vehicles\phantom\phantom"),
                    (b"scen", r"objects\levels\multi\s3d_turf\turf_hornet\turf_hornet"),
                ],
            ),
            (
                GameId::Halo3Odst,
                &[
                    (b"bipd", r"objects\characters\odst\odst"),
                    (b"bipd", r"objects\characters\odst_recon\odst_recon"),
                    (b"weap", r"objects\weapons\rifle\smg_silenced\smg_silenced"),
                    (b"vehi", r"objects\vehicles\phantom\phantom"),
                    (b"vehi", r"objects\vehicles\brute_chopper\brute_chopper"),
                    (b"mach", r"objects\gear\atlas\civilian\super_laser_scanner\super_laser_scanner"),
                ],
            ),
            (
                GameId::HaloReach,
                &[
                    (b"bipd", r"objects\characters\spartans\spartans"),
                    (b"bipd", r"objects\characters\elite\elite"),
                    (b"weap", r"objects\weapons\rifle\assault_rifle\assault_rifle"),
                    (b"weap", r"objects\weapons\melee\energy_sword\energy_sword"),
                    (b"vehi", r"objects\vehicles\human\warthog\warthog"),
                    (b"vehi", r"objects\vehicles\covenant\banshee\banshee"),
                ],
            ),
            (
                GameId::Halo4,
                &[
                    (b"bipd", r"objects\characters\storm_masterchief\storm_masterchief"),
                    (b"bipd", r"objects\characters\storm_cortana\storm_cortana"),
                    (b"weap", r"objects\weapons\rifle\storm_assault_rifle\storm_assault_rifle"),
                    (b"vehi", r"objects\vehicles\human\storm_warthog\storm_warthog"),
                    (b"vehi", r"objects\vehicles\covenant\storm_banshee\storm_banshee"),
                    (b"proj", r"objects\weapons\support_high\storm_fuel_rod_cannon\projectiles\flak_bolt"),
                ],
            ),
        ];
        let settings = ObjectLoadSettings { game_shaders: true, ..Default::default() };
        let mut resolved = BTreeSet::new();
        let mut unresolved = BTreeMap::new();
        let mut loaded = 0;
        for (game, objects) in SET {
            let Some(kit) = kit(*game) else { continue };
            for (group, path) in *objects {
                let tags = kit.tags();
                let (result, read) = recording(|| load_object(&named(**group, path), &settings, &tags));
                result.unwrap_or_else(|error| panic!("{game:?} {path}: {error}"));
                loaded += 1;
                for (field, option, found) in read {
                    if found {
                        resolved.insert((field, option));
                    } else {
                        unresolved.entry((field, option)).or_insert_with(|| format!("{game:?} {path}"));
                    }
                }
            }
        }
        if loaded == 0 {
            return;
        }
        assert!(!resolved.is_empty(), "the loads asked for flags by name");
        let stale: Vec<String> = unresolved
            .iter()
            .filter(|(key, _)| !resolved.contains(*key))
            .map(|((field, option), first)| format!("{field} / {option} (first in {first})"))
            .collect();
        assert!(stale.is_empty(), "flag names no loaded object's field lists:\n{}", stale.join("\n"));
    }

    /// With `BLAM_TEST_H4EK`: what draws a face is made ahead for the meshes
    /// that an animation of the object can move, and those hold every mesh that
    /// a clip does move.
    #[test]
    fn an_object_knows_which_of_its_faces_can_move() {
        let Some(kit) = kit(GameId::Halo4) else { return };
        let tags = kit.tags();
        let path = r"objects\characters\storm_lasky\storm_lasky";
        let chain = ObjectClips::new(&tags).chain(&definition(&tags, *b"bipd", path)).expect("its animations");
        let faces = chain.facial_meshes().expect("a face that moves");
        assert_eq!(faces.render, tags.key((b"mode", path)).expect("a key"));
        assert!(faces.meshes.is_sorted() && !faces.meshes.is_empty());
        assert!(faces.meshes.iter().all(|&mesh| faces.contains(mesh)) && !faces.contains(usize::MAX));
        let clip = chain.find("vin:m40:sync:palmer_and_lasky_las").expect("the clip of the pictures");
        assert!(chain.facial_clip(clip).is_some(), "it moves the face");
    }
}
