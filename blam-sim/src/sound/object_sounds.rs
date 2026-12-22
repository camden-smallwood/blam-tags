//! What one object definition says about sound that
//! [`crate::objects::object_definitions::ObjectDefinition`] does not hold:
//! the rows of Halo 4's and H2AMP's Wwise blocks, the footstep table, a
//! device's own sounds, how much a door's portal is closed for sound, the
//! animation graph the cues are read from, and the functions that switch a
//! Reach vehicle's engine loops.
//!
//! Its attachments, its variants with their child objects, its functions and
//! its `sweetener size` are the object definition's, which the plan of a
//! scene reads beside this ([`crate::sound::sound_scene`]).
//!
//! The form keeps no tag. A `sound_combiner` a sweetener names is resolved
//! here ([`crate::sound::sound_combiners`]), so a change to that tag makes
//! the form anew.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{TagLoadError, TagReferenceAt, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_placement::ObjectType;
use crate::objects::object_types::object_type_from_group_tag;
use crate::sound::game_sound::DeviceSounds;
use crate::sound::sound_combiners::{read_sound_combiner, resolve_sweetener_combiners};
use crate::sound::sound_commands::SilenceReason;
use crate::sound::sound_object_rtpcs::{ObjectRtpcRow, ObjectRtpcRows, read_object_rtpc_rows};
use crate::sound::sound_object_sweeteners::{ObjectSweetenerRow, read_object_sweetener_rows};
use crate::sound::sound_scene::labeled_note;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// The sound rows of one object definition that
/// [`crate::objects::object_definitions::ObjectDefinition`] does not have.
/// Seven games.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ObjectSounds {
    /// Halo 4 and H2AMP: `Sound RTPCs`.
    pub rtpcs: ObjectRtpcRows,
    /// Halo 4 and H2AMP: `Sound Sweeteners`, a combiner a row names resolved
    /// to the sound the object impulse posts.
    pub sweeteners: Vec<ObjectSweetenerRow>,
    /// Its footstep table: Halo CE's biped `footsteps`, from Halo 2 on the
    /// object's `material effects`. `None`: it names none.
    pub material_effects: Option<TagReference>,
    /// Machines, controls and terminals: the sounds and effects of their
    /// edges.
    pub device: Option<Arc<DeviceSounds>>,
    /// Machines from Halo 2 on: `door occlusion bounds`, how much the
    /// machine closes its portals for sound when shut (upper) and when open
    /// (lower).
    pub door_occlusion: Option<(f32, f32)>,
    /// The graph its cues are read from: the object's own (Halo CE), else
    /// its model's.
    pub animation_graph: Option<TagReference>,
    /// The object's `model` as the definition names it: Halo CE's
    /// `gbxmodel`, from Halo 2 on the `model` an animation cue of Halo 4 and
    /// H2AMP can be limited to.
    pub model: Option<TagReference>,
    /// Reach vehicles: by attachment, the function that switches its loop to
    /// the alternate (the engine's `load and cruise sound` rows).
    pub alternates: Vec<(u16, FunctionName)>,
    /// A unit whose `flags` have `top level for AOE damage`: the walk up the
    /// seats stops there (Halo 4 `0x140E6B584`, `+468` mask `0x40000`).
    /// False for what is no unit and for Halo CE and Halo 2, whose units
    /// have no such option.
    pub top_level_for_aoe_damage: bool,
    /// What did not read, each note led by its reason
    /// ([`crate::sound::sound_scene::note_reason`]).
    pub notes: Vec<String>,
}

impl RuntimeTag for ObjectSounds {
    type Params = ();
    const LAYER: u8 = layer::OBJECT + 5;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        // The object's own struct, however deep the group's parents put it.
        let object = root.holder_of("attachments").unwrap_or(root);
        let rules = cx.rules().sound;
        let kind = cx.game().and_then(|game| object_type_from_group_tag(game, cx.key().group.to_be_bytes()));
        let mut notes = Vec::new();

        let mut sweeteners = read_object_sweetener_rows(&root, rules);
        resolve_sweetener_combiners(rules, kind, &mut sweeteners, |combiner| read_sound_combiner(cx, combiner), &mut notes);

        let model = object.reference("model").map(owned);
        let animation_graph = object.reference("animation graph").map(owned).or_else(|| model_graph(cx, model.as_ref(), &mut notes));

        Ok(ObjectSounds {
            rtpcs: read_object_rtpc_rows(&root, &object, rules),
            sweeteners,
            material_effects: footstep_table(&root, &object, cx.game()),
            device: kind.is_some_and(has_device_sounds).then(|| Arc::new(DeviceSounds::read(&root, cx.key().name.as_str()))),
            door_occlusion: door_occlusion(&root, kind),
            animation_graph,
            model,
            alternates: if cx.game() == Some(GameId::HaloReach) { load_and_cruise_functions(&root) } else { Vec::new() },
            top_level_for_aoe_damage: root
                .descend("unit")
                .and_then(|unit| unit.field("flags"))
                .and_then(|flags| flags.flag("top level for AOE damage"))
                .is_some_and(|flag| flag.is_set()),
            notes,
        })
    }

    fn heap_bytes(&self) -> usize {
        let texts = self.notes.iter().map(String::capacity).sum::<usize>();
        self.rtpcs.rows.capacity() * size_of::<ObjectRtpcRow>()
            + self.sweeteners.capacity() * size_of::<ObjectSweetenerRow>()
            + self.alternates.capacity() * size_of::<(u16, FunctionName)>()
            + self.notes.capacity() * size_of::<String>()
            + self.device.as_ref().map_or(0, |_| size_of::<DeviceSounds>())
            + texts
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The devices with sounds of their own on their edges: the seven references
/// of the `device` struct are read for these, as are a control's and a
/// terminal's further ones.
fn has_device_sounds(kind: ObjectType) -> bool {
    matches!(kind, ObjectType::Machine | ObjectType::Control | ObjectType::Terminal)
}

/// A reference as the tag has it, kept after the tag is let go.
fn owned(at: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

/// The graph a `model` names, from Halo 2 on. Halo CE's `gbxmodel` names
/// none. A model that does not read is noted.
fn model_graph(tags: &Tags, model: Option<&TagReference>, notes: &mut Vec<String>) -> Option<TagReference> {
    let model = model.filter(|model| model.group == Some(u32::from_be_bytes(*b"hlmt")))?;
    match tags.tag(model) {
        Ok(tag) => tag.root().reference("animation").map(owned),
        Err(error) => {
            notes.push(labeled_note(SilenceReason::MissingTag, &format!("its model: {error}")));
            None
        }
    }
}

/// An object definition's footstep table: Halo CE's biped `footsteps` (on
/// the biped's own struct, footfalls.md: by material type, water at 28),
/// from Halo 2 on the object's `material effects`.
fn footstep_table(root: &TagStruct<'_>, object: &TagStruct<'_>, game: Option<GameId>) -> Option<TagReference> {
    let (from, field) = if game == Some(GameId::HaloCe) { (root, "footsteps") } else { (object, "material effects") };
    from.holder_of(field)?.reference(field).map(owned)
}

/// A machine's `door occlusion bounds`. Halo CE's machines have no such
/// field.
fn door_occlusion(root: &TagStruct<'_>, kind: Option<ObjectType>) -> Option<(f32, f32)> {
    const FIELD: &str = "door occlusion bounds";
    if kind != Some(ObjectType::Machine) || root.field(FIELD).is_none() {
        return None;
    }
    let [lower, upper] = root.bounds(FIELD);
    Some((lower, upper))
}

/// The function that switches each attachment's loop to its alternate, by
/// attachment row: a Reach vehicle engine's `load and cruise sound` rows,
/// whose loop plays its alternate ("loaded") while the function is above 0.5
/// and its normal loop ("cruise") otherwise. Every vehicle type with an
/// `engine` runs the same update (Reach Sapien `0x1411A1320`), which sets
/// the rows in order, so the last row of an attachment stands, and does
/// nothing while `engine max angular velocity` is 0.001 or less. A row that
/// names no function reads the constant one.
///
/// Reach alone: Halo 3, ODST and the classic titles have no such block.
/// Halo 4 and H2AMP keep it and still set the record's flag (H4 Sapien
/// `0x14134E820`, H2AMP Sapien `0x14134AEA0`), but the update of their Wwise
/// loops never reads that flag (`0x14062BF60`, `0x140629E90`).
///
/// No title switches a loop by the attachment's `secondary scale` (Halo 2
/// `0x866D20`, Reach `0x141070910`).
fn load_and_cruise_functions(root: &TagStruct<'_>) -> Vec<(u16, FunctionName)> {
    /// The engine's update returns early at or below this.
    const LEAST_ANGULAR_VELOCITY: f32 = 0.001;
    let mut out: Vec<(u16, FunctionName)> = Vec::new();
    let Some(types) = root.descend("physics types") else { return out };
    for vehicle in types.fields().filter_map(|f| f.as_block()).filter_map(|block| block.element(0)) {
        // A revenant's engine is its tank's.
        let Some(engine) = vehicle.descend("engine").or_else(|| vehicle.descend("tank block/engine")) else { continue };
        if engine.real("engine max angular velocity") <= LEAST_ANGULAR_VELOCITY {
            continue;
        }
        for row in engine.elements("load and cruise sound") {
            let Some(attachment) = row.index("attachment index").and_then(|index| u16::try_from(index).ok()) else { continue };
            let function = match row.string_id("load cruise function").trim() {
                "" => FunctionName::of("one"),
                name => FunctionName::of(name),
            };
            match out.iter_mut().find(|(known, _)| *known == attachment) {
                Some((_, last)) => *last = function,
                None => out.push((attachment, function)),
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use blam_tags::{StringIdData, TagFieldData, TagFile, TagReferenceData};

    use super::*;
    use crate::tag_files::test_kits::{definitions_root, documents, kit};

    /// A new tag of `group` in `game`'s layout.
    fn new_tag(game: GameId, group: &str) -> TagFile {
        TagFile::new(definitions_root().join(game.as_str()).join(format!("{group}.json"))).expect("the definitions have the group")
    }

    fn add_element(tag: &mut TagFile, block: &str) {
        tag.root_mut().field_path_mut(block).expect(block).as_block_mut().expect(block).add_element();
    }

    fn set_field(tag: &mut TagFile, field: &str, value: TagFieldData) {
        tag.root_mut().field_path_mut(field).expect(field).set(value).expect(field);
    }

    fn reference(group: &[u8; 4], path: &str) -> TagFieldData {
        TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*group), path.to_owned())) })
    }

    /// The form of `tag`, the only tag of its kit.
    fn read(game: GameId, group: &[u8; 4], tag: TagFile) -> Arc<ObjectSounds> {
        documents(game, vec![(group, "object", tag)]).tags().runtime::<ObjectSounds>((group, "object"), &()).expect("the definition reads")
    }

    /// Only a Reach vehicle engine's `load and cruise sound` rows switch an
    /// attachment's loop (Sapien `0x1411A1320`), and only while the engine
    /// updates at all.
    #[test]
    fn only_a_reach_engine_names_a_loops_alternate_function() {
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let vehicle = |speed: f32| {
                let mut tag = new_tag(game, "vehicle");
                for row in 0..3 {
                    add_element(&mut tag, "unit/object/attachments");
                    set_field(&mut tag, &format!("unit/object/attachments[{row}]/type"), reference(b"lsnd", &format!("sound\\loop_{row}")));
                    set_field(&mut tag, &format!("unit/object/attachments[{row}]/secondary scale"), TagFieldData::StringId(StringIdData { string: "engine_ducker".to_owned() }));
                }
                add_element(&mut tag, "physics types/type-human_jeep");
                // Halo 3 and ODST have no such block.
                if !matches!(game, GameId::Halo3 | GameId::Halo3Odst) {
                    let rows = "physics types/type-human_jeep[0]/engine/load and cruise sound";
                    for (row, attachment) in [2, 0].into_iter().enumerate() {
                        add_element(&mut tag, rows);
                        set_field(&mut tag, &format!("{rows}[{row}]/attachment index"), TagFieldData::LongBlockIndex(attachment));
                    }
                    // The second row names no function: the constant one.
                    set_field(&mut tag, &format!("{rows}[0]/load cruise function"), TagFieldData::StringId(StringIdData { string: "abs_throttle".to_owned() }));
                }
                set_field(&mut tag, "physics types/type-human_jeep[0]/engine/engine max angular velocity", TagFieldData::Real(speed));
                read(game, b"vehi", tag)
            };
            assert!(vehicle(0.0).alternates.is_empty(), "{game:?}: an engine with no angular velocity never updates");
            let expected: Vec<(u16, FunctionName)> = if game == GameId::HaloReach { vec![(2, FunctionName::of("abs_throttle")), (0, FunctionName::of("one"))] } else { Vec::new() };
            assert_eq!(vehicle(9.5).alternates, expected, "{game:?}");
        }
    }

    /// Every Reach vehicle type with an engine runs that update, a revenant
    /// with its tank's; the last row of an attachment stands.
    #[test]
    fn every_reach_engine_reads_its_load_and_cruise_rows() {
        for (kind, engine) in [("human_tank", "engine"), ("human_jeep", "engine"), ("wolverine", "engine"), ("chopper", "engine"), ("boat", "engine"), ("revenant", "tank block/engine")] {
            let mut tag = new_tag(GameId::HaloReach, "vehicle");
            add_element(&mut tag, &format!("physics types/type-{kind}"));
            let engine = format!("physics types/type-{kind}[0]/{engine}");
            for (row, function) in ["speed", "abs_throttle"].into_iter().enumerate() {
                add_element(&mut tag, &format!("{engine}/load and cruise sound"));
                set_field(&mut tag, &format!("{engine}/load and cruise sound[{row}]/attachment index"), TagFieldData::LongBlockIndex(4));
                set_field(&mut tag, &format!("{engine}/load and cruise sound[{row}]/load cruise function"), TagFieldData::StringId(StringIdData { string: function.to_owned() }));
            }
            let read: Vec<(u16, FunctionName)> = vec![(4, FunctionName::of("abs_throttle"))];
            for (speed, expected) in [(0.001, Vec::new()), (0.002, read)] {
                set_field(&mut tag, &format!("{engine}/engine max angular velocity"), TagFieldData::Real(speed));
                assert_eq!(load_and_cruise_functions(&tag.root()), expected, "{kind} at {speed}");
            }
        }
    }

    /// The `unit` struct's flag is read by its option's name (Halo 3 and
    /// ODST, Reach `unit_flags`, Halo 4 / H2AMP `unit_flags_part1`); a tag
    /// that is no unit, or a title without the option (Halo 2), reads it
    /// clear.
    #[test]
    fn the_unit_top_level_for_aoe_damage_flag_is_read_by_name() {
        let units: [(GameId, &str, &[u8; 4]); 5] = [
            (GameId::Halo4, "vehicle", b"vehi"),
            (GameId::Halo2Amp, "biped", b"bipd"),
            (GameId::Halo3, "vehicle", b"vehi"),
            (GameId::Halo3Odst, "giant", b"gint"),
            (GameId::HaloReach, "biped", b"bipd"),
        ];
        for (game, group, code) in units {
            assert!(!read(game, code, new_tag(game, group)).top_level_for_aoe_damage, "{game:?} {group}: clear in a new tag");
            let mut tag = new_tag(game, group);
            {
                let mut root = tag.root_mut();
                let mut flags = root.field_path_mut("unit/flags").unwrap_or_else(|| panic!("{game:?} {group}: a unit has `unit/flags`"));
                let mut flag = flags.flag_mut("top level for AOE damage").unwrap_or_else(|| panic!("{game:?} {group}: the option is named"));
                assert!(flag.set(true).is_ok());
            }
            assert!(read(game, code, tag).top_level_for_aoe_damage, "{game:?} {group}: set");
        }
        assert!(!read(GameId::Halo4, b"weap", new_tag(GameId::Halo4, "weapon")).top_level_for_aoe_damage, "a weapon is no unit");
        assert!(!read(GameId::Halo2, b"vehi", new_tag(GameId::Halo2, "vehicle")).top_level_for_aoe_damage, "Halo 2 names no such option");
    }

    /// The footstep table, the graph and the model come from the struct the
    /// parent groups hold, by each title's field.
    #[test]
    fn the_object_structs_references_are_read_through_the_parents() {
        let mut biped = new_tag(GameId::HaloCe, "biped");
        set_field(&mut biped, "footsteps", reference(b"foot", "globals\\cyborg"));
        set_field(&mut biped, "unit/object/animation graph", reference(b"antr", "characters\\cyborg\\cyborg"));
        let sounds = read(GameId::HaloCe, b"bipd", biped);
        assert_eq!(sounds.material_effects.as_ref().map(|r| r.path.as_str()), Some("globals\\cyborg"));
        assert_eq!(sounds.animation_graph.as_ref().map(|r| r.path.as_str()), Some("characters\\cyborg\\cyborg"));
        assert!(sounds.device.is_none() && sounds.door_occlusion.is_none() && sounds.notes.is_empty(), "{sounds:?}");

        let mut biped = new_tag(GameId::Halo3, "biped");
        set_field(&mut biped, "unit/object/material effects", reference(b"foot", "fx\\elite"));
        set_field(&mut biped, "unit/object/model", reference(b"hlmt", "objects\\elite\\elite"));
        let mut model = new_tag(GameId::Halo3, "model");
        set_field(&mut model, "animation", reference(b"jmad", "objects\\elite\\elite"));
        let kit = documents(GameId::Halo3, vec![(b"bipd", "object", biped), (b"hlmt", "objects\\elite\\elite", model)]);
        let sounds = kit.tags().runtime::<ObjectSounds>((b"bipd", "object"), &()).expect("the biped reads");
        assert_eq!(sounds.material_effects.as_ref().map(|r| r.path.as_str()), Some("fx\\elite"));
        assert_eq!(sounds.animation_graph.as_ref().and_then(|r| r.group), Some(u32::from_be_bytes(*b"jmad")), "its model's graph");
        assert_eq!(sounds.model.as_ref().map(|r| r.path.as_str()), Some("objects\\elite\\elite"));
    }

    /// A model that is not there is said, and the rest still reads.
    #[test]
    fn a_missing_model_is_a_note() {
        let mut scenery = new_tag(GameId::Halo3, "scenery");
        set_field(&mut scenery, "object/model", reference(b"hlmt", "objects\\gone"));
        let sounds = read(GameId::Halo3, b"scen", scenery);
        assert!(sounds.animation_graph.is_none());
        assert_eq!(sounds.notes.len(), 1, "{:?}", sounds.notes);
        assert_eq!(crate::sound::sound_scene::note_reason(&sounds.notes[0]).map(|(reason, _)| reason), Some(SilenceReason::MissingTag));
    }

    /// Kit: a50's `small door` waits 0.5 s before it moves (device-edges.md:
    /// Sapien converts it to 15 ticks) and names its delay cue; 1 s each for
    /// position transition and acceleration, so it arrives 28 ticks after it
    /// starts moving.
    #[test]
    fn kit_halo1_small_door_reads_its_authored_delay() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let Ok(sounds) = kit.tags().runtime::<ObjectSounds>((b"mach", "levels\\a50\\devices\\small door\\small door"), &()) else { return };
        let door = sounds.device.as_ref().expect("a machine has device sounds");
        assert_eq!(door.delay_s, Some(0.5), "{door:?}");
        assert_eq!((door.transition_s, door.acceleration_s), (Some(1.0), Some(1.0)), "{door:?}");
        assert_eq!(crate::sound::game_sound::device_arrival_ticks(GameId::HaloCe, 1.0, 1.0, 30.0), Some(28));
    }
}
