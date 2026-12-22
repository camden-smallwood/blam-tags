//! Halo 4 / H2AMP: an object definition's `Sound RTPCs` block, the object
//! functions it pushes to Wwise game parameters every object update.
//!
//! The block sits on the type's own struct: `biped`, `vehicle`, `weapon`,
//! `equipment` and `projectile` (definitions `halo4_mcc` / `halo2amp_mcc`:
//! `BipedSoundRTPCBlock`, `SoundRTPCBlock`, `WeaponSoundRTPCBlock`,
//! `EquipmentSoundRTPCBlock`, `ProjectileSoundRTPCBlock`). A row names an
//! `Attachment Index` (into the object's `attachments`), a `Function` and
//! an `RTPC Name`; the vehicle, weapon and equipment rows also carry the
//! name's compiled `RTPC name hash value`.
//!
//! # The game's rule (traced, `halo4_tag_test`; H2AMP the same shape)
//!
//! Each type's update runs the rows in order, unconditionally, every
//! object update (equipment: its update `0x140F1D690` calls the producer
//! after its abilities):
//!
//! | Type | H4 producer | H2AMP producer | An index outside the attachments |
//! |---|---|---|---|
//! | biped | `0x140F02710` | `0x140F01610` | the object's emitter |
//! | weapon | `0x140E90E70` | `0x140E8FB90` | the object's emitter |
//! | projectile | `0x140EEFDC0` (and `0x140EEFF20`) | `0x140EEED40` (and `0x140EEEEA0`) | the object's emitter |
//! | vehicle | `0x140F20900` | `0x140F1F810` | nothing |
//! | equipment | `0x140F1D410` | `0x140F1C320` | nothing |
//!
//! - **An index inside the attachments** (`0 ≤ index < count`) sends only
//!   when that attachment's runtime record is live (its state byte is 1)
//!   and holds a looping sound (its handle is not `NONE`): message 33
//!   (H4 `0x140206020`, H2AMP `0x140201C60`), drained by the main-thread
//!   handler (H4 `0x140207D40` case `0x21`) to the **loop's own** Wwise
//!   object (the loop record's `+28`). An attachment that is not a looping
//!   sound (an effect, a light, an empty row) never has a loop handle, so
//!   its rows send nothing.
//! - **An index outside them** (the `NONE` the biped, weapon and projectile
//!   definitions document as "leave empty for main body") sends to the
//!   object's own emitter (object `+604`, when it is not zero: H2AMP's
//!   weapon producer `0x140E8FB90` tests it at `0x140E8FC76`): message 41
//!   (H4 `0x140204B70`, H2AMP `0x1402007B0`), handler case `0x29`. Which
//!   objects have one is `sound_combiners::object_has_emitter`: a living
//!   biped, a readied weapon, never a projectile (nothing allocates a
//!   projectile's), so a projectile's and a lying weapon's object rows send
//!   nothing. Vehicles
//!   and equipment have no such branch: their `NONE` rows (the H2AMP
//!   `h2a_scorpion` has nine) send nothing.
//! - **The value** is `object_get_function_value`'s magnitude (H4
//!   `0x140E43910` through `0x140E438E0`), whatever its activity: the
//!   producer starts from 0, ignores the returned "active" flag and sends
//!   what was written. An empty name and `one` give 1, `zero` gives 0, a
//!   function nothing answers gives 0. No clamp.
//! - **The value reaches the post** in `xmm2` in both titles: Hex-Rays
//!   drops the float argument from H2AMP's two posts, but their
//!   disassembly stores it into the message (`0x1402007B0`: `movss
//!   [rsp+68h+var_28], xmm2` at `0x1402007BD`, message `0x29`;
//!   `0x140201C60`: `movaps xmm6, xmm2` at `0x140201C7A`, stored at
//!   `0x140201C9A`, message `0x21`), and the weapon producer `0x140E8FB90`
//!   loads it from `object_get_function_value`'s output (`0x140E429B0`,
//!   the output zeroed first) into `xmm2` before each (`0x140E8FC60`,
//!   `0x140E8FCA4`). So H2AMP sends the function value exactly as H4's
//!   `0x140204B70` / `0x140206020` do.
//! - **The send** (H4 `0x14034B8B0`, H2AMP `0x140348A60`):
//!   `AK::SoundEngine::SetRTPCValue(id, value, game object, 0 ms, curve 4)`:
//!   no ramp.
//! - **The id**: the vehicle, weapon and equipment producers pass the row's
//!   `RTPC name hash value` (the FNV-1 short id of `RTPC Name`, compiled).
//!   The biped and projectile rows have no hash field and pass the row's
//!   third word; the research harness (`verify_wwise_producers.py`, the
//!   `storm_masterchief` sprint rows) put the FNV-1 of `RTPC Name` there and
//!   saw it reach the RTPC manager. Here every row's id is
//!   [`wwise_short_id`] of its `RTPC Name` [traced: the biped and
//!   projectile row postprocesses overwrite that third word with the
//!   FNV-1 of the `RTPC Name` string, as the vehicle's writes its hash
//!   field (Halo 4 360 `BipedSoundRTPCBlockDefinitionPostProcess`
//!   `0x84AF4928`, `ProjectileSoundRTPCBlockDefinitionPostProcess`
//!   `0x84AD7B40`, `vehicleSoundRTPCBlockDefinitionPostProcess`
//!   `0x84AF3130`; Halo 4 MCC `0x140EB0DB0` / `0x140EB6BB0` write `+8`,
//!   H2AMP MCC `0x140EAFD40` / `0x140EB5B40`), skipped only on the load
//!   flag a cache load sets, so a cache carries the hashed word; the
//!   kits' names are all lower case, so the hash of the string equals
//!   Wwise's lower-cased id].
//!
//! # What the preview does with it
//!
//! A planned owner carries its rows ([`ObjectRtpc`], in
//! [`crate::sound::sound_scene::PlannedOwner::rtpcs`]) with their targets
//! resolved by the rule above and each function named by its position in
//! [`crate::sound::sound_scene::PlannedOwner::functions`]. Every world
//! update sends each row whose target is live the value the owner's
//! function has now. A row aimed at an attachment's loop is computed while
//! that attachment's loop lives (posted, held by its gate, or waiting on a
//! lost dependency) and goes to that loop's game object
//! ([`crate::sound::sound_wwise_emitters::LoopEmitters::route_rtpc_ops`]):
//! the loop's own emitter once it has one (an attachment loop not flagged
//! `combine all 3d playback`; dropped, and replayed when the emitter is
//! bound, while it has none: handler case `0x21` skips a `NONE` `+28`), the
//! owner's emitter for a combined loop. An object row goes to the owner's
//! emitter while the owner is present and has one in the game
//! ([`RtpcOwner::has_emitter`]). A value is sent again only when
//! it changes or its target comes back (the game re-sends every update
//! with no ramp; repeating an unchanged 0 ms set changes nothing).

use std::collections::{HashMap, HashSet};

use blam_tags::TagStruct;

use crate::objects::object_placement::ObjectType;
use crate::sound::sound_commands::{SoundBatch, SoundOp};
use crate::sound::sound_ids::{OwnerId, ProducerKind};
use crate::sound::sound_media::wwise_short_id;
use crate::sound::sound_rules::SoundRules;

/// Whether a type's producer sends a row whose attachment index is outside
/// the object's attachments to the object's own emitter: biped (H4
/// `0x140F02710`), weapon (`0x140E90E70`) and projectile (`0x140EEFDC0`)
/// do; vehicle (`0x140F20900`) and equipment (`0x140F1D410`) skip it.
pub fn sends_main_body_rows(kind: ObjectType) -> bool {
    matches!(kind, ObjectType::Biped | ObjectType::Weapon | ObjectType::Projectile)
}

/// One `Sound RTPCs` row as authored.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectRtpcRow {
    /// The row's index in the block.
    pub row: u16,
    /// `Attachment Index` (`NONE` is −1).
    pub attachment: i64,
    /// `Function`, lowercased and trimmed (empty: none named).
    pub function: String,
    /// `RTPC Name`.
    pub name: String,
}

/// A definition's `Sound RTPCs` and how many `attachments` rows it has (the
/// producers' range check is against the attachment records, one per row).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ObjectRtpcRows {
    pub attachments: usize,
    pub rows: Vec<ObjectRtpcRow>,
}

/// Read a definition's `Sound RTPCs` (the type struct at the tag root) and
/// the count of its `object` struct's `attachments`. Rows without an `RTPC
/// Name` are dropped: they name no game parameter. Empty for the titles
/// without the block ([`SoundRules::object_rtpcs`]).
pub fn read_object_rtpc_rows(root: &TagStruct<'_>, object: &TagStruct<'_>, rules: &SoundRules) -> ObjectRtpcRows {
    if !rules.object_rtpcs {
        return ObjectRtpcRows::default();
    }
    let attachments = object.elements("attachments").len();
    let rows = root
        .elements("Sound RTPCs")
        .iter()
        .enumerate()
        .filter_map(|(row, e)| {
            let name = e.string_id("RTPC Name").trim().to_owned();
            if name.is_empty() {
                return None;
            }
            Some(ObjectRtpcRow {
                row: u16::try_from(row).ok()?,
                attachment: e.int_or("Attachment Index", -1),
                function: e.string_id("Function").trim().to_ascii_lowercase(),
                name,
            })
        })
        .collect();
    ObjectRtpcRows { attachments, rows }
}

/// Where a row's value goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RtpcTarget {
    /// The looping sound of the attachment at this ordinal (message 33).
    Attachment(u16),
    /// The object's own emitter (message 41).
    Object,
}

/// One planned row: its target, function and parameter id.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectRtpc {
    pub row: u16,
    pub target: RtpcTarget,
    /// The function's position in the owner's
    /// [`crate::sound::sound_scene::PlannedOwner::functions`]; `None`: the
    /// constant one (no name, or `one`).
    pub function: Option<u16>,
    pub name: String,
    /// The Wwise game parameter id: [`wwise_short_id`] of `name`.
    pub parameter: u32,
}

/// Whether `object_get_function_value` answers `function` 1 before it looks
/// at the object (H4 `0x140E43910`: the empty id and id 680, `one`). Its
/// other constant, `zero` (id 681), is a function that is off, so it is
/// asked of the object like any name.
pub(crate) fn is_constant_one(function: &str) -> bool {
    matches!(function, "" | "one")
}

/// The magnitude of the function at `position` this update: 1 for the
/// constant one, 0 for a function that is off (a value that is no number),
/// else the owner's value. `None`: no value has been given for it yet, so
/// whoever asks waits. The producers read the magnitude whatever the
/// activity, and what is off has none.
pub(crate) fn live_value(position: Option<u16>, functions: &[f32]) -> Option<f32> {
    let Some(position) = position else { return Some(1.0) };
    functions.get(usize::from(position)).map(|value| if value.is_finite() { *value } else { 0.0 })
}

/// The planned rows of an owner of type `kind` (`None`: not an object type
/// that has the block, nothing planned). `position` gives a function's
/// place in the owner's list, adding it when it is not there; `None` when
/// the list has no room, which leaves the row out.
pub fn plan_object_rtpcs(rows: &ObjectRtpcRows, kind: Option<ObjectType>, mut position: impl FnMut(&str) -> Option<u16>) -> Vec<ObjectRtpc> {
    let Some(kind) = kind else { return Vec::new() };
    rows.rows
        .iter()
        .filter_map(|r| {
            let inside = r.attachment >= 0 && (r.attachment as u64) < rows.attachments as u64;
            let target = if inside {
                RtpcTarget::Attachment(u16::try_from(r.attachment).ok()?)
            } else if sends_main_body_rows(kind) {
                RtpcTarget::Object
            } else {
                return None;
            };
            let function = if is_constant_one(&r.function) { None } else { Some(position(&r.function)?) };
            Some(ObjectRtpc { row: r.row, target, function, name: r.name.clone(), parameter: wwise_short_id(&r.name) })
        })
        .collect()
}

/// What the world shows the RTPC update of one present owner.
#[derive(Debug, Clone)]
pub struct RtpcOwner<'a> {
    pub id: OwnerId,
    pub rows: &'a [ObjectRtpc],
    /// The owner's function values now, by position in
    /// [`crate::sound::sound_scene::PlannedOwner::functions`]; a value that
    /// is no number: off. Shorter than that list, or empty, while the owner
    /// has had no pose: its rows wait.
    pub functions: &'a [f32],
    /// The ordinals of its attachments whose looping sound lives (posted,
    /// held by its gate, or waiting on a lost dependency; not stopping):
    /// the runtime record's "active, loop handle set".
    pub live_attachments: &'a [u32],
    /// Whether the owner has its own emitter (object `+604` not zero): an
    /// object row sends only then (the module note;
    /// `sound_combiners::object_has_emitter`).
    pub has_emitter: bool,
}

/// The values last sent, by owner, row and parameter.
#[derive(Debug, Clone, Default)]
pub struct ObjectRtpcState {
    sent: HashMap<(OwnerId, u16, u32), f32>,
}

/// One update of every present owner's rows: the `SetGameParameter` ops to
/// send (0 ms ramp, H4 `0x14034B8B0`), each with the attachment it is aimed
/// at. A row whose target is not live sends nothing and is forgotten, so it
/// sends again when its target returns (a new loop, a new emitter in the
/// game).
pub fn object_rtpc_ops<'a>(state: &mut ObjectRtpcState, owners: impl IntoIterator<Item = RtpcOwner<'a>>) -> Vec<(RtpcTarget, SoundOp)> {
    let mut ops = Vec::new();
    let mut seen = HashSet::new();
    for owner in owners {
        for row in owner.rows {
            let live = match row.target {
                RtpcTarget::Attachment(ordinal) => owner.live_attachments.contains(&u32::from(ordinal)),
                RtpcTarget::Object => owner.has_emitter,
            };
            if !live {
                continue;
            }
            let Some(value) = live_value(row.function, owner.functions) else { continue };
            let key = (owner.id, row.row, row.parameter);
            seen.insert(key);
            if state.sent.get(&key).is_some_and(|v| v.to_bits() == value.to_bits()) {
                continue;
            }
            state.sent.insert(key, value);
            ops.push((row.target, SoundOp::SetGameParameter { owner: Some(owner.id), parameter: row.parameter, value, ramp_ms: 0.0 }));
        }
    }
    state.sent.retain(|key, _| seen.contains(key));
    ops
}

/// Put `ops` into `batch`: a row aimed at an attachment whose start was
/// posted in this batch goes right before that post, so the loop's first
/// block already plays at the value (the game sets it on the loop's own
/// object; Wwise applies a game object's value to a voice it starts);
/// every other op goes at the end.
pub fn push_object_rtpc_ops(batch: &mut SoundBatch, ops: Vec<(RtpcTarget, SoundOp)>) {
    for (target, op) in ops {
        let at = match (&op, target) {
            (SoundOp::SetGameParameter { owner: Some(owner), .. }, RtpcTarget::Attachment(ordinal)) => batch
                .ops
                .iter()
                .position(|o| matches!(o, SoundOp::PostEvent { role, .. } if role.owner == *owner && role.producer == ProducerKind::Attachment && role.ordinal == u32::from(ordinal))),
            _ => None,
        };
        match at {
            Some(i) => batch.ops.insert(i, op),
            None => batch.push(op),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_ids::{RoleId, WorldId};

    fn row(row: u16, attachment: i64, function: &str, name: &str) -> ObjectRtpcRow {
        ObjectRtpcRow { row, attachment, function: function.into(), name: name.into() }
    }

    fn owner_id(slot: u32) -> OwnerId {
        OwnerId { world: WorldId::default(), slot, generation: 1 }
    }

    /// The H2AMP `h2a_scorpion` shape: 14 attachments, the alarm loop at 9
    /// scaled by `veh_scorpion_health` from `body_vitality`, an engine row
    /// at 0 and a vehicle `NONE` row.
    fn scorpion_rows() -> ObjectRtpcRows {
        ObjectRtpcRows {
            attachments: 14,
            rows: vec![row(0, 0, "engine_audio", "veh_scorpion_engine"), row(1, -1, "engine_audio", "veh_scorpion_engine"), row(12, 9, "body_vitality", "veh_scorpion_health"), row(13, -1, "vehicle_occupied", "veh_on")],
        }
    }

    /// The rows planned over a list of functions that starts empty, and
    /// that list.
    fn planned(rows: &ObjectRtpcRows, kind: Option<ObjectType>) -> (Vec<ObjectRtpc>, Vec<String>) {
        let mut names: Vec<String> = Vec::new();
        let planned = plan_object_rtpcs(rows, kind, |name| {
            let at = names.iter().position(|known| known == name).unwrap_or_else(|| {
                names.push(name.to_owned());
                names.len() - 1
            });
            u16::try_from(at).ok()
        });
        (planned, names)
    }

    #[test]
    fn vehicle_rows_target_attachments_and_drop_none_rows() {
        let (rows, names) = planned(&scorpion_rows(), Some(ObjectType::Vehicle));
        // Vehicles (H4 `0x140F20900`) have no main-body branch.
        assert_eq!(rows.iter().map(|r| (r.row, r.target, r.function)).collect::<Vec<_>>(), vec![(0, RtpcTarget::Attachment(0), Some(0)), (12, RtpcTarget::Attachment(9), Some(1))]);
        assert_eq!(names, vec!["engine_audio".to_owned(), "body_vitality".to_owned()], "only what a kept row reads");
        assert_eq!(rows[1].parameter, wwise_short_id("veh_scorpion_health"));
    }

    #[test]
    fn biped_none_and_out_of_range_rows_go_to_the_object() {
        let rows = ObjectRtpcRows { attachments: 8, rows: vec![row(0, -1, "audio_player_sprint_charge", "player_sprint_charge"), row(1, 8, "", "always_one"), row(2, 7, "zero", "never")] };
        let (biped, names) = planned(&rows, Some(ObjectType::Biped));
        assert_eq!(biped.iter().map(|r| (r.target, r.function)).collect::<Vec<_>>(), vec![(RtpcTarget::Object, Some(0)), (RtpcTarget::Object, None), (RtpcTarget::Attachment(7), Some(1))]);
        assert_eq!(names, vec!["audio_player_sprint_charge".to_owned(), "zero".to_owned()]);
        // Equipment, like vehicles, skips them.
        assert_eq!(planned(&rows, Some(ObjectType::Equipment)).0.len(), 1);
        assert!(planned(&rows, None).0.is_empty());
    }

    /// The constant one needs no value; a function that is off reads 0; one
    /// nobody has given a value for yet makes its row wait.
    #[test]
    fn a_value_is_the_functions_or_waits_for_it() {
        assert_eq!(live_value(None, &[]), Some(1.0));
        assert_eq!(live_value(Some(1), &[0.25, 0.5]), Some(0.5));
        assert_eq!(live_value(Some(0), &[f32::NAN]), Some(0.0));
        assert_eq!(live_value(Some(2), &[0.25, 0.5]), None);
    }

    /// An object row sends only while the owner has its emitter (`+604`
    /// not zero; H2AMP `0x140E8FC76`): a lying weapon or a projectile sends
    /// none, its attachment rows still go to their loops; a readied
    /// weapon's emitter, once it exists, takes the row.
    #[test]
    fn object_rows_wait_for_the_owners_emitter() {
        let rows = ObjectRtpcRows { attachments: 2, rows: vec![row(0, -1, "one", "body"), row(1, 1, "one", "loop")] };
        let (rows, _) = planned(&rows, Some(ObjectType::Weapon));
        assert_eq!(rows.iter().map(|r| r.target).collect::<Vec<_>>(), vec![RtpcTarget::Object, RtpcTarget::Attachment(1)]);
        let mut state = ObjectRtpcState::default();
        let id = owner_id(5);
        let step = |state: &mut ObjectRtpcState, has_emitter: bool| object_rtpc_ops(state, [RtpcOwner { id, rows: &rows, functions: &[], live_attachments: &[1], has_emitter }]).into_iter().map(|(target, _)| target).collect::<Vec<_>>();
        assert_eq!(step(&mut state, false), vec![RtpcTarget::Attachment(1)], "no emitter: the object row sends nothing");
        assert_eq!(step(&mut state, true), vec![RtpcTarget::Object], "the emitter appears: the object row sends");
        assert!(step(&mut state, true).is_empty());
        assert!(step(&mut state, false).is_empty(), "released");
        assert_eq!(step(&mut state, true), vec![RtpcTarget::Object], "a new emitter is sent the value again");
    }

    #[test]
    fn a_function_value_reaches_its_rtpc_on_its_owner() {
        let (rows, _) = planned(&scorpion_rows(), Some(ObjectType::Vehicle));
        let mut state = ObjectRtpcState::default();
        let (a, b) = (owner_id(1), owner_id(2));
        // `engine_audio`, then `body_vitality`.
        let owner = |id: OwnerId, functions: &'static [f32], live: &'static [u32]| (id, functions, live);
        let mut step = |owners: &[(OwnerId, &'static [f32], &'static [u32])]| -> Vec<(OwnerId, u32, f32)> {
            object_rtpc_ops(&mut state, owners.iter().map(|&(id, functions, live_attachments)| RtpcOwner { id, rows: &rows, functions, live_attachments, has_emitter: true }))
                .iter()
                .map(|(_, op)| match op {
                    SoundOp::SetGameParameter { owner: Some(o), parameter, value, ramp_ms } => {
                        assert_eq!(*ramp_ms, 0.0);
                        (*o, *parameter, *value)
                    }
                    other => panic!("{other:?}"),
                })
                .collect()
        };
        let (engine, health) = (wwise_short_id("veh_scorpion_engine"), wwise_short_id("veh_scorpion_health"));
        let first = [owner(a, &[0.75, 0.3], &[0, 9]), owner(b, &[0.25, 1.0], &[0])];
        assert_eq!(step(&first), vec![(a, engine, 0.75), (a, health, 0.3), (b, engine, 0.25)]);
        // Unchanged: nothing again. A changed value: once.
        assert!(step(&first).is_empty());
        assert_eq!(step(&[owner(a, &[0.75, 0.1], &[0, 9])]), vec![(a, health, 0.1)]);
        // Off: 0, not the value it last had.
        assert_eq!(step(&[owner(a, &[f32::NAN, 0.1], &[0, 9])]), vec![(a, engine, 0.0)]);
    }

    #[test]
    fn a_row_waits_for_its_attachment_loop_and_resends_when_it_returns() {
        let (rows, _) = planned(&scorpion_rows(), Some(ObjectType::Vehicle));
        let mut state = ObjectRtpcState::default();
        let id = owner_id(4);
        let step = |state: &mut ObjectRtpcState, functions: &[f32], live: &[u32]| object_rtpc_ops(state, [RtpcOwner { id, rows: &rows, functions, live_attachments: live, has_emitter: true }]).len();
        assert_eq!(step(&mut state, &[0.0, 1.0], &[]), 0);
        assert_eq!(step(&mut state, &[], &[9]), 0, "no value yet");
        assert_eq!(step(&mut state, &[0.0, 1.0], &[9]), 1);
        assert_eq!(step(&mut state, &[0.0, 1.0], &[9]), 0);
        assert_eq!(step(&mut state, &[0.0, 1.0], &[]), 0);
        assert_eq!(step(&mut state, &[0.0, 1.0], &[9]), 1);
    }

    #[test]
    fn an_attachment_row_goes_before_its_loops_start_post() {
        let id = owner_id(5);
        let mut batch = SoundBatch::new(WorldId::default());
        let role = RoleId { owner: id, producer: ProducerKind::Attachment, ordinal: 9, part: 0 };
        batch.push(SoundOp::SetState { group: 1, value: 2 });
        batch.push(SoundOp::PostEvent { request: Default::default(), role, at: Default::default(), event_id: 7, event_name: "play_alarm".into(), voice: Default::default(), external: None });
        let set = SoundOp::SetGameParameter { owner: Some(id), parameter: wwise_short_id("veh_scorpion_health"), value: 1.0, ramp_ms: 0.0 };
        let object = SoundOp::SetGameParameter { owner: Some(id), parameter: 11, value: 0.5, ramp_ms: 0.0 };
        push_object_rtpc_ops(&mut batch, vec![(RtpcTarget::Attachment(9), set.clone()), (RtpcTarget::Object, object.clone())]);
        assert_eq!(batch.ops[1], set);
        assert!(matches!(batch.ops[2], SoundOp::PostEvent { .. }));
        assert_eq!(batch.ops[3], object);
    }

    /// The H2AMP kit's `h2a_scorpion`: row 12 binds `body_vitality` to
    /// `veh_scorpion_health` on attachment 9 (the critical-damage alarm
    /// loop), and the vehicle's `NONE` rows plan nothing.
    #[test]
    #[ignore = "reads the H2AMP editing kit (BLAM_TEST_H2AEK)"]
    fn kit_h2amp_scorpion_health_rtpc() {
        use blam_tags::game::GameId;

        use crate::sound::object_sounds::ObjectSounds;
        use crate::tag_files::test_kits::kit;
        let Some(kit) = kit(GameId::Halo2Amp) else { return };
        let tags = kit.tags();
        let vehicle = (b"vehi", "objects\\vehicles\\h2a_scorpion\\h2a_scorpion");
        if !tags.exists(vehicle) {
            eprintln!("skip: {} is not in the H2AMP kit", vehicle.1);
            return;
        }
        let sounds = tags.runtime::<ObjectSounds>(vehicle, &()).expect("the scorpion reads");
        let (rows, names) = planned(&sounds.rtpcs, Some(ObjectType::Vehicle));
        let health = rows.iter().find(|r| r.row == 12).expect("row 12");
        let function = health.function.and_then(|f| names.get(usize::from(f))).map(String::as_str);
        assert_eq!((health.target, function, health.parameter), (RtpcTarget::Attachment(9), Some("body_vitality"), wwise_short_id("veh_scorpion_health")));
        assert!(rows.iter().all(|r| r.target != RtpcTarget::Object), "a vehicle sends no main-body rows");
    }
}
