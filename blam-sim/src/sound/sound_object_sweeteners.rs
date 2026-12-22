//! Halo 4 / H2AMP: an object definition's `Sound Sweeteners` block, a
//! one-shot posted when an object function crosses the row's `Switch point`.
//!
//! The block sits on the type's own struct: `biped`, `vehicle`, `weapon` and
//! `equipment` (definitions `halo4_mcc` / `halo2amp_mcc`:
//! `BipedSoundSweetenerBlock`, `SoundSweetenerBlock`,
//! `WeaponSoundSweetenerBlock`, `EquipmentSoundSweetenerBlock`, at most 16
//! rows; projectiles have none). A row names a `Function`, a `sound`
//! (`snd!` or `scmb`), a `Switch point` and a `Mode` ("0 for triggering
//! while function is decreasing, 1 for increasing").
//!
//! # The game's rule (traced, `halo4_tag_test`; H2AMP the same shape)
//!
//! The same per-type producers that push `Sound RTPCs`
//! ([`crate::sound::sound_object_rtpcs`]) run the sweetener rows after them,
//! every object update:
//!
//! | Type | H4 producer | H2AMP producer | History word |
//! |---|---|---|---|
//! | biped | `0x140F02710` | `0x140F01610` | object data `+4892` |
//! | vehicle | `0x140F20900` | `0x140F1F810` | object data `+4920` |
//! | weapon | `0x140E90E70` | `0x140E8FB90` | the weapon's own word (H4 object data `+1596`, H2AMP `+1604`) |
//! | equipment | `0x140F1D410` (from its update `0x140F1D690`) | `0x140F1C320` | the equipment's own word (object data `+1352` in both) |
//!
//! All eight producers decompiled (H4 and H2AMP): the same loop over the
//! 28-byte rows (`Function` `+0`, `sound` index `+16`, `Switch point`
//! `+20`, `Mode` `+24`), the value from `object_get_function_value` (H4
//! `0x140E438E0`, H2AMP `0x140E429B0`), the history rules below, and the
//! post: H4 `0x14020D230` / H2AMP `0x140208ED0` with marker `NONE`, the
//! point `(0, 0, 0)` and forward `(1, 0, 0)` (H4 `off_1421E5978` /
//! `off_1421E5998`, H2AMP `off_1421E69E8` / `off_1421E6A08`), scale 1.0;
//! the bipeds alone try their emitter (`+604`) first (H4 `0x1402047D0`,
//! H2AMP `0x140200410`).
//!
//! - **The history** is one 32-bit word per object, two bits per row: bit
//!   `2·row` "the last sample was at or above the switch point", bit
//!   `2·row + 1` "it was below". The producer copies the word, clears it,
//!   then for each row sets exactly one of its two bits. A row whose sound
//!   reference is empty (tag index `NONE`) is skipped before anything is
//!   read, so its bits stay clear.
//! - **The value** is `object_get_function_value`'s magnitude (H4
//!   `0x140E438E0`), the same source as the RTPC rows.
//! - **Mode 1** (any nonzero `Mode`, the producer tests the word for
//!   nonzero): posts when the previous sample's "below" bit is set, its
//!   "at or above" bit is clear, and the value is **strictly above** the
//!   switch point.
//! - **Mode 0**: posts when the previous "at or above" bit is set, "below"
//!   is clear, and the value is **strictly below** the switch point.
//! - **The first sample** finds both bits clear (a new object's word is
//!   zero: traced for Halo 4 bipeds, whose creation `0x140F10850` calls
//!   `0x140F13D10`, which stores 0 (`r12d`, cleared at `0x140F13D65`) at
//!   biped `+0x131C` (`0x140F1419F`), the word the producer `0x140F02710`
//!   reads and rewrites; H2AMP's biped initializer `0x140F12C20` stores
//!   0 at `+0x131C` likewise (`0x140F130AF`, `r12d` cleared at `0x140F12C75`), the word its producer
//!   `0x140F01610` reads; Halo 4's vehicles, weapons and equipment
//!   likewise [traced: 360 `object_header_new` `0x84A3DBE0` zeroes the
//!   whole new object, and neither `vehicle_new` `0x84B63278` (its only
//!   fill, `-1` over `+4272..+4784`, ends before the word at `+4844` that
//!   `SetVehicleSoundRTPCs` `0x82B5DFF8` keeps) nor
//!   `WeaponInstance::NewWeapon` `0x82AD4618` (word `+1588`,
//!   `SetWeaponSoundRTPCs` `0x82A240B8`) writes it, and `equipment_new`
//!   `0x84B45068` stores 0 at `+1352` (`SetEquipmentSoundRTPCs`
//!   `0x82B5E410`)]; H2AMP's likewise [traced: `object_new`
//!   `0x140E47120` sets the new object's whole datum (its type
//!   definition's size, `off_1425DD6C0`) to 0; `vehicle_new` `0x140F21D90`
//!   stores 0 over `+4916..+4924`, which holds the word `+4920` its
//!   producer `0x140F1F810` keeps; `equipment_new` `0x140F1DD30` stores 0
//!   at `+1352` (producer `0x140F1C320`); and neither `item_new`
//!   `0x140F6C640` nor `weapon_new` `0x140E8F130` (its stores nearest the
//!   word are `+1592..+1602` and `+1608`) writes the weapon's word `+1604`
//!   (producer `0x140E8FB90`)]):
//!   it only records history. Landing exactly on the switch point records
//!   "at or above" without posting, so mode 1 with a switch point of 0 does
//!   not fire on `−0.1 → 0 → 0.1` and does on `−0.1 → 0.1`
//!   (`docs/preview-audio-research/wwise-producers.md`, "Object updates and
//!   event edges": both builds).
//! - **The post**: vehicles, weapons and equipment call the object impulse
//!   `0x14020D230(object, sound, marker 0xFFFF, …, scale 1.0)` (a `snd!`
//!   plays at the object's origin, or at the world origin when the sound
//!   has `ignore node transform`, the producers' point `(0, 0, 0)` taken as
//!   a world point: [`crate::sound::sound_combiners::impulse_world_point`],
//!   which the world applies to the posted sound; an `scmb` posts its last
//!   non-`NONE` entry, located by entry 0's sound). Bipeds post on the object's emitter (object `+604`) with
//!   `0x1402047D0(emitter, sound, 0)` when it is not zero, else through the
//!   same `0x14020D230`. The posted sound goes through the ordinary Wwise
//!   sound path: its event, player event and `Don't play time` cooldown
//!   (`wwise-routing.md`; `storm_masterchief`'s `equip_storm_sprint_in` /
//!   `_out`).
//!
//! # What the preview does with it
//!
//! The plan carries each owner's playable rows ([`ObjectSweetener`], in
//! [`crate::sound::sound_scene::SoundPlan::object_sweeteners`]) with each
//! function's rest value. Every world update evaluates them on each present
//! owner from the host's function values, else the rest value (as the RTPC
//! rows do), keeps the two-bit history per owner, and posts each crossing as
//! an impulse on the owner. The preview has one Wwise emitter per owner, so
//! the biped's emitter post and the others' object impulse both land on the
//! owner's emitter, at its origin; [`SweetenerEmitter`] records which the
//! game uses. An owner that leaves forgets its history (a new object in the
//! game starts from zero). A sweetener on an `scmb` posts what the object
//! impulse picks from the combiner, its last non-`NONE` entry
//! ([`crate::sound::sound_combiners`], resolved when the plan reads the
//! definition: [`SweetenerSound::Combined`]), at the world origin when the
//! combiner's entry 0 sound has `ignore node transform` (the producers pass
//! the point `(0, 0, 0)`, which that flag leaves untransformed). Which path
//! a biped's crossing takes is decided per update by
//! [`SweetenerOwner::has_emitter`] (H4 `0x140EFF660`: a living biped has an
//! emitter, a dead one none): on the emitter a combiner row posts nothing
//! (the emitter post reads a combiner as a sound; no rule to play) while
//! its history still advances, as the producer's does; through the impulse
//! it posts the pick. A combiner that posts nothing is not played, and the
//! plan says so.

use std::collections::{HashMap, HashSet};

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::objects::object_placement::ObjectType;
use crate::scenario::scenario_lights::elements_of;
use crate::sound::sound_ids::OwnerId;
use crate::sound::sound_object_rtpcs::{live_value, planned_values};

/// The ordinal base of the sweetener roles (`ProducerKind::Unit`): row `r`
/// posts as ordinal `SWEETENER_ROLE_BASE + r`, apart from the unit's other
/// roles (ordinal 0: the seat diagnostics).
pub const SWEETENER_ROLE_BASE: u32 = 0x100;

/// Whether `game` runs object `Sound Sweeteners` (Halo 4 and H2AMP).
pub fn has_object_sweeteners(game: GameId) -> bool {
    matches!(game, GameId::Halo4 | GameId::Halo2Amp)
}

/// Which crossing a row posts on (`Mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweetenerMode {
    /// `Mode` 0: "triggering while function is decreasing" — from at or
    /// above the switch point to strictly below it.
    Decreasing,
    /// `Mode` nonzero ("1 for increasing"; the producer tests the word for
    /// nonzero): from below the switch point to strictly above it.
    Increasing,
}

impl SweetenerMode {
    pub fn from_mode(mode: i64) -> Self {
        if mode != 0 { SweetenerMode::Increasing } else { SweetenerMode::Decreasing }
    }
}

/// A row's `sound` reference, by its group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SweetenerSound {
    /// A `sound` (`snd!`), path without extension.
    Sound(String),
    /// A `sound_combiner` (`scmb`), path without extension, not (yet)
    /// resolved: not played. The plan resolves the ones the object impulse
    /// posts into [`Self::Combined`]
    /// ([`crate::sound::sound_combiners::resolve_sweetener_combiners`]).
    Combiner(String),
    /// A `sound_combiner` the object impulse resolves (H4 `0x14020D230`,
    /// H2AMP `0x140208ED0`): `sound` is its last non-`NONE` entry, the one
    /// sound posted; `world_origin`: entry 0's sound has `ignore node
    /// transform`, so the post lands at the given point `(0, 0, 0)` in
    /// world space (`0x14020D140`).
    Combined { combiner: String, sound: String, world_origin: bool },
}

impl SweetenerSound {
    /// The sound a row posts: the `snd!` itself or a resolved combiner's
    /// pick; `None` for an unresolved combiner.
    pub fn posted_sound(&self) -> Option<&str> {
        match self {
            SweetenerSound::Sound(sound) | SweetenerSound::Combined { sound, .. } => Some(sound),
            SweetenerSound::Combiner(_) => None,
        }
    }
}

/// One `Sound Sweeteners` row as authored (rows with an empty `sound` are
/// dropped: the producer skips them before reading anything).
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectSweetenerRow {
    /// The row's index in the block (its history bits: `2·row`,
    /// `2·row + 1`).
    pub row: u16,
    /// `Function`, lowercased and trimmed (empty: none named).
    pub function: String,
    pub sound: SweetenerSound,
    /// `Switch point`.
    pub switch_point: f32,
    pub mode: SweetenerMode,
}

/// Read a definition's `Sound Sweeteners` (the type struct at the tag
/// root). Empty for the titles without the block and for projectiles.
pub fn read_object_sweetener_rows(root: &TagStruct<'_>, game: GameId) -> Vec<ObjectSweetenerRow> {
    if !has_object_sweeteners(game) {
        return Vec::new();
    }
    elements_of(root, "Sound Sweeteners")
        .iter()
        .enumerate()
        .filter_map(|(row, e)| {
            let (group, path) = e.read_tag_ref_with_group("sound")?;
            let path = path.trim();
            if path.is_empty() {
                return None;
            }
            let sound = match &group.to_be_bytes() {
                b"scmb" => SweetenerSound::Combiner(crate::sound::sound_scene::strip_tag_extension(path, &["sound_combiner"])),
                _ => SweetenerSound::Sound(crate::sound::sound_scene::strip_tag_extension(path, &["sound"])),
            };
            Some(ObjectSweetenerRow {
                row: u16::try_from(row).ok()?,
                function: e.read_string_id("Function").unwrap_or_default().trim().to_ascii_lowercase(),
                sound,
                switch_point: e.read_real("Switch point").unwrap_or(0.0),
                mode: SweetenerMode::from_mode(e.read_int_any("Mode").and_then(|v| i64::try_from(v).ok()).unwrap_or(0)),
            })
        })
        .collect()
}

/// Where the game posts a type's sweetener.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SweetenerEmitter {
    /// Bipeds: on the object's own emitter (`0x1402047D0`, object `+604`),
    /// through the object impulse when it has none.
    ObjectEmitter,
    /// Vehicles, weapons, equipment: the object impulse `0x14020D230`
    /// (marker `0xFFFF`: the object's origin).
    ObjectImpulse,
}

/// The emitter a type posts its sweeteners on; `None` for a type with no
/// sweetener producer.
pub fn sweetener_emitter(kind: ObjectType) -> Option<SweetenerEmitter> {
    match kind {
        ObjectType::Biped => Some(SweetenerEmitter::ObjectEmitter),
        ObjectType::Vehicle | ObjectType::Weapon | ObjectType::Equipment => Some(SweetenerEmitter::ObjectImpulse),
        _ => None,
    }
}

/// One planned row.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectSweetener {
    pub row: u16,
    /// The function, lowercased (empty: none named).
    pub function: String,
    /// The `sound` path, no extension.
    pub sound: String,
    pub switch_point: f32,
    pub mode: SweetenerMode,
    pub emitter: SweetenerEmitter,
    /// The function's magnitude at rest, whatever its activity; 0 when
    /// nothing answers it.
    pub rest: f32,
    /// Its magnitude once the host says it is inactive
    /// ([`crate::sound::sound_object_rtpcs::ObjectRtpc::inactive`]).
    pub inactive: f32,
    /// Whether a post on the object's own emitter plays: false for a
    /// combiner row (the emitter post reads a combiner as a sound
    /// definition, [`crate::sound::sound_combiners`]).
    pub emitter_post_plays: bool,
    /// Through the object impulse, the post lands at the world origin
    /// (a combiner whose entry 0 sound ignores the node transform).
    pub world_origin: bool,
    /// The row posts a combiner's pick: the impulse locates it by entry 0's
    /// sound (`world_origin`), not by the posted sound, and posts it with
    /// first-person 0 (H4 `0x14020D230`, H2AMP `0x140208ED0`).
    pub combiner: bool,
}

/// The planned rows of an owner of type `kind` (`None` or a type without a
/// producer: nothing), each function's rest magnitude from `rest` (as
/// [`crate::sound::sound_object_rtpcs::plan_object_rtpcs`] reads it).
/// Unresolved `scmb` rows are left out (not played); resolved ones post
/// their combiner's pick.
pub fn plan_object_sweeteners(rows: &[ObjectSweetenerRow], kind: Option<ObjectType>, rest: impl Fn(&str) -> Option<(f32, bool)>) -> Vec<ObjectSweetener> {
    let Some(emitter) = kind.and_then(sweetener_emitter) else { return Vec::new() };
    rows.iter()
        .filter_map(|r| {
            let sound = r.sound.posted_sound()?;
            let (rest, inactive) = planned_values(&r.function, &rest);
            let (emitter_post_plays, world_origin, combiner) = match &r.sound {
                SweetenerSound::Combined { world_origin, .. } => (false, *world_origin, true),
                _ => (true, false, false),
            };
            Some(ObjectSweetener {
                row: r.row,
                function: r.function.clone(),
                sound: sound.to_owned(),
                switch_point: r.switch_point,
                mode: r.mode,
                emitter,
                rest,
                inactive,
                emitter_post_plays,
                world_origin,
                combiner,
            })
        })
        .collect()
}

/// What the world shows the sweetener update of one present owner.
#[derive(Debug, Clone)]
pub struct SweetenerOwner<'a> {
    pub id: OwnerId,
    pub rows: &'a [ObjectSweetener],
    /// The host's function values, by lowercased name.
    pub functions: &'a HashMap<String, f32>,
    /// The object has its own emitter (object `+604`) this update: a
    /// biped's posts go to it when it does, through the object impulse when
    /// not (H4 `0x140F02710`). A living biped always has one
    /// ([`crate::sound::sound_combiners::biped_has_emitter`]); the other
    /// types' producers never read it.
    pub has_emitter: bool,
}

/// Each owner's history word (two bits a row, as the game's).
#[derive(Debug, Clone, Default)]
pub struct ObjectSweetenerState {
    history: HashMap<OwnerId, u32>,
}

/// A crossing to post.
#[derive(Debug, Clone, PartialEq)]
pub struct SweetenerPost {
    pub owner: OwnerId,
    pub row: u16,
    /// The `sound` path, no extension.
    pub sound: String,
    /// The path the post takes this update: a biped without an emitter
    /// posts through the object impulse.
    pub emitter: SweetenerEmitter,
    /// It lands at the world origin rather than on the owner (an impulse
    /// post of a combiner whose entry 0 sound ignores the node transform).
    /// A plain `snd!` row's own `ignore node transform` is the posted
    /// sound's, which the world reads when it posts
    /// ([`crate::sound::sound_combiners::impulse_world_point`]).
    pub world_origin: bool,
    /// A combiner's pick ([`ObjectSweetener::combiner`]).
    pub combiner: bool,
}

/// The path a row's crossing takes on an owner (H4 `0x140F02710`: a biped
/// posts on `+604` when it is not zero, else through `0x14020D230`).
pub fn post_path(row: &ObjectSweetener, has_emitter: bool) -> SweetenerEmitter {
    match row.emitter {
        SweetenerEmitter::ObjectEmitter if has_emitter => SweetenerEmitter::ObjectEmitter,
        _ => SweetenerEmitter::ObjectImpulse,
    }
}

/// One row against the previous word: whether it posts, and the bit it
/// sets in the new word (H4 `0x140F02710` / `0x140F20900`; `wrapping_shl`
/// masks the count as the x86 shift does — the block's 16 rows fill the
/// word exactly). `value` is finite ([`live_value`]).
fn row_edge(row: &ObjectSweetener, value: f32, previous: u32) -> (bool, u32) {
    let i = 2 * u32::from(row.row);
    let at_or_above = 1u32.wrapping_shl(i);
    let below = 1u32.wrapping_shl(i + 1);
    let was_above = previous & at_or_above != 0;
    let was_below = previous & below != 0;
    let fires = match row.mode {
        SweetenerMode::Increasing => was_below && !was_above && value > row.switch_point,
        SweetenerMode::Decreasing => !was_below && was_above && value < row.switch_point,
    };
    (fires, if row.switch_point <= value { at_or_above } else { below })
}

/// One update of every present owner's rows: the crossings to post, in
/// owner and row order. An owner not shown forgets its history.
pub fn object_sweetener_posts<'a>(state: &mut ObjectSweetenerState, owners: impl IntoIterator<Item = SweetenerOwner<'a>>) -> Vec<SweetenerPost> {
    let mut posts = Vec::new();
    let mut seen = HashSet::new();
    for owner in owners {
        if owner.rows.is_empty() {
            continue;
        }
        seen.insert(owner.id);
        let previous = state.history.get(&owner.id).copied().unwrap_or(0);
        let mut next = 0u32;
        for row in owner.rows {
            let value = live_value(&row.function, row.rest, row.inactive, owner.functions);
            let (fires, bit) = row_edge(row, value, previous);
            next |= bit;
            if fires {
                // The producer posts whatever the row names; on the emitter
                // a combiner is read as a sound and plays nothing the
                // preview can follow (`emitter_post_plays`), while the
                // history above advances as the game's does.
                let path = post_path(row, owner.has_emitter);
                if path == SweetenerEmitter::ObjectImpulse || row.emitter_post_plays {
                    posts.push(SweetenerPost { owner: owner.id, row: row.row, sound: row.sound.clone(), emitter: path, world_origin: path == SweetenerEmitter::ObjectImpulse && row.world_origin, combiner: row.combiner });
                }
            }
        }
        state.history.insert(owner.id, next);
    }
    state.history.retain(|id, _| seen.contains(id));
    posts
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_ids::WorldId;

    fn owner_id(slot: u32) -> OwnerId {
        OwnerId { world: WorldId::default(), slot, generation: 1 }
    }

    /// `storm_masterchief`'s two sprint rows' shape (wwise-producers.md):
    /// `…sprint_in` on a fall through 0.2 (mode 0), `…sprint_out` on a rise
    /// through 0 (mode 1).
    fn sprint_rows() -> Vec<ObjectSweetenerRow> {
        vec![
            ObjectSweetenerRow { row: 0, function: "sprint".into(), sound: SweetenerSound::Sound("sound\\equip_storm_sprint_in".into()), switch_point: 0.2, mode: SweetenerMode::Decreasing },
            ObjectSweetenerRow { row: 1, function: "sprint".into(), sound: SweetenerSound::Sound("sound\\equip_storm_sprint_out".into()), switch_point: 0.0, mode: SweetenerMode::Increasing },
        ]
    }

    fn step(state: &mut ObjectSweetenerState, rows: &[ObjectSweetener], id: OwnerId, value: Option<f32>) -> Vec<u16> {
        let mut functions = HashMap::new();
        if let Some(v) = value {
            functions.insert("sprint".to_owned(), v);
        }
        object_sweetener_posts(state, [SweetenerOwner { id, rows, functions: &functions, has_emitter: true }]).iter().map(|p| p.row).collect()
    }

    #[test]
    fn mode_one_posts_on_a_strict_rise_through_the_switch_point() {
        let rows = plan_object_sweeteners(&sprint_rows()[1..], Some(ObjectType::Biped), |_| None);
        let id = owner_id(1);
        let mut state = ObjectSweetenerState::default();
        // The first sample only sets history.
        assert!(step(&mut state, &rows, id, Some(-0.1)).is_empty());
        assert_eq!(step(&mut state, &rows, id, Some(0.1)), vec![1]);
        // Staying above: nothing.
        assert!(step(&mut state, &rows, id, Some(0.5)).is_empty());
        // Landing on the switch point records "at or above": −0.1 → 0 → 0.1
        // does not fire.
        assert!(step(&mut state, &rows, id, Some(-0.1)).is_empty());
        assert!(step(&mut state, &rows, id, Some(0.0)).is_empty());
        assert!(step(&mut state, &rows, id, Some(0.1)).is_empty());
    }

    #[test]
    fn mode_zero_posts_on_a_strict_fall_below_the_switch_point() {
        let rows = plan_object_sweeteners(&sprint_rows()[..1], Some(ObjectType::Biped), |_| None);
        let id = owner_id(2);
        let mut state = ObjectSweetenerState::default();
        assert!(step(&mut state, &rows, id, Some(0.2)).is_empty());
        assert_eq!(step(&mut state, &rows, id, Some(0.19)), vec![0]);
        assert!(step(&mut state, &rows, id, Some(0.0)).is_empty());
        // Back to exactly 0.2 (at or above), then below: fires again.
        assert!(step(&mut state, &rows, id, Some(0.2)).is_empty());
        assert_eq!(step(&mut state, &rows, id, Some(0.1)), vec![0]);
        // A rise never fires a mode 0 row.
        assert!(step(&mut state, &rows, id, Some(1.0)).is_empty());
    }

    #[test]
    fn no_post_at_rest() {
        // Rest values on either side of both switch points: no crossing
        // however many updates pass.
        for rest in [0.0f32, 1.0, -1.0, 0.2] {
            let rows = plan_object_sweeteners(&sprint_rows(), Some(ObjectType::Biped), |_| Some((rest, false)));
            let id = owner_id(3);
            let mut state = ObjectSweetenerState::default();
            for _ in 0..4 {
                assert!(step(&mut state, &rows, id, None).is_empty(), "rest {rest}");
            }
        }
    }

    /// An inactive function (NaN) falls through a switch point it was above,
    /// though the same function is active, and above it, at rest.
    #[test]
    fn a_function_going_inactive_is_a_fall() {
        let rows = plan_object_sweeteners(&sprint_rows()[..1], Some(ObjectType::Biped), |_| Some((1.0, true)));
        let id = owner_id(8);
        let mut state = ObjectSweetenerState::default();
        assert!(step(&mut state, &rows, id, None).is_empty());
        assert_eq!(step(&mut state, &rows, id, Some(f32::NAN)), vec![0]);
        assert!(step(&mut state, &rows, id, Some(f32::NAN)).is_empty());
    }

    #[test]
    fn a_returning_owner_starts_from_fresh_history() {
        let rows = plan_object_sweeteners(&sprint_rows()[1..], Some(ObjectType::Vehicle), |_| None);
        let id = owner_id(4);
        let mut state = ObjectSweetenerState::default();
        assert!(step(&mut state, &rows, id, Some(-1.0)).is_empty());
        // Gone for an update.
        assert!(object_sweetener_posts(&mut state, std::iter::empty()).is_empty());
        assert!(step(&mut state, &rows, id, Some(1.0)).is_empty());
    }

    #[test]
    fn the_emitter_follows_the_type() {
        let posts_for = |kind| {
            let rows = plan_object_sweeteners(&sprint_rows()[1..], Some(kind), |_| None);
            let id = owner_id(5);
            let mut state = ObjectSweetenerState::default();
            let functions_low: HashMap<String, f32> = [("sprint".to_owned(), -1.0)].into();
            let functions_high: HashMap<String, f32> = [("sprint".to_owned(), 1.0)].into();
            object_sweetener_posts(&mut state, [SweetenerOwner { id, rows: &rows, functions: &functions_low, has_emitter: true }]);
            object_sweetener_posts(&mut state, [SweetenerOwner { id, rows: &rows, functions: &functions_high, has_emitter: true }])
        };
        let biped = posts_for(ObjectType::Biped);
        assert_eq!(biped, vec![SweetenerPost { owner: owner_id(5), row: 1, sound: "sound\\equip_storm_sprint_out".into(), emitter: SweetenerEmitter::ObjectEmitter, world_origin: false, combiner: false }]);
        for kind in [ObjectType::Vehicle, ObjectType::Weapon, ObjectType::Equipment] {
            assert_eq!(posts_for(kind)[0].emitter, SweetenerEmitter::ObjectImpulse);
        }
        // Projectiles and other types have no sweetener producer.
        assert!(plan_object_sweeteners(&sprint_rows(), Some(ObjectType::Projectile), |_| None).is_empty());
        assert!(plan_object_sweeteners(&sprint_rows(), None, |_| None).is_empty());
    }

    #[test]
    fn combiner_rows_are_not_planned_and_constants_are_read() {
        let mut rows = sprint_rows();
        rows[0].sound = SweetenerSound::Combiner("sound\\combined".into());
        rows[1].function = "one".into();
        let planned = plan_object_sweeteners(&rows, Some(ObjectType::Weapon), |_| None);
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].rest, 1.0);
    }

    #[test]
    fn rows_keep_their_own_bits() {
        // Row 0 (mode 0 at 0.2) and row 1 (mode 1 at 0) on one function:
        // 0.5 → −0.5 crosses both thresholds downward (row 0 posts), and
        // −0.5 → 0.5 crosses both upward (row 1 posts).
        let rows = plan_object_sweeteners(&sprint_rows(), Some(ObjectType::Biped), |_| None);
        let id = owner_id(6);
        let mut state = ObjectSweetenerState::default();
        assert!(step(&mut state, &rows, id, Some(0.5)).is_empty());
        assert_eq!(step(&mut state, &rows, id, Some(-0.5)), vec![0]);
        assert_eq!(step(&mut state, &rows, id, Some(0.5)), vec![1]);
    }

    /// A biped's combiner row (H4 `0x140F02710`): on the living biped's
    /// emitter it posts nothing (the emitter post reads a combiner as a
    /// sound) but its history advances; once the biped has no emitter the
    /// same crossing goes through the object impulse and posts the
    /// combiner's pick, at the world origin when entry 0 ignores the node
    /// transform.
    #[test]
    fn biped_combiner_rows_post_only_without_an_emitter() {
        let mut rows = sprint_rows();
        rows[1].sound = SweetenerSound::Combined { combiner: "sound\\comb".into(), sound: "sound\\picked".into(), world_origin: true };
        let planned = plan_object_sweeteners(&rows[1..], Some(ObjectType::Biped), |_| None);
        assert_eq!((planned[0].emitter_post_plays, planned[0].world_origin, planned[0].combiner), (false, true, true));
        let id = owner_id(7);
        let low: HashMap<String, f32> = [("sprint".to_owned(), -1.0)].into();
        let high: HashMap<String, f32> = [("sprint".to_owned(), 1.0)].into();
        let run = |state: &mut ObjectSweetenerState, functions: &HashMap<String, f32>, has_emitter: bool| object_sweetener_posts(state, [SweetenerOwner { id, rows: &planned, functions, has_emitter }]);
        // Alive: the rise crosses, nothing posts, and the history moved
        // (a second rise needs a new fall first).
        let mut state = ObjectSweetenerState::default();
        assert!(run(&mut state, &low, true).is_empty());
        assert!(run(&mut state, &high, true).is_empty());
        assert!(run(&mut state, &high, false).is_empty(), "no new crossing");
        // Dead (no emitter): the impulse posts the pick at the world origin.
        let mut state = ObjectSweetenerState::default();
        assert!(run(&mut state, &low, false).is_empty());
        assert_eq!(run(&mut state, &high, false), vec![SweetenerPost { owner: id, row: 1, sound: "sound\\picked".into(), emitter: SweetenerEmitter::ObjectImpulse, world_origin: true, combiner: true }]);
    }

    /// The other types post through the object impulse whatever
    /// `has_emitter` says; a plain sound row on a biped's emitter plays.
    #[test]
    fn post_path_follows_the_emitter_only_for_bipeds() {
        let biped = plan_object_sweeteners(&sprint_rows()[1..], Some(ObjectType::Biped), |_| None);
        assert_eq!(post_path(&biped[0], true), SweetenerEmitter::ObjectEmitter);
        assert_eq!(post_path(&biped[0], false), SweetenerEmitter::ObjectImpulse);
        assert!(biped[0].emitter_post_plays && !biped[0].world_origin && !biped[0].combiner);
        let vehicle = plan_object_sweeteners(&sprint_rows()[1..], Some(ObjectType::Vehicle), |_| None);
        assert_eq!(post_path(&vehicle[0], true), SweetenerEmitter::ObjectImpulse);
    }

    /// The H4 kit's `storm_masterchief`: its two sprint sweeteners
    /// (wwise-routing.md, wwise-producers.md): `equip_storm_sprint_in` on a
    /// fall through 0.2 (mode 0), `equip_storm_sprint_out` on a rise
    /// through 0 (mode 1), posted on the biped's emitter.
    #[test]
    #[ignore = "reads the H4 editing kit (BLAM_TEST_H4EK)"]
    fn kit_h4_storm_masterchief_sprint_sweeteners() {
        use std::sync::Arc;

        use crate::sound::looping_sound_manager::SoundLookup;
        use crate::sound::sound_scene::{ObjectSceneInput, OwnerLocator, PrepareOptions, SceneInput, prepare_sound_scene};
        use crate::tag_files::BackendTags;
        use crate::tag_files::test_kits::{definitions_root, kit_source};
        let Some(source) = kit_source(GameId::Halo4) else { return };
        let tags = BackendTags::new(Arc::new(source), GameId::Halo4, &definitions_root());
        let path = "objects\\characters\\storm_masterchief\\storm_masterchief";
        if !tags.tags().join(format!("{}.biped", path.replace('\\', "/"))).is_file() {
            eprintln!("skip: {path} is not in the H4 kit");
            return;
        }
        let input = ObjectSceneInput { group: "biped", path, loaded: None, variant: None, animation_graph: None, held_weapons: [None, None] };
        let plan = prepare_sound_scene(&tags, SceneInput::Object(input), &PrepareOptions::default()).expect("H4 has a sound engine").plan;
        let rows = plan.object_sweeteners.get(&OwnerLocator::Standalone { path: path.to_owned() }).expect("the biped plans its Sound Sweeteners");
        let find = |name: &str| rows.iter().find(|r| r.sound.to_ascii_lowercase().ends_with(name)).unwrap_or_else(|| panic!("{name}"));
        let sprint_in = find("equip_storm_sprint_in");
        assert_eq!((sprint_in.mode, sprint_in.switch_point, sprint_in.emitter), (SweetenerMode::Decreasing, 0.2, SweetenerEmitter::ObjectEmitter));
        let sprint_out = find("equip_storm_sprint_out");
        assert_eq!((sprint_out.mode, sprint_out.switch_point), (SweetenerMode::Increasing, 0.0));
        assert!(plan.sound(&sprint_in.sound).is_some() && plan.sound(&sprint_out.sound).is_some(), "both sounds are in the plan");
    }
}
