//! Halo 2's range rules around the per-update sound walks that are not the
//! loop controller's own: the object-record gate of the looping-sound
//! record walk, and the per-sound update's inaudible fade as it applies to
//! one-shots. The world ([`crate::sound::sound_world::SoundWorld`]) calls
//! these with what it knows of its owners and voices.
//!
//! # 1. The record walk's "connected to the map" gate
//!
//! `halo2_tag_test` `0x451950` (the per-update walk of the looping-sound
//! records, `game_sound.cpp`) skips an **object record** (record type 1,
//! byte `+3`) whose object fails `0x870390` before it tests the object's
//! cluster (`0x86F580`, the audible-cluster bit vector `0x44F550` builds)
//! and before the range refresh `0x457FB0`. Other record types (2, 3:
//! impact and effect records) go straight to `0x457FB0` without either
//! gate.
//!
//! `0x870390` is `object_is_connected_to_map`: the assert that follows its
//! call at `0x8EC18A` is `"object_is_connected_to_map(object_index)"`
//! (string `0xD5FE18`, `0x8EC1A2`). It takes the object's **ultimate
//! parent** (`0x86FB50` walks the parent index at object `+20` to `NONE`)
//! and tests bit `0x40` of that root's object header flags word (header
//! `+2`, `0x4A24F0` returns the header as `__int16*`, `[1] & 0x40`): bit 6,
//! `_object_header_connected_to_map_bit` (Ares `objects.h`
//! `e_object_header_flags`: active, awake, requires motion, post update,
//! being deleted, do not update, **connected to map**, child; H2 asserts
//! the same name, `"TEST_BIT(object_header->flags,
//! _object_header_connected_to_map_bit)"` at `0x86E709`, `0x8780FB`, and
//! its negation at `0x8734B0`).
//!
//! What sets and clears it (Ares `objects.cpp`, the same assert strings in
//! H2): `object_reconnect_to_map` sets it for every **root** object that is
//! not in limbo, whether or not its location is inside a cluster (outside
//! the map it only sets `_object_outside_of_map_bit`); it is cleared by
//! `object_disconnect_from_map`, called when the object is attached to a
//! parent (a child carries `_object_header_child_bit` instead), put in
//! limbo (`object_set_in_limbo`), deleted, or while the structure BSP is
//! switched (`objects_disconnect_from_structure_bsp`, reconnected after).
//!
//! In the preview no object is put in limbo and no BSP switch is in
//! progress, so the bit is set for every root that is in the world; an
//! object attached to another is decided by its root. The gate
//! therefore closes only for an owner whose root object is not in the world
//! ([`object_connected_to_map`]). Limbo (a picked-up weapon, a unit's
//! stowed inventory) and BSP switches need the game's simulation, which
//! the preview does not run; they are not modelled.
//!
//! The not-connected skip leaves the record's refresh flag (`+4` bit
//! `0x100`) alone, where the cluster skip clears it; either way
//! `0x457FB0` is not called, so the loop is not refreshed and is deleted on
//! the next game update (`0x4F2830`), as the cluster gate's skip.
//!
//! # 2. The inaudible fade of one-shots
//!
//! The per-sound update `0x42D6A0` visits every playing sound, not only a
//! loop's: when no listener qualifies (`0x433370`: the nearest listener at
//! least the inner silence distance away, `0x4E8030`, and within the
//! maximum, the source's override when set else `0x4E78C0`, and through
//! the cluster test `0x4F0AE0`) it starts a fade out (`0x432530`, fade mode
//! 0 = linear, 2.0 s) and sets sound flag `0x4`; when one qualifies again
//! it fades back in over 0.5 s and clears the flag. Halo 3 does the same
//! for every sound (Ares `sound_manager.cpp:3404–3423`,
//! `_sound_fade_out_inaudible`, `_sound_fade_in_audible_again`). The tested
//! one-shots are [`one_shot_fade_tested`].
//!
//! The channel walk `0x4342C0` stops a fading-out sound (`0x4326E0` reason
//! 4) once `sound +32 + fade dB ≤ −64` (Ares: `fade_db +
//! sound->source.gain_db <= k_minimum_sound_gain_db` while
//! `sound_is_fading_out`). The fade value (`0x42E1B0`) runs between 0 dB
//! and −64 dB (`0xBA6C10` = 0.0, `0xBA6C14` = −64.0) at
//! `u = (now − T) / (D + 1)`; fade mode 0 is `0x4E2630` case 1, a straight
//! line in **amplitude** between the two levels, converted back to dB
//! (`0x4E2870`). `sound +32` is the sound's **source gain**: sound
//! creation (`0x42F9E0` → `0x42FBA0`) copies the request's source into the
//! sound from `+24`, so `+32` is the source's `+8` (Ares
//! `sound->source.gain_db`), which the producer sets (`0x457C20`: 0; a
//! loop's track and detail sounds, `0x4F2010` and `0x4F1440`, copy the
//! loop's source, whose gain `0x44FBC0` sets to 0 for an object's,
//! impact's or effect's record and to a type-0 (unattached) record's
//! `+24`, which its only creator `0x44F8D0` sets to 0; the detail copy
//! `0x4F1440` adds no gain to it). The random gain draw, the definition's additional gain and a
//! track's gain go to `+156` instead (`0x42FBA0`, `0x4F2010`), and the
//! permutation's gain is not stored in the sound at creation. So the stop
//! point depends on the source gain `g`
//! ([`inaudible_floor_offset_ms`]): `g = 0` stops at the fade's end, a
//! negative gain earlier, `g ≤ −64` at once, and a positive gain never
//! (the fade holds at −64 dB and `g − 64 > −64`).
//!
//! # 3. Effect and impact records: the range gate alone
//!
//! `0x451950` sends every record whose type (byte `+3`) is not 1 straight
//! to `0x457FB0` (its `!= 1 → LABEL_24` branch): an **effect** record
//! (type 3, created by `0x44F760` from `0x518970`, the effect's `looping
//! sound`, `effects.cpp:1343`; it writes `+2..+5` = `03 03 01 01`, the
//! effect datum at `+24`) and an **impact** record (type 2, `0x4548D0`
//! from `0x5260C0`, `impacts.cpp`) take neither the connected-to-map
//! gate nor the cluster gate. `0x457FB0` then range-tests them as it does
//! an object record: the test is armed for record types 1–3 whose
//! definition is not `fake spatialization with distance` (definition `+16`
//! bit `0x40`), and is skipped when the source is invalid (source flag
//! `0x2`). The source comes from `0x44FBC0`:
//!
//! - **Effect** (type 3): `0x518EC0(record +24, …)` gives the position of
//!   the effect's location that the definition's `+52` names (the
//!   `looping sound`'s location; `0x516C50` → `0x516730`, the location's
//!   matrix position). When that location does not resolve (`0x518EC0`
//!   returns 0) or the record's flag `+4` bit `0x2` is set, the source is
//!   flagged invalid (`0x2`) and the range test is **skipped** (the record
//!   is refreshed). The source override maximum (source flag `0x8`) is
//!   only written for an object record whose object is sound scenery
//!   (`0x44FBC0`'s type-1 path, object type 10), so an effect record is
//!   always tested against its definition's runtime maximum (`lsnd +32`).
//! - **Impact** (type 2): `0x526C40` on the impact datum. The preview runs
//!   no physics contacts, so it makes no impact records.
//!
//! A listener qualifies when `maximum² ≥ |listener − source|²` (the point,
//! not a volume: `0x457FB0` compares the squared distance from the
//! source's `+12` position). No listener → the record's refresh flag
//! (`+4` bit `0x100`) is cleared and its sound-manager loop is not
//! refreshed, so `0x4F2830` deletes the loop on the next game update. The
//! **record** is untouched (it lives as long as the effect does), and its
//! state byte `+2` keeps what the last refresh wrote. The record's return
//! is decided by that byte, the same for every record type (`0x457FB0`'s
//! active path, then `0x4F3B30`):
//!
//! - `0x457FB0` passes `0x4F3B30` refresh state 1 (continue) when `+2 ≤
//!   1` (or a cinematic forces it for a vehicle, §4), else 0 (start), and writes that state back to `+2` (3 when
//!   `0x4F3B30` reports a `fake impulse sound` loop). `+2` is 0 or 1 once
//!   a refresh has run the loop; a refresh while the record's scale is
//!   inactive sets it to 3 (or, through the stop refresh, state 2, to 2).
//! - `0x4F3B30`, when no loop of the record's identifier exists, creates
//!   one for states 0 and 1 (`0x4F1E30`; states above 1 return without
//!   creating). Each track's `in` is played only under state 0
//!   (`!refresh_state && track +32 != NONE`); under state 1 the track's
//!   loop sound starts with the 0.5 s fade-in (`0x432530(1, 2, 0.5)`), the
//!   loop command. The `in` test does not depend on the loop being new:
//!   a state-0 refresh that **finds** a loop plays each track's `in` on
//!   it too (unless the record's flag `0x10` turns the start into the
//!   loop command), so each record that start-refreshes a running
//!   `combine all 3d playback` loop adds an `in`
//!   (`sound_combined_halo2`, `SoundWorld::h2_replay_shared_in`).
//! - A new record starts at `+2` = 3: an attachment's (`0x44F8D0`), an
//!   effect's (`0x44F760`), and so their peers' (`0x455790` copies bytes
//!   2–31 at creation).
//!
//! So a record whose loop was running returns under the loop command (no
//! `in`), and one that never ran (still 3) starts normally, with `in`.
//! The byte is followed per record by [`step_record`] (§4). The remastered peer
//! record (`0x455790` copies bytes 2–31: same type, same effect datum)
//! is tested on its own definition's maximum and `fake spatialization`.
//! [`effect_record_in_range`].
//!
//! # 4. The record's state byte, update by update
//!
//! `0x457FB0` (`halo2_tag_test`, read whole for this section) per call, with
//! the record's activity first: when the record's flag `+4` bit `0x1` is
//! set the activity is fixed (`active = !(+4 & 0x2)`), else it is
//! `object_get_function_value(object, +28 function, &scale)`'s active
//! result. Flag `+4` bit `0x100` is the record's "refreshed" flag
//! ([`H2RecordState::refreshed`]).
//!
//! - **Inactive**: `+2 == 3` → nothing. Else `0x100` clear → `+2 = 3`.
//!   Else the range test (the same test as below); failed → `0x100`
//!   cleared, `+2` kept; passed → the stop refresh (`0x4F3B30` state 2),
//!   `+2 = 2` when it returns 0, 3 when it returns nonzero, `0x100` set.
//! - **Active**: the range test; failed → `0x100` cleared, `+2` kept.
//!   Passed → refresh state `s = 1` (continue) when `+2 ≤ 1` **or** the
//!   force-continue test holds, else `s = 0` (start); `+2 = s`; `+2 = 3`
//!   when `0x4F3B30` returns nonzero (it asserts the definition is
//!   `not a loop`, `_looping_sound_fake_impulse_sound_bit`); `0x100` set.
//!
//! The walk's gates before `0x457FB0` (§1): the connected-to-map skip
//! touches neither `+2` nor `0x100`; the cluster skip clears `0x100`. A
//! new record: `0x44F8D0` (an object's attachment) writes `+2 = 3`, `+4 =
//! 0x100` (activity from the attachment's function); `0x44F760` (an
//! effect's) writes `+2..+5 = 03 03 01 01`, so `+4 = 0x0101`: fixed
//! activity, active. `0x455790` (the remastered peer) copies bytes 2–31 of
//! the original **as they stand when it is called** (it is called right
//! after each creator, so a peer starts at 3 with its original).
//!
//! So a record that ran (`+2` 0 or 1) and then goes inactive is left at 2
//! or 3 and its next active refresh is a **start** (`in` played): an
//! inactive refresh with `0x100` clear (after a range failure or a cluster
//! skip) sets 3 at once; with `0x100` set it takes the stop refresh (2 or
//! 3) when in range, or clears `0x100` (and sets 3 the update after) when
//! not. Only an active, in-range refresh moves `+2` back to 0/1.
//!
//! **Force continue.** The `s = 1` override is `0x4D3B00() && record type
//! == 1 && the object's type (object header `+3`) == 1`. `0x4D3B00` reads
//! byte `+10` of the `"cinematic globals"` block (`0x4D3B50` allocates
//! it, `cinematics.cpp:208`); `0x4D4690` (the cinematic start: it shows
//! `/showCinematicSkipButton`) sets it to 1 and `0x4D3A70` / `0x4D4A00`
//! clear it: it is `cinematic_in_progress`. Object type 1 is a vehicle
//! (H2 `e_object_type`: biped 0, vehicle 1, …, sound scenery 10, the type
//! `0x44FBC0` tests for the source override). So during a cinematic a
//! vehicle's attachment loops always continue (no `in`). The preview runs
//! no cinematic ([`PREVIEW_CINEMATIC_IN_PROGRESS`]), so the override never
//! holds there; [`force_continue`] keeps the rule.
//!
//! **The stop refresh** (`0x4F3B30` with refresh state 2, read whole for
//! this; Ares `sound_refresh_looping`, `looping_sound_manager.cpp:617`,
//! is the same function in Halo 3). The loop datum (`lp_11`, keyed as in
//! §3: the definition for a `combine all 3d playback` loop with a 3D
//! source, else the record) has `+80` its loop flags (bit `0x8`: ordered
//! permutations finished), `+81` its **component sound count**, `+82` its
//! last refresh state and `+83` the flip-flop (Ares `looping_sound_datum`
//! `+0x5C..+0x5F`, the same four bytes):
//!
//! - No loop of the identifier: states above 1 create nothing, return 1.
//!   The sound system off (`0x4309C0`): return 1 for state 2.
//! - `(state == 2 || ordered permutations finished) && component count ==
//!   0`: the loop is deleted at once (`0x4F71F0`, `0x4A23D0`), return 1.
//! - Otherwise each track takes the stop unless the loop's last refresh
//!   state is already 2 (a repeated stop refresh changes nothing): with a
//!   nonzero forced-stop time (`0x4F1AD0(5, time)`), else the
//!   definition's stop: the track's `out` (`stop`, or `alternate stop`
//!   in the alternate state) queued after the playing sound, which is
//!   marked a stopping track (sound `+2 = 3`), or, with `fade out at
//!   stop`, the playing sound faded out over the track's fade-out duration
//!   (`0x4F1AD0(6, duration)`) with `out` played as an impulse beside it.
//!   Then the loop's last refresh state is set to 2 and the function
//!   returns 0.
//! - `0x457FB0` passes the forced-stop time from the record's flags:
//!   `+4` bit `0x4` the sound mix's fixed fade-out (sound globals `+60` →
//!   `snmx +84`, else 4.0 s), bit `0x8` 0.01 s, else 0. An attachment's
//!   record is created with `+4 = 0x100` (`0x44F8D0`), so it stops with
//!   its definition's stop.
//!
//! So a running loop whose record goes inactive while in range is stopped
//! by its definition (the preview's normal stop), and the record's `+2`
//! is 2 while the loop still has sounds (return 0) and 3 once it has none
//! (the stop refresh repeated each update deletes it, return 1): either
//! way the next active refresh is a start, with `in` ([`step_record`]'s
//! `loop_live`). Reach's emitter walk (`reach_tag_test` `0x1401fb550`)
//! has the same inactive branch: `+2 == 3` nothing, refreshed flag `+4`
//! bit `0x200` clear → `+2 = 3`, the range test failed → `0x200`
//! cleared, else the stop refresh `0x140273020(…, 2, …, force time)` with
//! the same forced-stop time choice (`+4` bit `0x4` the sound mix's `+120`,
//! else 4.0; bit `0x8` 0.01; else 0), `+2 = 2` on a zero return, else 3.
//! Halo 3 (Ares `update_potentially_audible_looping_sound`,
//! `game_sound.cpp:4146`, the stop at `:4296–4325`) and ODST
//! (`0x1404BBE70`): an inactive loop that was audible last frame and is
//! not already inactive takes `sound_refresh_looping(…,
//! _looping_sound_refresh_stop, …, fadeout_time)` (0 for an attachment),
//! state `deactivating` (not in `k_game_looping_sound_active_flags`), so
//! its next active refresh is a start too.
//!
//! **Not modelled.** Under states 0/1, `0x4F3B30`'s nonzero return needs a
//! `not a loop` definition's played-out impulse (`+2 = 3`, flag `0x2`,
//! and for a fixed-activity record its deletion at `0x44F9A0`), which the
//! preview's loop controller does not report.

use crate::objects::object_placement::ObjectIndex;
use crate::sound::sound_scene::SourceOwner;

/// A Halo 2 looping-sound record's state byte `+2` and its refreshed flag
/// (`+4` bit `0x100`), as `0x457FB0` reads and writes them (module doc,
/// §3–§4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H2RecordState {
    /// `+2`: 0 start and 1 continue (the last refresh state passed), 2 the
    /// stop refresh, 3 not running (new, or gone inactive).
    pub state: u8,
    /// `+4 & 0x100`: the last walk refreshed the record.
    pub refreshed: bool,
}

impl H2RecordState {
    /// A new record: `0x44F8D0` / `0x44F760` write `+2 = 3` with `0x100`
    /// set; a peer made with it copies the same (`0x455790`).
    pub const NEW: Self = Self { state: 3, refreshed: true };

    /// Whether the record's next active, in-range refresh is a continue
    /// (`+2 ≤ 1`: no `in`) rather than a start.
    pub fn continues(self) -> bool {
        self.state <= 1
    }
}

/// What the record walk `0x451950` did with a record before `0x457FB0`
/// (module doc, §1 and §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H2RecordGate {
    /// The object record's root is not connected to the map (`0x870390`):
    /// skipped, nothing written.
    NotConnected,
    /// The object's cluster is not audible (`0x86F580` against
    /// `0x44F550`'s set): skipped, `0x100` cleared.
    ClusterSkipped,
    /// `0x457FB0` ran; `in_range`: its range test passed or was not armed
    /// (`fake spatialization with distance`, an invalid source).
    Tested { in_range: bool },
}

/// The refresh `0x457FB0` passed `0x4F3B30`, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H2Refresh {
    /// No refresh (a gate or the range test skipped it, or the record is
    /// inactive and not running).
    None,
    /// State 0: the tracks' `in` is played when the loop is created.
    Start,
    /// State 1: the loop command (no `in`, the body fades in over 0.5 s).
    Continue,
    /// State 2: the stop refresh.
    Stop,
}

/// The preview runs no cinematic: `0x4D3B00` (`cinematic_in_progress`,
/// module doc §4) is false.
pub const PREVIEW_CINEMATIC_IN_PROGRESS: bool = false;

/// `0x457FB0`'s force-continue test: a cinematic in progress
/// (`0x4D3B00`), an object record (type 1) and the object a vehicle
/// (object type 1). Module doc, §4.
pub fn force_continue(cinematic_in_progress: bool, object_record: bool, object_is_vehicle: bool) -> bool {
    cinematic_in_progress && object_record && object_is_vehicle
}

/// One game update of the record walk on a record (`0x451950` → `0x457FB0`,
/// module doc §4): updates `s` and returns the refresh passed to
/// `0x4F3B30`. `active`: the record's activity this update; `force`:
/// [`force_continue`]; `loop_live`: a loop of the record's identifier
/// exists and still has component sounds, which decides the stop
/// refresh's return (`0x4F3B30` state 2: 0 → `+2 = 2`; no loop, or one
/// with no sounds left, which it deletes → nonzero → `+2 = 3`; module doc
/// §4, "The stop refresh").
pub fn step_record(s: &mut H2RecordState, gate: H2RecordGate, active: bool, force: bool, loop_live: bool) -> H2Refresh {
    let in_range = match gate {
        H2RecordGate::NotConnected => return H2Refresh::None,
        H2RecordGate::ClusterSkipped => {
            s.refreshed = false;
            return H2Refresh::None;
        }
        H2RecordGate::Tested { in_range } => in_range,
    };
    if !active {
        if s.state == 3 {
            return H2Refresh::None;
        }
        if !s.refreshed {
            s.state = 3;
            return H2Refresh::None;
        }
        if !in_range {
            s.refreshed = false;
            return H2Refresh::None;
        }
        // `0x4F3B30` state 2: 0 (the loop lives and takes the stop) →
        // `+2 = 2`; nonzero (no loop, or one with no component sounds,
        // deleted) → `+2 = 3`. `0x100` set either way (module doc §4).
        s.state = if loop_live { 2 } else { 3 };
        s.refreshed = true;
        return H2Refresh::Stop;
    }
    if !in_range {
        s.refreshed = false;
        return H2Refresh::None;
    }
    let continuing = force || s.continues();
    s.state = u8::from(continuing);
    s.refreshed = true;
    if continuing { H2Refresh::Continue } else { H2Refresh::Start }
}

/// The level the inaudible fade runs to and the stop threshold, dB
/// (`0xBA6C14` = −64.0; `0x4342C0`'s `> −64.0`; Ares
/// `k_minimum_sound_gain_db`).
pub const H2_MINIMUM_SOUND_GAIN_DB: f32 = -64.0;

/// Halo 2 `0x870390` (`object_is_connected_to_map`) for `owner`, as the
/// preview can know it (see the module doc, §1): the test is of the owner's
/// root object ([`root_of`]), which is connected while it is in the world
/// (`root_present`; a root that makes no sound is no owner and is in the
/// world all the same). `parent` gives the object an object is attached to.
/// An owner that is not an object (a placed effect) has no object record and
/// is not gated (`0x451950` tests record type 1 only).
pub fn object_connected_to_map(owner: SourceOwner, parent: impl Fn(ObjectIndex) -> Option<ObjectIndex>, root_present: impl Fn(SourceOwner) -> bool) -> bool {
    match owner {
        SourceOwner::PlacedEffect(_) => true,
        SourceOwner::Object(object) => root_present(SourceOwner::Object(root_of(object, parent))),
    }
}

/// How many links [`root_of`] follows: more than any object tree has, so a
/// chain that closes on itself ends.
const PARENT_LINKS: usize = 16;

/// The ultimate parent of `object` (`0x86FB50`), itself when it is attached
/// to nothing.
fn root_of(object: ObjectIndex, parent: impl Fn(ObjectIndex) -> Option<ObjectIndex>) -> ObjectIndex {
    let mut root = object;
    for _ in 0..PARENT_LINKS {
        let Some(above) = parent(root) else { break };
        root = above;
    }
    root
}

/// What the inaudible-fade walk needs of a one-shot voice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OneShotVoice {
    /// It is playing (the session reported its first piece started). A
    /// request still waiting on its travel delay or its recording is not a
    /// playing sound yet.
    pub started: bool,
    /// The world already stopped it (its `Cancel` is sent).
    pub retired: bool,
    /// It plays at a position (its class is not played without position).
    pub positional: bool,
    /// It is the first-person view's own object's (listener-relative).
    pub first_person: bool,
}

/// Whether the inaudible fade tests one-shot `v`: a playing, positional
/// sound that is not the first-person view's own (`0x42D6A0` visits every
/// playing sound; a first-person or non-positional sound takes
/// `0x433370`'s non-3D branch, which has a listener whenever the inner
/// silence distance is not above 0.001, and is left alone here).
pub fn one_shot_fade_tested(v: &OneShotVoice) -> bool {
    v.started && !v.retired && v.positional && !v.first_person
}

/// `0x433370`'s 3D test of one listener: `distance` from the source (`None`
/// out of reach), the inner silence `minimum` (`0x4E8030`; Halo 3 0), the
/// `maximum` (the source's override, else `0x4E78C0`), and whether the
/// cluster test failed (`0x4F0AE0`). The listener qualifies when
/// `minimum² ≤ d² ≤ maximum²` and the cluster test passes.
pub fn listener_qualifies(distance: Option<f32>, minimum: f32, maximum: f32, cluster_occluded: bool) -> bool {
    let Some(d) = distance else { return false };
    let d2 = d * d;
    d2 >= minimum * minimum && d2 <= maximum * maximum && !cluster_occluded
}

/// `0x457FB0`'s range gate on an effect (or impact) record (module doc,
/// §3): `true` when the record is refreshed. The test is skipped (the
/// record refreshes) when its definition is `fake_spatialization_with_distance`
/// or its source is invalid (`!source_valid`: the effect's location does
/// not resolve, `0x518EC0` → source flag `0x2`); otherwise the listener
/// must be within `maximum` (the definition's runtime maximum, `lsnd +32`:
/// an effect record has no source override) of the `source` point.
pub fn effect_record_in_range(fake_spatialization_with_distance: bool, source_valid: bool, source: [f32; 3], listener: [f32; 3], maximum: f32) -> bool {
    if fake_spatialization_with_distance || !source_valid {
        return true;
    }
    let d = [listener[0] - source[0], listener[1] - source[1], listener[2] - source[2]];
    maximum * maximum >= d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// When, after the inaudible fade-out starts, the channel walk stops a
/// sound whose source gain (`sound +32`, module doc §2) is `gain_db`
/// (`0x4342C0`: `gain + fade ≤ −64` while fading out), milliseconds;
/// `None` when it never does (a positive gain).
///
/// The fade (`0x42E1B0`, fade mode 0 → `0x4E2630` case 1) is a straight
/// line in amplitude from 0 dB (1) to −64 dB (`f`) over `D + 1` ms,
/// `D` = 2,000 ([`INAUDIBLE_FADE_OUT_MS`]): `a(u) = 1 − (1 − f)·u`. The
/// stop is the first `u` with `a(u) ≤ f·10^(−g/20)`.
pub fn inaudible_floor_offset_ms(gain_db: f32) -> Option<f32> {
    let span_ms = INAUDIBLE_FADE_OUT_MS + 1.0;
    if !gain_db.is_finite() || gain_db <= H2_MINIMUM_SOUND_GAIN_DB {
        return Some(0.0);
    }
    if gain_db > 0.0 {
        return None;
    }
    let floor = db_to_amplitude(H2_MINIMUM_SOUND_GAIN_DB);
    let threshold = floor * db_to_amplitude(-gain_db);
    if threshold >= 1.0 {
        return Some(0.0);
    }
    let u = ((1.0 - threshold) / (1.0 - floor)).clamp(0.0, 1.0);
    Some(u * span_ms)
}

/// The inaudible fade-out time, milliseconds (`0x42D6A0`: 2.0 s; Ares
/// `sound_inaudible_fade_out_time`).
pub const INAUDIBLE_FADE_OUT_MS: f32 = 2000.0;

fn db_to_amplitude(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(index: u32) -> SourceOwner {
        SourceOwner::Object(ObjectIndex(index))
    }

    /// 5 hangs on 4, 4 on 3; every other object is a root.
    fn parent(object: ObjectIndex) -> Option<ObjectIndex> {
        matches!(object.0, 4 | 5).then(|| ObjectIndex(object.0 - 1))
    }

    #[test]
    fn a_present_root_is_connected_to_the_map() {
        assert!(object_connected_to_map(object(3), parent, |r| r == object(3)));
    }

    #[test]
    fn a_child_is_decided_by_its_ultimate_parent() {
        assert!(object_connected_to_map(object(5), parent, |r| r == object(3)));
        assert!(!object_connected_to_map(object(5), parent, |r| r == object(4)));
    }

    #[test]
    fn an_absent_root_is_not_connected() {
        assert!(!object_connected_to_map(object(3), parent, |_| false));
    }

    #[test]
    fn a_placed_effect_has_no_object_record_and_is_not_gated() {
        assert!(object_connected_to_map(SourceOwner::PlacedEffect(0), parent, |_| false));
    }

    #[test]
    fn a_chain_that_closes_on_itself_ends() {
        let closed = |object: ObjectIndex| Some(ObjectIndex(1 - object.0));
        assert!(root_of(ObjectIndex(0), closed).0 <= 1);
    }

    #[test]
    fn only_playing_positional_third_person_one_shots_are_tested() {
        let base = OneShotVoice { started: true, retired: false, positional: true, first_person: false };
        assert!(one_shot_fade_tested(&base));
        assert!(!one_shot_fade_tested(&OneShotVoice { started: false, ..base }));
        assert!(!one_shot_fade_tested(&OneShotVoice { retired: true, ..base }));
        assert!(!one_shot_fade_tested(&OneShotVoice { positional: false, ..base }));
        assert!(!one_shot_fade_tested(&OneShotVoice { first_person: true, ..base }));
    }

    #[test]
    fn a_listener_qualifies_between_the_inner_silence_distance_and_the_maximum() {
        assert!(listener_qualifies(Some(5.0), 1.0, 10.0, false));
        assert!(listener_qualifies(Some(10.0), 1.0, 10.0, false));
        assert!(!listener_qualifies(Some(10.5), 1.0, 10.0, false));
        assert!(!listener_qualifies(Some(0.5), 1.0, 10.0, false));
        assert!(!listener_qualifies(Some(5.0), 1.0, 10.0, true));
        assert!(!listener_qualifies(None, 0.0, 10.0, false));
    }

    #[test]
    fn unity_gain_stops_at_the_end_of_the_fade() {
        let at = inaudible_floor_offset_ms(0.0).unwrap();
        assert!((at - (INAUDIBLE_FADE_OUT_MS + 1.0)).abs() < 0.01, "{at}");
    }

    #[test]
    fn a_quieter_sound_reaches_the_floor_earlier() {
        // −6 dB: threshold a = f·10^(6/20) ≈ 0.001259; u = (1 − a)/(1 − f).
        let f = 10f32.powf(-64.0 / 20.0);
        let a = f * 10f32.powf(6.0 / 20.0);
        let expected = (1.0 - a) / (1.0 - f) * (INAUDIBLE_FADE_OUT_MS + 1.0);
        let at = inaudible_floor_offset_ms(-6.0).unwrap();
        assert!((at - expected).abs() < 0.01, "{at} vs {expected}");
        assert!(at < INAUDIBLE_FADE_OUT_MS + 1.0);
    }

    #[test]
    fn a_sound_at_or_below_the_floor_stops_at_once() {
        assert_eq!(inaudible_floor_offset_ms(-64.0), Some(0.0));
        assert_eq!(inaudible_floor_offset_ms(-80.0), Some(0.0));
    }

    #[test]
    fn a_source_gain_of_zero_the_loops_and_most_one_shots_stops_at_the_fade_end() {
        // `0x44FBC0` gives an object's loop record a source gain of 0 and
        // `0x457C20` a one-shot's: both stop when the fade ends, whatever
        // their permutation or track gain (those are not `sound +32`).
        assert_eq!(inaudible_floor_offset_ms(0.0), Some(INAUDIBLE_FADE_OUT_MS + 1.0));
    }

    #[test]
    fn a_louder_than_unity_sound_never_reaches_the_floor() {
        assert_eq!(inaudible_floor_offset_ms(3.0), None);
    }

    /// `0x457FB0` on an effect record: the listener within the
    /// definition's maximum of the location's point (inclusive) refreshes
    /// it; beyond, it is skipped.
    #[test]
    fn an_effect_record_is_refreshed_only_with_a_listener_within_its_maximum() {
        assert!(effect_record_in_range(false, true, [0.0; 3], [30.0, 0.0, 0.0], 30.0), "at the maximum");
        assert!(effect_record_in_range(false, true, [10.0, 0.0, 0.0], [0.0, 20.0, 0.0], 30.0));
        assert!(!effect_record_in_range(false, true, [0.0; 3], [30.5, 0.0, 0.0], 30.0), "past the maximum");
    }

    /// The test is not armed for a `fake spatialization with distance`
    /// definition (`+16` bit `0x40`), nor for an invalid source (the
    /// effect's location does not resolve: `0x518EC0` → source flag `0x2`).
    #[test]
    fn an_effect_record_with_fake_spatialization_or_an_invalid_source_is_not_range_tested() {
        assert!(effect_record_in_range(true, true, [0.0; 3], [1000.0, 0.0, 0.0], 30.0), "fake spatialization with distance");
        assert!(effect_record_in_range(false, false, [0.0; 3], [1000.0, 0.0, 0.0], 30.0), "invalid source");
    }

    const IN: H2RecordGate = H2RecordGate::Tested { in_range: true };
    const OUT: H2RecordGate = H2RecordGate::Tested { in_range: false };

    /// `0x457FB0`: a new record (3) is refreshed as a start, then as a
    /// continue; a range failure keeps `+2`, so its return continues.
    #[test]
    fn a_new_record_starts_then_continues_and_returns_continuing() {
        let mut s = H2RecordState::NEW;
        assert_eq!(step_record(&mut s, IN, true, false, true), H2Refresh::Start);
        assert_eq!(s, H2RecordState { state: 0, refreshed: true });
        assert_eq!(step_record(&mut s, IN, true, false, true), H2Refresh::Continue);
        assert_eq!(step_record(&mut s, OUT, true, false, true), H2Refresh::None);
        assert_eq!(s, H2RecordState { state: 1, refreshed: false });
        assert_eq!(step_record(&mut s, IN, true, false, true), H2Refresh::Continue);
    }

    /// A record that never ran (out of range from its creation) stays at 3
    /// and starts, with `in`, when a listener arrives.
    #[test]
    fn a_record_never_refreshed_starts_on_arrival() {
        let mut s = H2RecordState::NEW;
        for _ in 0..3 {
            assert_eq!(step_record(&mut s, OUT, true, false, true), H2Refresh::None);
        }
        assert_eq!(s.state, 3);
        assert_eq!(step_record(&mut s, IN, true, false, true), H2Refresh::Start);
    }

    /// The gap this byte closes: a record that ran, went out of range
    /// (`0x100` cleared) and went inactive there is set to 3, so its
    /// return is a start (`in` played), not a continue.
    #[test]
    fn a_record_that_went_inactive_out_of_range_returns_as_a_start() {
        let mut s = H2RecordState::NEW;
        step_record(&mut s, IN, true, false, true);
        step_record(&mut s, OUT, true, false, true);
        assert!(s.continues());
        assert_eq!(step_record(&mut s, OUT, false, false, true), H2Refresh::None);
        assert_eq!(s.state, 3, "inactive with 0x100 clear: +2 = 3");
        assert_eq!(step_record(&mut s, IN, true, false, true), H2Refresh::Start);
    }

    /// Inactive in range with `0x100` set: the stop refresh (state 2);
    /// the next active refresh starts. Inactive out of range with `0x100`
    /// set: `0x100` cleared, `+2` kept for one update, then 3.
    #[test]
    fn an_inactive_record_takes_the_stop_refresh_or_falls_to_three() {
        let mut s = H2RecordState::NEW;
        step_record(&mut s, IN, true, false, true);
        assert_eq!(step_record(&mut s, IN, false, false, true), H2Refresh::Stop);
        assert_eq!(s, H2RecordState { state: 2, refreshed: true });
        assert_eq!(step_record(&mut s, IN, true, false, true), H2Refresh::Start);

        let mut s = H2RecordState::NEW;
        step_record(&mut s, IN, true, false, true);
        assert_eq!(step_record(&mut s, OUT, false, false, true), H2Refresh::None);
        assert_eq!(s, H2RecordState { state: 0, refreshed: false });
        assert_eq!(step_record(&mut s, OUT, false, false, true), H2Refresh::None);
        assert_eq!(s.state, 3);
        // Already 3: nothing more.
        assert_eq!(step_record(&mut s, IN, false, false, true), H2Refresh::None);
        assert_eq!(s.state, 3);
    }

    /// The walk's gates: the connected-to-map skip writes nothing; the
    /// cluster skip clears `0x100`, so an inactive refresh after it sets 3.
    #[test]
    fn the_cluster_skip_clears_the_refreshed_flag_and_the_connected_skip_writes_nothing() {
        let mut s = H2RecordState::NEW;
        step_record(&mut s, IN, true, false, true);
        let before = s;
        assert_eq!(step_record(&mut s, H2RecordGate::NotConnected, false, false, true), H2Refresh::None);
        assert_eq!(s, before);
        assert_eq!(step_record(&mut s, H2RecordGate::ClusterSkipped, true, false, true), H2Refresh::None);
        assert_eq!(s, H2RecordState { state: 0, refreshed: false });
        step_record(&mut s, IN, false, false, true);
        assert_eq!(s.state, 3);
    }

    /// `0x4D3B00` (`cinematic_in_progress`) with a vehicle's object record
    /// forces the continue even for a new record; never in the preview.
    #[test]
    fn force_continue_needs_a_cinematic_an_object_record_and_a_vehicle() {
        assert!(force_continue(true, true, true));
        assert!(!force_continue(true, true, false));
        assert!(!force_continue(true, false, true));
        assert!(!force_continue(PREVIEW_CINEMATIC_IN_PROGRESS, true, true));
        let mut s = H2RecordState::NEW;
        assert_eq!(step_record(&mut s, IN, true, true, true), H2Refresh::Continue);
        assert_eq!(s.state, 1);
    }

    /// `0x4F3B30` state 2 on a running loop: it lives (its `out` or fade
    /// still playing) → 0 → `+2 = 2`, and the stop refresh repeats each
    /// update while the record stays inactive in range; once the loop has
    /// no component sounds the refresh deletes it → nonzero → `+2 = 3`,
    /// after which the inactive record is left alone.
    #[test]
    fn the_stop_refresh_holds_two_while_the_loop_plays_out_then_three() {
        let mut s = H2RecordState::NEW;
        step_record(&mut s, IN, true, false, true);
        assert_eq!(step_record(&mut s, IN, false, false, true), H2Refresh::Stop);
        assert_eq!(s, H2RecordState { state: 2, refreshed: true });
        assert_eq!(step_record(&mut s, IN, false, false, true), H2Refresh::Stop, "repeated while inactive in range");
        assert_eq!(s.state, 2);
        assert_eq!(step_record(&mut s, IN, false, false, false), H2Refresh::Stop, "the last stop deletes the drained loop");
        assert_eq!(s, H2RecordState { state: 3, refreshed: true });
        assert_eq!(step_record(&mut s, IN, false, false, false), H2Refresh::None);
        assert_eq!(step_record(&mut s, IN, true, false, false), H2Refresh::Start, "its return plays `in`");
    }

    /// `0x4F3B30` state 2 with no loop of the identifier (states above 1
    /// create none) returns 1: the record goes straight to 3.
    #[test]
    fn a_stop_refresh_with_no_loop_sets_three() {
        let mut s = H2RecordState { state: 1, refreshed: true };
        assert_eq!(step_record(&mut s, IN, false, false, false), H2Refresh::Stop);
        assert_eq!(s, H2RecordState { state: 3, refreshed: true });
    }
}
