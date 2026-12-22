//! Halo 4 / H2AMP: the Wwise game object (emitter) of each looping sound
//! record that does not share its owner's.
//!
//! # The game's rule (traced, `halo4_tag_test`; `halo2a_tag_test` the same)
//!
//! A game looping-sound record (the loop's `+28` is its Wwise game object)
//! is created with `+28 = NONE`. Its byte `+3` is its type and its `+6` the
//! owner's attachment index:
//!
//! - **Object loops** (type 1): H4 message case `0x14` → `0x140206180`
//!   (H2AMP `0x140201DC0`): `+60` the owner object, `+6` the attachment
//!   index (`NONE` for a loop not started by an attachment row).
//! - **Effect loops** (type 3, message 25): created inline in the handler
//!   (H4 `0x140207D40` case `0x19`): `+6 = NONE`, no owner object in the
//!   record's object slot the update reads. Impact loops (type 2, case
//!   `0x18`) the same.
//!
//! The loop's update (H4 `0x140212350`, H2AMP `0x14020E020`) gives it a
//! game object the first time it is audible while `+28` is `NONE`. It
//! reads the owner object only for a type-1 record (`+3 == 1` → `+60`, else
//! `NONE`), then:
//!
//! - **Its own** game object, when that owner is `NONE` or gone, or has no
//!   emitter (object `+604` is 0), or the loop definition is not `combine
//!   all 3d playback` and the loop is an attachment's (`+6` not `NONE`).
//!   So an **effect loop always gets its own** (its owner lookup is
//!   `NONE`), whatever its definition's `combine all 3d playback`. The
//!   emitter is allocated with the loop's position callback (`0x140348980`
//!   / H2AMP `0x140345BC0` → `0x140348690` / `0x1403458D0`):
//!   `RegisterGameObj`, `SetActiveListeners`, and the `player_type` switch
//!   (below); its position is the callback's (the loop's marker on its
//!   owner, child-lifetime.md "Resolve position"), set through
//!   `0x14034B810`. Record flag `0x2000` is cleared.
//! - **The owner's** game object otherwise (`0x140348EB0`), with record flag
//!   `0x2000`: an attachment loop flagged `combine all 3d playback`, and an
//!   object loop with no attachment index on an owner that has an emitter.
//!
//! **Playerness** of a loop's own emitter (H4 `0x140204BC0`, H2AMP
//! `0x140200800`, called with the update's owner and the definition's `Use
//! vehicle parent for playerness`):
//!
//! - With the flag, on an owner that is a vehicle (object type 1): when the
//!   vehicle's parent (object `+36`) is a vehicle too, whether a
//!   player-controlled unit sits in that parent (H4 `0x140F20770`
//!   "isPlayerInVehicle": a seat's unit whose player is not `NONE`);
//!   otherwise **not a player** (the function returns its zeroed result:
//!   a vehicle with no vehicle parent is `non_player` under the flag even
//!   when a player drives it).
//! - Otherwise: a player when some local player's unit is the owner or one
//!   of its parents, or the owner is one of that unit's parents (the vehicle
//!   it rides; `0x140E464D0` walks the `+36` parent chain). A `NONE` owner
//!   (an effect loop) is never a player.
//!
//! What then targets the loop's game object: its start (`in` / `loop`) and
//! stop (`out`) posts, its `looping_scale`, `looping_sound_speed` (H4
//! `0x140212350` case 4) and, for an impact's loop alone,
//! `looping_alternate` (handler case `0x1E`) parameters, and its owner's
//! `Sound RTPCs` rows aimed at the attachment (message 33, handler case
//! `0x21`: `SetRTPCValue` on the record's `+28`, skipped while it is
//! `NONE`; wwise-producers.md: attachment 7's `npc_storm_player_sprint` on
//! emitter 714, the object's `player_sprint_charge` on 712). The aux-send
//! refresh (H4 `0x14034A050`, H2AMP `0x1403471F0`) and the obstruction both
//! run per emitter over the whole emitter pool, so the loop's emitter gets
//! the shared send list and its own obstruction like any other.
//!
//! **Loop parameters** (H4 `0x140212350` case 4, every update while the
//! emitter plays; H2AMP `0x14020E020` the same):
//!
//! - `looping_scale` is sent for **every** record, whatever its type: the
//!   scale `0x1402065F0` computed. An object record's is
//!   `object_get_function_value` (`0x140E43910`) of its scale function,
//!   which returns 1 for no function (string id 0); an effect record's is
//!   `0x140375D30`'s: 1 when its row's `bind scale to event` is `NONE`,
//!   else the effect's scale (effect `+84`; effect-producers.md: "bound rows
//!   used effect scale A; unbound rows used 1").
//! - `looping_sound_speed` only when the loop definition is flagged
//!   `Implicit speed RPTC` (the flag's own name, `#looping_sound_speed`)
//!   **and** the record is an object record (`+3 == 1`): the owner object's
//!   velocity magnitude (object `+136..+144`). An effect loop never gets it.
//!
//! **Release**: deleting the record (H4 `0x140206400`, handler case `0x1B`:
//! an attachment detached or its object deleted) while it holds its own
//! game object stops everything on it (`0x14034C1F0`:
//! `AK::SoundEngine::StopAll` on the game object, no transition, so an
//! `out` post still playing there is cut) and then releases the emitter
//! (`0x14034B6C0`: clears its active bit and its position callback); a
//! shared one stops only its start's playing id (`0x14034C380`:
//! `StopPlayingID(id, 600 / interval, 4)`, 600 ms linear,
//! [`crate::sound::sound_world::WWISE_STOP_PLAYING_ID_MS`]), so whatever
//! else plays on the owner's emitter drains. A loop that stops while its record lives
//! (its gate closed, an effect's stop intent: message 32 sets flag `0x2`)
//! posts its `out` (case 4 → state 5) and, once the emitter's post count is
//! zero (`0x140349AD0`), case 5 decides:
//!
//! - **Reopened first** (the record audible again before or as the `out`
//!   drains): state 2 on the **same** game object (released only when
//!   record flag `0x1000`, a playerness change, is set).
//! - **Gate closed, drained** (an attachment record, flag `0x1` "not
//!   attachment" clear): state 1, the game object released
//!   (`0x14034B6C0(+28, 1, 1)`; H2AMP `0x140348870(+28, 1, 1)`) and
//!   `+28 = NONE`; the record lives, and when
//!   its gate opens again the update allocates a **new** game object
//!   (`RegisterGameObj`, a new `player_type` switch, its parameters sent
//!   fresh).
//! - **Stop intent, drained** (flag `0x2`): state 7 → `0x140206400`, the
//!   record deleted; its StopAll finds nothing left to cut.
//!
//! The "gate" is the record's **activity** (traced 2026-12-17, H2AMP
//! `0x14020E020` and its activity `0x140202230`, read as disassembly:
//! Hex-Rays fails on its frame; H4 `0x140212350` decompiled the same,
//! its `0x1402065F0` not re-read): the update's `v9` is `0x140202230`'s
//! return, the record's function activity (`0x140E429B0` on the
//! record's object and its function at `+64`, for a record without fixed
//! activity; `!(+4 & 2)` with record flag `0x1`), not its audibility, which the update tests apart (states
//! 0–2 return early while inaudible). So a record whose activity drops
//! while its loop plays (state 4) sends `looping_scale`, then takes the
//! stop path above: its track's `out` posts (`0x1402050D0` / H2AMP
//! `0x140200D10`), or, with no `out`, its start is stopped at once
//! (`StopPlayingID` over 600 ms, curve 4, on the owner's game object,
//! `0x14034C380` / H2AMP `0x140349530`; `StopAll`, no transition, on its
//! own, `0x14034C1F0` / `0x1403493A0`); state 5. Inactive at states 0–2 it posts
//! nothing (`if (!v9) return`); active again it posts its start (`in`,
//! else `loop`): at once on the same game object when its `out` has not
//! drained (case 5 → 2), else on a new one (case 5 → 1, then the
//! allocation). The world's `update_wwise_loops` follows this: the
//! attachment gate is the record's activity, a playing loop whose gate
//! closes posts its `out` (or, with none, takes the case-4 stop of its
//! game object) and waits held, and an opened gate posts the start again.
//! The playerness restart and an effect's stop intent take the same
//! case-4 stop (`SoundWorld::stop_wwise_loop`).
//!
//! A released emitter is unregistered by the emitter sweep once its posts
//! have ended and its idle grace ran out, the same rule as an owner's
//! ([`crate::sound::sound_world::WWISE_EMITTER_IDLE_GRACE`];
//! h2amp-completion.md, h2amp-passenger-release.md).
//!
//! **An effect loop's owner deleted**: the object's teardown (H4
//! `0x140E411F0`) walks its attachment entries: an attachment loop (entry
//! type 1) is deleted (`0x140206390` → message 27 → `0x140206400` above), an
//! attached effect (entry type 2) goes to `0x140370D10`, which detaches it
//! (its locations frozen in world space, its object `NONE`) and deletes it
//! only when its runtime flag `0x40000000` is set (`0x14036F930`). An effect
//! deleted or stopped (`0x140375AC0`) walks its two loop slots
//! (`0x140375BE0`) and sends each loop message 32 (`0x140205FD0`): stop
//! intent, never a record delete. So an effect loop is not cut with its
//! owner: it posts its `out` on its own game object and drains, then its
//! record goes (case 7).
//!
//! # What the preview does
//!
//! The world binds an emitter id (an [`OwnerId`] from the world's own slot
//! allocator, so it never collides with an owner's) to `(owner, producer,
//! ordinal, run)` — an attachment's ordinal ([`ATTACHMENT_RUN`]), or an
//! effect run's loop slot and run instance — when that loop first posts
//! its start, and keeps it while the owner has a loop for that key that
//! wants it ([`LoopUse::Live`]). Posts carry the emitter as their role's
//! owner on the way to the session ([`LoopEmitters::route_role`]); the
//! world's own bookkeeping keeps the true role. When the key's loop is held
//! by its closed gate with its `out` drained ([`LoopUse::Held`]) or gone
//! ([`LoopUse::Gone`]) the emitter drains with the owner's rule and is
//! unregistered with [`crate::sound::sound_commands::SoundOp::StopOwner`];
//! a reopened gate binds a new one. When an attachment loop's record is
//! deleted ([`LoopEmitters::delete`]: its owner removed, its attachment
//! replaced) the world cancels every post still live on its emitter, `out`
//! included, and releases it at once. A removed owner's effect loops keep
//! playing where the owner last was (the game detaches the effect: below)
//! until their run ends; then they take the stop-intent path: their `out`
//! posts and drains.
//!
//! **Playerness change** (traced 2026-12-17, H4 `0x140212350` case 4;
//! H2AMP `0x14020E020` case 4 the same): each time a loop's start posts
//! (case 0..2 → 4) the record's flag `0x4000` is set to whether its game
//! object was registered as a player (`0x140349B10`: the game object's
//! `+8` bit `0x2`, which the allocation `0x140348690` sets from its
//! `player_type`: `sub_14034D6D0(+8, 1, player)`, `"-player"` name suffix,
//! `SetSwitch("player_type", "player" / "non_player")`; H2AMP
//! `0x140346CB0`). While the loop plays, case 4 then tests, for an object
//! record (`+3 == 1`) whose owner is a vehicle (`0x1400D81F0` = 1) with
//! flag `0x4000` set, the playerness again (`0x140204BC0(owner, Use
//! vehicle parent for playerness)`); when it is no longer a player the
//! record gets flag `0x1000` and takes the stop path although it is still
//! audible: its `out` posts on the game object (or, with no `out`, the
//! shared loop's start is stopped / an own game object's posts all stop:
//! `0x14034C380` / `0x14034C1F0`) and it goes to state 5. Case 5, the
//! record audible, goes back to state 2 at once (before the `out`
//! drains) and, flag `0x1000` set, releases its own game object
//! (`0x14034B6C0(+28, 1, 1)`) or drops the owner's (flag `0x2000`), sets
//! `+28 = NONE` and clears `0x1000`; the next update allocates a new game
//! object with the new `player_type` and posts the start again. Only the
//! loss of playerness restarts a loop: one that becomes a player keeps
//! its game object and its `non_player` switch (the switch is set only at
//! allocation), and a non-vehicle owner's loop never restarts.
//! [`playerness_lost`] is the test; the world applies it every update
//! ([`LoopEmitters::release_for_playerness`]). The start posts again two
//! updates after the `out`, as in the game (case 5 the next update, the
//! allocation the update after), and the old game object is released in
//! case 5's update, one update after the `out`, as the game does.
//!
//! **An effect outliving its owner** (traced 2026-12-17): an object's
//! attached effect (attachment entry type 2) is created by
//! `attachments_update` (H4 `0x140E362A0`) through `0x140373400` →
//! `0x140371DA0` (effect new), which sets the runtime flags from the
//! creation data and the definition (`force looping` → bit `0x1`, `cannot
//! be restarted` → bit 22, and others) and never bit `0x40000000`; the
//! attachment update itself adds only `0x04000000`. So at the owner's
//! teardown `0x140370D10` detaches such an effect (it is deleted only
//! with `0x40000000`, whose setter is on none of these paths: not
//! traced further) and its loops keep playing at its frozen locations
//! until the effect is destroyed (below: one more update, then its
//! `death_delay`); then `0x14036F930` → `0x140375BE0` sends each loop
//! message 32 (stop intent). The preview keeps a removed owner's
//! effect loops until their run's end is reported
//! ([`crate::game::world_clock::StepEventKind::EffectEnded`]) for that
//! owner. The effects the picture draws report theirs; the world's own
//! clock reports those the world started. What ends a detached run
//! ([`crate::sound::sound_rules::OwnerRemoval::Detach`]): `0x140370D10`
//! marks an effect already stopped (runtime bit `0x2`, set only by the
//! effect stop `0x140375AC0`, which already sent its loops message 32)
//! deleted (runtime `0x20`) with its definition's
//! `death_delay`, any other object-deleted (`0x40`), and destroys one with
//! runtime bit `0x40000000` at once (`0x14036F930` → `0x140375BE0`:
//! message 32 now; no caller of the flags setter `0x14037D4E0` sets that
//! bit). The effects update (`0x140376D70`) runs an object-deleted effect's
//! events once more and deletes it with its `death_delay` (`0x14036F6B0`,
//! which does not stop its loops); the update that finds the delay run out
//! destroys it (`0x14036F930`), and only then do its loops get message 32.
//! H2AMP the same (`0x14036DED0`, `0x140373F30`, `0x14036C870`,
//! `0x14036CAF0`).
//!
//! Not modelled: the owner-has-no-emitter branch (the preview's owner
//! emitter always exists, so a non-attachment or combined loop always
//! shares it); impact loops (the preview has none).

use std::collections::{HashMap, HashSet};

use crate::sound::looping_sound_definitions::LoopingSoundDefinition;
use crate::sound::sound_commands::SoundOp;
use crate::sound::sound_ids::{OwnerId, ProducerKind, RequestId, RoleId};
use crate::sound::sound_object_rtpcs::RtpcTarget;

/// Whether a Wwise loop gets a game object of its own (H4 `0x140212350`,
/// H2AMP `0x14020E020`): an attachment's loop whose definition is not
/// `combine all 3d playback`, and every effect loop (its record is not an
/// object record, so the update's owner is `NONE`: H4 handler case `0x19`
/// writes type 3 and `+6 = NONE`).
pub fn has_own_emitter(producer: ProducerKind, looping: &LoopingSoundDefinition) -> bool {
    match producer {
        ProducerKind::Attachment => !looping.flags.combine_all_3d_playback,
        ProducerKind::Effect => true,
        _ => false,
    }
}

/// What [`loop_emitter_is_player`] needs to know of the owners: indices
/// into the caller's owner list.
pub trait PlayernessOwners {
    /// How many owners there are (indices `0..count`).
    fn count(&self) -> usize;
    /// Whether owner `index` is a vehicle (H4 object type 1).
    fn is_vehicle(&self, index: usize) -> bool;
    /// Owner `index`'s parent object (object `+36`), when it has one.
    fn parent(&self, index: usize) -> Option<usize>;
    /// Whether owner `index` is a local player's unit.
    fn is_player_unit(&self, index: usize) -> bool;
    /// Whether a player-controlled unit sits in vehicle `index` (H4
    /// `0x140F20770` "isPlayerInVehicle").
    fn player_in_vehicle(&self, index: usize) -> bool;
}

/// The `player_type` of a loop's own emitter: H4 `0x140204BC0`, H2AMP
/// `0x140200800` (module doc "Playerness"). `owner` is the update's owner:
/// `None` for an effect loop (its record is not an object record).
pub fn loop_emitter_is_player(owners: &impl PlayernessOwners, owner: Option<usize>, use_vehicle_parent_for_playerness: bool) -> bool {
    let Some(owner) = owner else { return false };
    if use_vehicle_parent_for_playerness && owners.is_vehicle(owner) {
        return owners.parent(owner).is_some_and(|parent| owners.is_vehicle(parent) && owners.player_in_vehicle(parent));
    }
    // `0x140E464D0(a, b)`: whether `a` is `b` or one of `b`'s parents.
    let in_chain = |a: usize, b: usize| {
        let mut at = Some(b);
        let mut steps = 0;
        while let Some(i) = at {
            if i == a {
                return true;
            }
            steps += 1;
            if steps > owners.count() {
                return false;
            }
            at = owners.parent(i);
        }
        false
    };
    (0..owners.count()).filter(|u| owners.is_player_unit(*u)).any(|unit| in_chain(unit, owner) || in_chain(owner, unit))
}

/// Whether a playing loop takes the playerness-change release (H4
/// `0x140212350` case 4, H2AMP `0x14020E020`; module doc "Playerness
/// change"): an object record (`object_record`: an attachment's loop, `+3
/// == 1`) on a vehicle owner (`0x1400D81F0` = 1) whose game object was
/// registered as a player when its start posted (record flag `0x4000`)
/// and which is no longer a player (`player_now`: `0x140204BC0` with the
/// loop definition's `Use vehicle parent for playerness`). The game then
/// sets record flag `0x1000`, posts the `out` and moves the loop to a new
/// game object.
pub fn playerness_lost(object_record: bool, owner_is_vehicle: bool, started_as_player: bool, player_now: bool) -> bool {
    object_record && owner_is_vehicle && started_as_player && !player_now
}

/// A loop's key: its owner, producer, ordinal (an attachment's row, an
/// effect run's loop slot) and run ([`ATTACHMENT_RUN`] for an attachment;
/// an effect loop's run instance). Each effect run's loop record gets its
/// own game object (H4 handler case `0x19` makes one record per message 25,
/// and the update `0x140212350` allocates `+28` per record), so two runs of
/// one effect on one owner that use the same loop slot are two keys.
type Key = (OwnerId, ProducerKind, u32, u32);

/// The run of an attachment loop's key (an object record has one loop per
/// attachment row, H4 `0x140206180`).
pub const ATTACHMENT_RUN: u32 = 0;

/// What the world says of a bound loop at a sweep
/// ([`LoopEmitters::sweep`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopUse {
    /// Its record wants its game object: playing, stopping with posts on
    /// its emitter, or held by a gate that opened this update (H4
    /// `0x140212350` case 5 tests the record's audibility first: reopened,
    /// it goes back to state 2 on the same `+28`).
    Live,
    /// Its record lives but is held by its closed gate and its `out` has
    /// drained (H4 `0x140212350` case 5, audibility false and the emitter's
    /// post count zero, `0x140349AD0`: an attachment record, flag `0x1`
    /// clear, goes to state 1 and releases its game object through
    /// `0x14034B6C0(+28, 1, 1)`, `+28 = NONE`; H2AMP `0x14020E020` the
    /// same). The binding is released; the reopened loop allocates a new
    /// game object (a new `player_type` switch, its parameters sent fresh).
    /// Its `Sound RTPCs` values are kept: the game sends them every update,
    /// so the new game object gets the current ones ([`LoopEmitters::replay`]).
    Held,
    /// Its record is gone (deleted after its stop drained, case 7 →
    /// `0x140206400`): the binding is released and its values forgotten.
    Gone,
}

/// An emitter released from its loop, waiting for its posts to drain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Draining {
    key: Key,
    emitter: OwnerId,
    /// The sweep's grace counter ([`crate::sound::sound_world::WWISE_EMITTER_IDLE_GRACE`]).
    grace: i32,
}

/// The world's looping-sound emitters.
#[derive(Debug, Clone, Default)]
pub struct LoopEmitters {
    /// `(owner, producer, ordinal, run)` → its loop's emitter.
    bound: HashMap<Key, OwnerId>,
    draining: Vec<Draining>,
    /// The last value of each attachment-aimed `Sound RTPCs` parameter, by
    /// `(owner, ordinal, parameter)`: the game sends every update, so a value
    /// computed while the loop had no game object lands as soon as it has
    /// one ([`Self::replay`]).
    last: HashMap<(OwnerId, u32, u32), f32>,
    /// Each live post sent on a loop's emitter, by request: the emitter's
    /// play count (the sweep's activity test) and the owner emitter's (a
    /// post on a loop's emitter does not hold its owner's).
    posted: HashMap<RequestId, OwnerId>,
    /// Each loop emitter's `player_type` as registered (H4 `0x140348690`
    /// sets the game object's `+8` bit `0x2` with its switch; the loop's
    /// record flag `0x4000` copies it at each start, `0x140349B10`).
    players: HashMap<OwnerId, bool>,
}

impl LoopEmitters {
    /// Remember the `player_type` an emitter was registered with.
    pub fn note_player(&mut self, emitter: OwnerId, player: bool) {
        self.players.insert(emitter, player);
    }

    /// The `player_type` an emitter was registered with (`None`: not a
    /// loop emitter the world registered).
    pub fn registered_player(&self, emitter: OwnerId) -> Option<bool> {
        self.players.get(&emitter).copied()
    }

    /// Release a loop's game object for a playerness change (H4
    /// `0x140212350` case 5 with record flag `0x1000`: `0x14034B6C0(+28, 1,
    /// 1)`, `+28 = NONE`; module doc "Playerness change"): the binding
    /// drains with the sweep's rule (its `out`, just posted, plays out on
    /// it), the record lives, so its attachment's `Sound RTPCs` values are
    /// kept for the new game object ([`Self::replay`]). `live` says whether
    /// a request still lives. The released emitter, or `None` when the
    /// loop had none of its own.
    pub fn release_for_playerness(&mut self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32, grace: i32, live: impl Fn(RequestId) -> bool) -> Option<OwnerId> {
        self.posted.retain(|request, _| live(*request));
        let playing: HashSet<OwnerId> = self.posted.values().copied().collect();
        self.release((owner, producer, ordinal, run), grace, &playing, false)
    }

    /// Release a loop's game object after its start post failed (H4 360
    /// `update_potentially_audible_looping_sound` `0x82F88998` case 6:
    /// `DeleteSoundEmitter(+28, 1)`, `+28 = NONE`; MCC `0x140212350`, H2AMP
    /// `0x14020E020` the same): the record lives and posts its next start on
    /// a new game object, so the binding drains as
    /// [`Self::release_for_playerness`]'s does and the attachment's `Sound
    /// RTPCs` values are kept. A delayed entry still holding the old game
    /// object keeps it up ([`Self::hold`]). The released emitter, or `None`
    /// when the loop had none of its own.
    pub fn release_for_retry(&mut self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32, grace: i32, live: impl Fn(RequestId) -> bool) -> Option<OwnerId> {
        self.release_for_playerness(owner, producer, ordinal, run, grace, live)
    }

    /// Whether `emitter` is one of the world's loop game objects (bound, or
    /// released and still draining).
    pub fn holds(&self, emitter: OwnerId) -> bool {
        self.bound.values().any(|e| *e == emitter) || self.draining.iter().any(|d| d.emitter == emitter)
    }

    /// Hold a draining loop game object up for one update: its grace
    /// counter rises by one while it is below `most` (a delayed entry on it,
    /// H4 360 `UpdateDelayedSounds` `0x82F5EF20`). Nothing for a bound one
    /// or one the world does not hold.
    pub fn hold(&mut self, emitter: OwnerId, most: i32) {
        if let Some(d) = self.draining.iter_mut().find(|d| d.emitter == emitter)
            && d.grace < most
        {
            d.grace += 1;
        }
    }

    /// The emitter bound to a loop.
    pub fn emitter(&self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32) -> Option<OwnerId> {
        self.bound.get(&(owner, producer, ordinal, run)).copied()
    }

    /// Bind an emitter to a loop, allocating one when there is none:
    /// `Some(emitter)` when it is new (the caller registers it: its
    /// `player_type` switch and [`Self::replay`]), `None` when it was bound
    /// already.
    pub fn bind(&mut self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32, allocate: impl FnOnce() -> OwnerId) -> Option<OwnerId> {
        let key = (owner, producer, ordinal, run);
        if self.bound.contains_key(&key) {
            return None;
        }
        let emitter = allocate();
        self.bound.insert(key, emitter);
        Some(emitter)
    }

    /// Every bound loop of `owner`: `(producer, ordinal, run, emitter)`,
    /// sorted.
    pub fn bindings_of(&self, owner: OwnerId) -> Vec<(ProducerKind, u32, u32, OwnerId)> {
        let mut out: Vec<(ProducerKind, u32, u32, OwnerId)> = self.bound.iter().filter(|((o, _, _, _), _)| *o == owner).map(|((_, p, a, r), e)| (*p, *a, *r, *e)).collect();
        out.sort();
        out
    }

    /// Every emitter the world still holds (bound or draining).
    pub fn emitters(&self) -> impl Iterator<Item = OwnerId> + '_ {
        self.bound.values().copied().chain(self.draining.iter().map(|d| d.emitter))
    }

    /// The emitter a post plays on: the loop's own while one is bound (or
    /// still draining) for it, else the role's owner. `run` is the run of
    /// the loop the post starts or stops (`None`: not a loop's post). An
    /// effect role is a loop's only with a run (an effect's one-shot parts
    /// stay on the owner); an attachment role is always a loop's.
    fn emitter_for(&self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: Option<u32>) -> OwnerId {
        let run = match (producer, run) {
            (ProducerKind::Attachment, run) => run.unwrap_or(ATTACHMENT_RUN),
            (ProducerKind::Effect, Some(run)) => run,
            _ => return owner,
        };
        let key = (owner, producer, ordinal, run);
        // A key released while its posts drain may be bound again (a gate
        // reopened after its `out` drained); the new binding wins.
        self.bound.get(&key).copied().or_else(|| self.draining.iter().rev().find(|d| d.key == key).map(|d| d.emitter)).unwrap_or(owner)
    }

    /// `role` as the session sees it: its owner replaced by the emitter its
    /// post plays on (`run`: the post is a loop's start or stop, of that
    /// run; [`ATTACHMENT_RUN`] for an attachment's).
    pub fn route_role(&self, role: RoleId, run: Option<u32>) -> RoleId {
        RoleId { owner: self.emitter_for(role.owner, role.producer, role.ordinal, run), ..role }
    }

    /// [`Self::route_role`] for a post the world is about to send as
    /// `request`, remembering the emitter it went to while it lives.
    pub fn route_post(&mut self, request: RequestId, role: RoleId, run: Option<u32>) -> RoleId {
        let routed = self.route_role(role, run);
        if routed.owner != role.owner {
            self.posted.insert(request, routed.owner);
        }
        routed
    }

    /// [`Self::route_post`] for a post that names its game object (a
    /// fallback or a delayed retry of an earlier post: the game posts it on
    /// the same emitter handle): `role` with `emitter` as its owner.
    pub fn route_post_on(&mut self, request: RequestId, role: RoleId, emitter: OwnerId) -> RoleId {
        if emitter != role.owner {
            self.posted.insert(request, emitter);
        }
        RoleId { owner: emitter, ..role }
    }

    /// The loop emitter a post was sent on (`None`: its role's owner).
    pub fn posted_on(&self, request: RequestId) -> Option<OwnerId> {
        self.posted.get(&request).copied()
    }

    /// The emitter a loop's own game parameters go to (`looping_scale`,
    /// `looping_sound_speed`: the record's `+28`).
    pub fn route(&self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32) -> OwnerId {
        self.emitter_for(owner, producer, ordinal, Some(run))
    }

    /// Aim the `Sound RTPCs` ops ([`crate::sound::sound_object_rtpcs::object_rtpc_ops`])
    /// at their game objects: an attachment row goes to its loop's emitter;
    /// when `own(owner, ordinal)` says that loop gets one but none is bound
    /// yet, the op is dropped (handler case `0x21` skips a `NONE` `+28`)
    /// and its value kept for [`Self::replay`]; a loop sharing its owner's
    /// emitter (`combine all 3d playback`) keeps the owner. Object rows stay
    /// on the owner.
    pub fn route_rtpc_ops(&mut self, ops: Vec<(RtpcTarget, SoundOp)>, own: impl Fn(OwnerId, u32) -> bool) -> Vec<(RtpcTarget, SoundOp)> {
        let mut out = Vec::with_capacity(ops.len());
        for (target, op) in ops {
            match (target, op) {
                (RtpcTarget::Attachment(ordinal), SoundOp::SetGameParameter { owner: Some(owner), parameter, value, ramp_ms }) => {
                    let ordinal = u32::from(ordinal);
                    self.last.insert((owner, ordinal, parameter), value);
                    match self.emitter(owner, ProducerKind::Attachment, ordinal, ATTACHMENT_RUN) {
                        Some(emitter) => out.push((target, SoundOp::SetGameParameter { owner: Some(emitter), parameter, value, ramp_ms })),
                        None if own(owner, ordinal) => {}
                        None => out.push((target, SoundOp::SetGameParameter { owner: Some(owner), parameter, value, ramp_ms })),
                    }
                }
                (target, op) => out.push((target, op)),
            }
        }
        out
    }

    /// A newly bound emitter's attachment `Sound RTPCs` values, last
    /// computed (no ramp, H4 `0x14034B8B0`), sorted by parameter. An effect
    /// loop has none (the rows aim at attachments).
    pub fn replay(&self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32) -> Vec<SoundOp> {
        if producer != ProducerKind::Attachment {
            return Vec::new();
        }
        let Some(emitter) = self.emitter(owner, producer, ordinal, run) else { return Vec::new() };
        let mut rows: Vec<(u32, f32)> = self.last.iter().filter(|((o, a, _), _)| *o == owner && *a == ordinal).map(|((_, _, p), v)| (*p, *v)).collect();
        rows.sort_by_key(|(p, _)| *p);
        rows.into_iter().map(|(parameter, value)| SoundOp::SetGameParameter { owner: Some(emitter), parameter, value, ramp_ms: 0.0 }).collect()
    }

    /// Release a binding: it starts draining, with the full `grace` while a
    /// post on it lives and none when it is idle (h2amp-passenger-release.md:
    /// an emitter with no playing record "was reclaimed on its first idle
    /// pass"). `forget`: the record is gone, so its attachment's `Sound
    /// RTPCs` values go too.
    fn release(&mut self, key: Key, grace: i32, playing: &HashSet<OwnerId>, forget: bool) -> Option<OwnerId> {
        let emitter = self.bound.remove(&key)?;
        if forget && key.1 == ProducerKind::Attachment {
            self.last.retain(|(o, a, _), _| !(*o == key.0 && *a == key.2));
        }
        self.draining.push(Draining { key, emitter, grace: if playing.contains(&emitter) { grace } else { 0 } });
        Some(emitter)
    }

    /// Delete a loop's record while it holds its own game object (H4
    /// `0x140206400`: `0x14034C1F0` StopAll, then `0x14034B6C0` release):
    /// the binding is released now and the live requests posted on its
    /// emitter are returned for the caller to cancel — the loop's `out`
    /// included, which a stop with the record alive would let drain. The
    /// emitter then drains with the sweep's rule as its cancelled posts
    /// end. `live` says whether a request still lives. Nothing when the
    /// loop has no emitter of its own (a shared one: the caller stops only
    /// the start, `0x14034C380`).
    pub fn delete(&mut self, owner: OwnerId, producer: ProducerKind, ordinal: u32, run: u32, grace: i32, live: impl Fn(RequestId) -> bool) -> Vec<RequestId> {
        let key = (owner, producer, ordinal, run);
        let Some(&emitter) = self.bound.get(&key) else { return Vec::new() };
        self.posted.retain(|request, _| live(*request));
        let mut cut: Vec<RequestId> = self.posted.iter().filter(|(_, e)| **e == emitter).map(|(r, _)| *r).collect();
        cut.sort();
        let playing: HashSet<OwnerId> = self.posted.values().copied().collect();
        self.release(key, grace, &playing, true);
        cut
    }

    /// One sweep over `ticks` sound updates (H4 `0x140212350` case 5 /
    /// `0x140206400`, then the emitter sweep, H2AMP `0x1403471F0`):
    ///
    /// - A binding whose loop `use_of(owner, producer, ordinal, run)` says
    ///   is [`LoopUse::Held`] (its gate closed and its `out` drained) or
    ///   [`LoopUse::Gone`] (its record deleted) is released: it drains, with
    ///   the full `grace` while a post on it lives, none when it is idle.
    /// - A draining emitter with a live post reloads its grace; an idle one
    ///   counts it down by `ticks` and is unregistered when it goes
    ///   negative.
    ///
    /// `live` says whether a request still lives. Returns the emitters to
    /// unregister (the caller sends `StopOwner` with no fade and frees
    /// their slots).
    pub fn sweep(&mut self, ticks: u64, grace: i32, use_of: impl Fn(OwnerId, ProducerKind, u32, u32) -> LoopUse, live: impl Fn(RequestId) -> bool) -> Vec<OwnerId> {
        self.posted.retain(|request, _| live(*request));
        let playing: HashSet<OwnerId> = self.posted.values().copied().collect();
        let mut released: Vec<(Key, LoopUse)> = self.bound.keys().map(|k| (*k, use_of(k.0, k.1, k.2, k.3))).filter(|(_, u)| *u != LoopUse::Live).collect();
        released.sort_by_key(|(k, _)| *k);
        for (key, how) in released {
            self.release(key, grace, &playing, how == LoopUse::Gone);
        }
        let passes = i32::try_from(ticks).unwrap_or(i32::MAX);
        let mut gone = Vec::new();
        let mut kept = Vec::new();
        for mut d in std::mem::take(&mut self.draining) {
            if playing.contains(&d.emitter) {
                d.grace = grace;
                kept.push(d);
                continue;
            }
            d.grace = d.grace.saturating_sub(passes);
            if d.grace >= 0 {
                kept.push(d);
            } else {
                self.players.remove(&d.emitter);
                gone.push(d.emitter);
            }
        }
        self.draining = kept;
        gone
    }

    /// Forget everything (the world retires: the session drops its
    /// emitters with it).
    pub fn clear(&mut self) {
        self.bound.clear();
        self.draining.clear();
        self.last.clear();
        self.posted.clear();
        self.players.clear();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::TagName;
    use blam_tags::game::GameId;
    use blam_tags::math::real_math::BoundingSphere;
    use blam_tags_definitions::runtime::TagReference;

    use super::*;
    use crate::game::world_clock::{StepEvent, StepEventKind, StepEvents, TickTime, WorldClock};
    use crate::objects::object_functions::names::FunctionName;
    use crate::objects::object_placement::{ObjectIndex, ObjectOrigin, ObjectType};
    use crate::sound::game_sound::EffectSound;
    use crate::sound::looping_sound_definitions::{LoopFlags, LoopTrack};
    use crate::sound::object_sounds::ObjectSounds;
    use crate::sound::sound_commands::{ListenerState, PlaybackFeedback, SilenceReason, SoundBatch};
    use crate::sound::sound_environment_definitions::ListenerCluster;
    use crate::sound::sound_definitions::{SoundDefinition, SoundEvents};
    use crate::sound::sound_ids::WorldId;
    use crate::sound::sound_media::wwise_short_id;
    use crate::sound::sound_object_rtpcs::ObjectRtpc;
    use crate::sound::sound_scene::{PlannedAttachment, PlannedOwner, SoundPlan, SourceOwner};
    use crate::sound::sound_world::{OwnerPose, SoundStep, SoundWorld, WWISE_EMITTER_IDLE_GRACE};

    const W: WorldId = WorldId { slot: 1, generation: 0 };

    fn id(slot: u32) -> OwnerId {
        OwnerId { world: W, slot, generation: 0 }
    }

    fn looping(path: &str, combined: bool) -> LoopingSoundDefinition {
        LoopingSoundDefinition {
            path: path.to_owned(),
            game: GameId::Halo4,
            flags: LoopFlags { combine_all_3d_playback: combined, ..LoopFlags::default() },
            music_time_s: 0.0,
            distance_bounds: (0.0, 0.0),
            sound_class: None,
            tracks: vec![LoopTrack { name: "track".to_owned(), ..LoopTrack::default() }],
            details: Vec::new(),
            remastered: None,
            wwise: true,
            maximum_radius: 0.0,
            notes: Vec::new(),
        }
    }

    #[test]
    fn uncombined_attachment_loops_and_every_effect_loop_get_their_own_emitter() {
        assert!(has_own_emitter(ProducerKind::Attachment, &looping("a", false)));
        assert!(!has_own_emitter(ProducerKind::Attachment, &looping("a", true)), "`combine all 3d playback` shares the owner's");
        // H4 handler case `0x19`: an effect record is type 3 with `+6 =
        // NONE`; the update reads no owner for it, so it always gets its own.
        assert!(has_own_emitter(ProducerKind::Effect, &looping("a", false)));
        assert!(has_own_emitter(ProducerKind::Effect, &looping("a", true)), "the owner test comes first: `combine all 3d playback` does not matter");
        assert!(!has_own_emitter(ProducerKind::Unit, &looping("a", false)));
    }

    #[test]
    fn roles_and_rtpcs_route_to_the_bound_emitter() {
        let mut e = LoopEmitters::default();
        let (owner, loop_emitter) = (id(1), id(7));
        assert_eq!(e.bind(owner, ProducerKind::Attachment, 9, ATTACHMENT_RUN, || loop_emitter), Some(loop_emitter));
        assert_eq!(e.bind(owner, ProducerKind::Attachment, 9, ATTACHMENT_RUN, || id(8)), None, "bound once");
        let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 9, part: 0 };
        assert_eq!(e.route_role(role, Some(ATTACHMENT_RUN)).owner, loop_emitter);
        assert_eq!(e.route_role(RoleId { ordinal: 3, ..role }, Some(ATTACHMENT_RUN)).owner, owner, "another attachment, unbound");
        assert_eq!(e.route_role(RoleId { producer: ProducerKind::Unit, ..role }, None).owner, owner, "a one-shot stays on the owner");
        assert_eq!(e.route_role(RoleId { producer: ProducerKind::Effect, ..role }, Some(ATTACHMENT_RUN)).owner, owner, "an effect loop with the same ordinal is another key");
        let set = |target, owner, parameter| (target, SoundOp::SetGameParameter { owner: Some(owner), parameter, value: 0.5, ramp_ms: 0.0 });
        let ops = vec![set(RtpcTarget::Attachment(9), owner, 1), set(RtpcTarget::Attachment(3), owner, 2), set(RtpcTarget::Attachment(4), owner, 3), set(RtpcTarget::Object, owner, 4)];
        // Attachment 3 would get its own emitter but has none yet; 4 shares.
        let routed = e.route_rtpc_ops(ops, |_, ordinal| ordinal == 3);
        let owners: Vec<(u32, OwnerId)> = routed.iter().map(|(_, op)| if let SoundOp::SetGameParameter { owner: Some(o), parameter, .. } = op { (*parameter, *o) } else { panic!() }).collect();
        assert_eq!(owners, vec![(1, loop_emitter), (3, owner), (4, owner)]);
        // Attachment 3's emitter arrives: its value replays on it.
        assert_eq!(e.bind(owner, ProducerKind::Attachment, 3, ATTACHMENT_RUN, || id(11)), Some(id(11)));
        assert_eq!(e.replay(owner, ProducerKind::Attachment, 3, ATTACHMENT_RUN), vec![SoundOp::SetGameParameter { owner: Some(id(11)), parameter: 2, value: 0.5, ramp_ms: 0.0 }]);
    }

    #[test]
    fn a_released_emitter_drains_then_unregisters() {
        use crate::sound::sound_ids::RequestId;
        let mut e = LoopEmitters::default();
        let owner = id(1);
        let request = RequestId { world: W, serial: 1 };
        e.bind(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, || id(5));
        let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 0, part: 0 };
        assert_eq!(e.route_post(request, role, Some(ATTACHMENT_RUN)).owner, id(5));
        assert_eq!(e.posted_on(request), Some(id(5)));
        // In use: nothing.
        assert!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Live, |_| true).is_empty());
        // Released with its post still live: it waits while the post lives,
        // and a late post for the attachment still lands on it.
        assert!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Gone, |_| true).is_empty());
        assert_eq!(e.emitter(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN), None);
        assert_eq!(e.route_role(RoleId { part: 1, ..role }, Some(ATTACHMENT_RUN)).owner, id(5));
        assert!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Gone, |_| true).is_empty());
        // Idle: the grace counts down per update and runs out.
        assert!(e.sweep(1, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Gone, |_| false).is_empty());
        assert_eq!(e.posted_on(request), None, "the post ended");
        assert_eq!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Gone, |_| false), vec![id(5)]);
        assert_eq!(e.emitters().count(), 0);
        // Released idle: the first pass reclaims it.
        e.bind(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, || id(6));
        assert_eq!(e.sweep(1, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Gone, |_| false), vec![id(6)]);
    }

    /// H4 handler case `0x19` / the update `0x140212350`: an effect loop's
    /// start and stop go to its own emitter, but an effect's one-shot part
    /// (its role's ordinal is the event, which may equal a loop slot) stays
    /// on the owner.
    #[test]
    fn an_effect_role_routes_to_its_loops_emitter_only_for_loop_posts() {
        let mut e = LoopEmitters::default();
        let owner = id(1);
        assert_eq!(e.bind(owner, ProducerKind::Effect, 2, 1, || id(7)), Some(id(7)));
        let role = RoleId { owner, producer: ProducerKind::Effect, ordinal: 2, part: 0 };
        assert_eq!(e.route_role(role, Some(1)).owner, id(7));
        assert_eq!(e.route_role(role, None).owner, owner, "a one-shot part of event 2");
        assert_eq!(e.route(owner, ProducerKind::Effect, 2, 1), id(7), "the loop's own parameters");
        assert_eq!(e.route_role(RoleId { producer: ProducerKind::Attachment, ..role }, Some(ATTACHMENT_RUN)).owner, owner, "attachment 2 is another key");
        assert!(e.replay(owner, ProducerKind::Effect, 2, 1).is_empty(), "no `Sound RTPCs` row aims at an effect loop");
        assert_eq!(e.bindings_of(owner), vec![(ProducerKind::Effect, 2, 1, id(7))]);
    }

    /// H4 `0x140206400`: deleting a record that holds its own game object
    /// stops everything on it (`0x14034C1F0`, StopAll) and releases it
    /// (`0x14034B6C0`): every live post on the emitter is returned to cut,
    /// the binding goes at once (a new loop for the attachment gets a new
    /// emitter), and the emitter drains with the sweep's rule. A loop with
    /// no emitter of its own has nothing to cut here.
    #[test]
    fn deleting_a_loop_record_cuts_every_post_on_its_own_emitter() {
        let mut e = LoopEmitters::default();
        let owner = id(1);
        e.bind(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, || id(5));
        let (start, out, other) = (RequestId { world: W, serial: 1 }, RequestId { world: W, serial: 2 }, RequestId { world: W, serial: 3 });
        let role = RoleId { owner, producer: ProducerKind::Attachment, ordinal: 0, part: 0 };
        e.route_post(start, role, Some(ATTACHMENT_RUN));
        e.route_post(out, RoleId { part: 1, ..role }, Some(ATTACHMENT_RUN));
        e.route_post(other, RoleId { producer: ProducerKind::Unit, ..role }, None);
        assert!(e.delete(owner, ProducerKind::Attachment, 3, ATTACHMENT_RUN, WWISE_EMITTER_IDLE_GRACE, |_| true).is_empty(), "attachment 3 has no emitter of its own");
        assert_eq!(e.delete(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, WWISE_EMITTER_IDLE_GRACE, |_| true), vec![start, out]);
        assert_eq!(e.emitter(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN), None, "released at once");
        assert_eq!(e.route_role(RoleId { part: 1, ..role }, Some(ATTACHMENT_RUN)).owner, id(5), "still draining");
        assert_eq!(e.bind(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, || id(9)), Some(id(9)), "a new record, a new game object");
        // The cut posts end; the released emitter's grace runs out.
        assert!(e.sweep(1, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Live, |_| false).is_empty());
        assert_eq!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Live, |_| false), vec![id(5)]);
        assert_eq!(e.emitter(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN), Some(id(9)));
    }

    /// Owners for [`loop_emitter_is_player`]: indices with a vehicle mark,
    /// a parent, a player-unit mark and a player-in-vehicle mark.
    struct Owners(Vec<(bool, Option<usize>, bool, bool)>);

    impl PlayernessOwners for Owners {
        fn count(&self) -> usize {
            self.0.len()
        }
        fn is_vehicle(&self, index: usize) -> bool {
            self.0[index].0
        }
        fn parent(&self, index: usize) -> Option<usize> {
            self.0[index].1
        }
        fn is_player_unit(&self, index: usize) -> bool {
            self.0[index].2
        }
        fn player_in_vehicle(&self, index: usize) -> bool {
            self.0[index].3
        }
    }

    /// H4 `0x140204BC0` / H2AMP `0x140200800`.
    #[test]
    fn loop_emitter_playerness_follows_the_owner_or_its_vehicle_parent() {
        // 0: a player-driven vehicle (the player's unit is the vehicle here).
        // 1: a vehicle riding on 0. 2: a turret child of 1. 3: an unrelated
        // vehicle. 4: a biped that is the player's unit, no parent.
        let owners = Owners(vec![(true, None, true, true), (true, Some(0), false, false), (false, Some(1), false, false), (true, None, false, false), (false, None, true, false)]);
        assert!(!loop_emitter_is_player(&owners, None, false), "an effect loop: NONE owner");
        assert!(!loop_emitter_is_player(&owners, None, true));
        // `Use vehicle parent for playerness` on a vehicle: its parent's.
        assert!(loop_emitter_is_player(&owners, Some(1), true), "the parent vehicle has a player in it");
        assert!(!loop_emitter_is_player(&owners, Some(0), true), "no vehicle parent: non_player, even driven by the player");
        assert!(!loop_emitter_is_player(&owners, Some(3), true));
        // Not a vehicle: the flag is not consulted.
        assert!(loop_emitter_is_player(&owners, Some(4), true));
        // Without the flag: the owner, a parent or a child of a player's unit.
        assert!(loop_emitter_is_player(&owners, Some(0), false));
        assert!(loop_emitter_is_player(&owners, Some(1), false), "the player's unit is its parent");
        assert!(loop_emitter_is_player(&owners, Some(2), false), "two levels down");
        assert!(!loop_emitter_is_player(&owners, Some(3), false));
        // The owner as a parent of the player's unit (the vehicle it rides).
        let riding = Owners(vec![(true, None, false, true), (false, Some(0), true, false)]);
        assert!(loop_emitter_is_player(&riding, Some(0), false));
        assert!(!loop_emitter_is_player(&riding, Some(0), true), "under the flag a vehicle with no vehicle parent is non_player");
    }

    // ---- The world ----

    fn wwise_sound(path: &str, event: &str) -> Arc<SoundDefinition> {
        let mut def = SoundDefinition::empty(path, GameId::Halo4);
        def.events = SoundEvents { event: Some(event.to_owned()), ..SoundEvents::default() };
        Arc::new(def)
    }

    fn tag(path: &str) -> TagReference {
        TagReference { group: None, path: path.to_owned() }
    }

    fn add_sound(plan: &mut SoundPlan, sound: Arc<SoundDefinition>) {
        plan.sounds.insert(TagName::new(&sound.path), sound);
    }

    fn add_loop(plan: &mut SoundPlan, looping: LoopingSoundDefinition) {
        plan.loops.insert(TagName::new(&looping.path), Arc::new(looping));
    }

    /// A copy of the plan's loop called `path`.
    fn planned_loop(plan: &SoundPlan, path: &str) -> LoopingSoundDefinition {
        plan.loops.get(&TagName::new(path)).map(|planned| (**planned).clone()).expect("the plan's loop")
    }

    /// The effect `fx\smoke` holds the loop `sound\fx_loop` for its life.
    fn add_smoke(plan: &mut SoundPlan) {
        let slot = EffectSound { effect: tag("fx\\smoke"), event: u16::MAX, part: 0, sound: tag("sound\\fx_loop"), looping: true, location: None, delay_s: (0.0, 0.0), via: Arc::from([]), world_space: false, type_scales: [false; 2] };
        plan.effect_sounds.insert(TagName::new("fx\\smoke"), Arc::from([slot]));
    }

    /// The vehicle, every test's only owner.
    const VEHICLE: SourceOwner = SourceOwner::Object(ObjectIndex(0));

    fn attachment(ordinal: u16, looping: &str) -> PlannedAttachment {
        PlannedAttachment { ordinal, looping: tag(looping), marker: None, primary: None, secondary: None }
    }

    /// Its one function, [`pose`]'s value, is `body_vitality`.
    fn vehicle() -> PlannedOwner {
        PlannedOwner {
            owner: VEHICLE,
            origin: Some(ObjectOrigin::Placed { created: 0, placement: 0 }),
            kind: Some(ObjectType::Vehicle),
            definition: Some(tag("objects\\vehicles\\tank\\tank")),
            parent: None,
            held: None,
            name: None,
            variant: None,
            model: None,
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 0.0, 0.0],
            markers: Vec::new(),
            functions: vec![FunctionName::of("body_vitality")],
            attachments: vec![attachment(0, "sound\\engine_loop"), attachment(1, "sound\\alarm_loop")],
            sounds: Arc::new(ObjectSounds::default()),
            rtpcs: Vec::new(),
            sweeteners: Vec::new(),
            sound_scenery: None,
            effects: Vec::new(),
        }
    }

    /// A Halo 4 vehicle with two attachment loops (the engine at 0, the
    /// alarm at 1) and one `Sound RTPCs` row aimed at the alarm (the
    /// `h2a_scorpion` shape: `body_vitality` → `veh_scorpion_health` on its
    /// alarm loop).
    fn plan(alarm_combined: bool) -> Arc<SoundPlan> {
        Arc::new(plan_from(alarm_combined))
    }

    fn plan_from(alarm_combined: bool) -> SoundPlan {
        let mut plan = SoundPlan::empty(GameId::Halo4);
        for (loop_path, in_path, event, combined) in [("sound\\engine_loop", "sound\\engine_in", "play_engine", false), ("sound\\alarm_loop", "sound\\alarm_in", "play_alarm", alarm_combined)] {
            add_sound(&mut plan, wwise_sound(in_path, event));
            let mut l = looping(loop_path, combined);
            l.tracks[0].r#in = Some(in_path.to_owned());
            l.flags.implicit_speed_rtpc = true;
            add_loop(&mut plan, l);
        }
        let mut owner = vehicle();
        owner.rtpcs = vec![ObjectRtpc { row: 0, target: RtpcTarget::Attachment(1), function: Some(0), name: "veh_scorpion_health".to_owned(), parameter: wwise_short_id("veh_scorpion_health") }];
        plan.owners = vec![Arc::new(owner)];
        plan
    }

    /// Six ticks. `absent`: the owners gone, named in every step they are.
    fn advance(world: &mut SoundWorld, clock: &mut WorldClock, owners: &[OwnerPose], absent: &[SourceOwner]) -> SoundBatch {
        advance_with(world, clock, owners, absent, Vec::new())
    }

    /// `(event name, request, the emitter the session posts it on)`.
    fn posts(batch: &SoundBatch) -> Vec<(String, crate::sound::sound_ids::RequestId, OwnerId)> {
        batch.ops.iter().filter_map(|op| if let SoundOp::PostEvent { event_name, request, role, .. } = op { Some((event_name.clone(), *request, role.owner)) } else { None }).collect()
    }

    fn parameters(batch: &SoundBatch, parameter: u32) -> Vec<(Option<OwnerId>, f32)> {
        batch.ops.iter().filter_map(|op| if let SoundOp::SetGameParameter { owner, parameter: p, value, .. } = op { (*p == parameter).then_some((*owner, *value)) } else { None }).collect()
    }

    fn switched(batch: &SoundBatch) -> Vec<OwnerId> {
        batch.ops.iter().filter_map(|op| if let SoundOp::SetSwitch { owner, group, .. } = op { (*group == wwise_short_id("player_type")).then_some(*owner) } else { None }).collect()
    }

    /// The vehicle where it stands at rest, its function at `value` (NaN:
    /// off).
    fn pose(value: f32) -> OwnerPose {
        let transform = vehicle().transform;
        OwnerPose {
            owner: VEHICLE,
            transform,
            sphere: BoundingSphere { center: [transform[9], transform[10], transform[11]], radius: 0.0 },
            markers: Vec::new(),
            functions: vec![(0, value)],
            velocity: [0.0; 3],
            speed: None,
            device: None,
            scripted: false,
        }
    }

    /// wwise-producers.md (message 33 → handler case `0x21`, H4
    /// `0x140207D40`): an attachment's `Sound RTPCs` row sets its parameter
    /// on that attachment loop's own game object, so it changes only that
    /// loop's voice: the alarm's emitter, not the owner's and not the
    /// engine loop's. Each loop's own `looping_sound_speed` (both loops are
    /// `Implicit speed RPTC` here) goes to its own emitter too, and each new
    /// emitter gets its `player_type` switch.
    #[test]
    fn an_attachment_rtpc_reaches_only_its_loops_emitter() {
        let mut world = SoundWorld::new(W, plan(false));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let posted = posts(&first);
        let on = |name: &str| posted.iter().find(|(n, _, _)| n == name).map(|(_, _, e)| *e).expect(name);
        let (engine, alarm) = (on("play_engine"), on("play_alarm"));
        assert_ne!(engine, alarm, "two looping attachments, two game objects");
        let switches = switched(&first);
        assert!(switches.contains(&engine) && switches.contains(&alarm), "{switches:?}");
        let owner = *switches.iter().find(|o| **o != engine && **o != alarm).expect("the owner's own switch");
        let health = wwise_short_id("veh_scorpion_health");
        assert_eq!(parameters(&first, health), vec![(Some(alarm), 1.0)], "the function's value, on the alarm's emitter only");
        // The row goes before the alarm's start post (its first block plays at the value).
        let at_set = first.ops.iter().position(|op| matches!(op, SoundOp::SetGameParameter { parameter, .. } if *parameter == health)).expect("the set");
        let at_post = first.ops.iter().position(|op| matches!(op, SoundOp::PostEvent { event_name, .. } if event_name == "play_alarm")).expect("the post");
        assert!(at_set < at_post);
        let speeds: Vec<Option<OwnerId>> = parameters(&first, wwise_short_id("looping_sound_speed")).into_iter().map(|(o, _)| o).collect();
        assert!(speeds.contains(&Some(engine)) && speeds.contains(&Some(alarm)) && !speeds.contains(&Some(owner)), "{speeds:?}");
        // A changed value: once, on the alarm's emitter.
        let hurt = advance(&mut world, &mut clock, &[pose(0.25)], &[]);
        assert_eq!(parameters(&hurt, health), vec![(Some(alarm), 0.25)]);
    }

    /// A `combine all 3d playback` attachment loop shares its owner's game
    /// object (H4 `0x140212350`: definition flag set → the owner's emitter,
    /// record flag `0x2000`), so its row lands on the owner's emitter.
    #[test]
    fn a_combined_attachment_loop_shares_its_owners_emitter() {
        let mut world = SoundWorld::new(W, plan(true));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let posted = posts(&first);
        let on = |name: &str| posted.iter().find(|(n, _, _)| n == name).map(|(_, _, e)| *e).expect(name);
        let (engine, alarm) = (on("play_engine"), on("play_alarm"));
        assert_ne!(engine, alarm);
        let switches = switched(&first);
        assert_eq!(switches.len(), 2, "the owner's and the engine loop's: {switches:?}");
        assert!(switches.contains(&alarm), "the alarm posts on the owner's emitter");
        assert_eq!(parameters(&first, wwise_short_id("veh_scorpion_health")), vec![(Some(alarm), 1.0)]);
    }

    /// H4 `0x140206400` / the emitter sweep (H2AMP `0x1403471F0`): a removed
    /// owner's loop emitters are unregistered (`StopOwner`, no fade) only
    /// after their posts end and their idle grace runs out, each once; the
    /// owner's own emitter follows the same rule.
    #[test]
    fn loop_emitters_unregister_after_their_posts_drain() {
        let mut world = SoundWorld::new(W, plan(false));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let posted = posts(&first);
        let emitters: Vec<OwnerId> = posted.iter().map(|(_, _, e)| *e).collect();
        let unregistered = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::StopOwner { owner, fade_ms } = op { assert_eq!(*fade_ms, 0.0); Some(*owner) } else { None }).collect::<Vec<_>>();
        let removed = advance(&mut world, &mut clock, &[], &[VEHICLE]);
        assert!(unregistered(&removed).iter().all(|o| !emitters.contains(o)), "posts still live: {:?}", removed.ops);
        let waiting = advance(&mut world, &mut clock, &[], &[VEHICLE]);
        assert!(unregistered(&waiting).iter().all(|o| !emitters.contains(o)), "posts still live: {:?}", waiting.ops);
        // The session ends the cancelled starts.
        let ended: Vec<PlaybackFeedback> = posted.iter().map(|(_, request, _)| PlaybackFeedback::Ended { request: *request, reason: SilenceReason::Cancelled, frame: 0 }).collect();
        let mut gone = unregistered(&world.feedback(&ended));
        for _ in 0..4 {
            gone.extend(unregistered(&advance(&mut world, &mut clock, &[], &[VEHICLE])));
        }
        for e in &emitters {
            assert_eq!(gone.iter().filter(|o| *o == e).count(), 1, "{e} unregistered once: {gone:?}");
        }
    }

    /// [`advance`], the vehicle's effects doing `kinds` at the step's start.
    fn advance_with(world: &mut SoundWorld, clock: &mut WorldClock, owners: &[OwnerPose], absent: &[SourceOwner], kinds: Vec<StepEventKind>) -> SoundBatch {
        let step = clock.advance_ticks(6);
        let mut events = StepEvents::default();
        for kind in kinds {
            events.push(StepEvent { owner: Some(ObjectIndex(0)), at: TickTime::at(step.from), kind });
        }
        let input = SoundStep {
            plan: world.plan().id,
            step,
            listener: ListenerState::default(),
            listener_teleported: false,
            listener_cluster: ListenerCluster::default(),
            owners,
            absent,
            skipped: &[],
            events: &events,
            colliders: None,
            rain: 0.0,
            raining: None,
            underwater: None,
        };
        world.advance(&input)
    }

    /// `(emitter, value)` of each `player_type` switch.
    fn switch_values(batch: &SoundBatch) -> Vec<(OwnerId, u32)> {
        batch.ops.iter().filter_map(|op| if let SoundOp::SetSwitch { owner, group, value } = op { (*group == wwise_short_id("player_type")).then_some((*owner, *value)) } else { None }).collect()
    }

    fn cancels(batch: &SoundBatch) -> Vec<crate::sound::sound_ids::RequestId> {
        batch.ops.iter().filter_map(|op| if let SoundOp::Cancel { request, .. } = op { Some(*request) } else { None }).collect()
    }

    /// H4 handler case `0x19` (message 25) makes an effect loop's record
    /// with `+6 = NONE` and no object owner; the update `0x140212350` then
    /// gives it its own game object (its owner lookup is `NONE`), whatever
    /// its `combine all 3d playback`, with `player_type` `non_player`
    /// (`0x140204BC0` on `NONE`). Its slot ordinal equals attachment 0's
    /// here: they stay two loops on two emitters.
    #[test]
    fn an_effect_loop_posts_on_its_own_non_player_emitter() {
        let mut p = plan_from(false);
        add_sound(&mut p, wwise_sound("sound\\fx_in", "play_fx"));
        let mut l = looping("sound\\fx_loop", true);
        l.tracks[0].r#in = Some("sound\\fx_in".to_owned());
        add_loop(&mut p, l);
        add_smoke(&mut p);
        let mut world = SoundWorld::new(W, Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let before: Vec<OwnerId> = switched(&first);
        let engine = posts(&first).iter().find(|(n, _, _)| n == "play_engine").map(|(_, _, e)| *e).expect("engine");
        let started = StepEventKind::EffectStarted { effect: "fx\\smoke".to_owned(), event: 0, part: 0, instance: 1, scale: None, power: None, marker: None };
        let batch = advance_with(&mut world, &mut clock, &[], &[], vec![started]);
        let fx = posts(&batch).iter().find(|(n, _, _)| n == "play_fx").map(|(_, _, e)| *e).expect("the effect loop's start");
        assert_ne!(fx, engine, "effect slot 0 is not attachment 0");
        assert!(!before.contains(&fx), "not the owner's emitter nor an attachment loop's: {before:?}");
        assert_eq!(switch_values(&batch).into_iter().filter(|(o, _)| *o == fx).map(|(_, v)| v).collect::<Vec<_>>(), vec![wwise_short_id("non_player")]);
    }

    /// The engine loop gated on `engine_power`, with an `out` event.
    fn gated_plan(combined: bool) -> Arc<SoundPlan> {
        let mut plan = SoundPlan::empty(GameId::Halo4);
        add_sound(&mut plan, wwise_sound("sound\\engine_in", "play_engine"));
        add_sound(&mut plan, wwise_sound("sound\\engine_out", "stop_engine"));
        let mut l = looping("sound\\engine_loop", combined);
        l.tracks[0].r#in = Some("sound\\engine_in".to_owned());
        l.tracks[0].out = Some("sound\\engine_out".to_owned());
        add_loop(&mut plan, l);
        let mut owner = vehicle();
        owner.functions = vec![FunctionName::of("engine_power")];
        owner.attachments = vec![PlannedAttachment { primary: Some(0), ..attachment(0, "sound\\engine_loop") }];
        plan.owners = vec![Arc::new(owner)];
        Arc::new(plan)
    }

    /// Start the gated engine, close its gate (its `out` posts), then
    /// remove the vehicle: `(start, out, the emitter the out went to, the
    /// removal batch)`.
    fn out_then_removed(combined: bool) -> (crate::sound::sound_ids::RequestId, crate::sound::sound_ids::RequestId, OwnerId, SoundBatch) {
        let mut world = SoundWorld::new(W, gated_plan(combined));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        let on = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let (_, start, _) = posts(&on).into_iter().find(|(n, _, _)| n == "play_engine").expect("the gate opened");
        let off = advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        let (_, out, on_emitter) = posts(&off).into_iter().find(|(n, _, _)| n == "stop_engine").expect("the gate closed: `out`");
        let removed = advance(&mut world, &mut clock, &[], &[VEHICLE]);
        (start, out, on_emitter, removed)
    }

    /// H4 `0x140206400`: deleting the vehicle deletes its engine loop's
    /// record, which holds its own game object: StopAll (`0x14034C1F0`)
    /// cuts the `out` still playing there, and the start with it.
    #[test]
    fn deleting_the_owner_cuts_an_out_on_its_loops_own_emitter() {
        let (start, out, _, removed) = out_then_removed(false);
        let cut = cancels(&removed);
        assert!(cut.contains(&out), "{:?}", removed.ops);
        assert!(cut.contains(&start), "{:?}", removed.ops);
        assert_eq!(cut.iter().filter(|r| **r == out).count(), 1, "cancelled once");
    }

    /// A `combine all 3d playback` loop shares its owner's game object: the
    /// record's deletion stops only its playing id (`0x14034C380`), so its
    /// `out` on the owner's emitter drains with the owner's rule.
    #[test]
    fn deleting_the_owner_lets_a_combined_loops_out_drain() {
        let (_, out, _, removed) = out_then_removed(true);
        assert!(!cancels(&removed).contains(&out), "{:?}", removed.ops);
    }

    /// A player-driven vehicle opened alone, with one looping attachment, the
    /// loop flagged `Use vehicle parent for playerness` or not.
    fn player_vehicle_plan(use_vehicle_parent: bool) -> Arc<SoundPlan> {
        let mut plan = SoundPlan::empty(GameId::Halo4);
        add_sound(&mut plan, wwise_sound("sound\\engine_in", "play_engine"));
        let mut l = looping("sound\\engine_loop", false);
        l.flags.use_vehicle_parent_for_playerness = use_vehicle_parent;
        l.tracks[0].r#in = Some("sound\\engine_in".to_owned());
        add_loop(&mut plan, l);
        let mut root = vehicle();
        root.origin = Some(ObjectOrigin::Opened);
        root.attachments = vec![attachment(0, "sound\\engine_loop")];
        plan.owners = vec![Arc::new(root)];
        plan.settings.player_controlled = true;
        Arc::new(plan)
    }

    /// H4 `0x140204BC0`: without the flag the loop's emitter is a player
    /// with its player-driven owner; with it, a vehicle with no vehicle
    /// parent gives `non_player` while its own emitter stays `player`.
    #[test]
    fn use_vehicle_parent_for_playerness_reads_the_vehicles_parent() {
        for (flag, expected) in [(false, "player"), (true, "non_player")] {
            let mut world = SoundWorld::new(W, player_vehicle_plan(flag));
            let mut clock = WorldClock::new(60.0);
            let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
            let engine = posts(&first).iter().find(|(n, _, _)| n == "play_engine").map(|(_, _, e)| *e).expect("engine");
            let values = switch_values(&first);
            let of = |emitter: OwnerId| values.iter().filter(|(o, _)| *o == emitter).map(|(_, v)| *v).collect::<Vec<_>>();
            assert_eq!(of(engine), vec![wwise_short_id(expected)], "flag {flag}: {values:?}");
            let owner = values.iter().map(|(o, _)| *o).find(|o| *o != engine).expect("the owner's switch");
            assert_eq!(of(owner), vec![wwise_short_id("player")], "the owner itself is the player's");
        }
    }

    /// H4 `0x140212350` case 5 (H2AMP `0x14020E020`): an attachment loop
    /// held by its closed gate whose `out` drained releases its game object
    /// (`0x14034B6C0(+28, 1, 1)`); its `Sound RTPCs` values are kept, so the
    /// new game object of the reopened loop gets them at once. A loop whose
    /// gate reopened first keeps its game object.
    #[test]
    fn a_held_loops_emitter_is_released_and_its_reopening_binds_a_new_one() {
        let mut e = LoopEmitters::default();
        let owner = id(1);
        e.bind(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN, || id(5));
        let set = (RtpcTarget::Attachment(1), SoundOp::SetGameParameter { owner: Some(owner), parameter: 4, value: 0.25, ramp_ms: 0.0 });
        assert_eq!(e.route_rtpc_ops(vec![set], |_, _| true)[0].1, SoundOp::SetGameParameter { owner: Some(id(5)), parameter: 4, value: 0.25, ramp_ms: 0.0 });
        // Reopened before its `out` drained: the same game object.
        assert!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Live, |_| false).is_empty());
        assert_eq!(e.emitter(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN), Some(id(5)));
        // Held and drained: released (idle: its first pass unregisters it).
        assert_eq!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Held, |_| false), vec![id(5)]);
        assert_eq!(e.emitter(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN), None);
        // The gate opens: a new game object, the kept value replayed on it.
        assert_eq!(e.bind(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN, || id(6)), Some(id(6)));
        assert_eq!(e.replay(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN), vec![SoundOp::SetGameParameter { owner: Some(id(6)), parameter: 4, value: 0.25, ramp_ms: 0.0 }]);
        // A deleted record forgets its values.
        assert_eq!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Gone, |_| false), vec![id(6)]);
        e.bind(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN, || id(7));
        assert!(e.replay(owner, ProducerKind::Attachment, 1, ATTACHMENT_RUN).is_empty());
    }

    /// H4 handler case `0x19`: each message 25 makes its own effect loop
    /// record, and the update gives each record its own `+28`, so two runs
    /// of one effect on one owner using the same loop slot are two game
    /// objects; one run's end releases only its own.
    #[test]
    fn two_runs_of_one_effect_slot_get_two_emitters() {
        let mut e = LoopEmitters::default();
        let owner = id(1);
        assert_eq!(e.bind(owner, ProducerKind::Effect, 0, 1, || id(7)), Some(id(7)));
        assert_eq!(e.bind(owner, ProducerKind::Effect, 0, 2, || id(8)), Some(id(8)), "another run: its own game object");
        let role = RoleId { owner, producer: ProducerKind::Effect, ordinal: 0, part: 0 };
        assert_eq!(e.route_role(role, Some(1)).owner, id(7));
        assert_eq!(e.route_role(role, Some(2)).owner, id(8));
        assert_eq!(e.route(owner, ProducerKind::Effect, 0, 2), id(8));
        assert_eq!(e.bindings_of(owner), vec![(ProducerKind::Effect, 0, 1, id(7)), (ProducerKind::Effect, 0, 2, id(8))]);
        // Run 1 ends (its record deleted after its `out` drained).
        assert_eq!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, run| if run == 1 { LoopUse::Gone } else { LoopUse::Live }, |_| false), vec![id(7)]);
        assert_eq!(e.emitter(owner, ProducerKind::Effect, 0, 2), Some(id(8)));
    }

    /// Feedback ending `requests`.
    fn ended(world: &mut SoundWorld, requests: &[crate::sound::sound_ids::RequestId]) -> SoundBatch {
        let ended: Vec<PlaybackFeedback> = requests.iter().map(|request| PlaybackFeedback::Ended { request: *request, reason: SilenceReason::Cancelled, frame: 0 }).collect();
        world.feedback(&ended)
    }

    /// H4 `0x140212350` case 5: the gate closes, the `out` posts and drains,
    /// and the game object is released (`StopOwner` once its grace ran out:
    /// none, it is idle); the gate opens again and the loop's start posts on
    /// a new game object with its own `player_type` switch.
    #[test]
    fn a_reopened_gate_after_the_out_drained_posts_on_a_new_emitter() {
        let mut world = SoundWorld::new(W, gated_plan(false));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        let on = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let (_, start, first) = posts(&on).into_iter().find(|(n, _, _)| n == "play_engine").expect("the gate opened");
        let off = advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        let (_, out, on_emitter) = posts(&off).into_iter().find(|(n, _, _)| n == "stop_engine").expect("the gate closed: `out`");
        assert_eq!(on_emitter, first, "the `out` plays on the loop's game object");
        ended(&mut world, &[start, out]);
        let drained = advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        assert!(drained.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { owner, .. } if *owner == first)), "released once drained: {:?}", drained.ops);
        let again = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let (_, _, second) = posts(&again).into_iter().find(|(n, _, _)| n == "play_engine").expect("the gate opened again");
        assert_ne!(second, first, "a new game object");
        assert!(switched(&again).contains(&second), "the new game object's `player_type`: {:?}", again.ops);
    }

    /// H4 `0x140212350` case 5 with the record audible again: back to state 2
    /// on the same game object while the `out` still plays.
    #[test]
    fn a_gate_reopened_before_the_out_drained_keeps_its_emitter() {
        let mut world = SoundWorld::new(W, gated_plan(false));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        let on = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let (_, _, first) = posts(&on).into_iter().find(|(n, _, _)| n == "play_engine").expect("the gate opened");
        let off = advance(&mut world, &mut clock, &[pose(f32::NAN)], &[]);
        assert!(posts(&off).iter().any(|(n, _, _)| n == "stop_engine"));
        let again = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let (_, _, second) = posts(&again).into_iter().find(|(n, _, _)| n == "play_engine").expect("the gate opened again");
        assert_eq!(second, first);
        assert!(!switched(&again).contains(&first), "no new registration");
    }

    /// The vehicle's engine flagged `Implicit speed RPTC`, its alarm not,
    /// and a flagged effect loop.
    fn speed_plan() -> SoundPlan {
        let mut p = plan_from(false);
        let mut alarm = planned_loop(&p, "sound\\alarm_loop");
        alarm.flags.implicit_speed_rtpc = false;
        add_loop(&mut p, alarm);
        add_sound(&mut p, wwise_sound("sound\\fx_in", "play_fx"));
        let mut l = looping("sound\\fx_loop", false);
        l.tracks[0].r#in = Some("sound\\fx_in".to_owned());
        l.flags.implicit_speed_rtpc = true;
        add_loop(&mut p, l);
        add_smoke(&mut p);
        p
    }

    /// H4 `0x140212350` case 4 (H2AMP `0x14020E020`): `looping_sound_speed`
    /// only for a definition flagged `Implicit speed RPTC` on an object
    /// record (an attachment's loop), never for an effect loop (type 3);
    /// `looping_scale` for every loop, 1 with no scale function
    /// (`object_get_function_value`: function 0 → 1) and 1 for an effect
    /// loop whose row binds no scale event (`0x140375D30`).
    #[test]
    fn loop_speed_needs_implicit_speed_rptc_on_an_object_record_and_scale_goes_to_every_loop() {
        let mut world = SoundWorld::new(W, Arc::new(speed_plan()));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let on = |batch: &SoundBatch, name: &str| posts(batch).iter().find(|(n, _, _)| n == name).map(|(_, _, e)| *e).expect(name);
        let (engine, alarm) = (on(&first, "play_engine"), on(&first, "play_alarm"));
        let started = StepEventKind::EffectStarted { effect: "fx\\smoke".to_owned(), event: 0, part: 0, instance: 1, scale: None, power: None, marker: None };
        let batch = advance_with(&mut world, &mut clock, &[], &[], vec![started]);
        let fx = on(&batch, "play_fx");
        let speeds: Vec<Option<OwnerId>> = parameters(&first, wwise_short_id("looping_sound_speed")).into_iter().chain(parameters(&batch, wwise_short_id("looping_sound_speed"))).map(|(o, _)| o).collect();
        assert_eq!(speeds, vec![Some(engine)], "the flagged attachment loop only");
        let scales: Vec<(Option<OwnerId>, f32)> = parameters(&first, wwise_short_id("looping_scale")).into_iter().chain(parameters(&batch, wwise_short_id("looping_scale"))).collect();
        for e in [engine, alarm, fx] {
            assert!(scales.contains(&(Some(e), 1.0)), "{e}: {scales:?}");
        }
    }

    /// H4 handler case `0x19`: two runs of one effect on one owner, each with
    /// its own loop record, post their starts on two game objects.
    #[test]
    fn two_concurrent_effect_runs_post_on_two_emitters() {
        let mut world = SoundWorld::new(W, Arc::new(speed_plan()));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let run = |instance| StepEventKind::EffectStarted { effect: "fx\\smoke".to_owned(), event: 0, part: 0, instance, scale: None, power: None, marker: None };
        let batch = advance_with(&mut world, &mut clock, &[], &[], vec![run(1), run(2)]);
        let fx: Vec<OwnerId> = posts(&batch).into_iter().filter(|(n, _, _)| n == "play_fx").map(|(_, _, e)| e).collect();
        assert_eq!(fx.len(), 2, "{:?}", batch.ops);
        assert_ne!(fx[0], fx[1], "each run's record has its own game object");
        let switches = switch_values(&batch);
        for e in &fx {
            assert_eq!(switches.iter().filter(|(o, _)| o == e).map(|(_, v)| *v).collect::<Vec<_>>(), vec![wwise_short_id("non_player")]);
        }
    }

    /// H4 `0x140E411F0` → `0x140370D10`: an attached effect is detached
    /// with its owner, not deleted (runtime flag `0x40000000` is set on no
    /// creation path of an attachment's effect: `0x140E362A0` →
    /// `0x140373400` → `0x140371DA0`), so its loop plays on where the owner
    /// last was: the removal neither cuts its start nor posts its `out`.
    /// When the run ends (`0x140375AC0` → `0x140375BE0` → message 32,
    /// `0x140205FD0`) the loop gets stop intent: its `out` posts on its own
    /// game object, and the emitter goes once both posts ended.
    #[test]
    fn a_removed_owners_effect_loop_plays_on_until_its_run_ends() {
        let mut p = speed_plan();
        add_sound(&mut p, wwise_sound("sound\\fx_out", "stop_fx"));
        let mut l = planned_loop(&p, "sound\\fx_loop");
        l.tracks[0].out = Some("sound\\fx_out".to_owned());
        add_loop(&mut p, l);
        let mut world = SoundWorld::new(W, Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let started = StepEventKind::EffectStarted { effect: "fx\\smoke".to_owned(), event: 0, part: 0, instance: 1, scale: None, power: None, marker: None };
        let batch = advance_with(&mut world, &mut clock, &[], &[], vec![started]);
        let (_, start, fx) = posts(&batch).into_iter().find(|(n, _, _)| n == "play_fx").expect("the effect loop's start");
        let removed = advance(&mut world, &mut clock, &[], &[VEHICLE]);
        assert!(!posts(&removed).iter().any(|(n, _, _)| n == "stop_fx"), "detached, still playing: {:?}", removed.ops);
        assert!(!cancels(&removed).contains(&start), "not cut: {:?}", removed.ops);
        let later = advance(&mut world, &mut clock, &[], &[VEHICLE]);
        assert!(!later.ops.iter().any(|op| matches!(op, SoundOp::StopOwner { owner, .. } if *owner == fx)), "its game object lives: {:?}", later.ops);
        assert!(!cancels(&later).contains(&start));
        // The run ends: the removed owner's detached loop takes stop intent.
        let end = StepEventKind::EffectEnded { effect: "fx\\smoke".to_owned(), cancelled: false, instance: 1 };
        let ended_run = advance_with(&mut world, &mut clock, &[], &[VEHICLE], vec![end]);
        let (_, out, on_emitter) = posts(&ended_run).into_iter().find(|(n, _, _)| n == "stop_fx").expect("stop intent posts the `out`");
        assert_eq!(on_emitter, fx);
        assert!(!cancels(&ended_run).contains(&start));
        assert!(!cancels(&ended_run).contains(&out));
        let mut gone: Vec<OwnerId> = Vec::new();
        let unregistered = |batch: &SoundBatch| batch.ops.iter().filter_map(|op| if let SoundOp::StopOwner { owner, .. } = op { Some(*owner) } else { None }).collect::<Vec<_>>();
        gone.extend(unregistered(&ended(&mut world, &[start, out])));
        for _ in 0..3 {
            gone.extend(unregistered(&advance(&mut world, &mut clock, &[], &[VEHICLE])));
        }
        assert_eq!(gone.iter().filter(|o| **o == fx).count(), 1, "{gone:?}");
    }

    /// H4 `0x140212350` case 4 (H2AMP `0x14020E020`): only an object record
    /// on a vehicle whose game object was registered as a player and that
    /// is no longer one takes the record flag `0x1000` release.
    #[test]
    fn playerness_lost_needs_a_vehicle_loop_registered_as_a_player() {
        assert!(playerness_lost(true, true, true, false));
        assert!(!playerness_lost(true, true, true, true), "still a player");
        assert!(!playerness_lost(true, true, false, true), "becoming a player keeps the game object");
        assert!(!playerness_lost(true, true, false, false), "never a player");
        assert!(!playerness_lost(true, false, true, false), "not a vehicle (`0x1400D81F0` != 1)");
        assert!(!playerness_lost(false, true, true, false), "an effect record (`+3 != 1`)");
    }

    /// H4 `0x140212350` case 5 with record flag `0x1000`: the game object is
    /// released while the record lives: the binding drains (with its
    /// `out` playing on it), the next bind is a new game object, and the
    /// attachment's `Sound RTPCs` values are replayed on it.
    #[test]
    fn a_playerness_release_drains_the_old_emitter_and_keeps_the_values() {
        use crate::sound::sound_ids::RequestId;
        let mut e = LoopEmitters::default();
        let owner = id(1);
        e.bind(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, || id(5));
        e.note_player(id(5), true);
        assert_eq!(e.registered_player(id(5)), Some(true));
        let set = (RtpcTarget::Attachment(0), SoundOp::SetGameParameter { owner: Some(owner), parameter: 4, value: 0.5, ramp_ms: 0.0 });
        e.route_rtpc_ops(vec![set], |_, _| true);
        let out = RequestId { world: W, serial: 2 };
        e.route_post(out, RoleId { owner, producer: ProducerKind::Attachment, ordinal: 0, part: 1 }, Some(ATTACHMENT_RUN));
        assert_eq!(e.release_for_playerness(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, WWISE_EMITTER_IDLE_GRACE, |_| true), Some(id(5)));
        assert_eq!(e.release_for_playerness(owner, ProducerKind::Attachment, 3, ATTACHMENT_RUN, WWISE_EMITTER_IDLE_GRACE, |_| true), None, "no emitter of its own");
        assert_eq!(e.emitter(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN), None);
        assert_eq!(e.bind(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN, || id(6)), Some(id(6)), "a new game object");
        assert_eq!(e.replay(owner, ProducerKind::Attachment, 0, ATTACHMENT_RUN), vec![SoundOp::SetGameParameter { owner: Some(id(6)), parameter: 4, value: 0.5, ramp_ms: 0.0 }]);
        // The old emitter waits for its `out`, then goes (and its noted
        // playerness with it).
        assert!(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Live, |r| r == out).is_empty());
        let mut gone = Vec::new();
        for _ in 0..4 {
            gone.extend(e.sweep(6, WWISE_EMITTER_IDLE_GRACE, |_, _, _, _| LoopUse::Live, |_| false));
        }
        assert_eq!(gone, vec![id(5)]);
        assert_eq!(e.registered_player(id(5)), None);
    }

    /// [`player_vehicle_plan`] with an `out` on the engine loop.
    fn player_vehicle_plan_with_out(use_vehicle_parent: bool) -> Arc<SoundPlan> {
        let mut plan = (*player_vehicle_plan(use_vehicle_parent)).clone();
        add_sound(&mut plan, wwise_sound("sound\\engine_out", "stop_engine"));
        let mut l = planned_loop(&plan, "sound\\engine_loop");
        l.tracks[0].out = Some("sound\\engine_out".to_owned());
        add_loop(&mut plan, l);
        Arc::new(plan)
    }

    fn set_player(world: &mut SoundWorld, on: bool) {
        let mut settings = world.settings().clone();
        settings.player_controlled = on;
        world.set_settings(settings);
    }

    /// H4 `0x140212350` case 4 → 5 → 2 with record flag `0x1000` (H2AMP
    /// `0x14020E020`): turning "Player controlled" off makes the
    /// player-driven vehicle's engine loop, registered as a player, post
    /// its `out` on that game object, then start again on a new game object
    /// registered `non_player`. The owner's own emitter only changes its
    /// switch (message 42). Turning it back on restarts nothing: the loop's
    /// game object keeps its `non_player` switch.
    #[test]
    fn a_vehicle_loop_that_loses_its_playerness_moves_to_a_new_game_object() {
        let mut world = SoundWorld::new(W, player_vehicle_plan_with_out(false));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let (_, _, engine) = posts(&first).into_iter().find(|(n, _, _)| n == "play_engine").expect("engine");
        assert!(switch_values(&first).contains(&(engine, wwise_short_id("player"))), "{:?}", first.ops);
        set_player(&mut world, false);
        let off = advance(&mut world, &mut clock, &[], &[]);
        let (_, _, out_on) = posts(&off).into_iter().find(|(n, _, _)| n == "stop_engine").expect("the `out` posts");
        assert_eq!(out_on, engine, "on the game object it played on");
        assert!(!switch_values(&off).contains(&(engine, wwise_short_id("non_player"))), "a loop's game object is not switched: {:?}", off.ops);
        let owner = switch_values(&off).into_iter().find(|(_, v)| *v == wwise_short_id("non_player")).map(|(o, _)| o).expect("the owner's switch (message 42)");
        assert_ne!(owner, engine);
        // Case 5 the next update (state 2, the game object released): no
        // start yet; the allocation and the start the update after.
        let between = advance(&mut world, &mut clock, &[], &[]);
        assert!(!posts(&between).iter().any(|(n, _, _)| n == "play_engine"), "two updates after the `out`, not one: {:?}", between.ops);
        let again = advance(&mut world, &mut clock, &[], &[]);
        let (_, _, second) = posts(&again).into_iter().find(|(n, _, _)| n == "play_engine").expect("the start again");
        assert_ne!(second, engine, "a new game object");
        assert_eq!(switch_values(&again).into_iter().filter(|(o, _)| *o == second).map(|(_, v)| v).collect::<Vec<_>>(), vec![wwise_short_id("non_player")]);
        set_player(&mut world, true);
        for _ in 0..3 {
            let batch = advance(&mut world, &mut clock, &[], &[]);
            assert!(!posts(&batch).iter().any(|(n, _, _)| n == "stop_engine" || n == "play_engine"), "becoming a player restarts nothing: {:?}", batch.ops);
            assert!(!switch_values(&batch).iter().any(|(o, _)| *o == second), "{:?}", batch.ops);
        }
    }

    /// Under `Use vehicle parent for playerness` the vehicle with no vehicle
    /// parent was never a player (`0x140204BC0`), so its loop's record flag
    /// `0x4000` is clear and the toggle restarts nothing.
    #[test]
    fn a_vehicle_loop_never_registered_as_a_player_does_not_restart() {
        let mut world = SoundWorld::new(W, player_vehicle_plan_with_out(true));
        let mut clock = WorldClock::new(60.0);
        advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        set_player(&mut world, false);
        for _ in 0..3 {
            let batch = advance(&mut world, &mut clock, &[], &[]);
            assert!(!posts(&batch).iter().any(|(n, _, _)| n == "stop_engine" || n == "play_engine"), "{:?}", batch.ops);
        }
    }

    /// H4 `0x140212350` case 4: `looping_sound_speed` is the magnitude of the
    /// object's velocity (object floats 34..36, `+136`), not its ground speed
    /// (`OwnerPose::speed`, the footstep gait's input).
    #[test]
    fn loop_speed_is_the_objects_velocity_not_its_ground_speed() {
        let mut world = SoundWorld::new(W, plan(false));
        let mut clock = WorldClock::new(60.0);
        let first = advance(&mut world, &mut clock, &[pose(1.0)], &[]);
        let engine = posts(&first).iter().find(|(n, _, _)| n == "play_engine").map(|(_, _, e)| *e).expect("engine");
        let speed_id = wwise_short_id("looping_sound_speed");
        assert_eq!(parameters(&first, speed_id).into_iter().filter(|(o, _)| *o == Some(engine)).map(|(_, v)| v).collect::<Vec<_>>(), vec![0.0]);
        // A ground speed alone: the object does not move.
        let still = advance(&mut world, &mut clock, &[OwnerPose { speed: Some(9.0), ..pose(1.0) }], &[]);
        assert!(parameters(&still, speed_id).iter().all(|(o, _)| *o != Some(engine)), "unchanged at 0: {:?}", still.ops);
        let moving = OwnerPose { speed: Some(9.0), velocity: [6.0, 0.0, -8.0], ..pose(1.0) };
        let batch = advance(&mut world, &mut clock, &[moving], &[]);
        let sent: Vec<f32> = parameters(&batch, speed_id).into_iter().filter(|(o, _)| *o == Some(engine)).map(|(_, v)| v).collect();
        assert_eq!(sent.len(), 1, "{:?}", batch.ops);
        assert!((sent[0] - 10.0).abs() < 1e-3, "{sent:?}");
    }
}
