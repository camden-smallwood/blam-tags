//! Halo 2: the remastered peer of a `combine all 3d playback` loop.
//!
//! In the remastered edition every classic looping-sound record gets its
//! own remastered peer record: attachment wrapper `0x44F450` creates the
//! object's record (`0x44F8D0`) and then calls `0x455790`, which copies
//! record bytes 2–31 (object, marker, functions), swaps in the `remastered
//! looping sound` definition at `+12` and links the pair
//! (h2-paired-loops.md "Creation and refresh"). The record walk refreshes
//! each record with **its own** definition (`0x457FB0` →
//! `0x4F3B30(record +12, …, identifier = the record)`), and `0x4F3B30`
//! keys the sound-manager loop by the definition alone only when **that**
//! definition sets `combine all 3d playback` (definition `+16` sign bit →
//! identifier `0x52B280(definition, 3)`; otherwise the record's identifier,
//! one loop per record). `halo2_tag_test`, read for this module:
//! `0x44F450`, `0x457FB0`, `0x4F3B30` (its keying prologue).
//!
//! So a combined classic loop's peer is per instance unless the peer's
//! own definition combines, and an uncombined classic loop whose peer
//! combines shares one remastered loop. The controller's built-in peer
//! (`LoopingSoundController::create_peer`) lives inside the instance that
//! runs the controller, which for a combined classic loop is the shared
//! host: one remastered voice at the classic loop's summed levels. As
//! every producer's record has a peer record of its own (`0x455790` is
//! called by every record creator, [`SoundWorld::h2_split_peer_definition`]),
//! the world runs the peer of every owner loop as its own loop
//! slot on each instance (the classic controller gets the definition
//! without its redirect, [`SoundWorld::h2_controller_definition`]), and the
//! slot takes the ordinary path: [`SoundWorld::join_combined`] keyed by the
//! peer's own definition, the class's per-tag limit and preemption by age
//! through admission like any uncombined loop.
//!
//! Edition and stop rules are the controller's peer rules:
//!
//! - The peer is created only in remastered mode (`0x455790` checks the
//!   mode); a toggle to remastered creates a missing one at the next
//!   update, as `LoopingSoundController::apply_edition` does for its own
//!   peer (h2-paired-loops.md: an editor recommendation; the game did not
//!   create it in the tested updates). Traced for this: the edition byte
//!   `0x455790` tests (`0xF5BE04`, read through `0x4085BF`; `0x4079F0`
//!   returns 1) has no writer in `halo2_tag_test` (its only references
//!   are reads: `0x4085BF`, `0x450F10`, `0x48FF70` ×3, `0x4D4C00`; it is
//!   not one of the debug globals `0x4512A0` registers), so the toggle is
//!   the host's and the module has no handler for it; `0x455790`'s only
//!   callers are the record creators (`0x44F450`, `0x44F760`, `0x4548D0`,
//!   `0x451D10` ×2, `0x455BF0`, `0x456F20` ×2 (a script command at
//!   `0x627400` that restarts the scripted loops), `0x457D20`), so an
//!   existing record gets no peer on a toggle. The preview's toggle peer
//!   follows the copy rule: `0x455790` copies record bytes 2–31 **as they
//!   stand**, so a peer made for a record that has run copies its `+2` (0
//!   or 1) and is refreshed as a continue (no `in`), where a peer made
//!   with its record copies 3 and starts (`sound_range_halo2` §4,
//!   [`SoundWorld::h2_ensure_split_peer_with`]).
//! - Edition muting is each controller's own (`legacy only` /
//!   `remastered only`).
//! - A normal stop of the original reaches the peer only in remastered
//!   mode (`0x455850` → `0x455720`: commands `(2, 2)` remastered, `(2, 1)`
//!   legacy); a forced stop retires both. The sites that force-stop an
//!   owner's loops (removal, lapse, range, retirement) walk every slot, so
//!   only the original's own stops are forwarded here.
//!
//! Range: the record walk `0x451950` visits every record, the peer's too,
//! and `0x457FB0` gates each one on **its own** definition: it fetches the
//! `lsnd` at the record's `+12` (the peer's: `0x455790` writes the
//! original definition's `+12` redirect there) and tests a listener
//! against that definition's runtime maximum (`+32`) unless the source
//! overrides it (`0x44FBC0` source flag `0x8`, from the object's sound
//! scenery, which the peer shares: the record copy keeps the object), and
//! skips the test when **that** definition is `fake spatialization with
//! distance`. The cluster gate is the object's, the same for both. So the
//! peer slot stops when no listener is within the peer's own range and
//! comes back when one is, apart from its original
//! ([`SoundWorld::h2_refresh_peer_range`]); the original's range stop does
//! not reach it ([`SoundWorld::h2_stop_without_peer`]). `halo2_tag_test`,
//! read for this: `0x451950`, `0x455790`, `0x457FB0`, `0x44FBC0`.
//!
//! Every owner loop (an attachment or an effect's loop) runs its peer as
//! its own slot, whether or not either side combines: every record creator
//! of the pool calls `0x455790` (attachments `0x44F450`, script loops
//! `0x455BF0` / `0x457D20`, effect loops `0x44F760`, impact loops
//! `0x4548D0`, background records `0x451D10`;
//! [`SoundWorld::h2_split_peer_definition`]). Range gating of the peer
//! record on its own definition is the attachment walk's here
//! ([`SoundWorld::h2_refresh_peer_range`]) and, for an effect's records
//! (original and peer alike, each on its own definition), the effect
//! record walk's ([`SoundWorld::h2_refresh_effect_ranges`]); the controller's built-in peer
//! remains only for the environment's background loops, which have no
//! object, combine or range to tell the two apart.

use super::*;
use crate::sound::sound_range_halo2::{H2RecordState, H2Refresh};

/// Halo 2: the record walk's state of an owner's looping-sound records
/// (`crate::sound::sound_range_halo2` §4), by which a record's loop,
/// created again after the walk stopped refreshing it, is refreshed as a
/// continue (no `in`) or a start.
#[derive(Debug, Clone, Default)]
pub(super) struct H2Records {
    /// Each attachment record's state byte `+2` and refreshed flag, keyed
    /// as the owner's `out_of_range`: the ordinal (the original record,
    /// `0x44F8D0`) or `ordinal | H2_PEER_RANGE_KEY` (its remastered peer,
    /// `0x455790`). Stepped once per game update by the walk
    /// ([`SoundWorld::h2_walk_attachment_record`],
    /// [`SoundWorld::h2_refresh_peer_range`]).
    pub(super) attachments: HashMap<u32, H2RecordState>,
    /// The effect records (`0x44F760`) whose loop the walk has refreshed,
    /// by ordinal, effect slot and definition (lowercase): their `+2` is
    /// 0 or 1. An effect record's activity is fixed and active (`+4 =
    /// 0x0101`, §4), so its `+2` leaves 3 only by an in-range refresh and
    /// does not return to it (the `not a loop` impulse's 3 is not
    /// modelled, §4); "has run" is the whole of its state. Read when a
    /// peer is made for it ([`SoundWorld::h2_ensure_split_peer_with`]).
    pub(super) effects_ran: HashSet<(u32, EffectSlot, String)>,
    /// Each attachment record's absolute index in the looping-sound record
    /// pool (`lp_6`), keyed as [`Self::attachments`]. `0x451950` walks the
    /// pool in index order (`0x4A1E60`), and a new record takes the lowest
    /// free index (`datum_new`, Ares `data.cpp:374`: the first index not
    /// in use from `first_possibly_free_absolute_index`, which a delete
    /// lowers), so the order is creation order with freed slots reused
    /// ([`SoundWorld::h2_allocate_record_slot`]). Read for which record
    /// recreates a shared `combine all 3d playback` loop
    /// ([`SoundWorld::h2_shared_return_continues`]).
    pub(super) pool: HashMap<u32, u32>,
    /// Each effect record's absolute index in the same pool, by the
    /// record family (the effect slot's ordinal and run slot): the
    /// original (`0x44F760`) and, in remastered mode, its peer (`0x455790`,
    /// called right after it), each with its definition's path
    /// (lowercase), in creation order. A family lives while a slot of it
    /// does (running or held, not stopping: the record goes with its
    /// effect); a dead one frees its indices at the next allocation
    /// ([`SoundWorld::h2_free_record_index`]).
    pub(super) effect_pool: HashMap<(u32, EffectSlot), Vec<(String, u32)>>,
    /// Each attachment record's refresh at its last walk, with the walk's
    /// stamp (the world's per-update counter), keyed as
    /// [`Self::attachments`].
    pub(super) walked: HashMap<u32, (i32, H2Refresh)>,
}

/// What the walk did with an attachment's own record this update
/// ([`SoundWorld::h2_walk_attachment_record`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct H2Walk {
    /// Should its loop be created again now, the refresh is the loop
    /// command (no `in`) ([`returns_continuing`]).
    pub(super) continuing: bool,
    /// The refresh the walk passed `0x4F3B30`.
    pub(super) refresh: H2Refresh,
}

/// Whether a record's loop, created by this update's walk, is created by
/// the loop command: the refresh the walk passed, else (no refresh of the
/// record's own this update: a shared `combine all 3d playback` loop
/// refreshed by another record) the record's `+2` before the walk, when
/// it is active (`crate::sound::sound_range_halo2` §3–§4).
fn returns_continuing(before: H2RecordState, refresh: H2Refresh, active: bool) -> bool {
    match refresh {
        H2Refresh::Continue => true,
        H2Refresh::Start => false,
        H2Refresh::None | H2Refresh::Stop => active && before.continues(),
    }
}

/// The seed salt of a peer slot's own generator (the controller's peer
/// takes `seed ^ 0x5045_4552`, "PEER").
const PEER_SEED_SALT: u64 = 0x5045_4552;

/// The bit that keys an attachment's remastered peer record in its owner's
/// `out_of_range` map (`ordinal | H2_PEER_RANGE_KEY`), apart from the
/// original's (keyed by the ordinal alone, a `u16`): a preview key, not a
/// game value.
pub(super) const H2_PEER_RANGE_KEY: u32 = 1 << 31;

impl SoundWorld {
    /// The definition of loop `looping`'s remastered peer when the world
    /// runs that peer as its own slot: Halo 2 and a redirect that is
    /// prepared. `None` on another title or when there is no peer.
    ///
    /// Every producer's record gets a peer record of its own through
    /// `0x455790` (halo2_tag_test, every caller read): the attachment
    /// wrapper `0x44F450`, the script loop `0x455BF0` (`game_sound.cpp:2158`,
    /// directly for one branch and through `0x457D20` → `0x44F8D0` for the
    /// other), the effect loop `0x44F760` (from `0x518970`, the effect's
    /// `looping sound`, `effects.cpp:1343`), the impact loop `0x4548D0`
    /// (from `0x5260C0`, `impacts.cpp`) and both background records of
    /// `0x451D10` (the structure's background sounds and the cluster
    /// sound). The two record creators of the pool are `0x44F8D0`, whose
    /// only callers (`0x44F450`, `0x457D20`) call `0x455790` after it, and
    /// those wrappers. So the peer is always its own record: the walk
    /// `0x451950` → `0x457FB0` refreshes it on **its own** definition (the
    /// record's `+12`), which the controller's built-in peer, living inside
    /// its original's controller, could not be. The world's owner loops
    /// (attachments and effects) therefore always split; the controller's
    /// built-in peer remains only for the environment's background loops,
    /// which have no object, no combine and no range gate, so one record
    /// inside the other plays the same.
    pub(super) fn h2_split_peer_definition(&self, looping: &LoopingSoundDefinition) -> Option<Arc<LoopingSoundDefinition>> {
        if self.plan.game != GameId::Halo2 {
            return None;
        }
        let redirect = looping.remastered.as_deref()?;
        if redirect.eq_ignore_ascii_case(&looping.path) {
            return None;
        }
        self.plan.looping(redirect)
    }

    /// Whether loop `l` is an object's `lsnd` attachment record (producer
    /// [`ProducerKind::Attachment`], no effect slot): the records whose
    /// peer the attachment walk range-gates on its own definition
    /// ([`Self::h2_refresh_peer_range`]).
    pub(super) fn h2_is_attachment_record(l: &OwnerLoop) -> bool {
        l.producer == ProducerKind::Attachment && l.effect.is_none()
    }

    /// The definition an owner loop's controller of `looping` runs: the
    /// authored one, except where the remastered peer runs as its own slot
    /// ([`Self::h2_split_peer_definition`]), where the redirect is cleared
    /// so the controller creates no built-in peer.
    pub(super) fn h2_controller_definition(&self, looping: &Arc<LoopingSoundDefinition>) -> Arc<LoopingSoundDefinition> {
        if self.h2_split_peer_definition(looping).is_none() {
            return Arc::clone(looping);
        }
        let mut own = (**looping).clone();
        own.remastered = None;
        Arc::new(own)
    }

    /// The slot of owner `index`'s loop `slot`'s peer: the same producer,
    /// ordinal and effect slot, playing `peer_path`, not stopping.
    fn h2_peer_slot(&self, index: usize, slot: usize, peer_path: &str) -> Option<usize> {
        let owner = self.owners.get(index)?;
        let l = owner.loops.get(slot)?.as_ref()?;
        let key = (l.producer, l.ordinal, l.effect);
        owner.loops.iter().enumerate().find_map(|(i, p)| {
            let p = p.as_ref()?;
            (i != slot && !p.stopping && (p.producer, p.ordinal, p.effect) == key && p.looping.path.eq_ignore_ascii_case(peer_path)).then_some(i)
        })
    }

    /// Give owner `index`'s running loop `slot` its remastered peer slot if
    /// it needs one and has none (remastered mode only, `0x455790`), and
    /// start it: a copy of the instance's record (marker, scale functions,
    /// rests, `turn off with`, effect slot and scale: `0x455790` copies
    /// record bytes 2–31) over the peer's definition, its own generator.
    /// The peer's start joins the peer definition's shared loop when that
    /// definition combines ([`Self::join_combined`]), else it is the
    /// instance's own loop.
    pub(super) fn h2_ensure_split_peer(&mut self, index: usize, slot: usize, batch: &mut SoundBatch) {
        self.h2_ensure_split_peer_with(index, slot, false, batch);
    }

    /// [`Self::h2_ensure_split_peer`]; `from_update`: called from the
    /// original's update (its loop was already running: the peer is made
    /// after a toggle to remastered), not its start.
    ///
    /// The peer record copies its original's state byte as it stands
    /// (`0x455790`, `sound_range_halo2` §4): made with its original (state
    /// 3) it starts (`in` played); made after the original has run (`+2`
    /// 0 or 1) it is refreshed as a continue, the loop command
    /// ([`LoopingSoundController::set_continue_start`]). An attachment's
    /// peer reads the tracked record ([`H2Records::attachments`]); an
    /// effect's, whether its original has run ([`H2Records::effects_ran`]).
    pub(super) fn h2_ensure_split_peer_with(&mut self, index: usize, slot: usize, from_update: bool, batch: &mut SoundBatch) {
        // An effect record's original that runs has been refreshed.
        let effect_ran_before = self.h2_note_effect_record_ran(index, slot);
        if !self.settings.h2_remastered {
            return;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return };
        if !self.owners[index].present || l.stopping || l.waiting.is_some() {
            return;
        }
        let Some(peer) = self.h2_split_peer_definition(&l.looping) else { return };
        if self.h2_peer_slot(index, slot, &peer.path).is_some() {
            return;
        }
        // An attachment's peer record has its own range gate (`0x457FB0`
        // on the peer's definition; module doc): a peer out of its own
        // range is not started with its original, and one already stopped
        // for range comes back only through the walk
        // ([`Self::h2_refresh_peer_range`]).
        let mut continuing = false;
        if Self::h2_is_attachment_record(l) {
            let key = l.ordinal | H2_PEER_RANGE_KEY;
            if self.owners[index].out_of_range.contains_key(&key) {
                return;
            }
            let ordinal = l.ordinal;
            let planned = self.owners[index].planned.attachments.iter().find(|a| u32::from(a.ordinal) == ordinal).cloned();
            // Made now (a toggle): a copy of the original's record.
            let copied = self.h2_copy_peer_record(index, ordinal);
            if let Some(a) = planned.as_ref()
                && !self.h2_peer_record_refreshes(index, a, &peer)
            {
                // The copy's first walk fails the range: `0x100` cleared,
                // `+2` kept, so its return reads the copied byte.
                if copied && let Some(s) = self.owners[index].h2_records.attachments.get_mut(&key) {
                    s.refreshed = false;
                }
                self.owners[index].out_of_range.insert(key, false);
                self.h2_note_peer_out_of_range(index, a, &peer);
                return;
            }
            // The copy's first walk (a record made with its original was
            // walked with it, `h2_refresh_peer_range`); its refresh is the
            // one that creates the loop.
            if copied && let Some(a) = planned.as_ref() {
                self.h2_step_record(index, key, a, &peer);
            }
            continuing = self.owners[index].h2_records.attachments.get(&key).is_some_and(|s| s.state == 1);
        } else if Self::h2_is_effect_record(l) {
            continuing = from_update || effect_ran_before;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return };
        let owner = &self.owners[index];
        let seed = SoundRandom::seeded(&[u64::from(owner.id.slot), u64::from(owner.id.generation), u64::from(l.ordinal), u64::from(l.effect.map_or(0, |e| e.instance)), PEER_SEED_SALT]).0;
        let mut controller = LoopingSoundController::new(self.h2_controller_definition(&peer), seed);
        if continuing {
            controller.set_continue_start();
        }
        let (owner_id, producer, ordinal, classic) = (owner.id, l.producer, l.ordinal, l.looping.path.clone());
        let copy = OwnerLoop {
            ordinal: l.ordinal,
            producer: l.producer,
            looping: Arc::clone(&peer),
            controller,
            marker: l.marker.clone(),
            primary_scale: l.primary_scale.clone(),
            secondary_scale: l.secondary_scale.clone(),
            primary_rest: l.primary_rest,
            secondary_rest: l.secondary_rest,
            turn_off_with: l.turn_off_with.clone(),
            effect: l.effect,
            fixed_scale: l.fixed_scale,
            stopping: false,
            waiting: None,
            combined: Combined::No,
        };
        let shared = self.combines(index, &peer);
        let role = self.role(owner_id, producer, ordinal, 0);
        // The record creator that called `0x455790` for this producer.
        let creator = if producer == ProducerKind::Effect { "0x518970 → 0x44F760" } else { "0x44F450" };
        self.record_owner_once(
            index,
            format!("h2 peer:{producer:?}:{ordinal}"),
            Some(role),
            SilenceReason::GameLimit,
            if shared {
                format!("{classic}: its remastered peer {} is `combine all 3d playback`: the instance's peer record joins the one loop of that definition (halo2_tag_test {creator} → 0x455790, 0x457FB0 → 0x4F3B30)", peer.path)
            } else {
                format!("{classic}: its remastered peer {} is not combined: this instance plays its own remastered loop, under the class's per-tag limit (halo2_tag_test {creator} → 0x455790, 0x457FB0 → 0x4F3B30)", peer.path)
            },
        );
        let peer_slot = self.owners[index].add_loop(copy);
        // An effect's peer record takes its pool index after its original
        // (`0x44F760` → `0x455790`); an attachment's took it with its
        // record ([`Self::h2_create_attachment_records`],
        // [`Self::h2_copy_peer_record`]).
        self.h2_allocate_effect_record_slot(index, peer_slot);
        self.drive_loop(index, peer_slot, LoopDrive::Start, batch);
    }

    /// Halo 2: owner `index`'s loop `slot` just joined a running shared
    /// `combine all 3d playback` loop as a member ([`Self::join_combined`]).
    /// Its record's refresh found the loop (`0x4F3B30` keys it by the
    /// definition), so nothing is created; but under refresh state 0 (a
    /// start: a new record, `+2 = 3`, or one returning after the stop
    /// refresh) `0x4F3B30` still plays each track's `in` on the loop
    /// (`!refresh_state && track +32 != NONE`, read whole for this): the
    /// host's controller replays them ([`LoopingSoundController::replay_in`]).
    /// A member refreshed as a continue (its controller set for the loop
    /// command, [`LoopingSoundController::continues_on_start`]) plays
    /// nothing.
    pub(super) fn h2_replay_shared_in(&mut self, index: usize, slot: usize, batch: &mut SoundBatch) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return };
        // Nothing to play without a track `in` (`track +32 != NONE`).
        if l.combined != Combined::Member || l.controller.continues_on_start() || !l.looping.tracks.iter().any(|t| t.r#in.is_some()) {
            return;
        }
        let (path, producer, ordinal) = (l.looping.path.clone(), l.producer, l.ordinal);
        let Some((mut host, mut host_slot)) = self.combined_host(&path) else { return };
        // `0x4F3B30` copies this record's source over the loop's before it
        // walks the tracks, so the `in` it plays is this record's sound
        // (its object, for `0x42F400`'s same-object test): the loop passes
        // to this record's slot first, running and without a restart
        // (`h2_move_shared_host`; the walk's end re-chooses the last
        // refreshed record, `h2_rehost_shared_loops`).
        if (host, host_slot) != (index, slot) && self.h2_move_shared_host(host, host_slot, index, slot, false) {
            // An old host whose record is inactive after its stop refresh
            // is a stopping member (as in `h2_rehost_shared_loops`).
            let old_owner = &mut self.owners[host];
            if let Some(Some(old)) = old_owner.loops.get_mut(host_slot)
                && Self::h2_is_attachment_record(old)
                && old_owner.activity_stopped.contains(&old.ordinal)
            {
                old.stopping = true;
            }
            (host, host_slot) = (index, slot);
        }
        let role = self.role(self.owners[index].id, producer, ordinal, 0);
        let key = format!("shared in:{ordinal}:{}:{}", path.to_ascii_lowercase(), self.now.tick.0);
        self.record_owner_once(
            index,
            key,
            Some(role),
            SilenceReason::GameLimit,
            format!("{path}: `combine all 3d playback`: this record's start refresh finds the shared loop running and plays each track's `in` on it again (halo2_tag_test 0x4F3B30: `!refresh_state && track +32 != NONE`)"),
        );
        self.drive_loop(host, host_slot, LoopDrive::ReplayIn, batch);
    }

    /// The peer slot's part of its original's drive (owner `index`, loop
    /// `slot`), before the original's own:
    ///
    /// - **Update**: create a missing peer after a toggle to remastered
    ///   ([`Self::h2_ensure_split_peer`]).
    /// - **Stop**: a normal stop reaches the peer only in remastered mode,
    ///   a forced one always (`0x455850` → `0x455720`).
    ///
    /// Start is [`Self::h2_ensure_split_peer`] after the original's gate
    /// opened (`drive_loop`); feedback and restores are each slot's own.
    pub(super) fn h2_drive_split_peer(&mut self, index: usize, slot: usize, drive: &LoopDrive<'_>, batch: &mut SoundBatch) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        match drive {
            LoopDrive::Update => self.h2_ensure_split_peer_with(index, slot, true, batch),
            LoopDrive::Stop(how) => {
                let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return };
                let Some(peer) = self.h2_split_peer_definition(&l.looping) else { return };
                if *how == LoopStop::Normal && !self.settings.h2_remastered {
                    return;
                }
                if let Some(peer_slot) = self.h2_peer_slot(index, slot, &peer.path) {
                    self.drive_loop(index, peer_slot, LoopDrive::Stop(*how), batch);
                }
            }
            _ => {}
        }
    }

    /// The host (owner, slot) of the shared `combine all 3d playback` loop
    /// of `path` that is still stopping and that a refresh would run again
    /// ([`LoopingSoundController::resumable_from_stop`]): present, started,
    /// stopped by the stop refresh (not a forced stop) and still playing
    /// its stop. `halo2_tag_test` `0x4F3B30` keys the loop by the
    /// definition alone and deletes it under state 2 only once it has no
    /// component sounds (`+81 == 0`), so until then every record of the
    /// definition finds this datum.
    pub(super) fn h2_combined_stopping_host(&self, path: &str) -> Option<(usize, usize)> {
        if self.plan.game != GameId::Halo2 {
            return None;
        }
        self.owners.iter().enumerate().filter(|(_, o)| o.present).find_map(|(index, o)| {
            o.loops.iter().enumerate().find_map(|(slot, l)| {
                let l = l.as_ref()?;
                (l.combined == Combined::Host && l.stopping && l.waiting.is_none() && l.looping.path.eq_ignore_ascii_case(path) && l.controller.resumable_from_stop() && !l.controller.is_finished()).then_some((index, slot))
            })
        })
    }

    /// Halo 2: run owner `index`'s stopping loop `slot` again on a refresh
    /// of its record under `refresh` (state 0, [`LoopDrive::Resume`]; state
    /// 1, [`LoopDrive::ResumeContinue`]). `halo2_tag_test` `0x4F3B30` (read
    /// whole) finds the loop by definition and identifier, takes the stop
    /// branch only under state 2, walks its tracks under the refresh's
    /// state and ends with `+82 = refresh state`, so the loop runs again.
    /// A member of a `combine all 3d playback` loop runs the shared loop
    /// again (its host's: the datum is the definition's) and is a running
    /// member once more. Returns whether a loop was run again; `false` for
    /// a slot that is not stopping, a loop a forced stop ended or one with
    /// nothing left, and any other refresh.
    pub(super) fn h2_resume_stopping(&mut self, index: usize, slot: usize, refresh: H2Refresh, batch: &mut SoundBatch) -> bool {
        let drive = match refresh {
            H2Refresh::Start => LoopDrive::Resume,
            H2Refresh::Continue => LoopDrive::ResumeContinue,
            H2Refresh::Stop | H2Refresh::None => return false,
        };
        if self.plan.game != GameId::Halo2 {
            return false;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return false };
        if !l.stopping || l.waiting.is_some() {
            return false;
        }
        let member = l.combined == Combined::Member;
        let target = if member {
            let path = l.looping.path.clone();
            match self.combined_host(&path) {
                // Another record already ran the shared loop again: this
                // one is a running member of it once more, and a start
                // refresh of a running loop plays each track's `in` on it
                // ([`Self::h2_replay_shared_in`]).
                Some(_) => {
                    if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                        l.stopping = false;
                    }
                    if refresh == H2Refresh::Start {
                        self.h2_replay_shared_in(index, slot, batch);
                    }
                    return true;
                }
                None => match self.h2_combined_stopping_host(&path) {
                    Some(host) => host,
                    None => return false,
                },
            }
        } else {
            if !l.controller.resumable_from_stop() || l.controller.is_finished() {
                return false;
            }
            (index, slot)
        };
        if member && let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
            l.stopping = false;
        }
        self.drive_loop(target.0, target.1, drive, batch);
        true
    }

    /// Halo 2: owner `index`'s attachment record `ordinal` of `looping`
    /// returns (a start refresh) while its shared `combine all 3d playback`
    /// loop still plays the stop an earlier walk gave it. `0x451950` walks
    /// the record pool in index order (`0x4A1E60`): a running record
    /// (state 1, [`Self::h2_record_runs`]) whose pool index is below this
    /// record's, and above that of any record whose stop refresh stopped
    /// the datum in this walk (`SoundWorld::h2_walk_stops`), refreshed the
    /// datum first and ran it again with no `in` (`0x4F3B30` state 1 on a
    /// loop whose `+82` is 2, then `+82 = 1`;
    /// [`LoopDrive::ResumeContinue`]). Returns whether it did; the caller's
    /// start refresh then finds the loop running.
    pub(super) fn h2_earlier_record_runs_shared_again(&mut self, index: usize, ordinal: u32, looping: &LoopingSoundDefinition, batch: &mut SoundBatch) -> bool {
        if self.plan.game != GameId::Halo2 || self.combined_host(&looping.path).is_some() {
            return false;
        }
        let Some((host, host_slot)) = self.h2_combined_stopping_host(&looping.path) else { return false };
        let Some(own_slot) = self.owners.get(index).and_then(|o| {
            o.loops.iter().position(|l| l.as_ref().is_some_and(|l| Self::h2_is_attachment_record(l) && l.ordinal == ordinal && l.stopping && l.combined != Combined::No && l.looping.path.eq_ignore_ascii_case(&looping.path)))
        }) else {
            return false;
        };
        let Some(own_pool) = self.h2_ensure_record_index(index, own_slot) else { return false };
        let stopper = self.h2_walk_stops.get(&looping.path.to_ascii_lowercase()).copied();
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for (i, o) in self.owners.iter().enumerate() {
            if i == index || !o.present {
                continue;
            }
            for (s, m) in o.loops.iter().enumerate() {
                if m.as_ref().is_some_and(|m| m.combined == Combined::Member && !m.stopping && m.waiting.is_none() && m.looping.path.eq_ignore_ascii_case(&looping.path)) {
                    candidates.push((i, s));
                }
            }
        }
        let mut earlier: Option<(usize, u32, u32)> = None;
        for (i, s) in candidates {
            let Some(pool) = self.h2_ensure_record_index(i, s) else { continue };
            let Some(Some(m)) = self.owners[i].loops.get(s) else { continue };
            if self.h2_record_runs(i, m) != Some(true) || pool >= own_pool || stopper.is_some_and(|p| pool <= p) {
                continue;
            }
            if earlier.is_none_or(|(_, p, _)| pool < p) {
                earlier = Some((i, pool, m.ordinal));
            }
        }
        let Some((runner, _, runner_ordinal)) = earlier else { return false };
        self.drive_loop(host, host_slot, LoopDrive::ResumeContinue, batch);
        let role = self.role(self.owners[runner].id, ProducerKind::Attachment, runner_ordinal, 0);
        self.record_owner_once(
            runner,
            format!("shared walk resume:{}:{}", looping.path.to_ascii_lowercase(), self.now.tick.0),
            Some(role),
            SilenceReason::GameLimit,
            format!("{}: `combine all 3d playback`: this running record, earlier in the walk, refreshes the stopping shared loop under state 1 and runs it again (halo2_tag_test 0x451950 pool order; 0x4F3B30 state 1 on a loop whose +82 is 2, then +82 = 1)", looping.path),
        );
        true
    }

    /// Halo 2: owner `index`'s loop `slot` is starting and
    /// [`Self::combines`], with no running shared loop of its definition
    /// but one still stopping ([`Self::h2_combined_stopping_host`]): its
    /// record's refresh finds that datum (`0x4F3B30` keys it by the
    /// definition) and runs it again under the record's refresh state (a
    /// start, or the loop command when the slot was made as a continue,
    /// [`LoopingSoundController::continues_on_start`]); the slot becomes a
    /// member of it and creates nothing. Returns whether it did.
    pub(super) fn h2_join_stopping_shared(&mut self, index: usize, slot: usize, batch: &mut SoundBatch) -> bool {
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return false };
        if !self.combines(index, &l.looping) {
            return false;
        }
        let (path, producer, ordinal, continuing) = (l.looping.path.clone(), l.producer, l.ordinal, l.controller.continues_on_start());
        if self.combined_host(&path).is_some() {
            return false;
        }
        let Some((host, host_slot)) = self.h2_combined_stopping_host(&path) else { return false };
        if (host, host_slot) == (index, slot) {
            return false;
        }
        if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
            l.combined = Combined::Member;
        }
        let (drive, state) = if continuing { (LoopDrive::ResumeContinue, 1) } else { (LoopDrive::Resume, 0) };
        let role = self.role(self.owners[index].id, producer, ordinal, 0);
        let host_id = self.owners[host].id;
        self.record_owner_once(
            index,
            format!("shared resume:{ordinal}:{}:{}", path.to_ascii_lowercase(), self.now.tick.0),
            Some(role),
            SilenceReason::GameLimit,
            format!("{path}: `combine all 3d playback`: this record's refresh finds the shared loop (run by owner {host_id}) still playing its stop and runs it again (halo2_tag_test 0x4F3B30 state {state} on a loop whose +82 is 2, then +82 = {state})"),
        );
        self.drive_loop(host, host_slot, drive, batch);
        true
    }

    /// A member's stop refresh stops the shared loop it joined
    /// (`SoundWorld::drive_member`), run by the host instance (`host`,
    /// `host_slot`). That is the shared classic loop's stop, not the host
    /// instance's: its remastered peer record is its own (`0x455790`) and
    /// is not stopped with it. The peer slot is hidden from the forward of
    /// [`Self::h2_drive_split_peer`] for the call. A peer that itself
    /// combines is stopped through its own shared loop by the member's
    /// peer.
    pub(super) fn h2_stop_shared_host(&mut self, host: usize, host_slot: usize, batch: &mut SoundBatch) {
        self.h2_stop_without_peer(host, host_slot, LoopStop::Normal, batch);
    }

    /// Stop owner `host`'s loop `host_slot` with `how`, its split peer slot
    /// hidden from the forward of [`Self::h2_drive_split_peer`]: the stop
    /// is of the original's record only (a shared host's stop refresh,
    /// [`Self::h2_stop_shared_host`]; a range stop, whose peer record is
    /// gated on its own, [`Self::h2_refresh_peer_range`]). Elsewhere (no
    /// split peer, another title) a plain stop.
    pub(super) fn h2_stop_without_peer(&mut self, host: usize, host_slot: usize, how: LoopStop, batch: &mut SoundBatch) {
        let peer_slot = self
            .owners
            .get(host)
            .and_then(|o| o.loops.get(host_slot))
            .and_then(|l| l.as_ref())
            .and_then(|l| self.h2_split_peer_definition(&l.looping))
            .and_then(|peer| self.h2_peer_slot(host, host_slot, &peer.path));
        let hide = |world: &mut Self, stopping: bool| {
            if let Some(p) = peer_slot
                && let Some(Some(l)) = world.owners[host].loops.get_mut(p)
            {
                l.stopping = stopping;
            }
        };
        hide(self, true);
        self.drive_loop(host, host_slot, LoopDrive::Stop(how), batch);
        hide(self, false);
    }

    /// Owner `index` is being removed and its loop `slot` runs a shared
    /// `combine all 3d playback` loop: hand the loop to another record of
    /// it, without a restart. Returns whether it did; the caller then
    /// leaves the slot alone (it is pruned as a member that left).
    ///
    /// The game's loop datum is keyed by the definition, not by a record
    /// (`halo2_tag_test` `0x4F3B30`, read whole: identifier `0x52B280(
    /// definition, 3)`), so deleting one record (`0x86E010` → `0x44F9A0`)
    /// leaves it to the records still refreshing it: each refresh finds it
    /// by definition, stamps it (`0x4F3850(loop +2, stamp)`, whatever the
    /// refresh state, a stop refresh's included) and copies the refreshing
    /// record's source over the loop's (`loop +12..+79` = the record's
    /// 68-byte source, unless that source is flagged invalid, which only a
    /// stop refresh may pass); only a stamp no refresh renewed deletes it
    /// (`0x4F2830`). Its tracks, voices, selection state and details carry
    /// on as they were, a stop it is playing included: a loop still playing
    /// its stop (`+82 == 2`) is the same datum, deleted by a stop refresh
    /// only once it has no component sounds (`+81 == 0`).
    ///
    /// The heir is a member of the same definition on another present
    /// owner, one whose own record the walk refreshes first
    /// ([`Self::h2_record_refreshed`]; any member when none is, the union
    /// then deciding the loop's fate at the next walk). As every refresh
    /// overwrites the loop's source, the loop's source after a walk is the
    /// **last** record the walk refreshed: `0x451950` walks the record pool
    /// in index order (`0x4A1E60`), so the heir is the member whose record
    /// has the highest pool index ([`H2Records::pool`],
    /// [`H2Records::effect_pool`]). Every record that can be a member holds
    /// a pool index ([`Self::h2_ensure_record_index`]); a slot with none is
    /// not a record of the walk and refreshes nothing, so it is no heir.
    /// Its slot takes the controller, its live requests are re-addressed to
    /// it (their role names the heir's record), and it becomes the host. A
    /// combined host's track voices play unspatialized at the summed gains
    /// of the records still refreshing it ([`Self::combined_spatial`]),
    /// which no longer include the removed one; what follows the source (a
    /// track impulse's position, its range) follows the heir.
    ///
    /// A loop playing its stop passes on still stopping (a member of it
    /// may itself be stopping: its record's repeated stop refreshes stamp
    /// the datum all the same); a heir whose record is running refreshes
    /// it as a continue (state 1), which runs the stopping datum again
    /// (`0x4F3B30` takes the stop branch only under state 2 and ends with
    /// `+82 = 1`; [`LoopDrive::ResumeContinue`]). Not handed over: a loop a
    /// forced stop ended or one with nothing left to play
    /// ([`LoopingSoundController::resumable_from_stop`]), and one with no
    /// member left; those take the removal's stop as before.
    pub(super) fn h2_hand_over_shared_loop(&mut self, index: usize, slot: usize, batch: &mut SoundBatch) -> bool {
        if self.plan.game != GameId::Halo2 {
            return false;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return false };
        if l.combined != Combined::Host || l.waiting.is_some() {
            return false;
        }
        let stopping = l.stopping;
        if stopping && (!l.controller.resumable_from_stop() || l.controller.is_finished()) {
            return false;
        }
        let path = l.looping.path.clone();
        let Some((heir, heir_slot)) = self.h2_shared_heir(Some(index), &path, stopping) else { return false };
        let heir_was_stopping = self.owners[heir].loops.get(heir_slot).and_then(Option::as_ref).is_some_and(|l| l.stopping);
        if !self.h2_move_shared_host(index, slot, heir, heir_slot, true) {
            return false;
        }
        if let Some(Some(l)) = self.owners[heir].loops.get_mut(heir_slot) {
            l.stopping = stopping;
        }
        let leaving_id = self.owners[index].id;
        let (producer, ordinal) = self.owners[heir].loops.get(heir_slot).and_then(Option::as_ref).map_or((ProducerKind::Attachment, 0), |l| (l.producer, l.ordinal));
        let role = self.role(self.owners[heir].id, producer, ordinal, 0);
        self.record_owner_once(
            heir,
            format!("shared handover:{ordinal}:{}:{}", path.to_ascii_lowercase(), self.now.tick.0),
            Some(role),
            SilenceReason::GameLimit,
            format!("{path}: `combine all 3d playback`: owner {leaving_id}'s record was deleted; the shared loop plays on, refreshed (and its source copied) by this record (halo2_tag_test 0x4F3B30 keys it by definition; only 0x4F2830 deletes an unrefreshed loop)"),
        );
        // A running record's refresh of the stopping datum runs it again.
        if stopping && !heir_was_stopping {
            self.drive_loop(heir, heir_slot, LoopDrive::ResumeContinue, batch);
        }
        true
    }

    /// The member slot (owner, slot) of the shared loop of `path` that
    /// takes it ([`Self::h2_hand_over_shared_loop`],
    /// [`Self::h2_resource_shared_loops`]): on a present owner (not
    /// `leaving`, the owner being removed), started (not waiting), not
    /// stopping unless `stopping` (the loop itself is playing its stop),
    /// with a record of the walk; of
    /// those, one whose record is refreshed this walk if any; then the
    /// highest pool index (the walk's last refresh, `0x451950` →
    /// `0x4A1E60` index order). Pool indices are unique across the pool,
    /// so the order is total.
    fn h2_shared_heir(&mut self, leaving: Option<usize>, path: &str, stopping: bool) -> Option<(usize, usize)> {
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        for (i, o) in self.owners.iter().enumerate() {
            if leaving == Some(i) || !o.present {
                continue;
            }
            for (s, m) in o.loops.iter().enumerate() {
                let Some(m) = m.as_ref() else { continue };
                if m.combined == Combined::Member && (stopping || !m.stopping) && m.waiting.is_none() && m.looping.path.eq_ignore_ascii_case(path) {
                    candidates.push((i, s));
                }
            }
        }
        let mut ranked: Vec<(bool, u32, usize, usize)> = Vec::new();
        for (i, s) in candidates {
            let Some(pool) = self.h2_ensure_record_index(i, s) else { continue };
            let Some(Some(m)) = self.owners[i].loops.get(s) else { continue };
            let refreshed = self.h2_record_refreshed(i, m).unwrap_or(false);
            ranked.push((refreshed, pool, i, s));
        }
        ranked.into_iter().max_by_key(|&(refreshed, pool, _, _)| (refreshed, pool)).map(|(_, _, i, s)| (i, s))
    }

    /// Move the running controller of the shared loop hosted by owner
    /// `from`'s slot `from_slot` to member owner `to`'s slot `to_slot`: the
    /// member's slot becomes the host and takes the loop's live and held
    /// requests (re-addressed, their role naming the new host's record);
    /// the old host's slot keeps the member's idle controller (a member
    /// runs nothing of its own) and becomes a member, stopping when
    /// `leaving` (its record is deleted) and a running member otherwise
    /// (its record lives on, [`Self::h2_resource_shared_loops`]). Returns
    /// whether it moved.
    fn h2_move_shared_host(&mut self, from: usize, from_slot: usize, to: usize, to_slot: usize, leaving: bool) -> bool {
        let Some(Some(heir_loop)) = self.owners.get(to).and_then(|o| o.loops.get(to_slot)) else { return false };
        let idle = heir_loop.controller.clone();
        let (heir_id, producer, ordinal) = (self.owners[to].id, heir_loop.producer, heir_loop.ordinal);
        let Some(Some(old)) = self.owners.get_mut(from).and_then(|o| o.loops.get_mut(from_slot)) else { return false };
        let controller = std::mem::replace(&mut old.controller, idle);
        old.combined = Combined::Member;
        if leaving {
            old.stopping = true;
        }
        if let Some(Some(heir_loop)) = self.owners[to].loops.get_mut(to_slot) {
            heir_loop.controller = controller;
            heir_loop.combined = Combined::Host;
        }
        let readdress = |r: &mut LiveRequest| {
            if let RequestKind::Loop { owner, slot: s } = &mut r.kind
                && *owner == from
                && *s == from_slot
            {
                *owner = to;
                *s = to_slot;
                r.role = RoleId { owner: heir_id, producer, ordinal, part: r.role.part };
                true
            } else {
                false
            }
        };
        for r in self.live.values_mut() {
            readdress(r);
        }
        // A request of the loop still waiting for its recording.
        for h in &mut self.held {
            if readdress(&mut h.live) {
                h.owner = Some(to);
                h.role = h.live.role;
            }
        }
        true
    }

    /// Halo 2, once per game update after the record walk: the running
    /// shared `combine all 3d playback` loop plays from the source of the
    /// **last** record the walk refreshed. The game's datum is the
    /// definition's (`0x4F3B30`), and every refresh copies its record's
    /// source over the loop's (`loop +12..+79`); `0x451950` walks the
    /// record pool in index order (`0x4A1E60`), so after the walk the
    /// loop's source is the refreshed record with the highest pool index,
    /// whether or not the host's own record was refreshed too. A record the
    /// walk skipped (out of its own range, its cluster not audible, its
    /// object not connected: [`Self::h2_record_refreshed`]) copies nothing
    /// and does not stop the loop (`0x4F2830` deletes only a loop no record
    /// stamped; the union keeps it, [`Self::h2_effect_record_refreshes`],
    /// `SoundWorld::attachment_refreshes`).
    ///
    /// So on every walk the host is re-chosen: the loop passes, running
    /// and without a restart, to the refreshed member the walk reached
    /// last ([`Self::h2_shared_heir`]) when that member ranks above the
    /// host's own record (a refreshed record over a skipped one, then the
    /// higher pool index). The old host's slot stays a running member: its
    /// record lives, and its next refresh is one more refresh of the same
    /// datum. The host's slot is where the controller runs; what follows
    /// the source (a track impulse's position, its range) follows it.
    pub(super) fn h2_resource_shared_loops(&mut self, batch: &mut SoundBatch) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        self.h2_resume_shared_by_host_record(batch);
        self.h2_rehost_shared_loops();
    }

    /// The re-hosting half of [`Self::h2_resource_shared_loops`]: each
    /// running shared loop passes to the record the walk refreshed last.
    /// Run again after the update's loop starts (`SoundWorld::advance`): a
    /// record whose loop started in step 5 (its gate opened there, so it
    /// joined in owner order) is the same walk's refresh (`0x451950`
    /// creates or refreshes the datum per record in pool order, and
    /// `0x4F3B30` copies each refresh's source), so the update ends with
    /// the last refreshed record as the host whichever step started it.
    pub(super) fn h2_rehost_shared_loops(&mut self) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        let mut hosts: Vec<(usize, usize, String, bool)> = Vec::new();
        for (i, o) in self.owners.iter().enumerate() {
            if !o.present {
                continue;
            }
            for (s, l) in o.loops.iter().enumerate() {
                let Some(l) = l.as_ref() else { continue };
                if l.combined == Combined::Host && !l.stopping && l.waiting.is_none() && let Some(refreshed) = self.h2_record_runs(i, l) {
                    hosts.push((i, s, l.looping.path.clone(), refreshed));
                }
            }
        }
        for (i, s, path, host_refreshed) in hosts {
            let Some((heir, heir_slot)) = self.h2_shared_heir(None, &path, false) else { continue };
            let refreshed = self.owners[heir].loops.get(heir_slot).and_then(Option::as_ref).and_then(|m| self.h2_record_refreshed(heir, m)) == Some(true);
            if !refreshed {
                continue;
            }
            // The walk's last refresh is the loop's source: a refreshed host
            // keeps the loop only while no refreshed member's record comes
            // after its own in pool order (`0x451950` → `0x4A1E60`).
            if host_refreshed {
                let heir_pool = self.h2_ensure_record_index(heir, heir_slot);
                let host_pool = self.h2_ensure_record_index(i, s);
                if !matches!((host_pool, heir_pool), (Some(host), Some(heir)) if heir > host) {
                    continue;
                }
            }
            if !self.h2_move_shared_host(i, s, heir, heir_slot, false) {
                continue;
            }
            // An old host whose record is inactive after its stop refresh
            // (`+2 = 2`, `h2_record_runs`) is no running member: it adds
            // nothing to the loop until it is active again, and its slot is
            // kept as a stopping member while the loop lives
            // (`h2_kept_stopping_members`), for its start refresh to rejoin.
            let owner = &mut self.owners[i];
            if let Some(Some(old)) = owner.loops.get_mut(s)
                && Self::h2_is_attachment_record(old)
                && owner.activity_stopped.contains(&old.ordinal)
            {
                old.stopping = true;
            }
            let (host_id, producer, ordinal) = match self.owners[heir].loops.get(heir_slot).and_then(Option::as_ref) {
                Some(l) => (self.owners[i].id, l.producer, l.ordinal),
                None => continue,
            };
            let role = self.role(self.owners[heir].id, producer, ordinal, 0);
            self.record_owner_once(
                heir,
                format!("shared resource:{ordinal}:{}:{}", path.to_ascii_lowercase(), self.now.tick.0),
                Some(role),
                SilenceReason::GameLimit,
                format!(
                    "{path}: `combine all 3d playback`: {}; the shared loop plays on from the source of this record, the last the walk refreshed (halo2_tag_test 0x451950 walks the pool in index order; 0x4F3B30 copies each refreshing record's source over the loop's)",
                    if host_refreshed { format!("owner {host_id}'s record was refreshed earlier in the walk than this one") } else { format!("owner {host_id}'s record was not refreshed this update") }
                ),
            );
        }
    }

    /// Halo 2: the stopping members of shared `combine all 3d playback`
    /// loops whose slot outlives its stop (`SoundWorld::prune_finished_loops`
    /// otherwise prunes a stopping member after one update). A member's
    /// stop refresh (`0x457FB0` → `0x4F3B30` state 2) returns 0 while the
    /// datum still has component sounds, which leaves the record at `+2 =
    /// 2`: the record is not deleted while the shared loop plays its stop
    /// (`sound_range_halo2` §4 "The stop refresh"; only `0x44F9A0`, the
    /// object's teardown, deletes the record). So the slot is kept while:
    ///
    /// - its owner is present (a removed owner's record was deleted,
    ///   `0x86E010` → `0x44F9A0`; [`Self::h2_hand_over_shared_loop`]),
    /// - it is an attachment's record ([`Self::h2_is_attachment_record`]),
    ///   or an effect's record ([`Self::h2_is_effect_record`]) whose effect
    ///   run still lives (`WorldOwner::effect_runs`): `0x44F760` makes the
    ///   effect's record and it lives with the effect, deleted only when
    ///   the effect is (`0x44F9A0`); its stop refresh (`0x4F3B30` state 2)
    ///   returns 0 while the datum still has component sounds, as an
    ///   attachment record's does. The run's end
    ///   (`SoundWorld::end_effect_run`) is that deletion, so the slot goes
    ///   with it,
    /// - the shared loop of its definition still exists: a host, running
    ///   (another record ran the datum again) or still playing its stop
    ///   and not finished (`+81 != 0`; the datum is deleted by the stop
    ///   refresh once it has no component sounds), and
    /// - the owner has no other live slot of the same record (a slot made
    ///   anew for it supersedes this one).
    ///
    /// A kept slot is what the record's later refresh finds: its start
    /// refresh runs the stopping datum again or joins the running one as a
    /// member (`SoundWorld::refresh_attachment_activity`,
    /// [`Self::h2_resume_stopping`]).
    pub(super) fn h2_kept_stopping_members(&self) -> HashSet<(usize, usize)> {
        let mut kept = HashSet::new();
        if self.plan.game != GameId::Halo2 {
            return kept;
        }
        for (i, o) in self.owners.iter().enumerate() {
            if !o.present {
                continue;
            }
            for (s, l) in o.loops.iter().enumerate() {
                let Some(l) = l.as_ref() else { continue };
                if l.combined != Combined::Member || !l.stopping || l.waiting.is_some() {
                    continue;
                }
                // An effect's record lives while its effect does (`0x44F760`;
                // deleted with the effect, `0x44F9A0`).
                let effect_lives = Self::h2_is_effect_record(l) && l.effect.is_some_and(|e| o.effect_runs.contains(&e.instance));
                if !Self::h2_is_attachment_record(l) && !effect_lives {
                    continue;
                }
                let superseded = o.loops.iter().enumerate().any(|(t, m)| {
                    t != s && m.as_ref().is_some_and(|m| !m.stopping && m.producer == l.producer && m.ordinal == l.ordinal && m.effect == l.effect && m.looping.path.eq_ignore_ascii_case(&l.looping.path))
                });
                if superseded {
                    continue;
                }
                if self.combined_host(&l.looping.path).is_some() || self.h2_combined_stopping_host(&l.looping.path).is_some() {
                    kept.insert((i, s));
                }
            }
        }
        kept
    }

    /// Whether the walk refreshes owner `index`'s record of loop `l` this
    /// update **as a running record** (state 0 or 1): its own gate passes
    /// ([`Self::h2_record_refreshed`]) and, for an attachment's record, its
    /// stop refresh has not run since it was last active
    /// (`WorldOwner::activity_stopped`: an inactive record after its stop
    /// refresh is `+2 = 2` and refreshes nothing more until it is active
    /// again, `sound_range_halo2` §4 "The stop refresh"). Only a running
    /// refresh copies its source over the shared loop's and runs a stopping
    /// datum again (`0x4F3B30`). `None` for a slot that is no record of the
    /// walk.
    pub(super) fn h2_record_runs(&self, index: usize, l: &OwnerLoop) -> Option<bool> {
        let refreshed = self.h2_record_refreshed(index, l)?;
        let stopped = Self::h2_is_attachment_record(l) && self.owners.get(index).is_some_and(|o| o.activity_stopped.contains(&l.ordinal));
        Some(refreshed && !stopped)
    }

    /// Halo 2, in the walk's pass over the shared loops
    /// ([`Self::h2_resource_shared_loops`]): a shared `combine all 3d
    /// playback` loop that another record's stop refresh stopped
    /// (`SoundWorld::drive_member`'s stop, which stops the host's
    /// controller) while the host's own record is still running. The
    /// host is the walk's last refreshed record (the loop's source,
    /// below), so the stopping record came earlier in pool order
    /// (`0x451950` → `0x4A1E60`) and the host's record's own refresh, later
    /// in the same walk, finds the datum (`0x4F3B30` keys it by the
    /// definition) under state 1: the stop branch is state 2's only, its
    /// tracks run on under state 1 and it ends with `+82 = 1`, so the loop
    /// runs again with no `in` ([`LoopDrive::ResumeContinue`],
    /// [`LoopingSoundController::continue_from_stop`]). Not a loop a forced
    /// stop ended or one with nothing left
    /// ([`LoopingSoundController::resumable_from_stop`]): that datum is
    /// gone.
    fn h2_resume_shared_by_host_record(&mut self, batch: &mut SoundBatch) {
        let mut resume: Vec<(usize, usize, String)> = Vec::new();
        for (i, o) in self.owners.iter().enumerate() {
            if !o.present {
                continue;
            }
            for (s, l) in o.loops.iter().enumerate() {
                let Some(l) = l.as_ref() else { continue };
                if l.combined == Combined::Host
                    && l.stopping
                    && l.waiting.is_none()
                    && l.controller.resumable_from_stop()
                    && !l.controller.is_finished()
                    && Self::h2_is_attachment_record(l)
                    && self.h2_record_runs(i, l) == Some(true)
                {
                    resume.push((i, s, l.looping.path.clone()));
                }
            }
        }
        for (i, s, path) in resume {
            let Some(Some(l)) = self.owners[i].loops.get(s) else { continue };
            let (producer, ordinal) = (l.producer, l.ordinal);
            self.drive_loop(i, s, LoopDrive::ResumeContinue, batch);
            let role = self.role(self.owners[i].id, producer, ordinal, 0);
            self.record_owner_once(
                i,
                format!("shared host resume:{ordinal}:{}:{}", path.to_ascii_lowercase(), self.now.tick.0),
                Some(role),
                SilenceReason::GameLimit,
                format!("{path}: `combine all 3d playback`: another record's stop refresh stopped the shared loop; this record, still running and later in the walk, refreshes it under state 1 and runs it again (halo2_tag_test 0x451950 pool order; 0x4F3B30 state 1 on a loop whose +82 is 2, then +82 = 1)"),
            );
        }
    }

    /// Whether the walk refreshes owner `index`'s record of loop `l` on its
    /// own gate this update (not the shared loop's union): an attachment's
    /// record or its remastered peer by the attachment's gate on the
    /// slot's own definition (`0x451950` → `0x457FB0`;
    /// `SoundWorld::h2_attachment_refreshes`, which the peer record shares
    /// with the peer's definition, [`Self::h2_peer_record_refreshes`]); an
    /// effect record by its range alone ([`Self::h2_effect_record_in_range`]).
    /// `None` for a slot that is no record of the walk.
    pub(super) fn h2_record_refreshed(&self, index: usize, l: &OwnerLoop) -> Option<bool> {
        let owner = self.owners.get(index)?;
        if !owner.present {
            return Some(false);
        }
        if Self::h2_is_effect_record(l) {
            return Some(self.h2_effect_record_in_range(index, l));
        }
        if !Self::h2_is_attachment_record(l) {
            return None;
        }
        let a = owner.planned.attachments.iter().find(|a| u32::from(a.ordinal) == l.ordinal)?;
        Some(self.h2_attachment_refreshes(index, a, &l.looping))
    }

    /// The record-pool index of owner `index`'s loop `slot`, given it now
    /// if its record holds none yet ([`Self::h2_loop_record_index`]): every
    /// creator of a record allocates from the pool when it makes the record
    /// (`datum_new`, [`Self::h2_free_record_index`]), so a record of the
    /// walk always has one. An effect record takes it as at its creation
    /// ([`Self::h2_allocate_effect_record_slot`], its peer's after it); an
    /// attachment's record or peer record by its key
    /// ([`Self::h2_allocate_record_slot`]). `None` for a slot that is no
    /// record of the walk (no attachment of its ordinal planned, another
    /// producer).
    pub(super) fn h2_ensure_record_index(&mut self, index: usize, slot: usize) -> Option<u32> {
        let l = self.owners.get(index)?.loops.get(slot)?.as_ref()?;
        if let Some(pool) = self.h2_loop_record_index(index, l) {
            return Some(pool);
        }
        if Self::h2_is_effect_record(l) {
            self.h2_allocate_effect_record_slot(index, slot);
        } else if Self::h2_is_attachment_record(l) {
            let key = self.h2_attachment_record_key(index, l)?;
            self.h2_allocate_record_slot(index, key);
        } else {
            return None;
        }
        let l = self.owners.get(index)?.loops.get(slot)?.as_ref()?;
        self.h2_loop_record_index(index, l)
    }

    /// The key of owner `index`'s attachment record of loop `l` in
    /// [`H2Records::pool`]: the attachment's ordinal for its original
    /// record, with [`H2_PEER_RANGE_KEY`] for its remastered peer's.
    fn h2_attachment_record_key(&self, index: usize, l: &OwnerLoop) -> Option<u32> {
        let owner = self.owners.get(index)?;
        let a = owner.planned.attachments.iter().find(|a| u32::from(a.ordinal) == l.ordinal)?;
        Some(if a.looping.eq_ignore_ascii_case(&l.looping.path) { l.ordinal } else { l.ordinal | H2_PEER_RANGE_KEY })
    }

    /// The record-pool index of owner `index`'s loop `l` (`0x451950` walks
    /// the pool in index order): an attachment's record (`0x44F8D0`) or
    /// its remastered peer (`0x455790`), by [`H2Records::pool`]; an
    /// effect's records by [`H2Records::effect_pool`]. `None` for a record
    /// not allocated yet ([`Self::h2_ensure_record_index`]) and for a slot
    /// that is no record of the walk.
    fn h2_loop_record_index(&self, index: usize, l: &OwnerLoop) -> Option<u32> {
        if Self::h2_is_effect_record(l) {
            return self.h2_effect_record_index(index, l);
        }
        if !Self::h2_is_attachment_record(l) {
            return None;
        }
        let key = self.h2_attachment_record_key(index, l)?;
        self.owners.get(index)?.h2_records.pool.get(&key).copied()
    }

    /// Whether the record walk refreshes the remastered peer record of
    /// owner `index`'s attachment `a` (its peer definition `peer`):
    /// [`Self::h2_attachment_refreshes`] with the **peer's** definition
    /// (`0x457FB0` reads the `lsnd` at the record's `+12`, which
    /// `0x455790` set to the peer; its `+32` maximum and its `fake
    /// spatialization with distance`). A peer that combines is one loop
    /// for every instance's peer record (`0x4F3B30` keyed by the
    /// definition) and lives while any of them is refreshed.
    pub(super) fn h2_peer_record_refreshes(&self, index: usize, a: &crate::sound::sound_scene::PlannedAttachment, peer: &LoopingSoundDefinition) -> bool {
        if !self.combines(index, peer) {
            return self.h2_attachment_refreshes(index, a, peer);
        }
        // The one loop is keyed by the definition alone (`0x4F3B30`), so an
        // effect record (or effect peer record) of the same definition
        // refreshes it too.
        self.h2_attachment_peer_union_refreshes(peer) || self.h2_effect_union_refreshes(peer)
    }

    /// Whether any present owner's attachment whose remastered peer is
    /// `peer` (a `combine all 3d playback` definition) has its peer record
    /// refreshed (`0x457FB0` on the peer's definition): the union that
    /// keeps the one loop of `peer` alive (`0x4F3B30` keys it by the
    /// definition).
    pub(super) fn h2_attachment_peer_union_refreshes(&self, peer: &LoopingSoundDefinition) -> bool {
        (0..self.owners.len()).filter(|&i| self.owners[i].present && self.combines(i, peer)).any(|i| {
            self.owners[i].planned.attachments.iter().any(|b| {
                self.looping_for(&b.looping)
                    .and_then(|def| self.h2_split_peer_definition(&def))
                    .is_some_and(|p| p.path.eq_ignore_ascii_case(&peer.path))
                    && self.h2_attachment_refreshes(i, b, peer)
            })
        })
    }

    /// Halo 2, remastered: the record walk's gate on owner `index`'s
    /// attachment `a`'s peer record, apart from its original's
    /// (`0x451950` → `0x457FB0` per record; module doc). `missed`: the
    /// walk skipped the whole owner.
    ///
    /// - A running peer slot whose record is not refreshed is cut
    ///   ([`SOURCE_LOSS_STOP`]), as its original would be (the loop is deleted,
    ///   `0x4F2830`), and is marked out of range.
    /// - A peer refreshed again while its record lives (the original's
    ///   slot is running or out of range: the pair is created and removed
    ///   together, `0x44F450`, `0x455850`) comes back from the attachment:
    ///   under the loop command (no `in`) when the peer record's own `+2`
    ///   says it ran, else a normal start (`sound_range_halo2` §4: a peer
    ///   that went inactive while out of range is at 3). The peer record's
    ///   byte is walked here in either edition. A peer whose original is running and was never
    ///   stopped for range is created by the original
    ///   ([`Self::h2_ensure_split_peer`]).
    pub(super) fn h2_refresh_peer_range(&mut self, index: usize, a: &crate::sound::sound_scene::PlannedAttachment, looping: &LoopingSoundDefinition, missed: bool, batch: &mut SoundBatch) {
        if self.plan.game != GameId::Halo2 || !self.owners[index].present {
            return;
        }
        let Some(peer) = self.h2_split_peer_definition(looping) else { return };
        let ordinal = u32::from(a.ordinal);
        let key = ordinal | H2_PEER_RANGE_KEY;
        // The walk on the peer record's state byte, on the peer's own
        // definition, in either edition: a peer record, once made, is
        // walked like any other (`0x451950`; `sound_range_halo2` §4).
        let stepped = self.h2_step_record(index, key, a, &peer);
        if !self.settings.h2_remastered {
            return;
        }
        let peer_in = !missed && self.h2_peer_record_refreshes(index, a, &peer);
        let find = |world: &Self, path: &str| {
            world.owners[index].loops.iter().position(|l| {
                l.as_ref().is_some_and(|l| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && !l.stopping && l.looping.path.eq_ignore_ascii_case(path))
            })
        };
        let peer_slot = find(self, &peer.path);
        let original_slot = find(self, &looping.path);
        let marked = self.owners[index].out_of_range.get(&key).copied();
        // The peer record's stop refresh (`0x4F3B30` state 2: its record
        // went inactive while refreshed and in its own range,
        // `sound_range_halo2` §4 "The stop refresh"): its running loop
        // takes its definition's stop; it returns as a start with its
        // original ([`Self::h2_ensure_split_peer`]).
        if let Some((_, H2Refresh::Stop, _)) = stepped {
            if let Some(slot) = peer_slot {
                self.drive_loop(index, slot, LoopDrive::Stop(LoopStop::Normal), batch);
            }
            return;
        }
        // The peer record's own state-0/1 refresh finding its loop still
        // stopping (its stop refresh above, or its original's normal stop
        // forwarded in remastered mode): `0x4F3B30` finds the loop by the
        // peer's definition and the peer record (or, combined, by the
        // definition alone) and runs it again under the refresh's state
        // ([`Self::h2_resume_stopping`]), apart from its original: the
        // record walk refreshes the peer record on its own (`0x451950` →
        // `0x457FB0`).
        if peer_slot.is_none()
            && peer_in
            && let Some((_, refresh @ (H2Refresh::Start | H2Refresh::Continue), _)) = stepped
        {
            let stopping: Vec<usize> = self.owners[index]
                .loops
                .iter()
                .enumerate()
                .filter(|(_, l)| l.as_ref().is_some_and(|l| l.producer == ProducerKind::Attachment && l.effect.is_none() && l.ordinal == ordinal && l.stopping && l.waiting.is_none() && l.looping.path.eq_ignore_ascii_case(&peer.path)))
                .map(|(i, _)| i)
                .collect();
            let mut resumed = false;
            for slot in stopping {
                resumed |= self.h2_resume_stopping(index, slot, refresh, batch);
            }
            if resumed {
                self.owners[index].out_of_range.remove(&key);
                let role = self.role(self.owners[index].id, ProducerKind::Attachment, ordinal, 0);
                let state = if refresh == H2Refresh::Start { 0 } else { 1 };
                self.record_owner_once(
                    index,
                    format!("peer resume:{ordinal}:{}", self.now.tick.0),
                    Some(role),
                    SilenceReason::InputUnavailable,
                    format!("{}: the remastered peer record's refresh finds its loop still playing its stop and runs it again, apart from its original (halo2_tag_test 0x451950 → 0x457FB0 → 0x4F3B30 state {state} on a loop whose +82 is 2, then +82 = {state})", peer.path),
                );
                return;
            }
        }
        match (peer_slot, peer_in) {
            (Some(slot), false) => {
                let how = SOURCE_LOSS_STOP;
                if let Some(Some(l)) = self.owners[index].loops.get_mut(slot) {
                    l.stopping = false;
                }
                self.h2_detach_track_impulses(index, slot);
                self.drive_loop(index, slot, LoopDrive::Stop(how), batch);
                self.owners[index].out_of_range.insert(key, true);
                self.h2_note_peer_out_of_range(index, a, &peer);
            }
            (Some(_), true) => {
                self.owners[index].out_of_range.remove(&key);
            }
            (None, true) => {
                let record_lives = original_slot.is_some() || self.owners[index].out_of_range.contains_key(&ordinal);
                if !record_lives || (marked.is_none() && original_slot.is_some()) {
                    return;
                }
                self.owners[index].out_of_range.remove(&key);
                // The peer record's own `+2` decides (`sound_range_halo2`
                // §4): one that went inactive while out of range starts.
                let continuing = stepped.map_or(marked == Some(true), |(before, refresh, active)| returns_continuing(before, refresh, active));
                self.h2_start_attachment_peer(index, a, &peer, continuing, batch);
            }
            (None, false) => {}
        }
    }

    /// Start owner `index`'s attachment `a`'s peer slot from the attachment
    /// itself (its original not running): the record copy
    /// ([`Self::h2_ensure_split_peer`]) over `peer`, its own generator;
    /// `continuing`: it was running when it went out of range, so the
    /// refresh is the loop command (no `in`,
    /// [`LoopingSoundController::set_continue_start`]).
    fn h2_start_attachment_peer(&mut self, index: usize, a: &crate::sound::sound_scene::PlannedAttachment, peer: &Arc<LoopingSoundDefinition>, continuing: bool, batch: &mut SoundBatch) {
        let owner = &self.owners[index];
        let seed = SoundRandom::seeded(&[u64::from(owner.id.slot), u64::from(owner.id.generation), u64::from(u32::from(a.ordinal)), 0, PEER_SEED_SALT]).0;
        let mut controller = LoopingSoundController::new(self.h2_controller_definition(peer), seed);
        if continuing {
            controller.set_continue_start();
        }
        let slot = self.owners[index].add_loop(OwnerLoop {
            ordinal: u32::from(a.ordinal),
            producer: ProducerKind::Attachment,
            looping: Arc::clone(peer),
            controller,
            marker: a.marker.clone(),
            primary_scale: a.primary_scale.clone(),
            secondary_scale: a.secondary_scale.clone(),
            primary_rest: a.primary_rest,
            secondary_rest: a.secondary_rest,
            turn_off_with: a.turn_off_with.clone(),
            effect: None,
            fixed_scale: None,
            stopping: false,
            waiting: None,
            combined: Combined::No,
        });
        self.drive_loop(index, slot, LoopDrive::Start, batch);
    }

    /// Record, once per owner, attachment and tick, that an attachment's
    /// remastered peer record is out of its own range.
    fn h2_note_peer_out_of_range(&mut self, index: usize, a: &crate::sound::sound_scene::PlannedAttachment, peer: &LoopingSoundDefinition) {
        let Some(owner) = self.owners.get(index) else { return };
        let maximum = self.attachment_maximum(owner, peer);
        let role = self.role(owner.id, ProducerKind::Attachment, u32::from(a.ordinal), 0);
        self.record_owner_once(
            index,
            format!("peer out of range:{}:{}", a.ordinal, self.now.tick.0),
            Some(role),
            SilenceReason::Retired,
            format!("{}: the remastered peer record has no listener within its own maximum distance ({maximum} world units), or its object's cluster is not audible, so the walk skips its refresh and deletes its loop apart from its original's (halo2_tag_test 0x451950, 0x457FB0 on the peer's definition, 0x455790)", peer.path),
        );
    }
}

/// Halo 2: the record walk on the state byte of an owner's records
/// (`crate::sound::sound_range_halo2` §4, [`H2Records`]).
impl SoundWorld {
    /// The owner's new attachment records: state 3 with the refreshed flag
    /// set (`0x44F8D0`: `+2 = 3`, `+4 = 0x100`), and in remastered mode
    /// each one's peer, made by `0x455790` right after its original and so
    /// a copy of the same (`0x44F450`). Replaces what the owner held (its
    /// records are new).
    pub(super) fn h2_create_attachment_records(&mut self, index: usize) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        let Some(owner) = self.owners.get(index) else { return };
        let mut records = HashMap::new();
        // The creation order of the pool: each original (`0x44F8D0`), then
        // its peer (`0x455790`), attachment by attachment (`0x44F450`).
        let mut order = Vec::new();
        for a in &owner.planned.attachments {
            let ordinal = u32::from(a.ordinal);
            records.insert(ordinal, H2RecordState::NEW);
            order.push(ordinal);
            if self.settings.h2_remastered && self.looping_for(&a.looping).is_some_and(|l| self.h2_split_peer_definition(&l).is_some()) {
                records.insert(ordinal | H2_PEER_RANGE_KEY, H2RecordState::NEW);
                order.push(ordinal | H2_PEER_RANGE_KEY);
            }
        }
        // The owner's records are new: its old ones (if any) are freed.
        self.owners[index].h2_records.pool.clear();
        self.owners[index].h2_records.walked.clear();
        for key in order {
            self.h2_allocate_record_slot(index, key);
        }
        self.owners[index].h2_records.attachments = records;
    }

    /// Give owner `index`'s attachment record `key` the lowest pool index
    /// no live record holds (`datum_new`: the first free absolute index;
    /// [`H2Records::pool`], [`Self::h2_free_record_index`]).
    pub(super) fn h2_allocate_record_slot(&mut self, index: usize, key: u32) {
        let free = self.h2_free_record_index(index);
        self.owners[index].h2_records.pool.insert(key, free);
    }

    /// The lowest index of the looping-sound record pool (`lp_6`) that no
    /// live record holds, the one `datum_new` (`0x4A2BB0`; Ares
    /// `data.cpp:374`) gives the next record, owner `index` counted as
    /// present (its records are being made). Every creator of the pool
    /// allocates through it, so the walk's order (`0x451950` →
    /// `0x4A1E60`, index order) is creation order with freed indices
    /// reused:
    ///
    /// - **Attachment** records (`0x44F450` → `0x44F8D0`, then `0x455790`
    ///   for the peer): [`H2Records::pool`] of every present owner.
    /// - **Effect** records (`0x518970` → `0x44F760`, then `0x455790`):
    ///   [`H2Records::effect_pool`] of every owner whose family still has
    ///   a slot ([`Self::h2_allocate_effect_record_slot`]; dead families
    ///   are pruned here first).
    /// - **Background** records (`0x451D10`: the structure's background
    ///   sounds, `+3 = 0`, created when the listener's set of them changes,
    ///   and the active cluster sound; each followed by `0x455790`):
    ///   [`EnvironmentState::h2_background_pool`], by ambience handle
    ///   ([`Self::h2_allocate_background_record_slots`]). `0x451D10` marks a
    ///   background record that faded out for deletion (`+4 |= 2`), which
    ///   the preview's stop of the handle stands for.
    /// - **Script** records (`0x455BF0` / `0x457D20`) and **impact**
    ///   records (`0x5260C0` → `0x4548D0`) are not made by the preview: it
    ///   runs no scripts and no physics contacts, so no index is held for
    ///   them.
    pub(super) fn h2_free_record_index(&mut self, index: usize) -> u32 {
        self.h2_prune_effect_records();
        let mut used: HashSet<u32> = HashSet::new();
        for (i, o) in self.owners.iter().enumerate() {
            if o.present || i == index {
                used.extend(o.h2_records.pool.values().copied());
            }
            used.extend(o.h2_records.effect_pool.values().flat_map(|v| v.iter().map(|(_, n)| *n)));
        }
        used.extend(self.environment.h2_background_pool.values().copied());
        (0u32..).find(|n| !used.contains(n)).unwrap_or(u32::MAX)
    }

    /// Forget every effect record family that no longer has a slot (its
    /// effect's loop ended or was stopped: the record is deleted with its
    /// effect, `0x44F9A0`), freeing its pool indices.
    fn h2_prune_effect_records(&mut self) {
        for o in &mut self.owners {
            if o.h2_records.effect_pool.is_empty() {
                continue;
            }
            // A stopping slot whose effect run still lives keeps its record
            // (and its pool index): the record lives with the effect
            // (`0x44F760`), only the effect's deletion deletes it
            // (`0x44F9A0`; [`Self::h2_kept_stopping_members`]).
            let runs = &o.effect_runs;
            let live: HashSet<(u32, EffectSlot)> = o
                .loops
                .iter()
                .flatten()
                .filter(|l| Self::h2_is_effect_record(l) && (!l.stopping || (l.combined == Combined::Member && l.effect.is_some_and(|e| runs.contains(&e.instance)))))
                .filter_map(|l| Some((l.ordinal, l.effect?)))
                .collect();
            o.h2_records.effect_pool.retain(|family, _| live.contains(family));
        }
    }

    /// Give owner `index`'s effect record loop `slot` (an original made by
    /// `0x44F760`, or its peer made by `0x455790` right after) its pool
    /// index, once per record: a held copy of a record that went out of
    /// range is the same record and keeps its index. Halo 2 only.
    pub(super) fn h2_allocate_effect_record_slot(&mut self, index: usize, slot: usize) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return };
        if !Self::h2_is_effect_record(l) {
            return;
        }
        let Some(effect) = l.effect else { return };
        let family = (l.ordinal, effect);
        let path = l.looping.path.to_ascii_lowercase();
        if self.owners[index].h2_records.effect_pool.get(&family).is_some_and(|v| v.iter().any(|(p, _)| *p == path)) {
            return;
        }
        let peer = self.settings.h2_remastered.then(|| self.h2_split_peer_definition(&l.looping)).flatten();
        let free = self.h2_free_record_index(index);
        self.owners[index].h2_records.effect_pool.entry(family).or_default().push((path, free));
        // The original's peer record is made right after it, at creation
        // (`0x44F760` → `0x455790`), held or not: it takes the next free
        // index now, not when its slot first starts (an original created
        // held, out of range, makes its peer slot only when it starts:
        // `h2_ensure_split_peer_with`, which then finds this index).
        if let Some(peer) = peer {
            let peer_path = peer.path.to_ascii_lowercase();
            if !self.owners[index].h2_records.effect_pool.get(&family).is_some_and(|v| v.iter().any(|(p, _)| *p == peer_path)) {
                let free = self.h2_free_record_index(index);
                self.owners[index].h2_records.effect_pool.entry(family).or_default().push((peer_path, free));
            }
        }
    }

    /// The pool index of owner `index`'s effect record loop `l`, if it has
    /// one ([`H2Records::effect_pool`]).
    fn h2_effect_record_index(&self, index: usize, l: &OwnerLoop) -> Option<u32> {
        let family = (l.ordinal, l.effect?);
        let records = self.owners.get(index)?.h2_records.effect_pool.get(&family)?;
        records.iter().find(|(p, _)| l.looping.path.eq_ignore_ascii_case(p)).map(|(_, n)| *n)
    }

    /// The background records `0x451D10` makes for ambience handle `id`
    /// playing `looping` (Halo 2, a classic loop): the original, then in
    /// remastered mode its peer when the definition names a `remastered
    /// looping sound` (`0x455790` right after), each at the lowest free
    /// pool index ([`Self::h2_free_record_index`]). Keyed by the handle
    /// (the peer `id | H2_PEER_RANGE_KEY`).
    pub(super) fn h2_allocate_background_record_slots(&mut self, id: u32, looping: &LoopingSoundDefinition) {
        if self.plan.game != GameId::Halo2 {
            return;
        }
        let mut keys = vec![id & !H2_PEER_RANGE_KEY];
        if self.settings.h2_remastered && self.h2_split_peer_definition(looping).is_some() {
            keys.push(id | H2_PEER_RANGE_KEY);
        }
        for key in keys {
            // No owner is being made: `usize::MAX` matches none.
            let free = self.h2_free_record_index(usize::MAX);
            self.environment.h2_background_pool.insert(key, free);
        }
    }

    /// Free the background records of ambience handle `id` (its handle
    /// stopped: `0x451D10` flags a faded-out background record for deletion,
    /// `+4 |= 2`).
    pub(super) fn h2_free_background_record_slots(&mut self, id: u32) {
        let base = id & !H2_PEER_RANGE_KEY;
        self.environment.h2_background_pool.retain(|k, _| k & !H2_PEER_RANGE_KEY != base);
    }

    /// One walk (`0x451950` → `0x457FB0`) on owner `index`'s attachment
    /// record `key` (attachment `a`, refreshed on definition `looping`:
    /// the attachment's own, or its peer's for the peer record): the
    /// walk's inputs ([`Self::h2_record_inputs`]) stepped on the record,
    /// whose refresh is kept with this update's stamp
    /// ([`H2Records::walked`]). Returns the state before the walk, the
    /// refresh and the activity; `None` off Halo 2 or when the record does
    /// not exist.
    fn h2_step_record(&mut self, index: usize, key: u32, a: &crate::sound::sound_scene::PlannedAttachment, looping: &LoopingSoundDefinition) -> Option<(H2RecordState, H2Refresh, bool)> {
        use crate::sound::sound_range_halo2::step_record;
        let (gate, active, force, loop_live) = self.h2_record_inputs(index, key, a, looping)?;
        let stamp = self.marker_counter;
        let records = &mut self.owners[index].h2_records;
        let s = records.attachments.get_mut(&key)?;
        let before = *s;
        let refresh = step_record(s, gate, active, force, loop_live);
        records.walked.insert(key, (stamp, refresh));
        Some((before, refresh, active))
    }

    /// What the walk reads for owner `index`'s attachment record `key`
    /// (attachment `a`, on definition `looping`): the gate
    /// ([`Self::h2_attachment_gate`]), the record's activity this update
    /// (the preview's activity gate, [`Self::activity_unavailable`]: an
    /// unsupplied scale function without a rest result, or an unsupplied
    /// `turn off with`), the force-continue test (never in the preview,
    /// `sound_range_halo2::PREVIEW_CINEMATIC_IN_PROGRESS`) and whether the
    /// record's loop lives for the stop refresh's return
    /// ([`Self::h2_record_loop_live`]). `None` off Halo 2 or when the
    /// record does not exist.
    fn h2_record_inputs(&self, index: usize, key: u32, a: &crate::sound::sound_scene::PlannedAttachment, looping: &LoopingSoundDefinition) -> Option<(crate::sound::sound_range_halo2::H2RecordGate, bool, bool, bool)> {
        use crate::sound::sound_range_halo2::{PREVIEW_CINEMATIC_IN_PROGRESS, force_continue};
        if self.plan.game != GameId::Halo2 || !self.owners.get(index)?.h2_records.attachments.contains_key(&key) {
            return None;
        }
        let gate = self.h2_attachment_gate(index, a, looping);
        let owner = self.owners.get(index)?;
        let active = Self::activity_unavailable(owner, a.primary_scale.as_ref(), a.primary_rest, a.turn_off_with.as_ref()).is_none();
        // `0x457FB0`: `0x4D3B00()` (cinematic in progress), record type 1
        // and object type 1 (vehicle).
        let vehicle = owner.planned.kind == Some(ObjectTypeKey::from(ObjectType::Vehicle));
        let force = force_continue(PREVIEW_CINEMATIC_IN_PROGRESS, true, vehicle);
        let loop_live = self.h2_record_loop_live(index, u32::from(a.ordinal), looping);
        Some((gate, active, force, loop_live))
    }

    /// Whether the sound-manager loop a refresh of owner `index`'s
    /// attachment `ordinal` on `looping` would find exists and still has
    /// component sounds (`0x4F3B30` state 2 returns 0 only then;
    /// `sound_range_halo2` §4, "The stop refresh"): the record's own slot
    /// started and not yet pruned (a stopping slot still plays its `out`
    /// or fade), or, for a `combine all 3d playback` loop keyed by the
    /// definition, any present owner's started host of it.
    pub(super) fn h2_record_loop_live(&self, index: usize, ordinal: u32, looping: &LoopingSoundDefinition) -> bool {
        let path = &looping.path;
        let started = |l: &OwnerLoop| l.waiting.is_none() && !l.controller.is_finished() && l.looping.path.eq_ignore_ascii_case(path);
        if self.combines(index, looping) {
            return self.owners.iter().filter(|o| o.present).any(|o| o.loops.iter().flatten().any(|l| l.combined == Combined::Host && started(l)));
        }
        self.owners.get(index).is_some_and(|o| o.loops.iter().flatten().any(|l| Self::h2_is_attachment_record(l) && l.ordinal == ordinal && started(l)))
    }

    /// The walk on owner `index`'s attachment `a`'s own record (definition
    /// `looping`), once per game update: the refresh it passed and whether,
    /// should its loop be created again now, the refresh is the loop
    /// command (no `in`) ([`returns_continuing`]). `None` off Halo 2.
    pub(super) fn h2_walk_attachment_record(&mut self, index: usize, a: &crate::sound::sound_scene::PlannedAttachment, looping: &LoopingSoundDefinition) -> Option<H2Walk> {
        let (before, refresh, active) = self.h2_step_record(index, u32::from(a.ordinal), a, looping)?;
        Some(H2Walk { continuing: returns_continuing(before, refresh, active), refresh })
    }

    /// The refresh owner `index`'s attachment record `key` takes in this
    /// update's walk: the stored one when the walk has reached it
    /// ([`H2Records::walked`] at this update's stamp), else the one it will
    /// take, stepped on a copy (the walk runs owner by owner, so a record
    /// later in it has not been stepped yet). `None`: no such record.
    fn h2_refresh_this_update(&self, index: usize, key: u32, a: &crate::sound::sound_scene::PlannedAttachment, looping: &LoopingSoundDefinition) -> Option<H2Refresh> {
        let records = &self.owners.get(index)?.h2_records;
        if let Some(&(stamp, refresh)) = records.walked.get(&key)
            && stamp == self.marker_counter
        {
            return Some(refresh);
        }
        let mut copy = *records.attachments.get(&key)?;
        let (gate, active, force, loop_live) = self.h2_record_inputs(index, key, a, looping)?;
        Some(crate::sound::sound_range_halo2::step_record(&mut copy, gate, active, force, loop_live))
    }

    /// Halo 2: whether owner `index`'s attachment loop of `looping`,
    /// created again now after the walk `walk` on its own record, is
    /// created by the loop command (no `in`): its own record's verdict,
    /// except for a `combine all 3d playback` loop with no live host,
    /// which the first record of the walk to create it decides
    /// ([`Self::h2_shared_return_continues`]). `None` off Halo 2.
    pub(super) fn h2_return_continues(&self, index: usize, looping: &LoopingSoundDefinition, walk: Option<H2Walk>) -> Option<bool> {
        let walk = walk?;
        if self.combines(index, looping) && self.combined_host(&looping.path).is_none() {
            return Some(self.h2_shared_return_continues(looping).unwrap_or(walk.continuing));
        }
        Some(walk.continuing)
    }

    /// Halo 2: whether the shared loop of `looping` (a `combine all 3d
    /// playback` definition), created again by this update's walk, is
    /// created by the loop command (no `in`). `0x4F3B30` keys the loop by
    /// the definition, so the **first** record of it in the walk's order
    /// whose refresh creates the loop decides: `0x451950` walks the record
    /// pool in index order ([`H2Records::pool`]), and `0x4F3B30` creates a
    /// missing loop only for refresh states 0 and 1 (`0x4F1E30`), playing
    /// the tracks' `in` under state 0 only; a later record finds the loop
    /// and creates nothing. The candidates are every present combining
    /// owner's attachment records of the definition, originals and (in
    /// remastered mode) peer records whose peer it is (`0x455790` puts the
    /// peer definition at the peer record's `+12`), and every held effect
    /// record of the definition (`0x44F760`, and its peer), each at its own
    /// pool index ([`H2Records::effect_pool`]); every creator allocates
    /// through [`Self::h2_free_record_index`], so the order is the game's.
    /// `None`: no record of it creates the loop this update.
    pub(super) fn h2_shared_return_continues(&self, looping: &LoopingSoundDefinition) -> Option<bool> {
        let path = &looping.path;
        let mut first: Option<(u32, H2Refresh)> = None;
        for i in (0..self.owners.len()).filter(|&i| self.owners[i].present && self.combines(i, looping)) {
            for b in &self.owners[i].planned.attachments {
                let ordinal = u32::from(b.ordinal);
                let mut keys = Vec::new();
                if b.looping.eq_ignore_ascii_case(path) {
                    keys.push(ordinal);
                }
                if self.settings.h2_remastered && self.looping_for(&b.looping).and_then(|d| self.h2_split_peer_definition(&d)).is_some_and(|p| p.path.eq_ignore_ascii_case(path)) {
                    keys.push(ordinal | H2_PEER_RANGE_KEY);
                }
                for key in keys {
                    let Some(refresh) = self.h2_refresh_this_update(i, key, b, looping) else { continue };
                    if !matches!(refresh, H2Refresh::Start | H2Refresh::Continue) {
                        continue;
                    }
                    let Some(&slot) = self.owners[i].h2_records.pool.get(&key) else { continue };
                    if first.is_none_or(|(s, _)| slot < s) {
                        first = Some((slot, refresh));
                    }
                }
            }
            // Effect records of the definition (originals and peers alike,
            // each on its own definition) held for their range: the walk
            // refreshes one when its own range gate passes
            // ([`Self::h2_effect_record_in_range`]: `0x457FB0` tests each
            // record; the shared loop's union is not the record's), as a continue when its
            // record has run (`+2` 0 or 1, [`H2Records::effects_ran`]) and
            // a start when it never has (`+2 = 3`, `0x44F760`). A running
            // effect record's loop is the live host or one of its members,
            // so it is not a candidate here.
            for l in self.owners[i].loops.iter().flatten() {
                if !Self::h2_is_effect_record(l) || l.stopping || l.waiting.is_none() || !l.looping.path.eq_ignore_ascii_case(path) {
                    continue;
                }
                if !self.h2_effect_record_in_range(i, l) {
                    continue;
                }
                let Some(slot) = self.h2_effect_record_index(i, l) else { continue };
                let ran = Self::h2_effect_record_key(l).is_some_and(|k| self.owners[i].h2_records.effects_ran.contains(&k));
                let refresh = if ran { H2Refresh::Continue } else { H2Refresh::Start };
                if first.is_none_or(|(s, _)| slot < s) {
                    first = Some((slot, refresh));
                }
            }
        }
        first.map(|(_, refresh)| refresh == H2Refresh::Continue)
    }

    /// The peer record of owner `index`'s attachment `ordinal` when the
    /// preview makes it after its original (a toggle to remastered): a
    /// copy of the original's record as it stands (`0x455790` copies
    /// bytes 2–31). `true` when it was made now; `false` when it already
    /// existed (made with its original, [`Self::h2_create_attachment_records`]).
    fn h2_copy_peer_record(&mut self, index: usize, ordinal: u32) -> bool {
        let records = &mut self.owners[index].h2_records.attachments;
        let key = ordinal | H2_PEER_RANGE_KEY;
        if records.contains_key(&key) {
            return false;
        }
        let original = records.get(&ordinal).copied().unwrap_or(H2RecordState::NEW);
        records.insert(key, original);
        // `0x455790` allocates the peer from the pool now (`datum_new`).
        self.h2_allocate_record_slot(index, key);
        true
    }

    /// The key of an effect record's loop slot `l` in
    /// [`H2Records::effects_ran`].
    fn h2_effect_record_key(l: &OwnerLoop) -> Option<(u32, EffectSlot, String)> {
        Some((l.ordinal, l.effect?, l.looping.path.to_ascii_lowercase()))
    }

    /// Note that owner `index`'s effect record loop `slot` runs (its record
    /// was refreshed: `+2` 0 or 1). Returns whether it had run before.
    fn h2_note_effect_record_ran(&mut self, index: usize, slot: usize) -> bool {
        if self.plan.game != GameId::Halo2 {
            return false;
        }
        let Some(Some(l)) = self.owners.get(index).and_then(|o| o.loops.get(slot)) else { return false };
        if !Self::h2_is_effect_record(l) || l.stopping || l.waiting.is_some() {
            return false;
        }
        let Some(key) = Self::h2_effect_record_key(l) else { return false };
        !self.owners[index].h2_records.effects_ran.insert(key)
    }
}

/// The seed salt of the held copy an effect record's range stop leaves
/// (a preview value, not a game one).
const EFFECT_RANGE_SEED_SALT: u64 = 0x7261_6e67;

/// The record walk's verdict on a held Halo 2 effect record at the last
/// game update ([`SoundWorld::h2_refresh_effect_ranges`]): the game
/// refreshes its records only in its update (`0x451950` → `0x457FB0`), so
/// a held copy's range gate ([`SoundWorld::h2_effect_range_gate`]) reads
/// this verdict instead of testing the listener again on a render-only
/// step. Kept per slot with the record it was made for (ordinal, effect
/// slot and definition), so a slot reused by another record does not take
/// it.
#[derive(Debug, Clone)]
pub(super) struct H2EffectVerdict {
    ordinal: u32,
    effect: Option<EffectSlot>,
    path: String,
    /// The walk refreshes the record: the held copy may start.
    refreshes: bool,
}

impl H2EffectVerdict {
    fn of(l: &OwnerLoop, refreshes: bool) -> Self {
        Self { ordinal: l.ordinal, effect: l.effect, path: l.looping.path.to_ascii_lowercase(), refreshes }
    }

    fn matches(&self, l: &OwnerLoop) -> bool {
        self.ordinal == l.ordinal && self.effect == l.effect && l.looping.path.eq_ignore_ascii_case(&self.path)
    }
}

/// Halo 2: the record walk's range gate on effect records (type 3) and
/// their remastered peers (`crate::sound::sound_range_halo2` §3).
///
/// `0x451950` sends an effect record straight to `0x457FB0` (no
/// connected-to-map or cluster gate). There the listener must be within
/// the record's own definition's runtime maximum (`lsnd +32`; an effect
/// record has no source override) of the effect's location (`0x44FBC0` →
/// `0x518EC0`), unless that definition is `fake spatialization with
/// distance` or the location does not resolve (source invalid, the test
/// skipped). An unrefreshed record's loop is deleted at the next game
/// update (`0x4F2830`) while the record lives on with its effect; it is
/// refreshed again when a listener returns. The world models the record
/// that outlives its loop as a held copy of the slot
/// (`waiting`, re-tested by [`SoundWorld::loop_gate`] through
/// [`SoundWorld::h2_effect_range_gate`] against the verdict of the last
/// game update, [`H2EffectVerdict`]), which starts under the loop command
/// (no `in`) when the range opens, as an attachment that was running does
/// ([`SoundWorld::refresh_attachment_ranges`]; the record's state byte
/// `+2`, `crate::sound::sound_range_halo2` §3). Impact records
/// (type 2, `0x4548D0`) take the same gate; the preview makes none (no
/// contacts).
impl SoundWorld {
    /// Halo 2: owner `index`'s loop `slot` is about to be deleted because
    /// the record walk did not refresh it (`0x4F2830` deletes a loop whose
    /// refresh stamp `+83` is stale). What becomes of its sounds is the
    /// sound update's (`0x42D6A0` → `0x42D490`, read whole): each tracked
    /// sound's tracker runs, and the loop track tracker `0x4F0C10` fails
    /// for a loop datum that is gone. Then `0x42D490`:
    ///
    /// - a sound of kind 1–4 (`sound +2`: a track's sounds created as
    ///   track sounds by `0x4F2010`, primaries and former primaries) is
    ///   stopped at once, reason 3 (`_sound_stopped_inaudible`): the
    ///   loop's stop here;
    /// - a sound of kind 0 (an impulse `0x4F3B30` made with `0x4F2010(…,
    ///   0, …)`: a transition, or `in` / `out` under the track's fade
    ///   flags, the preview's [`LoopPart::TrackOverlap`] voices) is marked
    ///   untracked (`+4 |= 0x20`) and plays on where its source last was,
    ///   unless its class has `is speech` or `stops with object` (internal
    ///   flags `& 0xA`, class `+8`) or `stop when object dies` (flags `&
    ///   0x800`, class `+10`), which stops it with the loop
    ///   ([`crate::sound::sound_loops_halo3::class_stops_when_attached_to_object`],
    ///   by option name).
    ///
    /// So each such overlap voice is taken from the controller (a stop no
    /// longer cuts it, the loop no longer waits for it) and left playing
    /// untracked ([`LiveRequest::untracked_position`]); the caller then
    /// stops the loop. The running inaudible test still applies to it.
    pub(super) fn h2_detach_track_impulses(&mut self, index: usize, slot: usize) {
        use crate::sound::sound_loops_halo3::class_stops_when_attached_to_object;
        if self.plan.game != GameId::Halo2 {
            return;
        }
        let marker = self.owners.get(index).and_then(|o| o.loops.get(slot)).and_then(Option::as_ref).and_then(|l| l.marker.clone());
        let mut ids: Vec<RequestId> = self
            .live
            .iter()
            .filter(|(_, r)| r.track_impulse && !r.retired && r.untracked_position.is_none() && matches!(r.kind, RequestKind::Loop { owner, slot: s } if owner == index && s == slot))
            .map(|(id, _)| *id)
            .collect();
        ids.sort();
        for id in ids {
            let Some(r) = self.live.get(&id) else { continue };
            if class_stops_when_attached_to_object(self.plan.classes.class(r.sound.class)) {
                continue;
            }
            let (role, path, kind, offset) = (r.role, r.sound.path.clone(), r.kind.clone(), r.offset);
            let forgotten = self.loop_controller_mut(&kind, id).is_some_and(|c| c.forget_overlap(id));
            if !forgotten {
                continue;
            }
            let position = self.request_position(&kind, marker.as_deref(), offset);
            if let Some(r) = self.live.get_mut(&id) {
                r.untracked_position = Some(position);
            }
            self.record(
                Some(role),
                Some(id),
                SilenceReason::GameLimit,
                format!("{path}: its loop is deleted unrefreshed; a track impulse plays on untracked where it is (halo2_tag_test 0x4F2830, 0x42D490: tracker 0x4F0C10 failed, sound kind 0)"),
            );
        }
    }

    /// Whether loop `l` is an effect's loop record (`0x44F760`, record type
    /// 3) or its remastered peer (`0x455790` copies the type and the effect
    /// datum).
    pub(super) fn h2_is_effect_record(l: &OwnerLoop) -> bool {
        l.producer == ProducerKind::Effect && l.effect.is_some()
    }

    /// The maximum `0x457FB0` tests an effect record against: its own
    /// definition's runtime maximum (`lsnd +32`, the tool's summary,
    /// [`crate::sound::game_sound_spatialization::loop_distance_bounds`]).
    /// `0x44FBC0` writes the override (source flag `0x8`) only for a
    /// sound scenery object's record, never for an effect's.
    fn h2_effect_record_maximum(&self, looping: &LoopingSoundDefinition) -> f32 {
        let game = self.plan.game;
        crate::sound::game_sound_spatialization::loop_distance_bounds(game, looping, &|p| self.plan.sound(p), &|c| self.plan.classes.class(c).cloned()).map_or(0.0, |b| b.maximum)
    }

    /// `0x457FB0`'s range test of owner `index`'s effect record `l` on its
    /// own (`sound_range_halo2::effect_record_in_range`): the source is
    /// the slot's location (its marker, else the owner's origin), invalid
    /// when the location no longer resolves ([`effect_location_lost`]).
    fn h2_effect_record_in_range(&self, index: usize, l: &OwnerLoop) -> bool {
        let Some(owner) = self.owners.get(index) else { return true };
        let source_valid = effect_location_lost(self.plan.game, owner, l).is_none();
        let position = Self::owner_point(owner, l.marker.as_deref());
        crate::sound::sound_range_halo2::effect_record_in_range(l.looping.flags.fake_spatialization_with_distance, source_valid, position, self.listener.position, self.h2_effect_record_maximum(&l.looping))
    }

    /// Whether the walk refreshes the loop of owner `index`'s effect record
    /// `l` this update. A `combine all 3d playback` definition's loop is
    /// one loop for all its records (`0x4F3B30` keys it by the definition
    /// alone: identifier `0x52B280(definition, 3)`), so it lives while any
    /// record of that definition is refreshed: another owner's effect
    /// record of it ([`Self::h2_effect_union_refreshes`]), an attachment's
    /// ([`Self::h2_shared_loop_refreshes`]), or, in remastered mode, an
    /// attachment's remastered peer record whose peer is this definition
    /// ([`Self::h2_attachment_peer_union_refreshes`]; `0x455790` sets the
    /// peer definition at the peer record's `+12`, the definition
    /// `0x457FB0` passes to `0x4F3B30`). `true` for anything that is not a
    /// Halo 2 effect record.
    pub(super) fn h2_effect_record_refreshes(&self, index: usize, l: &OwnerLoop) -> bool {
        if self.plan.game != GameId::Halo2 || !Self::h2_is_effect_record(l) {
            return true;
        }
        if !self.combines(index, &l.looping) {
            return self.h2_effect_record_in_range(index, l);
        }
        self.h2_shared_loop_refreshes(&l.looping) || (self.settings.h2_remastered && self.h2_attachment_peer_union_refreshes(&l.looping)) || self.h2_effect_union_refreshes(&l.looping)
    }

    /// Whether any present owner's effect record (original or remastered
    /// peer) of `looping`, a `combine all 3d playback` definition, is in
    /// its range (`0x457FB0`): a running or held record, not one stopping.
    pub(super) fn h2_effect_union_refreshes(&self, looping: &LoopingSoundDefinition) -> bool {
        let path = &looping.path;
        (0..self.owners.len()).filter(|&i| self.owners[i].present && self.combines(i, looping)).any(|i| {
            self.owners[i].loops.iter().flatten().any(|m| Self::h2_is_effect_record(m) && !m.stopping && m.looping.path.eq_ignore_ascii_case(path) && self.h2_effect_record_in_range(i, m))
        })
    }

    /// [`Self::loop_gate`]'s Halo 2 effect-record range gate: why owner
    /// `index`'s loop `slot` may not start (its record is not refreshed),
    /// or `None`. A held copy left by a range stop, or an effect loop
    /// created out of range, waits here until a listener comes within
    /// its maximum.
    ///
    /// The game refreshes its records only in its update (`0x451950`, from
    /// the game tick), so a held record's return is decided there: a slot
    /// already waiting reads the verdict the last game update stored
    /// ([`Self::h2_refresh_effect_ranges`], [`H2EffectVerdict`]), and one
    /// held by this gate since that update (no verdict yet) stays held
    /// until the next. Only a loop's first start (not yet waiting) is
    /// tested here and now: the record's creation and its first refresh
    /// are the same game update's.
    pub(super) fn h2_effect_range_gate(&self, index: usize, slot: usize) -> Option<String> {
        let owner = self.owners.get(index)?;
        let l = owner.loops.get(slot)?.as_ref()?;
        if self.plan.game != GameId::Halo2 || !Self::h2_is_effect_record(l) {
            return None;
        }
        let refreshes = match owner.h2_effect_verdicts.get(&slot).filter(|v| v.matches(l)) {
            Some(v) => v.refreshes,
            None if l.waiting == Some(SilenceReason::Retired) => false,
            None => self.h2_effect_record_refreshes(index, l),
        };
        if refreshes {
            return None;
        }
        let maximum = self.h2_effect_record_maximum(&l.looping);
        Some(format!(
            "{}: effect loop record with no listener within its maximum distance ({maximum} world units): the walk skips its refresh and the game makes no loop for it until a listener returns (halo2_tag_test 0x451950 → 0x457FB0, 0x4F2830)",
            l.looping.path
        ))
    }

    /// Halo 2, once per game update: the record walk's range gate on owner
    /// `index`'s running effect records (originals and remastered peers,
    /// each on its own definition). A running one whose record is not
    /// refreshed is cut ([`SOURCE_LOSS_STOP`]; its loop is deleted,
    /// `0x4F2830`; a peer's stop is its own, the original's leaves its
    /// peer alone, [`Self::h2_stop_without_peer`]) and leaves a held copy
    /// of the record that starts under the loop command (no `in`) when the
    /// range opens again ([`Self::h2_effect_range_gate`]). Then it stores
    /// the walk's verdict on every held effect record of the owner
    /// ([`H2EffectVerdict`]): a held record returns on a game update only,
    /// never on a render-only step.
    pub(super) fn h2_refresh_effect_ranges(&mut self, index: usize, batch: &mut SoundBatch) {
        if self.plan.game != GameId::Halo2 || !self.owners.get(index).is_some_and(|o| o.present) {
            return;
        }
        let out: Vec<usize> = self.owners[index]
            .loops
            .iter()
            .enumerate()
            .filter_map(|(slot, l)| {
                let l = l.as_ref()?;
                (Self::h2_is_effect_record(l) && !l.stopping && l.waiting.is_none() && !self.h2_effect_record_refreshes(index, l)).then_some(slot)
            })
            .collect();
        let how = SOURCE_LOSS_STOP;
        for slot in out {
            let (owner_id, held) = {
                let owner = &self.owners[index];
                let Some(Some(l)) = owner.loops.get(slot) else { continue };
                if l.stopping || l.waiting.is_some() {
                    continue;
                }
                let seed = SoundRandom::seeded(&[u64::from(owner.id.slot), u64::from(owner.id.generation), u64::from(l.ordinal), u64::from(l.effect.map_or(0, |e| e.instance)), EFFECT_RANGE_SEED_SALT, self.now.tick.0]).0;
                let mut controller = LoopingSoundController::new(self.h2_controller_definition(&l.looping), seed);
                // It was running: its return is the loop command, no `in`.
                controller.set_continue_start();
                (owner.id, OwnerLoop { controller, stopping: false, waiting: Some(SilenceReason::Retired), combined: Combined::No, ..l.clone() })
            };
            let role = self.role(owner_id, held.producer, held.ordinal, 0);
            let maximum = self.h2_effect_record_maximum(&held.looping);
            let (path, ordinal) = (held.looping.path.clone(), held.ordinal);
            self.h2_detach_track_impulses(index, slot);
            self.h2_stop_without_peer(index, slot, how, batch);
            self.owners[index].add_loop(held);
            self.record_owner_once(
                index,
                format!("effect out of range:{ordinal}:{}:{}", path.to_ascii_lowercase(), self.now.tick.0),
                Some(role),
                SilenceReason::Retired,
                format!("{path}: effect loop record with no listener within its maximum distance ({maximum} world units): the walk skips its refresh and deletes the loop; the record lives on with its effect and its loop returns under the loop command when a listener does (halo2_tag_test 0x451950 → 0x457FB0, 0x4F2830)"),
            );
        }
        // The walk's verdict on every held record (the copies just left
        // included), read by the range gate until the next game update.
        let verdicts: HashMap<usize, H2EffectVerdict> = self.owners[index]
            .loops
            .iter()
            .enumerate()
            .filter_map(|(slot, l)| {
                let l = l.as_ref()?;
                (Self::h2_is_effect_record(l) && !l.stopping && l.waiting.is_some()).then(|| (slot, H2EffectVerdict::of(l, self.h2_effect_record_refreshes(index, l))))
            })
            .collect();
        self.owners[index].h2_effect_verdicts = verdicts;
        // An effect record lives while a slot of it does (running or held);
        // forget the rest ([`H2Records::effects_ran`]).
        let live: HashSet<(u32, EffectSlot, String)> = self.owners[index].loops.iter().flatten().filter_map(Self::h2_effect_record_key).collect();
        self.owners[index].h2_records.effects_ran.retain(|k| live.contains(k));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use blam_tags::game::GameId;

    use super::super::*;
    use super::H2_PEER_RANGE_KEY;
    use crate::game::world_clock::{Step, WorldClock};
    use crate::sound::looping_sound_definitions::{LoopFlags, LoopTrack, LoopingSoundDefinition};
    use crate::sound::sound_classes::{SoundClass, SoundClasses};
    use crate::sound::sound_commands::PieceKind;
    use crate::sound::sound_definitions::{SoundPermutation, SoundPitchRange};
    use crate::sound::sound_media::MediaRef;
    use crate::sound::sound_scene::{OwnerLocator, PlannedAttachment, PlannedOwner, SoundPlan};

    const GAME: GameId = GameId::Halo2;
    const CLASSIC_LOOP: &str = "sound\\fire_loop";
    const CLASSIC_BODY: &str = "sound\\fire_body";
    const PEER_LOOP: &str = "sound_remastered\\fire_loop";
    const PEER_BODY: &str = "sound_remastered\\fire_body";
    /// The classic body's class (unlimited) and the remastered body's
    /// (limited), so a voice's class tells the edition.
    const CLASSIC_CLASS: u16 = 0;
    const PEER_CLASS: u16 = 1;

    fn sound(path: &str, class: u16) -> Arc<SoundDefinition> {
        let mut def = SoundDefinition::empty(path, GAME);
        let mut permutations = Vec::new();
        for i in 0..3u16 {
            let media = Arc::new(MediaRef::synthetic(&format!("{path}#{i}"), 4800, 1, 48_000, 440.0 + f32::from(i)));
            permutations.push(SoundPermutation { name: format!("p{i}"), skip_fraction: 0.0, gain_db: 0.0, media: Some(media.id), next_piece: None, sample_count: Some(4800), language_sample_counts: Vec::new() });
            def.media.push(media);
        }
        def.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 3,
            permutations,
        });
        def.playback.minimum_distance = Some(1.0);
        def.playback.maximum_distance = Some(50.0);
        def.class = Some(class);
        Arc::new(def)
    }

    fn looping(path: &str, body: &str, flags: LoopFlags, remastered: Option<&str>) -> Arc<LoopingSoundDefinition> {
        Arc::new(LoopingSoundDefinition {
            path: path.to_owned(),
            game: GAME,
            flags,
            music_time_s: 0.0,
            distance_bounds: (0.0, 0.0),
            sound_class: None,
            tracks: vec![LoopTrack { name: "track".to_owned(), r#loop: Some(body.to_owned()), ..LoopTrack::default() }],
            details: Vec::new(),
            remastered: remastered.map(str::to_owned),
            wwise: false,
            maximum_radius: None,
            notes: Vec::new(),
        })
    }

    fn owner(block_index: u32, at: [f32; 3]) -> PlannedOwner {
        PlannedOwner {
            locator: OwnerLocator::Placement { source: "levels\\test\\test".to_owned(), kind: crate::sound::sound_scene::ObjectTypeKey(9), block_index },
            definition: Some("scenery\\fire".to_owned()),
            kind: None,
            name: None,
            level_object: Some(block_index),
            transform: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, at[0], at[1], at[2]],
            attachments: vec![PlannedAttachment { ordinal: 0, looping: CLASSIC_LOOP.to_owned(), marker: None, primary_scale: None, secondary_scale: None, primary_rest: None, secondary_rest: None, turn_off_with: None }],
            sound_scenery: None,
            animation_graph: None,
            effects: Vec::new(),
            device: None,
            markers: Vec::new(),
            markers_known: false,
            node_zero: None,
            parent_marker: None,
            model: None,
            variant: None,
            material_effects: None,
            top_level_for_aoe_damage: false,
            held: None,
        }
    }

    /// `count` fires of a classic loop flagged `combine all 3d playback`
    /// and `legacy only` whose `remastered looping sound` is flagged
    /// `remastered only` and, with `peer_combines`, `combine all 3d
    /// playback` too (the 01b_spacestation gasoline fire's remastered loop
    /// is not combined). The remastered body's class has `max sounds per
    /// tag` 2, one per object and a 100 ms preemption time (the
    /// `object_looping` class of the uncombined control in
    /// `sound_world_tests`); the classic body's class has no limits.
    fn fire_plan(count: u32, peer_combines: bool, remastered: bool) -> Arc<SoundPlan> {
        let mut limited = SoundClass::unlimited(PEER_CLASS, "object_looping", 1.0, 50.0);
        limited.max_sounds_per_tag = 2;
        limited.max_sounds_per_object = 1;
        limited.preemption_time_ms = 100;
        limited.priority = 3;
        let free = SoundClass::unlimited(CLASSIC_CLASS, "object_looping_classic", 1.0, 50.0);
        let mut p = SoundPlan::empty(GAME);
        p.insert_sound(sound(CLASSIC_BODY, CLASSIC_CLASS));
        p.insert_sound(sound(PEER_BODY, PEER_CLASS));
        let classic = LoopFlags { combine_all_3d_playback: true, legacy_only: true, ..LoopFlags::default() };
        let peer = LoopFlags { combine_all_3d_playback: peer_combines, remastered_only: true, ..LoopFlags::default() };
        p.insert_looping(looping(CLASSIC_LOOP, CLASSIC_BODY, classic, Some(PEER_LOOP)));
        p.insert_looping(looping(PEER_LOOP, PEER_BODY, peer, None));
        p.classes = Arc::new(SoundClasses { game: GAME, classes: vec![free, limited], source: String::new(), notes: Vec::new() });
        p.settings.h2_remastered = remastered;
        p.owners = (0..count)
            .map(|i| {
                let angle = i as f32 * 1.1;
                let r = 2.0 + 2.0 * i as f32;
                owner(i, [r * angle.cos(), r * angle.sin(), 0.0])
            })
            .collect();
        Arc::new(p)
    }

    fn world(plan: Arc<SoundPlan>) -> SoundWorld {
        SoundWorld::new(WorldId { slot: 1, generation: 0 }, plan)
    }

    fn advance(world: &mut SoundWorld, clock: &mut WorldClock) -> SoundBatch {
        let events = StepEvents::default();
        let step: Step = clock.advance_ticks(6);
        let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
        world.advance(&input)
    }

    /// Starts and cancels per class over `updates` updates, and whether
    /// every started voice of each class was spatialized.
    #[derive(Default)]
    struct Churn {
        starts: [usize; 2],
        cancels: [usize; 2],
        spatialized: [Vec<bool>; 2],
    }

    fn churn(world: &mut SoundWorld, clock: &mut WorldClock, updates: usize) -> Churn {
        let mut out = Churn::default();
        let mut classes: HashMap<RequestId, usize> = HashMap::new();
        for _ in 0..updates {
            let batch = advance(world, clock);
            for op in &batch.ops {
                match op {
                    SoundOp::Start { request, voice, .. } => {
                        let class = usize::from(voice.class.unwrap_or(CLASSIC_CLASS));
                        classes.insert(*request, class);
                        out.starts[class] += 1;
                        out.spatialized[class].push(voice.spatial.spatialized);
                    }
                    SoundOp::Cancel { request, .. } => {
                        if let Some(&class) = classes.get(request) {
                            out.cancels[class] += 1;
                        }
                    }
                    _ => {}
                }
            }
        }
        out
    }

    fn slots_of(world: &SoundWorld, path: &str) -> Vec<Combined> {
        world.owners.iter().flat_map(|o| o.loops.iter().flatten()).filter(|l| !l.stopping && l.looping.path.eq_ignore_ascii_case(path)).map(|l| l.combined).collect()
    }

    /// Remastered edition, the remastered peer not combined: the classic
    /// loop stays one shared (muted) voice, and each of the six instances
    /// runs its own remastered loop (`0x44F450` → `0x455790` per record,
    /// `0x4F3B30` keyed by the record when the peer's definition does not
    /// combine). Six spatialized remastered loops over a per-tag limit of
    /// two keep being replaced by age, as any uncombined loop.
    #[test]
    fn halo2_remastered_peers_of_a_combined_loop_run_per_instance() {
        let mut world = world(fire_plan(6, false, true));
        let mut clock = WorldClock::new(60.0);
        let c = churn(&mut world, &mut clock, 60);
        let peers = slots_of(&world, PEER_LOOP);
        assert_eq!(peers.len(), 6, "one remastered loop per instance: {peers:?}");
        assert!(peers.iter().all(|&p| p == Combined::No), "none is shared: {peers:?}");
        let classic = slots_of(&world, CLASSIC_LOOP);
        assert_eq!(classic.iter().filter(|&&c| c == Combined::Host).count(), 1, "the classic loop keeps one host: {classic:?}");
        assert_eq!(c.starts[usize::from(CLASSIC_CLASS)], 1, "one shared classic voice");
        assert_eq!(c.cancels[usize::from(CLASSIC_CLASS)], 0);
        assert!(c.spatialized[usize::from(CLASSIC_CLASS)].iter().all(|s| !s), "the classic voice is the combined, unspatialized one");
        let (started, cancels) = (c.starts[usize::from(PEER_CLASS)], c.cancels[usize::from(PEER_CLASS)]);
        assert!(started > 6 && cancels > 0, "remastered loops over the per-tag limit are replaced by age: starts {started}, cancels {cancels}");
        assert!(c.spatialized[usize::from(PEER_CLASS)].iter().all(|&s| s), "each remastered voice is placed at its own instance");
        // No classic controller made a built-in peer.
        for o in &world.owners {
            for l in o.loops.iter().flatten().filter(|l| l.looping.path.eq_ignore_ascii_case(CLASSIC_LOOP)) {
                assert!(l.controller.live_requests().iter().all(|(_, s, _)| !s.path.eq_ignore_ascii_case(PEER_BODY)), "the classic controller plays no remastered voice");
            }
        }
    }

    /// Remastered edition, the remastered peer itself combined: the
    /// instances' peer records share one loop of the peer's definition
    /// (`0x4F3B30` keys it by that definition): one unspatialized
    /// remastered voice that never restarts.
    #[test]
    fn halo2_combined_remastered_peers_share_one_loop() {
        let mut world = world(fire_plan(6, true, true));
        let mut clock = WorldClock::new(60.0);
        let c = churn(&mut world, &mut clock, 60);
        let peers = slots_of(&world, PEER_LOOP);
        assert_eq!(peers.len(), 6, "every instance has its peer record: {peers:?}");
        assert_eq!(peers.iter().filter(|&&p| p == Combined::Host).count(), 1, "{peers:?}");
        assert_eq!(peers.iter().filter(|&&p| p == Combined::Member).count(), 5, "{peers:?}");
        assert_eq!((c.starts[usize::from(PEER_CLASS)], c.cancels[usize::from(PEER_CLASS)]), (1, 0), "one shared remastered voice");
        assert!(c.spatialized[usize::from(PEER_CLASS)].iter().all(|s| !s));
        assert_eq!((c.starts[usize::from(CLASSIC_CLASS)], c.cancels[usize::from(CLASSIC_CLASS)]), (1, 0));
    }

    /// Legacy edition: no peer record is created (`0x455790` checks the
    /// mode), and the classic combined loop is unchanged: one shared voice.
    #[test]
    fn halo2_legacy_combined_loop_has_one_voice_and_no_peers() {
        let mut world = world(fire_plan(6, false, false));
        let mut clock = WorldClock::new(60.0);
        let c = churn(&mut world, &mut clock, 60);
        assert!(slots_of(&world, PEER_LOOP).is_empty(), "no remastered peer in legacy mode");
        assert_eq!((c.starts[usize::from(CLASSIC_CLASS)], c.cancels[usize::from(CLASSIC_CLASS)]), (1, 0), "one shared classic voice");
        assert_eq!(c.starts[usize::from(PEER_CLASS)], 0);
        assert!(c.spatialized[usize::from(CLASSIC_CLASS)].iter().all(|s| !s));
    }

    /// A toggle to remastered after a legacy start gives every running
    /// instance its peer at the next update (the controller's
    /// `apply_edition` rule for its own peer), each its own loop.
    #[test]
    fn halo2_toggle_to_remastered_creates_per_instance_peers() {
        let mut world = world(fire_plan(4, false, false));
        let mut clock = WorldClock::new(60.0);
        churn(&mut world, &mut clock, 5);
        assert!(slots_of(&world, PEER_LOOP).is_empty());
        let mut settings = world.settings.clone();
        settings.h2_remastered = true;
        world.set_settings(settings);
        churn(&mut world, &mut clock, 2);
        let peers = slots_of(&world, PEER_LOOP);
        assert_eq!(peers.len(), 4, "{peers:?}");
        assert!(peers.iter().all(|&p| p == Combined::No));
    }

    /// One fire at 20 units from the origin whose classic body reaches
    /// `classic_max` and remastered body `peer_max` world units (the
    /// loops' runtime maximum, `lsnd +32`, comes from their sounds),
    /// remastered edition, the peer not combined.
    fn ranged_plan(classic_max: f32, peer_max: f32) -> Arc<SoundPlan> {
        let mut p = (*fire_plan(1, false, true)).clone();
        let mut classic = (*sound(CLASSIC_BODY, CLASSIC_CLASS)).clone();
        classic.playback.maximum_distance = Some(classic_max);
        let mut peer = (*sound(PEER_BODY, PEER_CLASS)).clone();
        peer.playback.maximum_distance = Some(peer_max);
        p.insert_sound(Arc::new(classic));
        p.insert_sound(Arc::new(peer));
        p.owners = vec![owner(0, [20.0, 0.0, 0.0])];
        Arc::new(p)
    }

    fn advance_at(world: &mut SoundWorld, clock: &mut WorldClock, listener: [f32; 3]) -> SoundBatch {
        let events = StepEvents::default();
        let step: Step = clock.advance_ticks(6);
        let input = SoundStep { step, listener: ListenerState { position: listener, ..ListenerState::default() }, listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
        world.advance(&input)
    }

    /// `0x451950` refreshes every record and `0x457FB0` gates each on the
    /// `lsnd` at its own `+12`, which `0x455790` set to the peer: the peer
    /// record is tested against the **peer's** maximum. With the classic
    /// body reaching 50 units and the remastered one 10, a listener 20
    /// units away keeps the classic loop and has no remastered loop; at 5
    /// units the peer comes back; at 20 again the peer stops alone.
    #[test]
    fn halo2_peer_record_is_gated_by_its_own_maximum() {
        let mut world = world(ranged_plan(50.0, 10.0));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let peer = world.plan.looping(PEER_LOOP).expect("peer");
        let classic = world.plan.looping(CLASSIC_LOOP).expect("classic");
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        let a = world.owners[fire].planned.attachments[0].clone();
        assert!(world.attachment_maximum(&world.owners[fire], &peer) < 20.0, "premise: the peer's maximum is below the distance");
        assert!(world.h2_attachment_refreshes(fire, &a, &classic), "the classic record is refreshed");
        assert!(!world.h2_peer_record_refreshes(fire, &a, &peer), "the peer record is not");
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1, "the classic loop runs");
        assert!(slots_of(&world, PEER_LOOP).is_empty(), "no remastered loop out of its own range");
        assert!(world.owners[fire].out_of_range.contains_key(&H2_PEER_RANGE_KEY), "the peer record is marked out of range");
        // The listener comes within the peer's range.
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "the peer comes back with its own range");
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1);
        // And leaves it again: the peer stops, the classic loop stays.
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(slots_of(&world, PEER_LOOP).is_empty(), "the peer stops alone");
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1, "the classic loop is not stopped with it");
    }

    /// The reverse: the classic body reaches 10 units, the remastered one
    /// 50. At 20 units the classic record is skipped (its loop never
    /// starts) while the peer record is refreshed and plays; the classic
    /// loop's range stop does not reach the peer, and its return does not
    /// make a second one.
    #[test]
    fn halo2_original_out_of_range_keeps_its_peer() {
        let mut world = world(ranged_plan(10.0, 50.0));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(slots_of(&world, CLASSIC_LOOP).is_empty(), "the classic record is out of range");
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "the peer record plays on its own range");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1, "the classic loop returns");
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "one peer, not a second");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(slots_of(&world, CLASSIC_LOOP).is_empty(), "the classic loop leaves its range");
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "the peer is not stopped with it");
    }

    /// The controller of an owner loop runs the definition without its
    /// redirect whenever the redirect is prepared, combined or not: every
    /// record creator calls `0x455790` (attachments `0x44F450`, scripts
    /// `0x455BF0` / `0x457D20`, effects `0x44F760`, impacts `0x4548D0`,
    /// backgrounds `0x451D10`), so the peer is always a record of its own.
    #[test]
    fn halo2_controller_definition_clears_the_redirect_for_every_producer() {
        let combined = world(fire_plan(1, false, true));
        let classic = combined.plan.looping(CLASSIC_LOOP).expect("classic");
        assert!(combined.h2_controller_definition(&classic).remastered.is_none());
        let uncombined = world(Arc::new(uncombined_plan(1, true)));
        let classic = uncombined.plan.looping(CLASSIC_LOOP).expect("classic");
        assert!(uncombined.h2_controller_definition(&classic).remastered.is_none(), "neither side combines: the peer is still its own slot");
        assert_eq!(uncombined.h2_split_peer_definition(&classic).map(|p| p.path.clone()).as_deref(), Some(PEER_LOOP));
        let peer = uncombined.plan.looping(PEER_LOOP).expect("peer");
        assert!(uncombined.h2_split_peer_definition(&peer).is_none(), "the peer has no redirect of its own");
    }

    /// An effect's looping sound (`0x518970` → `0x44F760` → `0x455790`)
    /// gets its remastered peer as a slot of its own, with the effect's
    /// slot, even when neither side combines; a normal stop of the
    /// original in remastered mode reaches it (`0x455850` → `0x455720`).
    #[test]
    fn halo2_effect_loop_runs_its_peer_as_its_own_slot() {
        let mut world = world(Arc::new(uncombined_plan(1, true)));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..2 {
            advance(&mut world, &mut clock);
        }
        let fire = world.owners.iter().position(|o| o.present).expect("an owner");
        let effect = EffectSlot { instance: 7, slot: 0, event: 0 };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance(&mut world, &mut clock);
        }
        let effect_slots = |world: &SoundWorld, path: &str| -> Vec<usize> {
            world.owners[fire].loops.iter().enumerate().filter_map(|(i, l)| l.as_ref().filter(|l| !l.stopping && l.effect == Some(effect) && l.looping.path.eq_ignore_ascii_case(path)).map(|_| i)).collect()
        };
        let original = effect_slots(&world, CLASSIC_LOOP);
        assert_eq!(original.len(), 1, "the effect's classic loop runs");
        assert_eq!(effect_slots(&world, PEER_LOOP).len(), 1, "its remastered peer is a slot of its own on the effect's slot");
        let l = world.owners[fire].loops[original[0]].as_ref().expect("slot");
        assert_eq!(l.producer, ProducerKind::Effect);
        assert!(!SoundWorld::h2_is_attachment_record(l), "an effect's loop is not an attachment record");
        let mut batch = SoundBatch::default();
        world.drive_loop(fire, original[0], LoopDrive::Stop(LoopStop::Normal), &mut batch);
        assert!(effect_slots(&world, PEER_LOOP).is_empty(), "the original's normal stop reaches its peer in remastered mode");
    }

    /// [`fire_plan`] with neither side `combine all 3d playback`.
    fn uncombined_plan(count: u32, remastered: bool) -> SoundPlan {
        let mut p = (*fire_plan(count, false, remastered)).clone();
        let plain = LoopFlags { legacy_only: true, ..LoopFlags::default() };
        p.insert_looping(looping(CLASSIC_LOOP, CLASSIC_BODY, plain, Some(PEER_LOOP)));
        p
    }

    /// [`ranged_plan`] with neither side `combine all 3d playback`: the
    /// pair the controller's built-in peer used to carry, gated with its
    /// original.
    fn uncombined_ranged_plan(classic_max: f32, peer_max: f32) -> Arc<SoundPlan> {
        let mut p = (*ranged_plan(classic_max, peer_max)).clone();
        let plain = LoopFlags { legacy_only: true, ..LoopFlags::default() };
        p.insert_looping(looping(CLASSIC_LOOP, CLASSIC_BODY, plain, Some(PEER_LOOP)));
        Arc::new(p)
    }

    /// Neither side combines: the attachment's peer record is still gated
    /// on its own definition (`0x451950` → `0x457FB0` per record, the
    /// record's `+12` written by `0x455790`). Classic body 50 units,
    /// remastered 10: at 20 units only the classic loop runs; at 5 the
    /// peer comes back; at 20 again it stops alone.
    #[test]
    fn halo2_uncombined_peer_record_is_gated_by_its_own_maximum() {
        let mut world = world(uncombined_ranged_plan(50.0, 10.0));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let classic = world.plan.looping(CLASSIC_LOOP).expect("classic");
        assert!(!world.combines(0, &classic), "premise: the classic loop does not combine");
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1, "the classic loop runs");
        assert!(slots_of(&world, PEER_LOOP).is_empty(), "no remastered loop out of its own range");
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        assert!(world.owners[fire].out_of_range.contains_key(&H2_PEER_RANGE_KEY), "the peer record is marked out of range");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "the peer comes back with its own range");
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(slots_of(&world, PEER_LOOP).is_empty(), "the peer stops alone");
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1, "the classic loop is not stopped with it");
    }

    /// Remastered, neither side combined, the attachment's activity the
    /// `power` function: the record and its peer record go inactive (each
    /// takes its stop refresh, `0x4F3B30` state 2) and come back while both
    /// loops still play their stops. Each record's start refresh finds its
    /// own stopping loop and runs it again (`0x4F3B30` state 0, then `+82
    /// = 0`): the peer record's on its own (`0x451950` → `0x457FB0` on the
    /// peer's definition), not by its original. No second loop of either.
    #[test]
    fn halo2_remastered_peer_record_resumes_its_own_stopping_loop() {
        let mut p = uncombined_plan(1, true);
        p.owners[0].attachments[0].primary_scale = Some("power".to_owned());
        let mut world = world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let step = |world: &mut SoundWorld, clock: &mut WorldClock, power: f32| {
            // The plan's owner: the world creates its owners at the first
            // update (`SoundWorld::install`).
            let o = &world.plan.owners[0];
            let pose = OwnerPose {
                owner: OwnerRef::LevelObject(o.level_object.expect("a placement")),
                transform: o.transform,
                markers: Vec::new(),
                functions: vec![("power".to_owned(), power)],
                node_zero: None,
                teleported: false,
                speed: None,
            };
            let events = StepEvents::default();
            let step: Step = clock.advance_ticks(6);
            let poses = [pose];
            let input = SoundStep { step, listener: ListenerState::default(), listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &poses, removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
            world.advance(&input)
        };
        let stopping_of = |world: &SoundWorld, path: &str| -> Vec<bool> { world.owners.iter().flat_map(|o| o.loops.iter().flatten()).filter(|l| l.looping.path.eq_ignore_ascii_case(path)).map(|l| l.stopping).collect() };
        step(&mut world, &mut clock, 1.0);
        assert_eq!(stopping_of(&world, CLASSIC_LOOP), vec![false]);
        assert_eq!(stopping_of(&world, PEER_LOOP), vec![false], "the peer record's own loop");
        step(&mut world, &mut clock, f32::NAN);
        assert_eq!(stopping_of(&world, CLASSIC_LOOP), vec![true], "the stop refresh");
        assert_eq!(stopping_of(&world, PEER_LOOP), vec![true], "the peer record's own stop refresh");
        step(&mut world, &mut clock, 1.0);
        assert_eq!(stopping_of(&world, CLASSIC_LOOP), vec![false], "the original runs again, no second loop");
        assert_eq!(stopping_of(&world, PEER_LOOP), vec![false], "the peer runs again on its own, no second loop");
        let notes: Vec<String> = world.snapshot().recent.into_iter().map(|o| o.detail).collect();
        assert!(notes.iter().any(|d| d.contains("remastered peer record's refresh finds its loop still playing its stop")), "{notes:?}");
    }

    /// Neither side combines, the reverse ranges: the classic record's
    /// range stop leaves the peer playing, and the classic loop's return
    /// makes no second peer.
    #[test]
    fn halo2_uncombined_original_out_of_range_keeps_its_peer() {
        let mut world = world(uncombined_ranged_plan(10.0, 50.0));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(slots_of(&world, CLASSIC_LOOP).is_empty(), "the classic record is out of range");
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "the peer record plays on its own range");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(slots_of(&world, CLASSIC_LOOP).len(), 1, "the classic loop returns");
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "one peer, not a second");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(slots_of(&world, CLASSIC_LOOP).is_empty(), "the classic loop leaves its range");
        assert_eq!(slots_of(&world, PEER_LOOP).len(), 1, "the peer is not stopped with it");
    }

    /// Owner `fire`'s loops on effect slot `effect` of definition `path`
    /// that are not stopping: `held` picks the held copies (an effect
    /// record whose loop the walk deleted, waiting for its range), else
    /// the running ones.
    fn effect_records(world: &SoundWorld, fire: usize, effect: EffectSlot, path: &str, held: bool) -> usize {
        world.owners[fire].loops.iter().flatten().filter(|l| !l.stopping && l.effect == Some(effect) && l.looping.path.eq_ignore_ascii_case(path) && l.waiting.is_some() == held).count()
    }

    /// One fire 20 units from the origin (classic body `classic_max`,
    /// remastered `peer_max`), neither side combined, in `remastered` mode
    /// (or legacy), with the classic loop's `flags`; a world with the
    /// listener at the origin for two updates, and the fire's index.
    fn effect_world(classic_max: f32, peer_max: f32, remastered: bool, flags: LoopFlags) -> (SoundWorld, WorldClock, usize) {
        let mut p = (*uncombined_ranged_plan(classic_max, peer_max)).clone();
        p.insert_looping(looping(CLASSIC_LOOP, CLASSIC_BODY, flags, Some(PEER_LOOP)));
        p.settings.h2_remastered = remastered;
        let mut world = world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        (world, clock, fire)
    }

    /// `0x451950` sends an effect record (type 3, `0x44F760`) straight to
    /// `0x457FB0`, which range-tests it on its definition's maximum
    /// (`lsnd +32`) at the effect's location (`0x44FBC0` → `0x518EC0`).
    /// Legacy mode (no peer): the effect's loop runs within 50 units; with
    /// the listener 180 units away its loop is deleted (`0x4F2830`) while
    /// the record lives on (a held copy), and it comes back when the
    /// listener does.
    #[test]
    fn halo2_effect_loop_out_of_range_is_deleted_and_returns() {
        let (mut world, mut clock, fire) = effect_world(50.0, 50.0, false, LoopFlags { legacy_only: true, ..LoopFlags::default() });
        let effect = EffectSlot { instance: 3, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "in range: the effect's loop runs");
        let l = world.owners[fire].loops.iter().flatten().find(|l| l.effect == Some(effect)).expect("the slot");
        assert!(SoundWorld::h2_is_effect_record(l));
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 0, "out of range: the loop is deleted");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1, "the record lives on, held for its range");
        assert!(world.effect_loop_live(fire, effect), "a repeated onset of the run does not start a second copy");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "the loop returns with the listener");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 0, "no held copy is left");
    }

    /// An effect loop created with no listener in range makes no loop: the
    /// first refresh of its record is skipped; it starts when a listener
    /// comes within its maximum.
    #[test]
    fn halo2_effect_loop_created_out_of_range_waits_for_its_range() {
        let (mut world, mut clock, fire) = effect_world(50.0, 50.0, false, LoopFlags { legacy_only: true, ..LoopFlags::default() });
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        let effect = EffectSlot { instance: 4, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1, "held at its creation");
        assert!(world.h2_effect_range_gate(fire, world.owners[fire].loops.iter().position(|l| l.as_ref().is_some_and(|l| l.effect == Some(effect))).expect("slot")).is_some());
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 0, "still out of range");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "it starts with the listener in range");
    }

    /// `0x457FB0` arms the range test only for a definition that is not
    /// `fake spatialization with distance`: such an effect loop keeps
    /// running whatever the listener's distance.
    #[test]
    fn halo2_fake_spatialization_effect_loop_is_not_range_gated() {
        let (mut world, mut clock, fire) = effect_world(50.0, 50.0, false, LoopFlags { legacy_only: true, fake_spatialization_with_distance: true, ..LoopFlags::default() });
        let effect = EffectSlot { instance: 5, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "never range-gated");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 0);
    }

    /// The effect record's remastered peer (`0x455790` copies the record:
    /// type 3, the same effect) is tested on **its own** definition's
    /// maximum. Classic body 50 units, remastered 10, the fire 20 units
    /// away: the original runs, the peer is held; at 5 units the peer
    /// runs; at 20 again the peer is deleted alone.
    #[test]
    fn halo2_effect_peer_record_is_gated_by_its_own_maximum() {
        let (mut world, mut clock, fire) = effect_world(50.0, 10.0, true, LoopFlags { legacy_only: true, ..LoopFlags::default() });
        let effect = EffectSlot { instance: 6, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "the original runs");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, false), 0, "the peer is out of its own range");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, true), 1, "the peer record is held");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, false), 1, "the peer comes in with its own range");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, true), 0, "one peer, not a second");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, false), 0, "the peer is deleted alone");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, true), 1);
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "the original is not stopped with it");
    }

    /// The reverse ranges: the original's range stop leaves its peer
    /// running (`h2_stop_without_peer`), and the original's return makes
    /// no second peer.
    #[test]
    fn halo2_effect_original_out_of_range_keeps_its_peer() {
        let (mut world, mut clock, fire) = effect_world(10.0, 50.0, true, LoopFlags { legacy_only: true, ..LoopFlags::default() });
        let effect = EffectSlot { instance: 8, slot: 0, event: u16::MAX };
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "both in range: the original runs");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, false), 1, "and its peer");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 0, "the original leaves its range");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1, "its record is held");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, false), 1, "the peer is not stopped with it");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [15.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "the original returns");
        assert_eq!(effect_records(&world, fire, effect, PEER_LOOP, false) + effect_records(&world, fire, effect, PEER_LOOP, true), 1, "one peer, not a second");
    }

    /// A render-only step (no tick): `refresh_owners` and the record walk
    /// do not run.
    fn render_at(world: &mut SoundWorld, clock: &mut WorldClock, listener: [f32; 3]) -> SoundBatch {
        let events = StepEvents::default();
        let step: Step = clock.advance_ticks(0);
        assert_eq!(step.ticks(), 0, "premise: a render-only step");
        let input = SoundStep { step, listener: ListenerState { position: listener, ..ListenerState::default() }, listener_teleported: false, listener_cluster: ListenerCluster::default(), owners: &[], removed: &[], events: &events, weather: None, raining: None, underwater: None, skipped: &[] };
        world.advance(&input)
    }

    /// The game refreshes its records only in its update (`0x451950`): a
    /// held effect record whose listener returns on render-only steps
    /// stays held (its range gate reads the last game update's verdict,
    /// [`H2EffectVerdict`]) and returns on the next game update. The same
    /// for a record created out of range.
    #[test]
    fn halo2_held_effect_record_returns_on_a_game_update_only() {
        let (mut world, mut clock, fire) = effect_world(50.0, 50.0, false, LoopFlags { legacy_only: true, ..LoopFlags::default() });
        let effect = EffectSlot { instance: 9, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "in range: the loop runs");
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1, "out of range: held");
        let held = world.owners[fire].loops.iter().position(|l| l.as_ref().is_some_and(|l| !l.stopping && l.effect == Some(effect) && l.waiting.is_some())).expect("the held slot");
        // The listener comes back between game updates.
        for _ in 0..3 {
            render_at(&mut world, &mut clock, [0.0; 3]);
        }
        let l = world.owners[fire].loops[held].as_ref().expect("held");
        assert!(world.h2_effect_record_refreshes(fire, l), "premise: a test now would refresh it");
        assert!(world.h2_effect_range_gate(fire, held).is_some(), "the gate reads the last game update's verdict");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 0, "no return on a render-only step");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1);
        advance_at(&mut world, &mut clock, [0.0; 3]);
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "it returns on the game update");
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 0);

        // Created out of range, the listener arriving on render-only steps.
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        let late = EffectSlot { instance: 10, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, late, CLASSIC_LOOP, None, &mut batch);
        assert_eq!(effect_records(&world, fire, late, CLASSIC_LOOP, true), 1, "held at its creation");
        for _ in 0..3 {
            render_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, late, CLASSIC_LOOP, false), 0, "still held between game updates");
        advance_at(&mut world, &mut clock, [0.0; 3]);
        assert_eq!(effect_records(&world, fire, late, CLASSIC_LOOP, false), 1, "it starts on the game update");
    }

    /// Remastered, both sides `combine all 3d playback`: an attachment's
    /// fire at 5 units and an effect's owner at 300 units, the listener at
    /// the origin (every body reaches 50 units). `0x4F3B30` keys the one
    /// loop of a combining definition by the definition alone, so the
    /// effect's remastered peer record, out of its own range, still lives
    /// while the attachment's peer record of the same definition is
    /// refreshed; and the other way round, an attachment far away lives
    /// while an effect record of its definition is in range.
    #[test]
    fn halo2_combined_effect_peer_lives_with_the_attachment_peer_union() {
        let mut p = (*fire_plan(1, true, true)).clone();
        let mut far = owner(1, [300.0, 0.0, 0.0]);
        far.attachments.clear();
        p.owners = vec![owner(0, [5.0, 0.0, 0.0]), far];
        let mut world = world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert!(world.owners.iter().any(|o| o.planned.level_object == Some(0)), "the fire");
        let far = world.owners.iter().position(|o| o.planned.level_object == Some(1)).expect("the effect's owner");
        let effect = EffectSlot { instance: 11, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(far, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let peer = world.plan.looping(PEER_LOOP).expect("peer");
        assert!(world.combines(far, &peer), "premise: the peer definition combines");
        let slot = world.owners[far].loops.iter().position(|l| l.as_ref().is_some_and(|l| !l.stopping && l.effect == Some(effect) && l.looping.path.eq_ignore_ascii_case(PEER_LOOP))).expect("the effect's peer record");
        let l = world.owners[far].loops[slot].as_ref().expect("slot").clone();
        assert!(!world.h2_effect_record_in_range(far, &l), "premise: the effect's peer record is out of its own range");
        assert!(world.h2_attachment_peer_union_refreshes(&peer), "the attachment's peer record of the same definition is refreshed");
        assert!(world.h2_effect_record_refreshes(far, &l), "so the effect's peer record's loop lives");
        assert!(world.h2_effect_range_gate(far, slot).is_none());
        assert_eq!(effect_records(&world, far, effect, PEER_LOOP, true), 0, "not held");

        // The other way round: the attachment far away, the effect near.
        let mut p = (*fire_plan(1, true, true)).clone();
        let mut near_owner = owner(1, [5.0, 0.0, 0.0]);
        near_owner.attachments.clear();
        p.owners = vec![owner(0, [300.0, 0.0, 0.0]), near_owner];
        let mut world = self::world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        let host = world.owners.iter().position(|o| o.planned.level_object == Some(1)).expect("the effect's owner");
        world.start_effect_loop(host, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let a = world.owners[fire].planned.attachments[0].clone();
        let classic = world.plan.looping(CLASSIC_LOOP).expect("classic");
        let peer = world.plan.looping(PEER_LOOP).expect("peer");
        assert!(!world.h2_attachment_refreshes(fire, &a, &classic), "premise: the attachment's own record is out of range");
        assert!(world.attachment_refreshes(fire, &a, &classic), "the effect record of the classic definition keeps the one loop");
        assert!(world.h2_peer_record_refreshes(fire, &a, &peer), "and the effect's peer record keeps the one remastered loop");
        // Nobody in range: none is refreshed.
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [-400.0, 0.0, 0.0]);
        }
        assert!(!world.attachment_refreshes(fire, &a, &classic));
        assert!(!world.h2_peer_record_refreshes(fire, &a, &peer));
    }

    /// Legacy mode, the classic loop `combine all 3d playback`: an effect's
    /// record of it on a second owner joins the fire's shared loop as a
    /// member. Its stop refresh (`0x4F3B30` state 2) returns 0 while the
    /// datum has component sounds, and the record lives with its effect
    /// (`0x44F760`; deleted only with the effect, `0x44F9A0`), so its
    /// stopping member slot is kept like an attachment record's while the
    /// shared loop exists and the run lives, and goes with the run's end.
    fn fire_index(world: &SoundWorld) -> usize {
        world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire")
    }

    #[test]
    fn halo2_a_stopping_effect_member_is_kept_while_its_effect_lives() {
        let mut p = (*fire_plan(1, false, false)).clone();
        let mut second = owner(1, [3.0, 0.0, 0.0]);
        second.attachments.clear();
        p.owners = vec![owner(0, [2.0, 0.0, 0.0]), second];
        let mut world = world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let e = world.owners.iter().position(|o| o.planned.level_object == Some(1)).expect("the effect's owner");
        let effect = EffectSlot { instance: 21, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(e, effect, CLASSIC_LOOP, None, &mut batch);
        world.owners[e].effect_runs.insert(effect.instance);
        advance_at(&mut world, &mut clock, [0.0; 3]);
        let slot = world.owners[e].loops.iter().position(|l| l.as_ref().is_some_and(|l| l.effect == Some(effect))).expect("the effect's record");
        // The effect's record (`0x44F760`) took its pool index after the
        // fire's, so the walk refreshes it last and the shared loop plays
        // from its source: it hosts (`h2_rehost_shared_loops`).
        assert_eq!(world.owners[e].loops[slot].as_ref().map(|l| l.combined), Some(Combined::Host), "premise: the effect's record joins the shared loop, last in the walk");
        // A walk whose last refreshed record is the fire's (an effect record
        // earlier in the pool) leaves the effect's record a member.
        let fire_slot = world.owners[fire_index(&world)].loops.iter().position(|l| l.as_ref().is_some_and(|l| l.combined == Combined::Member)).expect("the fire's record");
        assert!(world.h2_move_shared_host(e, slot, fire_index(&world), fire_slot, false));
        assert_eq!(world.owners[e].loops[slot].as_ref().map(|l| l.combined), Some(Combined::Member), "premise: the effect's record is a member");
        // The record's stop refresh: a stopping member.
        if let Some(Some(l)) = world.owners[e].loops.get_mut(slot) {
            l.stopping = true;
        }
        assert!(world.combined_host(CLASSIC_LOOP).is_some(), "premise: the shared loop runs");
        assert!(world.h2_kept_stopping_members().contains(&(e, slot)), "the record lives with its effect");
        world.prune_finished_loops();
        assert!(world.owners[e].loops[slot].is_some(), "the slot is not pruned while the effect lives");
        // The effect's end deletes the record (`0x44F9A0`).
        world.owners[e].effect_runs.remove(&effect.instance);
        assert!(!world.h2_kept_stopping_members().contains(&(e, slot)));
        world.prune_finished_loops();
        assert!(world.owners[e].loops[slot].is_none(), "the slot goes with its effect");
    }

    /// The record's state byte `+2` decides the return (`0x457FB0` →
    /// `0x4F3B30`; `sound_range_halo2` §3): a new effect record holds 3
    /// (`0x44F760`), refreshed as a start (state 0), which plays each
    /// track's `in`; a record whose loop ran holds 0 or 1, refreshed as a
    /// continue (state 1), which plays no `in`. Legacy mode; the `in`
    /// sound has a class of its own so its start is told apart.
    #[test]
    fn halo2_effect_record_state_decides_in_on_return() {
        const IN_SOUND: &str = "sound\\fire_in";
        let (world0, _, _) = effect_world(50.0, 50.0, false, LoopFlags { legacy_only: true, ..LoopFlags::default() });
        let mut p = (*world0.plan).clone();
        p.insert_sound(sound(IN_SOUND, PEER_CLASS));
        let mut with_in = (*looping(CLASSIC_LOOP, CLASSIC_BODY, LoopFlags { legacy_only: true, ..LoopFlags::default() }, Some(PEER_LOOP))).clone();
        with_in.tracks[0].r#in = Some(IN_SOUND.to_owned());
        p.insert_looping(Arc::new(with_in));
        // The effect's loop alone: the fire's own attachment would start
        // the same `in`.
        p.owners[0].attachments.clear();
        let mut world = world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        let starts = |batch: &SoundBatch| -> [usize; 2] {
            let mut out = [0; 2];
            for op in &batch.ops {
                if let SoundOp::Start { voice, .. } = op {
                    out[usize::from(voice.class.unwrap_or(CLASSIC_CLASS))] += 1;
                }
            }
            out
        };
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        let effect = EffectSlot { instance: 12, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1, "created out of range: held, never started");
        let first = starts(&advance_at(&mut world, &mut clock, [0.0; 3]));
        assert!(first[usize::from(PEER_CLASS)] >= 1, "a record that never ran starts with its `in`");
        for _ in 0..4 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [200.0, 0.0, 0.0]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, true), 1, "out of range: held");
        let back = starts(&advance_at(&mut world, &mut clock, [0.0; 3]));
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "it returns");
        assert_eq!(back[usize::from(PEER_CLASS)], 0, "a record whose loop ran returns without `in` (the loop command)");
    }

    const PEER_IN: &str = "sound_remastered\\fire_in";

    /// [`uncombined_ranged_plan`] (both bodies reaching 50 units) whose
    /// remastered loop's track has an `in`, in `remastered` mode or legacy.
    fn peer_in_plan(remastered: bool) -> SoundPlan {
        let mut p = (*uncombined_ranged_plan(50.0, 50.0)).clone();
        p.insert_sound(sound(PEER_IN, PEER_CLASS));
        let mut peer = (*looping(PEER_LOOP, PEER_BODY, LoopFlags { remastered_only: true, ..LoopFlags::default() }, None)).clone();
        peer.tracks[0].r#in = Some(PEER_IN.to_owned());
        p.insert_looping(Arc::new(peer));
        p.settings.h2_remastered = remastered;
        p
    }

    /// The first piece kinds of the remastered voices a batch starts.
    fn peer_starts(batch: &SoundBatch) -> Vec<Vec<PieceKind>> {
        batch
            .ops
            .iter()
            .filter_map(|op| match op {
                SoundOp::Start { voice, pieces, .. } if voice.class == Some(PEER_CLASS) => Some(pieces.iter().map(|p| p.kind).collect()),
                _ => None,
            })
            .collect()
    }

    /// `0x455790` copies record bytes 2–31 as they stand (`sound_range_halo2`
    /// §4). Made with its original (remastered from the start) the peer
    /// copies state 3 and starts with its `in`; made by the preview's
    /// toggle to remastered after the original has run, it copies the
    /// original's 0/1 and is refreshed as a continue: no `in`, the body
    /// fading in (`set_continue_start`).
    #[test]
    fn halo2_toggle_peer_copies_its_originals_state_and_continues() {
        // Remastered from the start: the peer starts with `in`.
        let mut first_world = world(Arc::new(peer_in_plan(true)));
        let mut clock = WorldClock::new(60.0);
        let first: Vec<Vec<PieceKind>> = (0..3).flat_map(|_| peer_starts(&advance_at(&mut first_world, &mut clock, [0.0; 3]))).collect();
        assert!(first.iter().any(|k| k.first() == Some(&PieceKind::In)), "a peer made with its record plays `in`: {first:?}");

        // Legacy, then the toggle: the peer made now continues.
        let mut world = world(Arc::new(peer_in_plan(false)));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..3 {
            assert!(peer_starts(&advance_at(&mut world, &mut clock, [0.0; 3])).is_empty(), "no peer in legacy mode");
        }
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        assert!(world.owners[fire].h2_records.attachments.get(&0).is_some_and(|s| s.continues()), "premise: the original record ran");
        assert!(!world.owners[fire].h2_records.attachments.contains_key(&H2_PEER_RANGE_KEY), "no peer record in legacy mode");
        let mut settings = world.settings.clone();
        settings.h2_remastered = true;
        world.set_settings(settings);
        let after: Vec<Vec<PieceKind>> = (0..2).flat_map(|_| peer_starts(&advance_at(&mut world, &mut clock, [0.0; 3]))).collect();
        assert!(!after.is_empty(), "the toggle makes the peer");
        assert!(after.iter().all(|k| !k.contains(&PieceKind::In)), "a peer copying a record that ran continues: {after:?}");
        assert_eq!(world.owners[fire].h2_records.attachments.get(&H2_PEER_RANGE_KEY).map(|s| s.state), Some(1));
    }

    /// The same for an effect record: its peer made on the toggle copies an
    /// original that has run (`+2` 0/1) and continues.
    #[test]
    fn halo2_toggle_effect_peer_continues() {
        let mut p = peer_in_plan(false);
        p.owners[0].attachments.clear();
        let mut world = world(Arc::new(p));
        let mut clock = WorldClock::new(60.0);
        advance_at(&mut world, &mut clock, [0.0; 3]);
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        let effect = EffectSlot { instance: 3, slot: 0, event: u16::MAX };
        let mut batch = SoundBatch::default();
        world.start_effect_loop(fire, effect, CLASSIC_LOOP, None, &mut batch);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        assert_eq!(effect_records(&world, fire, effect, CLASSIC_LOOP, false), 1, "premise: the effect's loop runs");
        let mut settings = world.settings.clone();
        settings.h2_remastered = true;
        world.set_settings(settings);
        let after: Vec<Vec<PieceKind>> = (0..2).flat_map(|_| peer_starts(&advance_at(&mut world, &mut clock, [0.0; 3]))).collect();
        assert!(!after.is_empty(), "the toggle makes the effect's peer");
        assert!(after.iter().all(|k| !k.contains(&PieceKind::In)), "{after:?}");
    }

    /// The peer record is walked in either edition: in legacy mode its
    /// byte still follows the walk (`0x451950` visits every record).
    #[test]
    fn halo2_peer_record_is_walked_in_legacy_mode() {
        let mut world = world(Arc::new(peer_in_plan(true)));
        let mut clock = WorldClock::new(60.0);
        for _ in 0..3 {
            advance_at(&mut world, &mut clock, [0.0; 3]);
        }
        let fire = world.owners.iter().position(|o| o.planned.level_object == Some(0)).expect("the fire");
        let mut settings = world.settings.clone();
        settings.h2_remastered = false;
        world.set_settings(settings);
        for _ in 0..2 {
            advance_at(&mut world, &mut clock, [400.0, 0.0, 0.0]);
        }
        let s = world.owners[fire].h2_records.attachments.get(&H2_PEER_RANGE_KEY).copied().expect("the peer record lives");
        assert!(!s.refreshed, "its range failures clear the refreshed flag in legacy mode too");
        assert!(s.continues(), "and keep its byte");
    }
}
