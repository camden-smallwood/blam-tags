//! Halo 3 and ODST looping-sound rules the world applies on top of the
//! classic loop controller: the track-sound creation gate, the owner-level
//! refresh gate whose miss deletes a loop, and the per-definition cull by
//! priority. The world ([`crate::sound::sound_world::SoundWorld`]) gathers
//! the inputs and applies the results; the rules themselves live here.
//!
//! **Sources.** Halo 3: Ares (`source/sound/looping_sound_manager.cpp`,
//! `sound_manager.cpp`, `game_sound.cpp`, `game_sound_transmission.cpp`,
//! `structures/structure_audibility.cpp`). ODST was traced on its own in
//! `atlas_tag_test.exe` (MCC qfe1 build) and matches Ares in every rule
//! below; each ODST address is given beside the Ares function:
//!
//! | Rule | Ares (H3 DLL address) | ODST `atlas_tag_test` |
//! |---|---|---|
//! | `looping_sound_new_sound` | `looping_sound_manager.cpp:1798` (`0x18037F570`) | `0x140571250` |
//! | `source_really_audible` | `sound_manager.cpp:1628` (`0x1801B6450`) | `0x14033D700` |
//! | `sound_definition_get_silence_distance` | `sound_definitions.cpp:445` (`0x18034AB30`) | `0x140567510` |
//! | `source_audible_internal` | `sound_manager.cpp:1552` (`0x1801BE270`) | `0x14033D300` |
//! | `sound_occluded_simply` | `game_sound_transmission.cpp:185` (`0x180383320`) | `0x140577FC0` |
//! | `game_sound_get_cluster_distance` | `game_sound.cpp:3003` (`0x180310610`) | `0x1404B3AE0` |
//! | `structure_get_cluster_distance` | `structure_audibility.cpp:204` (`0x18049F590`) | `0x14051F6D0` |
//! | `process_looping_sounds` | `looping_sound_manager.cpp:1113` (`0x18037C170`) | `0x140571CA0` |
//! | `get_priority_cutoff_for_looping_sound_definition_index` | `:1038` (`0x180380310`) | `0x1405706D0` |
//! | `cull_looping_sounds_by_priority` | `:1094` (`0x18037DA20`) | inlined at the end of `0x140571CA0` |
//! | `get_first_track_definition_index_from_looping_sound` | `:1014` (`0x1803801A0`) | `0x1405705B0` |
//! | `track_loop_track_sound` (the culled bit; the running re-test, [`loop_sound_tracked`]) | `:1967` (`0x18037EE60`) | `0x14056F8A0` (loop `+92 & 0x10`; `0x14033D700` on the loop source) |
//! | `refresh_sounds` / `sound_track_and_update` ([`tracker_miss`], [`running_sound_audible`]) | `sound_manager.cpp:3349`, `:1717` (`0x1801B90F0`, `0x1801B6150`) | `0x140335FA0` / `0x140335D70` (decompiled 2026-12-17; plus the class gate [`odst_class_admits`], `0x140337F00`) |
//! | the playback controller ([`PlaybackController`], [`SynchronizedSounds`]) | `sound_playback_controller.cpp:449–513` (`0x180385B50`…`0x180385C90`), `looping_sound_manager.cpp:1391, 1696, 1858–1868`, `sound_manager.cpp:881` | controller byte `+3` (ready count `& 0x3F`, ever `0x40`, yet `0x80`): `add_synch_count` `0x140579210` (from `0x140571250` for a loop-type sound of a `synchronize tracks` loop), `synchronized_sound_ready` `0x140579B30` (from the queue in `0x140573F30` and from `looping_sound_stop` `0x14056FC20`), the synch `0x1405799F0` (yet and ever set when the count is 0), the tracker test in `0x14056F8A0` (`0x140579B20` yet, `0x1405792A0` ever), `release_reference` `0x1405797F0` (ever cleared, the controller freed, at count 0); traced 2026-12-18 |
//! | `update_potentially_audible_looping_sound` | `game_sound.cpp:4146` (`0x180312AC0`) | `0x1404BBE70` |
//! | the object PVS gate (`game_sound_update`) | `game_sound.cpp:2826–2866` | `0x1404B4CD0` |
//!
//! ODST's `refresh_sounds` (`0x140335FA0`) is Ares's, with one addition:
//! its inaudible test is `source_audible_internal(…) == NONE ||
//! !0x140337F00(definition, source)`, a class gate Halo 3 does not have
//! ([`odst_class_admits`]). Its tracker step (`0x140335D70`) keeps an
//! impulse whose tracker failed unless the sound is a loop type (`type − 1
//! ≤ 3`), its class's internal flags hold `is speech` or `stops with
//! object` (`& 0xA`) or its flags `stop when object dies` (`& 0x800`), or
//! the source's stop bit is set: Ares `sound_track_and_update` exactly
//! ([`stops_when_attached_to_object`]).
//!
//! The same step's 300 ms fade (traced 2026-12-17) is **out of the
//! preview's scope**: once per sound (runtime sound flag `+4 & 0x4000`, no
//! definition names it: "stopped-tracker fade started"), an impulse
//! (sound `+2 == 0`) with a sound-tracker datum (`+164`) whose tracker was
//! stopped by its owner (`0x14057AA40`: tracker datum `+2 & 1`, in the
//! `sound tracker data` array of `sound_tracker_manager.cpp`,
//! `0x14057AB10`) fades out over 300 ms in mode 2. The tracker's stopped
//! bit is set only by `0x14057A880`, reached from `0x1406F50E0`, whose
//! callers are the scripted-sound table (`0x1404B8D40`: a scripted sound
//! replaced in its slot; `0x1404BA220`: `scripted sound stop`) and ODST's
//! UI / audio-log players (`0x1404B42A0` callers, e.g. `0x140A15200`,
//! `fourth_wall_audio`). It is not `don't fade on game over` (that option
//! is the class's external flag 12, `0x1000`). The preview runs no scripts
//! and no audio logs, so no tracker is ever stopped this way.
//!
//! ODST differences found on the way, none of which changes these rules:
//! its sound class block is 4 bytes longer before `attack bounds` (the class
//! silence distance is read at class `+56`, Ares `+0x34`); its new-sound
//! maximum is `0x140566CF0(definition, pitch range)` when the source does not
//! override it (the world's [`sound_distance_bounds`] stands for it).

use std::collections::HashSet;

use blam_tags::game::GameId;

use crate::scenario::scenario_zone_state::Level;
use crate::sound::game_sound_spatialization::sound_distance_bounds;
use crate::sound::looping_sound_definitions::{LoopTrack, LoopingSoundDefinition};
use crate::sound::sound_classes::SoundClass;
use crate::sound::sound_definitions::SoundDefinition;
use crate::sound::sound_ids::RequestId;
use crate::sound::sound_obstruction::{H2ClusterDistances, ObstructionWorld};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::BackendTags;

/// Whether these rules are `game`'s: Halo 3 (Ares) and ODST (traced,
/// matching; module table).
pub fn applies(game: GameId) -> bool {
    matches!(game, GameId::Halo3 | GameId::Halo3Odst)
}

/// Ares `k_valid_real_epsilon` (`math/real_math.h:72`): a silence distance
/// at or below it lets an unspatialized source be heard
/// (`source_audible_internal`; ODST `0x14033D300`: `a2 > 0.001`).
pub const VALID_REAL_EPSILON: f32 = 0.001;

/// Ares `k_maximum_cluster_distance` (`game_sound_transmission.cpp`,
/// `0x180CE1DD4`): a cluster path scaled by `nearest / maximum` at or past
/// it occludes (ODST `0x140577FC0`: `>= 256.0`).
pub const MAXIMUM_CLUSTER_DISTANCE: f32 = 256.0;

/// The size of the cutoff's priority array (Ares `c_static_array<float, 16>
/// priorities`; ODST `0x1405706D0` asserts `valid(index)` past 15). The
/// class's `max sounds per tag` is `[1,16]` by its definition; a larger value
/// would index past the array (an assert in the game), so it is clamped.
pub const PRIORITY_SLOTS: usize = 16;

/// The inner silence distance of `sound` (Ares
/// `sound_definition_get_silence_distance`, `sound_definitions.cpp:445`;
/// ODST `0x140567510`): its class's when the playback's `use class silence
/// distance` internal bit is set (Ares `_sound_playback_use_class_silence_
/// distance_bit`, bit 0 of the playback's `internal flags`), else the
/// sound's own `don't play distance`.
///
/// The bit is not in the tag file (`internal flags` read 0 in all 12,909
/// Halo 3 MCC `.sound` tags, blam-tags Python bindings, 2026-12-18): the
/// sound's postprocess sets it (ODST `0x140567CD0` → `0x14056E620`,
/// traced 2026-12-18; Ares `sound_playback_validify`,
/// `sound_definitions.cpp:1094`) when the sound's class index is valid
/// (`0..=63`) and its own distance is `<= 0` (a NaN is not), and leaves it
/// clear otherwise. The getter returns either value as it is, unclamped:
/// the class's [`SoundClass::inner_silence_distance`] (Ares class `+0x34`,
/// the lower bound of the class's `attack bounds`; ODST `+56`), else the
/// sound's own, nonpositive or not when the sound has no class.
pub fn silence_distance(sound: &SoundDefinition, class: Option<&SoundClass>) -> f32 {
    let own = sound.playback.envelope.dont_play;
    match class {
        Some(class) if own <= 0.0 => class.inner_silence_distance,
        _ => own,
    }
}

/// The listener's cluster against a source's, for Ares
/// `sound_occluded_simply` (`game_sound_transmission.cpp:185`; ODST
/// `0x140577FC0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClusterPath {
    /// No test: the same cluster, or the preview has no structure to place
    /// either point in.
    Open,
    /// The listener or the source outside every cluster (`bsp_index ==
    /// NONE`): occluded.
    Closed,
    /// `game_sound_get_cluster_distance` between the two clusters.
    Path(f32),
}

impl ClusterPath {
    /// Whether the test occludes a source `nearest` from the listener with
    /// maximum distance `maximum`: occluded unless `path · (nearest /
    /// maximum) < 256`, computed as the game does (a zero over a zero
    /// maximum is NaN and occludes).
    pub fn occludes(self, nearest: f32, maximum: f32) -> bool {
        match self {
            ClusterPath::Open => false,
            ClusterPath::Closed => true,
            ClusterPath::Path(path) => (path * (nearest / maximum)).partial_cmp(&MAXIMUM_CLUSTER_DISTANCE) != Some(std::cmp::Ordering::Less),
        }
    }
}

/// [`ClusterPath`] between the listener's location and the source's.
///
/// - Either in no cluster: [`ClusterPath::Closed`] (Ares `occluded = true`
///   unless both `bsp_index` are valid).
/// - One cluster: [`ClusterPath::Open`].
/// - Otherwise `game_sound_get_cluster_distance` (`game_sound.cpp:3003`):
///   **zero across BSPs**, else `structure_get_cluster_distance`
///   (`structure_audibility.cpp:204`), which is zero when the BSP cannot use
///   its audibility (`can_use_audibility`: more than one BSP referenced and
///   more than one active, or an empty `audibility` block) and otherwise
///   decodes the BSP's `audibility[0]` `cluster distances` code (0 → 0,
///   255 → 256, else `lo + (code − 1)/253 · (hi − lo)`). That decode and
///   index are [`H2ClusterDistances::Audibility`]'s, which
///   [`read_cluster_distances`] installs on each usable BSP; a BSP without
///   one reads zero here, as in the game.
///
/// What `structure_get_cluster_distance` maps to in the preview's data: the
/// structure BSP's own `audibility` block (one row, cluster-to-cluster
/// codes), **not** the zone set's audibility rooms and room distances
/// ([`crate::sound::sound_audibility`], `ObstructionWorld::room_distances`),
/// which the game reads through `c_game_audibility` for obstruction only.
///
/// [`ClusterPath::Open`] when the world has no BSPs (a standalone object):
/// nothing to place either in.
pub fn cluster_path(world: &ObstructionWorld, listener: Option<ClusterReference>, source: Option<ClusterReference>) -> ClusterPath {
    if world.bsps.is_empty() {
        return ClusterPath::Open;
    }
    let (Some(l), Some(s)) = (listener, source) else { return ClusterPath::Closed };
    if l == s {
        return ClusterPath::Open;
    }
    ClusterPath::Path(world.h2_cluster_distance_between(l, s).unwrap_or(0.0))
}

/// Install each usable BSP's `audibility[0]` cluster distances on `world`
/// (`ObstructionBsp::h2_cluster_distances`, the same decode) for
/// [`cluster_path`]. Usable is Ares `can_use_audibility`
/// (`structure_audibility.cpp:383`): the scenario references one BSP or one
/// is active, and the BSP's `audibility` block has an element. A BSP that is
/// not usable keeps none (its distances read zero). There is no legacy PAS
/// fallback in Halo 3 or ODST.
///
/// To be called from `ObstructionWorld::read` for Halo 3 and ODST.
pub fn read_cluster_distances(world: &mut ObstructionWorld, level: &Level, tags: &BackendTags) {
    let single = level.scenario.bsps.len() == 1 || world.bsps.len() == 1;
    let mut notes = Vec::new();
    for b in &mut world.bsps {
        let Some(reference) = level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.as_ref()) else { continue };
        if !single {
            notes.push(format!("BSP {} ({}): more than one BSP referenced and active, so the game reads no cluster distance (zero) for the loop audibility test", b.index, reference.path));
            continue;
        }
        let Ok(tag) = tags.read_reference(reference) else {
            notes.push(format!("InputUnavailable: BSP {} ({}): structure did not read; its cluster distances read zero for the loop audibility test", b.index, reference.path));
            continue;
        };
        match H2ClusterDistances::read(&tag.root()) {
            Ok(distances @ H2ClusterDistances::Audibility { .. }) => b.h2_cluster_distances = Some(distances),
            _ => notes.push(format!("BSP {} ({}): no audibility row, so its cluster distances read zero (Ares can_use_audibility)", b.index, reference.path)),
        }
    }
    world.notes.extend(notes);
}

/// Whether a loop's new track sound of `sound` may be created from one
/// source: Ares `looping_sound_new_sound` → `source_really_audible` with
/// the source's maximum (`sound_source_get_maximum_distance`: the source's
/// override when set, else the sound's) and the sound's silence distance
/// ([`silence_distance`]), i.e. `source_audible_internal` for the one
/// listener:
///
/// - an unspatialized source is heard only when the silence distance is at
///   most [`VALID_REAL_EPSILON`];
/// - otherwise the listener is a candidate only at or beyond the silence
///   distance (`d² ≥ silence²`, and `d²` below the largest float: `None`,
///   out of a cylinder's reach, never is), must not be occluded by the
///   cluster test at `nearest / maximum` ([`ClusterPath::occludes`]), and
///   must be within the maximum (`d² ≤ max²`).
///
/// The cluster test applies to every 3D loop source: the loop's source
/// carries `don't obstruct` only for an `always spatialized` first-person
/// loop (Ares `game_sound.cpp:3159`), not from the sound's `never
/// obstruct` (that is set on the running sound's source, `refresh_sounds`).
pub fn track_sound_admitted(game: GameId, sound: &SoundDefinition, class: Option<&SoundClass>, distance: Option<f32>, override_bounds: Option<(f32, f32)>, spatialized: bool, cluster: ClusterPath) -> bool {
    let silence = silence_distance(sound, class);
    if !spatialized {
        return silence <= VALID_REAL_EPSILON;
    }
    let maximum = sound_distance_bounds(game, sound, class, override_bounds).maximum;
    source_really_audible(distance, silence, maximum, cluster)
}

/// `source_audible_internal` for one listener `distance` from a 3D source
/// (see [`track_sound_admitted`]).
pub fn source_really_audible(distance: Option<f32>, silence: f32, maximum: f32, cluster: ClusterPath) -> bool {
    let Some(d) = distance.filter(|d| d.is_finite()) else { return false };
    let squared = d * d;
    if squared.is_nan() || squared < silence * silence || squared >= f32::MAX {
        return false;
    }
    if cluster.occludes(d, maximum) {
        return false;
    }
    squared <= maximum * maximum
}

/// Whether the game sound walk refreshes an object's looping sound this
/// game update (Halo 3: Ares `game_sound.cpp:2826–2866` and
/// `update_potentially_audible_looping_sound`; ODST `0x1404B4CD0`,
/// `0x1404BBE70`):
///
/// 1. `potentially_audible`: the object's ultimate parent is active, or a
///    valid listener's cluster sees the object's cluster in the zone set's
///    PVS (`location_potentially_audible`). In the editor both are the
///    camera's PVS row (`game_compute_pvs`, Ares `game.cpp:3422`: the first
///    output user's camera cluster; the listener is that camera), the same
///    rule as Reach's Sapien
///    ([`crate::sound::sound_world::reach_sapien_refreshed`], its activation
///    rules for sound scenery and door machines being Ares
///    `sound_scenery_compute_activation` / `machine_compute_activation`
///    too). The host reports the objects that fail it
///    (`SoundStep::skipped`).
/// 2. `in_range`: for a 3D loop (`fake spatialization with distance` not
///    set) whose source is valid, some valid listener within the maximum
///    (`audible_to_any_listener`: the source's override maximum when set,
///    else the loop's runtime maximum distance; `d² ≤ max²`).
///
/// A loop no refresh reached is deleted at the next sound update
/// ([`loop_deleted_unrefreshed`]).
pub fn owner_refreshes(potentially_audible: bool, in_range: bool) -> bool {
    potentially_audible && in_range
}

/// Whether `process_looping_sounds` deletes a loop (Ares
/// `looping_sound_manager.cpp:1126–1133`; ODST `0x140571CA0`: loop `+95`
/// against the manager's flip-flop, `+92 & 2`, `+93`): on a sound update
/// that follows a game update (`game_sound_updated_this_frame`), a loop
/// whose flip-flop was not refreshed is deleted unless it waits for its
/// components (`play to completion`, set only from a refresh's loop flags,
/// which the game sound walk never sets for an attachment) and still has
/// some. A deleted loop's track sounds then stop: their tracker finds no
/// loop (`track_loop_track_sound` returns false, a looping sound stops,
/// `sound_track_and_update`). When the walk refreshes the object again its
/// state is still active (neither skip changes it), so the refresh is the
/// loop command: a new loop whose tracks start without `in`, the body
/// fading in over `sound_inaudible_fade_back_in_time` (0.5 s,
/// `looping_sound_manager.cpp:700–812`).
pub fn loop_deleted_unrefreshed(game_updated: bool, refreshed: bool, play_to_completion: bool, component_sounds: usize) -> bool {
    game_updated && !refreshed && (!play_to_completion || component_sounds == 0)
}

/// The component path a track in state `state` plays (Ares
/// `get_current_definition_index`, `g_loop_component_offsets`), by the
/// controller's state label (`TrackSnapshot::state`).
pub fn track_component<'a>(track: &'a LoopTrack, state: &str) -> Option<&'a String> {
    match state {
        "in" => track.r#in.as_ref(),
        "loop" => track.r#loop.as_ref(),
        "out" => track.out.as_ref(),
        "alt trans in" => track.alt_trans_in.as_ref(),
        "alt loop" => track.alt_loop.as_ref(),
        "alt trans out" => track.alt_trans_out.as_ref(),
        "alt out" => track.alt_out.as_ref(),
        _ => None,
    }
}

/// The definition a loop is grouped by for the cull (Ares
/// `get_first_track_definition_index_from_looping_sound`,
/// `looping_sound_manager.cpp:1014`; ODST `0x1405705B0`): the first track,
/// in track order, that has a primary sound, and the sound its current
/// state plays; `None` when no track has one (the loop is in no group and
/// never culled).
///
/// `live`: each track with a main voice and its state label; `culled`: the
/// tracks the cull took ([`crate::sound::looping_sound_manager::LoopingSoundController::culled_tracks`])
/// and the sound each last played. A culled track counts as having a
/// primary sound: the game's refresh recreates it every game update before
/// the cull runs again (the stopped sound clears the track's primary sound,
/// `looping_sound_stop`; the next `sound_refresh_looping` makes a new one),
/// so it keeps competing. The key is lowercase.
///
/// The game takes the current definition only when the queued state's is
/// valid (`sound_definition_is_valid(get_queued_definition_index(…))`),
/// and stops at that first track either way: when the first track with a
/// primary sound heads for a state with no sound, the loop is in no group
/// and the later tracks are not looked at (Ares `:1022–1032`, read
/// 2026-12-18). `queued_without_sound`: the live tracks whose queued state
/// names no sound
/// ([`crate::sound::looping_sound_manager::LoopingSoundController::queued_state_has_sound`]).
pub fn first_track_sound(looping: &LoopingSoundDefinition, live: &[(u16, &str)], culled: &[(u16, String)], queued_without_sound: &[u16]) -> Option<String> {
    for (t, track) in looping.tracks.iter().enumerate() {
        let t = t as u16;
        if let Some((_, state)) = live.iter().find(|(lt, _)| *lt == t) {
            if queued_without_sound.contains(&t) {
                return None;
            }
            return track_component(track, state).map(|p| p.to_ascii_lowercase());
        }
        if let Some((_, path)) = culled.iter().find(|(ct, _)| *ct == t) {
            return Some(path.to_ascii_lowercase());
        }
    }
    None
}

/// A loop's priority for the cull (Ares `source_audible(source, k_real_max,
/// &priority)`): the nearest valid listener's distance to the loop's source
/// (zero for an unspatialized source; `sqrt(FLT_MAX)` when no listener is
/// a candidate, a cylinder the listener is past the ends of). Lower plays.
pub fn source_priority(distance: Option<f32>, spatialized: bool) -> f32 {
    if !spatialized {
        return 0.0;
    }
    distance.filter(|d| d.is_finite()).unwrap_or(f32::MAX.sqrt())
}

/// `get_priority_cutoff_for_looping_sound_definition_index` (Ares
/// `looping_sound_manager.cpp:1038`; ODST `0x1405706D0`), ported as it is:
/// the members' `priorities` in data-array order and the class's `max
/// sounds per tag` of the group's first loop (`limit`, clamped to
/// [`PRIORITY_SLOTS`]). Sixteen slots start at the largest float; each
/// priority not above the running cutoff replaces the highest slot when
/// lower than it (the cutoff becomes the replaced value), else lowers the
/// cutoff to itself. Every loop at or above the result is culled
/// ([`cull_by_priority`]): with more loops than the limit the cutoff is the
/// first excluded priority, so loops tied at it all lose; a limit of 0
/// culls nothing.
pub fn priority_cutoff(priorities: impl IntoIterator<Item = f32>, limit: usize) -> f32 {
    let limit = limit.min(PRIORITY_SLOTS);
    let mut slots = [f32::MAX; PRIORITY_SLOTS];
    let mut insert: Option<usize> = None;
    let mut cutoff = f32::MAX;
    for priority in priorities {
        if priority.is_nan() || priority > cutoff {
            continue;
        }
        if insert.is_none() {
            let mut highest = -f32::MAX;
            for (k, &slot) in slots.iter().enumerate().take(limit) {
                if slot > highest {
                    insert = Some(k);
                    highest = slot;
                }
            }
        }
        if let Some(k) = insert {
            if slots[k] > priority {
                cutoff = slots[k];
                slots[k] = priority;
                insert = None;
            } else {
                cutoff = cutoff.min(priority);
            }
        }
    }
    cutoff
}

/// One loop as the cull sees it, in data-array order.
#[derive(Debug, Clone, PartialEq)]
pub struct CullCandidate {
    /// [`first_track_sound`]: the group key; `None` is in no group.
    pub key: Option<String>,
    /// The loop definition's class's `max sounds per tag` (Ares
    /// `looping_sound_definition_get_sound_class` → the class's
    /// `maximum_number_per_definition`).
    pub limit: usize,
    /// [`source_priority`].
    pub priority: f32,
    /// The loop definition's `combine all 3d playback`: such a loop leads
    /// no group (Ares `process_looping_sounds` skips it as the first
    /// instance; it can still be a later member of another's group).
    pub combine: bool,
}

/// The end of `process_looping_sounds` (Ares
/// `looping_sound_manager.cpp:1290–1309`; ODST `0x140571CA0`): walk the
/// loops; each not yet counted leads its group (unless it combines or has
/// no key), the group being it and every later loop with the same key;
/// [`priority_cutoff`] over the not-yet-counted members (counting them)
/// with the leader's limit; then every member at or above the cutoff is
/// culled (`cull_looping_sounds_by_priority`, `_looping_sound_datum_culled_
/// by_prioritization_bit`). Returns, per candidate, whether it is culled.
///
/// Runs on every sound update, game update or not.
pub fn cull_by_priority(candidates: &[CullCandidate]) -> Vec<bool> {
    let n = candidates.len();
    let mut counted = vec![false; n];
    let mut culled = vec![false; n];
    for i in 0..n {
        if counted[i] {
            continue;
        }
        let leader = &candidates[i];
        if leader.combine {
            continue;
        }
        let Some(key) = leader.key.as_deref() else { continue };
        let members: Vec<usize> = (i..n).filter(|&j| candidates[j].key.as_deref() == Some(key)).collect();
        let mut fresh: Vec<f32> = Vec::new();
        for &j in &members {
            if !counted[j] {
                counted[j] = true;
                fresh.push(candidates[j].priority);
            }
        }
        let cutoff = priority_cutoff(fresh, leader.limit);
        for &j in &members {
            if candidates[j].priority >= cutoff {
                culled[j] = true;
            }
        }
    }
    culled
}

/// What a running loop sound is, for its tracker's verdict
/// ([`tracker_miss`]). Ares `looping_sound_new_sound`
/// (`looping_sound_manager.cpp:1798`, `0x18037F570`; ODST `0x140571250`)
/// gives **every** sound a loop creates the loop track tracker
/// (`g_loop_track_tracker`, `0x180CE0070`, whose `track_proc` is
/// `track_loop_track_sound`); what differs is the sound's type
/// (`sound_manager_internals.h:26–33`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoopVoiceKind {
    /// A track's primary sound: `_sound_start_track`, `_sound_loop_track`,
    /// `_sound_stopping_track` or `_sound_stop_track` (a type in
    /// `k_sound_type_loop_flags` = `0x1E`). The preview's track main voice.
    TrackMain,
    /// A transition, or `in` under `fade in at start` / `out` under `fade
    /// out at stop`, created as `_sound_impulse` (`looping_sound_manager.
    /// cpp:730` for `in`, `:788` for a transition). The preview's track
    /// overlap voice.
    TrackImpulse,
}

/// What `refresh_sounds` does with a loop sound whose tracker returned
/// false (Ares `sound_manager.cpp:3349`, `refresh_sounds` → `refresh_sound`
/// `:3330` → `sound_track_and_update` `:1717`, `0x1801B6150`; ODST
/// `0x140335FA0` → `0x140335D70`):
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrackerMiss {
    /// `continue_playing = !sound_is_looping(…) && …` is false for a loop
    /// type, so `refresh_sounds` calls `sound_stop(…,
    /// _sound_stopped_refresh_stopped)` at once (`:3386`; the 3 s fade at
    /// `:3384` needs the source's `long tail` bit, which only the detail
    /// tracker sets, `looping_sound_manager.cpp:2010`). The tracker's stop
    /// (`looping_sound_stop`) clears the track's primary sound, and the
    /// next loop refresh finds the track without one: it creates the body
    /// (not `in`) through `looping_sound_new_sound`'s own
    /// `source_really_audible` gate and fades it in over
    /// `sound_inaudible_fade_back_in_time` = 0.5 s
    /// (`looping_sound_manager.cpp:700–812`, `:810`).
    StopAndRecreate,
    /// An impulse whose class stops when attached to an object
    /// ([`stops_when_attached_to_object`]): `continue_playing` is false, so
    /// `refresh_sounds` stops it at once (`sound_stop(…,
    /// _sound_stopped_refresh_stopped)`, `:3386`; ODST `0x140335FA0`
    /// reason 3). Nothing recreates it: an impulse is not a track's
    /// primary sound.
    Stop,
    /// Any other impulse keeps playing, stops being tracked
    /// (`_sound_stop_tracking_bit`, so `refresh_sound` never calls the
    /// tracker again, `:3339`, and its source keeps the last copy the
    /// tracker made: it no longer follows the loop, [`SoundWorld`]'s
    /// `LiveRequest::untracked`) and goes on to `refresh_sounds`' inaudible
    /// test: the 2 s linear fade (`:3404–3423`).
    ///
    /// [`SoundWorld`]: crate::sound::sound_world::SoundWorld
    InaudibleFade,
}

/// [`TrackerMiss`] for a sound of `kind` whose class
/// [`stops_when_attached_to_object`] or not (`class_stops`; a loop type
/// stops whatever its class).
pub fn tracker_miss(kind: LoopVoiceKind, class_stops: bool) -> TrackerMiss {
    match kind {
        LoopVoiceKind::TrackMain => TrackerMiss::StopAndRecreate,
        LoopVoiceKind::TrackImpulse if class_stops => TrackerMiss::Stop,
        LoopVoiceKind::TrackImpulse => TrackerMiss::InaudibleFade,
    }
}

/// Ares `sound_class_definition::stops_when_attached_to_object`
/// (`sound_classes.inl:141`, `0x1801BFB30`): `is_speech() ||
/// stops_with_object() || stop_when_object_dies()`, i.e. the class's
/// internal flags `is speech` or `stops with object`, or its flags `stop
/// when object dies` (ODST `0x140335D70`: internal flags `& 0xA`, flags
/// `& 0x800`, the same three options by the ODST definition's order).
pub fn stops_when_attached_to_object(is_speech: bool, stops_with_object: bool, stop_when_object_dies: bool) -> bool {
    is_speech || stops_with_object || stop_when_object_dies
}

/// [`stops_when_attached_to_object`] of `class` (none: false): the
/// internal flags `is speech` and `stops with object`
/// ([`SoundClass::stops_with_object`]) and the flag `stop when object
/// dies`, each read by option name (Ares `sound_classes.inl:141`).
pub fn class_stops_when_attached_to_object(class: Option<&SoundClass>) -> bool {
    class.is_some_and(|c| stops_when_attached_to_object(c.is_speech, c.stops_with_object, c.stop_when_object_dies))
}

/// Whether a running loop sound's tracker keeps it: Ares
/// `track_loop_track_sound` (`looping_sound_manager.cpp:1967`,
/// `0x18037EE60`; ODST `0x14056F8A0`, decompiled 2026-12-17: loop `+92 &
/// 0x10` culled bit, the playback controller test, then `0x14033D700`
/// `source_really_audible` on the loop's source `+16` with the maximum of
/// `0x140566D60(definition)` unless the source overrides it, `+16 & 8`):
///
/// 1. the loop's playback controller, when it has one, has started its
///    synchronized sounds or never has (`controller->started_synchronized_
///    sounds() || !controller->ever_started_synchronized_sounds()`,
///    [`PlaybackController::tracker_admits`]; `controller` is `None` for a
///    loop without one);
/// 2. every sound update, the same `source_really_audible` as a new track
///    sound ([`track_sound_admitted`]): the sound's silence distance, the
///    cluster test and the maximum, on the **loop's** source. There is no
///    `never obstruct` exemption: that flag is set on the running sound's
///    source by `refresh_sounds` (`sound_manager.cpp:3399`), after the
///    tracker, and the tracker tests (and copies back over it) the loop's
///    source, which carries `don't obstruct` only for an `always
///    spatialized` first-person loop (`game_sound.cpp:3159`).
///
/// A passing loop sound always passes `refresh_sounds`' own inaudible test
/// as well (silence zero, the same maximum and cluster test, and `never
/// obstruct` only widens it), so in Halo 3 and ODST a track's primary
/// sound never takes the 2 s inaudible fade: it stops
/// ([`TrackerMiss::StopAndRecreate`]).
///
/// The culled bit is the world's cull (`SoundWorld::cull_loops_halo3`).
#[allow(clippy::too_many_arguments)]
pub fn loop_sound_tracked(game: GameId, sound: &SoundDefinition, class: Option<&SoundClass>, distance: Option<f32>, override_bounds: Option<(f32, f32)>, spatialized: bool, cluster: ClusterPath, controller: Option<&PlaybackController>) -> bool {
    controller.is_none_or(PlaybackController::tracker_admits) && track_sound_admitted(game, sound, class, distance, override_bounds, spatialized, cluster)
}

/// `refresh_sounds`' inaudible test of a 3D running sound in Halo 3 and
/// ODST (Ares `sound_manager.cpp:3399–3404`: `source_audible_internal`
/// with silence distance **zero**; ODST `0x140335FA0` → `0x14033D300`, the
/// maximum from `0x14033C290`, `sound_source_get_maximum_distance`): the
/// listener within the maximum and through `sound_occluded_simply` unless
/// the sound is `never obstruct` (whose source `refresh_sounds` marks
/// `don't obstruct` just before the test; ODST: definition flags `& 4`,
/// `never obstruct`, sets source flag `& 1`). A miss starts the 2 s fade.
/// ODST adds [`odst_class_admits`] to the same test.
pub fn running_sound_audible(distance: Option<f32>, maximum: f32, cluster: ClusterPath, never_obstruct: bool) -> bool {
    source_really_audible(distance, 0.0, maximum, if never_obstruct { ClusterPath::Open } else { cluster })
}

/// An ODST sound class's two runtime gates, by option name (ODST
/// `sound_classes` definition: `bind to acoustics` (`outside`, `inside`) at
/// class `+15`, `suppress spatialization` (`first person`, `third person`)
/// at `+16`). Halo 3's class has neither field.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OdstClassGate {
    /// `suppress spatialization`: `first person`.
    pub suppress_first_person: bool,
    /// `suppress spatialization`: `third person`.
    pub suppress_third_person: bool,
    /// `bind to acoustics`: `outside`.
    pub bind_outside: bool,
    /// `bind to acoustics`: `inside`.
    pub bind_inside: bool,
}

/// ODST `0x140337F00(definition, source)`, decompiled 2026-12-17: whether
/// the sound's class lets it be heard. Called by `refresh_sounds`
/// (`0x140335FA0`: a false result is inaudible, the 2 s fade) and by the
/// impulse start test (`0x140338020`, refusal 5). Two tests, both needed:
///
/// 1. `suppress spatialization`: the source's spatialization mode (source
///    `+3 & 0xF`) none tests `first person`, absolute or relative tests
///    `third person`; a set option fails.
/// 2. `bind to acoustics` (`0x14055E800(class, globals +556)`): no option
///    set passes; otherwise the listener's acoustics index must be valid
///    and its bit set (`1 << index & options`).
///
/// `listener_acoustics` is the sound manager's `+556` index
/// ([`odst_listener_acoustics`]): the `reverb` `type` of the listener's
/// nearest acoustics palette row, whose options are the class field's
/// (`outside` = 0, `inside` = 1: both name `sound_class_acoustics_string_
/// definition`). `None` (NONE) fails any bound class. `0x14055E800` also
/// fails a class index that is not valid (`0x14055EE70`); a sound with no
/// class is not tested here (its gate is the default, open).
pub fn odst_class_admits(gate: &OdstClassGate, spatialized: bool, listener_acoustics: Option<u8>) -> bool {
    let suppressed = if spatialized { gate.suppress_third_person } else { gate.suppress_first_person };
    if suppressed {
        return false;
    }
    let mask = u8::from(gate.bind_outside) | (u8::from(gate.bind_inside) << 1);
    mask == 0 || listener_acoustics.is_some_and(|i| i < 8 && (1u8 << i) & mask != 0)
}

/// ODST's listener acoustics index, the sound manager's `+556`
/// (`atlas_tag_test`, traced 2026-12-17):
///
/// - the listener update (`0x1404B63B0`) asks `0x1406F61D0` →
///   `0x1406F5960` for up to two acoustics palette indices of the BSP
///   (`structure_bsp +268`, 88-byte `acoustics palette` rows), nearest
///   first: the listener's cluster's own palette (cluster `+28`) at
///   distance 0, then palettes reached through its cluster's portals within
///   the row's `reverb` `cutoff distance` (row `+24`), sorted by distance;
/// - it stores the first one's row `+20`, the `reverb` struct's `type`
///   (a `long_enum` of `outside`, `inside`), or NONE when no palette was
///   reached, as the new environment's first dword (`0x14033AEF0`, globals
///   `+492`);
/// - the sound update's environment step (`0x14033AF90`) copies `+492` to
///   `+556`, which the class gate reads.
///
/// `nearest_palette` is the environment selection's first palette
/// (`EnvironmentSelection::reverbs` — Halo 3 and ODST: one `acoustics
/// palette` drives both the reverb and the ambience), `acoustics_type`
/// the row's `reverb` `type` by option (`outside` 0, `inside` 1).
pub fn odst_listener_acoustics(nearest_palette: Option<u16>, acoustics_type: impl Fn(u16) -> Option<u8>) -> Option<u8> {
    nearest_palette.and_then(acoustics_type)
}

/// Whether a loop has a playback controller (Ares `update_potentially_
/// audible_looping_sound`, `game_sound.cpp:4171–4177`): its definition
/// `synchronize playback` and it is attached to an object, or
/// `synchronize tracks`. The controller is the object's
/// (`generate_game_looping_sound_controller_identifier`, `:5415`: one per
/// object, shared by every such loop on it; the loop's own when it has no
/// object).
pub fn has_playback_controller(synchronize_playback: bool, synchronize_tracks: bool, attached: bool) -> bool {
    (synchronize_playback && attached) || synchronize_tracks
}

/// Ares `c_sound_playback_controller` (`sound_playback_controller.cpp`)
/// as the loop tracker sees it: the count of synchronized sounds created
/// but not yet queued on a channel, whether the controller's sounds have
/// started together since the last one queued (`m_synchronized_yet`), and
/// whether they ever have (`m_ever_synchronized`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlaybackController {
    ready_count: u32,
    synchronized_yet: bool,
    ever_synchronized: bool,
}

impl Default for PlaybackController {
    fn default() -> Self {
        Self::new()
    }
}

impl PlaybackController {
    /// `initialize` (`:398`, `0x180386010`): ready count 0, synchronized
    /// yet, never synchronized. The controller is made when its first loop
    /// references it and reset when the last releases it
    /// (`release_reference` clears `m_ever_synchronized`, `:385`).
    pub fn new() -> Self {
        PlaybackController { ready_count: 0, synchronized_yet: true, ever_synchronized: false }
    }

    /// `add_synch_count(1)` (`:497`, `0x180385C30`): a loop-type track sound
    /// of a `synchronize tracks` loop was created
    /// (`looping_sound_new_sound`, `looping_sound_manager.cpp:1858–1863`).
    pub fn add_sound(&mut self) {
        self.ready_count += 1;
    }

    /// `synchronized_sound_ready(NONE)` (`:477`, `0x180385BB0`): one of
    /// those sounds was queued on its channel (`looping_sound_manager.cpp:
    /// 1391`) or deleted before it was (`:1696`): the count drops and the
    /// controller waits to start its sounds together again.
    pub fn sound_ready(&mut self) {
        self.ready_count = self.ready_count.saturating_sub(1);
        self.synchronized_yet = false;
    }

    /// `sound_playback_controllers_synch_playback(false)` (`:293`, called
    /// last in the sound update, `sound_manager.cpp:881`): when nothing is
    /// left to queue (`can_start_synchronized_sounds`, `:463`) the queued
    /// sounds start together (`on_synch_playback`, `:508`).
    pub fn synch_playback(&mut self) {
        if !self.synchronized_yet && self.ready_count == 0 {
            self.synchronized_yet = true;
            self.ever_synchronized = true;
        }
    }

    /// The tracker's test (`looping_sound_manager.cpp:1980`):
    /// `started_synchronized_sounds() || !ever_started_synchronized_
    /// sounds()`. It fails only between a queue and the start that follows
    /// it once the controller has started sounds before: a sound update
    /// that ended with one of its sounds queued and another still waiting
    /// for a channel.
    pub fn tracker_admits(&self) -> bool {
        self.synchronized_yet || !self.ever_synchronized
    }
}

/// One object's [`PlaybackController`] with the synchronized sounds it has
/// counted, driven once per sound update from the live requests
/// ([`Self::end_update`]).
#[derive(Debug, Clone, Default)]
pub struct SynchronizedSounds {
    pub controller: PlaybackController,
    counted: HashSet<RequestId>,
    unqueued: HashSet<RequestId>,
}

impl SynchronizedSounds {
    /// The end of a sound update (`update_channels` then
    /// `sound_playback_controllers_synch_playback`, `sound_manager.cpp:
    /// 873–881`). `sounds` is every live loop-type track sound (a track's
    /// primary sound) of the object's `synchronize tracks` loops, with
    /// whether it has been queued (its start sent to the session; a
    /// virtual loop held without a channel has not). Each new sound is
    /// counted ([`PlaybackController::add_sound`]); each that is queued
    /// for the first time, or is gone without having been queued, is
    /// ready ([`PlaybackController::sound_ready`]); then the synch.
    ///
    /// The game readies a sound only when it queues it on its channel
    /// (Ares `looping_sound_manager.cpp:1377–1391`; ODST `0x140573F30`,
    /// read 2026-12-18: `synchronized_sound_ready(NONE)` right after the
    /// asserted `sound_permutation_available_to_start(chunk)` and the
    /// queue), and a sound whose first chunk is not resident gets no channel
    /// (`prioritize_sounds` asks `sound_make_permutation_ready` first;
    /// ODST `0x140334E70` → `0x14033A6E0`). The preview learns that a
    /// recording is not ready only from the session's `Pending`, reported
    /// after the update that sent the start, so a start counts as queued
    /// when it is sent (a preview limit: a start that turns out to wait for
    /// its recording has already been counted ready).
    pub fn end_update(&mut self, sounds: &[(RequestId, bool)]) {
        let live: HashSet<RequestId> = sounds.iter().map(|(id, _)| *id).collect();
        let gone: Vec<RequestId> = self.counted.iter().filter(|id| !live.contains(id)).copied().collect();
        for id in gone {
            self.counted.remove(&id);
            if self.unqueued.remove(&id) {
                self.controller.sound_ready();
            }
        }
        for &(id, queued) in sounds {
            if self.counted.insert(id) {
                self.controller.add_sound();
                if queued {
                    self.controller.sound_ready();
                } else {
                    self.unqueued.insert(id);
                }
            } else if queued && self.unqueued.remove(&id) {
                self.controller.sound_ready();
            }
        }
        self.controller.synch_playback();
    }

    /// [`PlaybackController::tracker_admits`].
    pub fn tracker_admits(&self) -> bool {
        self.controller.tracker_admits()
    }
}

#[cfg(test)]
#[path = "sound_loops_halo3_tests.rs"]
mod tracker_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(key: &str, limit: usize, priority: f32) -> CullCandidate {
        CullCandidate { key: Some(key.to_owned()), limit, priority, combine: false }
    }

    #[test]
    fn halo3_and_odst_apply_the_rules_and_others_do_not() {
        assert!(applies(GameId::Halo3));
        assert!(applies(GameId::Halo3Odst));
        assert!(!applies(GameId::Halo2));
        assert!(!applies(GameId::HaloReach));
    }

    #[test]
    fn silence_distance_is_the_sounds_else_the_classes() {
        let mut sound = SoundDefinition::empty("s", GameId::Halo3);
        let class = SoundClass { inner_silence_distance: 3.0, ..SoundClass::unlimited(0, "c", 1.0, 10.0) };
        assert_eq!(silence_distance(&sound, Some(&class)), 3.0);
        sound.playback.envelope.dont_play = 1.5;
        assert_eq!(silence_distance(&sound, Some(&class)), 1.5);
        sound.playback.envelope.dont_play = 0.0;
        assert_eq!(silence_distance(&sound, None), 0.0);
    }

    /// ODST `0x14056E620` (Ares `sound_playback_validify`): the class's
    /// distance replaces the sound's only when the sound has a class and its
    /// own is `<= 0`; either is returned as it is (`0x140567510`).
    #[test]
    fn silence_distance_follows_the_postprocess_bit() {
        let mut sound = SoundDefinition::empty("s", GameId::Halo3Odst);
        let class = SoundClass { inner_silence_distance: 3.0, ..SoundClass::unlimited(0, "c", 1.0, 10.0) };
        sound.playback.envelope.dont_play = -2.0;
        assert_eq!(silence_distance(&sound, None), -2.0, "no class: the sound's own, negative");
        assert_eq!(silence_distance(&sound, Some(&class)), 3.0);
        sound.playback.envelope.dont_play = f32::INFINITY;
        assert_eq!(silence_distance(&sound, Some(&class)), f32::INFINITY, "a positive own distance is kept");
        sound.playback.envelope.dont_play = f32::NAN;
        assert!(silence_distance(&sound, Some(&class)).is_nan(), "a NaN is not `<= 0`: the bit stays clear");
        let negative = SoundClass { inner_silence_distance: -1.0, ..class };
        sound.playback.envelope.dont_play = 0.0;
        assert_eq!(silence_distance(&sound, Some(&negative)), -1.0, "the class's, unclamped");
        // A negative silence distance squares: a listener within it is no
        // candidate (`source_audible_internal`).
        assert!(!source_really_audible(Some(1.0), -2.0, 10.0, ClusterPath::Open));
    }

    #[test]
    fn a_new_track_sound_needs_the_listener_beyond_the_silence_distance() {
        // Ares source_audible_internal: d² >= silence² is a candidate.
        assert!(!source_really_audible(Some(1.9), 2.0, 10.0, ClusterPath::Open));
        assert!(source_really_audible(Some(2.0), 2.0, 10.0, ClusterPath::Open));
        assert!(source_really_audible(Some(10.0), 2.0, 10.0, ClusterPath::Open));
        assert!(!source_really_audible(Some(10.01), 2.0, 10.0, ClusterPath::Open));
        // Out of a cylinder's reach: d² is the largest float, no candidate.
        assert!(!source_really_audible(None, 0.0, 10.0, ClusterPath::Open));
    }

    #[test]
    fn an_unspatialized_source_is_heard_only_without_a_silence_distance() {
        let mut sound = SoundDefinition::empty("s", GameId::Halo3);
        assert!(track_sound_admitted(GameId::Halo3, &sound, None, None, None, false, ClusterPath::Closed));
        sound.playback.envelope.dont_play = 0.001;
        assert!(track_sound_admitted(GameId::Halo3, &sound, None, None, None, false, ClusterPath::Closed));
        sound.playback.envelope.dont_play = 0.5;
        assert!(!track_sound_admitted(GameId::Halo3Odst, &sound, None, None, None, false, ClusterPath::Open));
    }

    #[test]
    fn the_cluster_test_scales_the_path_by_the_listeners_share_of_the_maximum() {
        // sound_occluded_simply: path · (nearest / maximum) < 256 is heard.
        assert!(!ClusterPath::Path(255.0).occludes(10.0, 10.0));
        assert!(ClusterPath::Path(256.0).occludes(10.0, 10.0));
        assert!(!ClusterPath::Path(400.0).occludes(5.0, 10.0));
        assert!(ClusterPath::Path(600.0).occludes(5.0, 10.0));
        // Across BSPs the distance is zero: heard, unless 0 · (0 / 0).
        assert!(!ClusterPath::Path(0.0).occludes(5.0, 10.0));
        assert!(ClusterPath::Path(0.0).occludes(0.0, 0.0));
        assert!(ClusterPath::Closed.occludes(0.0, 10.0));
        assert!(!ClusterPath::Open.occludes(1.0e9, 10.0));
        assert!(!source_really_audible(Some(5.0), 0.0, 10.0, ClusterPath::Closed));
        assert!(!source_really_audible(Some(5.0), 0.0, 10.0, ClusterPath::Path(600.0)));
        assert!(source_really_audible(Some(5.0), 0.0, 10.0, ClusterPath::Path(400.0)));
    }

    #[test]
    fn a_world_without_structure_places_nothing_and_tests_nothing() {
        assert_eq!(cluster_path(&ObstructionWorld::empty(), None, None), ClusterPath::Open);
        // With structure, both ends need a location.
        let world = crate::sound::sound_obstruction::tests::world(-0.1, 0.1, 100.0);
        let at = |cluster| Some(ClusterReference { bsp: 0, cluster });
        assert_eq!(cluster_path(&world, at(0), None), ClusterPath::Closed);
        assert_eq!(cluster_path(&world, None, at(1)), ClusterPath::Closed);
        assert_eq!(cluster_path(&world, at(1), at(1)), ClusterPath::Open);
        assert_eq!(cluster_path(&world, at(0), at(1)), ClusterPath::Path(0.0));
    }

    #[test]
    fn an_unrefreshed_loop_is_deleted_on_a_game_update_unless_it_waits_for_its_sounds() {
        assert!(loop_deleted_unrefreshed(true, false, false, 2));
        assert!(!loop_deleted_unrefreshed(false, false, false, 2));
        assert!(!loop_deleted_unrefreshed(true, true, false, 2));
        assert!(!loop_deleted_unrefreshed(true, false, true, 1));
        assert!(loop_deleted_unrefreshed(true, false, true, 0));
        assert!(owner_refreshes(true, true));
        assert!(!owner_refreshes(false, true));
        assert!(!owner_refreshes(true, false));
    }

    #[test]
    fn the_cutoff_keeps_the_nearest_limit_loops() {
        assert_eq!(priority_cutoff([10.0, 20.0, 30.0, 40.0, 50.0], 4), 50.0);
        assert_eq!(priority_cutoff([50.0, 40.0, 30.0, 20.0, 10.0], 2), 30.0);
        assert_eq!(priority_cutoff([10.0, 20.0, 30.0, 15.0], 2), 20.0);
        // No more loops than the limit: nothing is cut.
        assert_eq!(priority_cutoff([10.0, 20.0], 2), f32::MAX);
        // A limit of zero never fills a slot: nothing is cut.
        assert_eq!(priority_cutoff([10.0, 20.0], 0), f32::MAX);
    }

    #[test]
    fn loops_tied_at_the_cutoff_all_lose() {
        assert_eq!(priority_cutoff([10.0, 10.0], 1), 10.0);
        let culled = cull_by_priority(&[candidate("a", 1, 10.0), candidate("a", 1, 10.0)]);
        assert_eq!(culled, vec![true, true]);
    }

    #[test]
    fn the_cull_groups_by_first_track_sound_with_the_leaders_limit() {
        let culled = cull_by_priority(&[
            candidate("a", 2, 30.0),
            candidate("b", 1, 5.0),
            candidate("a", 9, 10.0),
            candidate("b", 1, 6.0),
            candidate("a", 9, 20.0),
        ]);
        // Group a (limit 2 from its first loop): 30 is cut; group b
        // (limit 1): 6 is cut.
        assert_eq!(culled, vec![true, false, false, true, false]);
    }

    #[test]
    fn a_loop_without_a_track_sound_or_combining_leads_no_group() {
        let none = CullCandidate { key: None, limit: 1, priority: 1.0, combine: false };
        let combine = CullCandidate { key: Some("a".into()), limit: 1, priority: 1.0, combine: true };
        assert_eq!(cull_by_priority(&[none.clone(), none]), vec![false, false]);
        // The combining loop leads nothing, but is a later member of the
        // next loop's group.
        assert_eq!(cull_by_priority(&[combine.clone(), candidate("a", 1, 0.5), combine]), vec![false, false, true]);
    }

    #[test]
    fn a_priority_is_the_listener_distance_and_zero_unspatialized() {
        assert_eq!(source_priority(Some(12.0), true), 12.0);
        assert_eq!(source_priority(Some(12.0), false), 0.0);
        assert_eq!(source_priority(None, true), f32::MAX.sqrt());
    }

    #[test]
    fn the_first_track_with_a_sound_names_the_group() {
        let track = |name: &str| LoopTrack { r#in: Some(format!("{name}_in")), r#loop: Some(format!("{name}_Loop")), ..LoopTrack::default() };
        let looping = LoopingSoundDefinition {
            path: "l".to_owned(),
            game: GameId::Halo3,
            flags: Default::default(),
            music_time_s: 0.0,
            distance_bounds: (0.0, 0.0),
            sound_class: None,
            tracks: vec![track("a"), track("b")],
            details: Vec::new(),
            remastered: None,
            wwise: false,
            maximum_radius: None,
            notes: Vec::new(),
        };
        assert_eq!(first_track_sound(&looping, &[(1, "loop"), (0, "in")], &[], &[]), Some("a_in".to_owned()));
        assert_eq!(first_track_sound(&looping, &[(1, "loop")], &[], &[]), Some("b_loop".to_owned()));
        assert_eq!(first_track_sound(&looping, &[(1, "loop")], &[(0, "X".to_owned())], &[]), Some("x".to_owned()));
        assert_eq!(first_track_sound(&looping, &[], &[], &[]), None);
        // Ares `:1022–1032`: the first track with a primary sound decides;
        // heading for a state with no sound, the loop is in no group, and
        // the second track is not looked at.
        assert_eq!(first_track_sound(&looping, &[(1, "loop"), (0, "in")], &[], &[0]), None);
        assert_eq!(first_track_sound(&looping, &[(1, "loop"), (0, "in")], &[], &[1]), Some("a_in".to_owned()));
    }
}
