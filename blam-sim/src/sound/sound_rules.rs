//! What differs between the games' sound and is a number, a switch or a
//! list: one value per game, asked for as `GameRules::sound` or, by code
//! that has only the game, [`SoundRules::of`]. A formula that differs keeps
//! its own `match` over all games beside its code.
//!
//! Each field says which games have it and where that was read in each
//! build. A title a field does not name was not traced for it and has the
//! value of [`SoundRules::PLAIN`].

use blam_tags::game::GameId;

use crate::game::game_rules::GameRules;
use crate::sound::sound_scene::FOOTSTEP_ACTIONS;

/// One game's sound rules (module documentation).
#[derive(Clone, Copy, Debug)]
pub struct SoundRules {
    /// The game has a sound path at all: the classic engine (Halo CE
    /// through Reach) or Wwise (Halo 4, H2AMP). False only for
    /// [`Self::PLAIN`]: Campaign Evolved, Halo 5 and an unknown game get no
    /// scene sound.
    pub scene_sound: bool,
    /// Halo 4 and H2AMP: a `sound` names a Wwise event in place of
    /// permutations, and the world posts it.
    pub wwise: bool,
    /// Halo 4 and H2AMP push an object's `Sound RTPCs` (its functions, as
    /// Wwise game parameters).
    pub object_rtpcs: bool,
    /// Halo 4 and H2AMP run an object's `Sound Sweeteners` (a one-shot when
    /// a function crosses its switch point).
    pub object_sweeteners: bool,
    /// Halo 4 and H2AMP resolve `sound_combiner` tags in the object impulse.
    /// Reach's kit has the group too, but nothing there was seen to play
    /// one.
    pub combiners: bool,
    /// The object impulse is the one traced in Halo 4 (`0x14020D230`) and
    /// H2AMP (`0x140208ED0`): its location, its slot 0 and its first-person
    /// bit apply.
    pub object_impulse_traced: bool,
    /// A listener under water hears another propagation: Halo 3, ODST and
    /// Reach (the class's `underwater` pairs, the `sound_global_propagation`
    /// `underwater propagation` bed, ducking, reverb and entry and exit
    /// one-shots; Halo 3 `sound_try_to_get_global_propagation`
    /// `0x1801B78A0`, Reach `0x1400D0060`). Halo CE's water is its fog's `is
    /// water` environment pair, which the environment selection reads; Halo
    /// 2 has no listener medium; Halo 4 and H2AMP route it through Wwise.
    pub underwater_propagation: bool,
    /// The classic engines' own obstruction: Halo CE (`haloce_mcc_tag_test`
    /// `0x879930`, called for the nearest listener by `0x886950`) and Halo 2
    /// (`halo2_tag_test` `0x431790` -> `0x4F0640` / `0x4EFE80`).
    pub classic_obstruction: bool,
    /// A ray is cast from the listener to the source: Halo CE to Reach
    /// (Halo 3 `0x18017D140`; Halo CE and Halo 2 as at
    /// [`Self::classic_obstruction`]). Halo 4 and H2AMP cast none.
    pub ray_obstruction: bool,
    /// Halo CE: placed scenery and machines stand in that ray, at the pose
    /// they have now (Sapien `0x40C310`: `collision_test_vector` `0x543C90`
    /// with flags `0xC0E1`). Every other game's ray meets the structure
    /// only.
    pub objects_block: bool,
    /// Portals exclude rooms and doors occlude: Halo 3 to H2AMP (Halo 3
    /// `0x18017D140`, a door's value `0x1409B4050` -> `0x14061CE30`).
    pub room_propagation: bool,
    /// Reach shortens the obstruction ray by the source's radius
    /// (later-collision.md).
    pub shortens_by_source_radius: bool,
    /// Each positive bound of a placement's distance override counts alone:
    /// Halo 3 on (`game_sound.cpp:3094-3151`, Reach `0x140263140`). Halo 2
    /// takes the override only with a positive maximum; Halo CE has none.
    pub override_bounds_independent: bool,
    /// Acoustic transitions and sectors choose the room before the cluster
    /// does: Reach, Halo 4 and H2AMP.
    pub acoustic_volumes: bool,
    /// A sound's scale gain is held inside its class's `gain bounds`: Halo
    /// 2, Halo 3, ODST, Reach (`0x1400CA960`) and Halo 4.
    pub class_gain_bounds: bool,
    /// ODST: a one-shot refused for channel exhaustion stays eligible and
    /// asks again at later updates. `0x1403341F0` returns false without a
    /// stop; Halo 3 (`0x1403CFCA0`) and Reach (`0x1400C5280`) stop the sound
    /// with reason 7 on the same exhausted range (voice-onset.md).
    pub exhaustion_keeps_eligible: bool,
    /// Halo 2 draws its sound randomness from one stream, the game's global
    /// seed (`halo2_tag_test` `0x467A30`, h2-layers.md), and shares a pitch
    /// range's played mask between every emitter of the sound (`0x4F3B30` ->
    /// `0x4E8520`, h2-shared.md). The other titles keep a stream and a
    /// history per owner or loop.
    pub shared_random: bool,
    /// A loop's track sound that finds no channel is deleted, and the loop's
    /// next refresh starts the track again: Halo CE (`0x881B80` ->
    /// `0x886030`), Halo 2 (`0x42C5E0`, stop reason 7 `0x4326E0`), Halo 3
    /// (`sound_manager.cpp:3445-3484`) and Reach (`0x1400C6430` ->
    /// `0x1400CF7D0`). ODST keeps it ([`Self::exhaustion_keeps_eligible`]);
    /// Halo 4 and H2AMP admit inside Wwise.
    pub refused_loop_sound_is_lost: bool,
    /// A loop's track sound is created only with a listener inside the
    /// sound's maximum distance: Halo CE (`0x881940` -> `0x886950`), Halo 2
    /// (`0x4F2010` -> `0x433370`), Halo 3 (`looping_sound_new_sound`
    /// `0x18037F570` -> `source_really_audible`) and ODST (`0x140571250` ->
    /// `0x14033D700`). Reach gates the whole attachment's refresh instead.
    pub tracks_gate_on_range: bool,
    /// The per-sound update fades a running voice no listener can hear:
    /// Halo 2 (`0x42D6A0`), Halo 3 (`sound_manager.cpp:3404-3423`) and ODST
    /// (`0x140335FA0`). Reach was not read for this path; Halo CE's
    /// zero-amplitude endpoint belongs to the placement pass.
    pub inaudible_fade: bool,
    /// A loop detail's sound is created before it seeks a channel: Halo 2
    /// (`0x42F9E0` / `0x42C5E0`), Halo 3 and ODST (`sound_impulse_new`,
    /// `prioritize_sounds`). A detail refused a channel was already
    /// scheduled again; one that could not be created stays overdue.
    pub detail_before_channel: bool,
    /// The loop rules of `sound_loops_halo3` apply (creation gate, refresh
    /// gate, playback controller, cull by priority): Halo 3 (`0x18037C170`)
    /// and ODST (`0x140571CA0`).
    pub track_controllers: bool,
    /// A global material without a sweetener takes its parent's, unless its
    /// `sweetener inheritance flags` bit for that slot is set: Halo 2
    /// (`0x4BEEF0` -> `0x4BFB00`) to H2AMP (`0x14050A2D0`); Halo 3 MCC
    /// `tool` `0x1407FC3B0` -> `0x1407FC700`, ODST `0x1403D46F0` ->
    /// `0x1403D5790`.
    pub sweetener_inheritance: bool,
    /// An object's `sweetener size` of `default` is medium: the object load
    /// step turns the stored size into `size ? size - 1 : 1` (Halo 3 MCC
    /// `tool` `0x140DAC880`, ODST `0x140B40030`, Reach `0x140D88C20`, Halo 4
    /// `0x140EB1F80`, H2AMP `0x140EB0F10`). Halo 2's option list has no
    /// `default`, and its step (`0x8DDEA0`) leaves the byte alone.
    pub default_sweetener_medium: bool,
    /// The rows of a `material effects` tag a footstep can ask for
    /// ([`FOOTSTEP_ACTIONS`]: walk, run, sprint). Halo CE's gait byte picks
    /// walk or run and Halo 3's path never sprints: the first two. Halo 2,
    /// ODST and later: all three (footfalls.md "Gait").
    pub footstep_actions: &'static [usize],
    /// The exports of its unit that a held weapon's type gives as its own:
    /// `active_camouflage` in Halo 2 (`halo2_tag_test` `0x8A0000`, the
    /// inventory unit's `+764`) and Halo 3 (`weapons.cpp:1827`). The later
    /// titles' exporters were not followed for it, so there it stays at
    /// rest.
    pub held_weapon_exports: &'static [&'static str],
    /// Which opened units hold the preview's weapons, as the drawing has
    /// them: in Halo CE bipeds and vehicles, in the others bipeds only (a
    /// vehicle's guns are part of it).
    pub vehicles_hold_weapons: bool,
    /// What happens to an effect's sounds when the object it hangs on goes
    /// away.
    pub owner_removal: OwnerRemoval,
}

/// What a title does to the effects attached to an object it deletes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OwnerRemoval {
    /// The run stops: the next step reports the exits of its events in
    /// duration and a cancelled end. Halo CE and Halo 2; also a title that
    /// was not traced.
    Cancel,
    /// The run is detached for one update (Halo 3 `0x1802FDAF0`, Reach
    /// `0x14036B010`, ODST `0x140490290`): its events run that update, then
    /// it is deleted with its looping sounds stopped (Halo 3
    /// `effect_delete_internal` `0x180307650`, Reach `0x1403698E0`, ODST
    /// `0x14048ECE0`), so it ends in that update, after its onsets.
    LastUpdate,
    /// The run is detached (Halo 4 `0x140370D10`, H2AMP `0x14036DED0`): its
    /// events run one more update, then it waits out its definition's
    /// `death_delay` and ends.
    Detach,
}

impl SoundRules {
    /// The shared answers of a title without scene sound: nothing of a
    /// particular game.
    pub const PLAIN: Self = SoundRules {
        scene_sound: false,
        wwise: false,
        object_rtpcs: false,
        object_sweeteners: false,
        combiners: false,
        object_impulse_traced: false,
        underwater_propagation: false,
        classic_obstruction: false,
        ray_obstruction: false,
        objects_block: false,
        room_propagation: false,
        shortens_by_source_radius: false,
        override_bounds_independent: true,
        acoustic_volumes: false,
        class_gain_bounds: false,
        exhaustion_keeps_eligible: false,
        shared_random: false,
        refused_loop_sound_is_lost: false,
        tracks_gate_on_range: false,
        inaudible_fade: false,
        detail_before_channel: false,
        track_controllers: false,
        sweetener_inheritance: false,
        default_sweetener_medium: false,
        footstep_actions: &FOOTSTEP_ACTIONS,
        held_weapon_exports: &[],
        vehicles_hold_weapons: false,
        owner_removal: OwnerRemoval::Cancel,
    };

    /// Halo CE.
    pub const HALO1: Self = SoundRules {
        scene_sound: true,
        classic_obstruction: true,
        ray_obstruction: true,
        objects_block: true,
        override_bounds_independent: false,
        refused_loop_sound_is_lost: true,
        tracks_gate_on_range: true,
        footstep_actions: &[FOOTSTEP_ACTIONS[0], FOOTSTEP_ACTIONS[1]],
        vehicles_hold_weapons: true,
        ..Self::PLAIN
    };

    /// Halo 2.
    pub const HALO2: Self = SoundRules {
        scene_sound: true,
        classic_obstruction: true,
        ray_obstruction: true,
        override_bounds_independent: false,
        class_gain_bounds: true,
        shared_random: true,
        refused_loop_sound_is_lost: true,
        tracks_gate_on_range: true,
        inaudible_fade: true,
        detail_before_channel: true,
        sweetener_inheritance: true,
        held_weapon_exports: &["active_camouflage"],
        ..Self::PLAIN
    };

    /// Halo 3.
    pub const HALO3: Self = SoundRules {
        scene_sound: true,
        underwater_propagation: true,
        ray_obstruction: true,
        room_propagation: true,
        class_gain_bounds: true,
        refused_loop_sound_is_lost: true,
        tracks_gate_on_range: true,
        inaudible_fade: true,
        detail_before_channel: true,
        track_controllers: true,
        sweetener_inheritance: true,
        default_sweetener_medium: true,
        footstep_actions: &[FOOTSTEP_ACTIONS[0], FOOTSTEP_ACTIONS[1]],
        held_weapon_exports: &["active_camouflage"],
        owner_removal: OwnerRemoval::LastUpdate,
        ..Self::PLAIN
    };

    /// Halo 3: ODST. Halo 3's, but for an exhausted channel range, the
    /// sprinting footstep and the held weapon's exports.
    pub const ODST: Self = SoundRules {
        exhaustion_keeps_eligible: true,
        refused_loop_sound_is_lost: false,
        footstep_actions: &FOOTSTEP_ACTIONS,
        held_weapon_exports: &[],
        ..Self::HALO3
    };

    /// Halo: Reach.
    pub const REACH: Self = SoundRules {
        scene_sound: true,
        underwater_propagation: true,
        ray_obstruction: true,
        room_propagation: true,
        shortens_by_source_radius: true,
        acoustic_volumes: true,
        class_gain_bounds: true,
        refused_loop_sound_is_lost: true,
        sweetener_inheritance: true,
        default_sweetener_medium: true,
        owner_removal: OwnerRemoval::LastUpdate,
        ..Self::PLAIN
    };

    /// Halo 4.
    pub const HALO4: Self = SoundRules {
        scene_sound: true,
        wwise: true,
        object_rtpcs: true,
        object_sweeteners: true,
        combiners: true,
        object_impulse_traced: true,
        room_propagation: true,
        acoustic_volumes: true,
        class_gain_bounds: true,
        sweetener_inheritance: true,
        default_sweetener_medium: true,
        owner_removal: OwnerRemoval::Detach,
        ..Self::PLAIN
    };

    /// Halo 2 Anniversary Multiplayer. Halo 4's, but its classes hold no
    /// scale gain.
    pub const H2A: Self = SoundRules { class_gain_bounds: false, ..Self::HALO4 };

    /// `GameRules::of(Some(game)).sound`, for code that has only the game.
    pub fn of(game: GameId) -> &'static SoundRules {
        GameRules::of(Some(game)).sound
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a title without scene sound may answer with the plain rules,
    /// and no title may do both engines' work.
    #[test]
    fn every_game_with_a_sound_path_has_its_own_rules() {
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let rules = SoundRules::of(game);
            assert!(rules.scene_sound, "{game:?}");
            assert!(!(rules.wwise && rules.ray_obstruction), "{game:?}: Wwise titles cast no ray");
            assert!(!rules.classic_obstruction || rules.ray_obstruction, "{game:?}: the classic model is a ray");
            assert!(!(rules.exhaustion_keeps_eligible && rules.refused_loop_sound_is_lost), "{game:?}: a refused sound waits or is lost");
        }
        for game in [GameId::CampaignEvolved, GameId::Halo5] {
            assert!(!SoundRules::of(game).scene_sound, "{game:?}");
        }
    }
}
