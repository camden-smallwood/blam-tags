//! Weapon eligibility, overlays and IK from an object's animation chain.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use blam_tags::{animation::GraphMode, game::GameId};

use crate::animations::animation_ik::solve::{IkHolder, IkMarker, clip_ik, ik_markers};
use crate::animations::animation_ik::weapon::{WeaponHold, WeaponIk, clip_runs_weapon_ik, weapon_ik};
use crate::animations::animation_pose::SkeletonCache;
use crate::animations::clip_poses::{ClipPlay, ObjectClips, OverlayPlay, PlaybackClock};
use crate::animations::model_animations::{AnimationGraphChain, ClipRef};
use crate::game::game_rules::GameRules;
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_definitions::{ModelMarker, ObjectDefinition, ObjectModel, ObjectRole};
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin};
use crate::units::units::{Equippable, sort_equippables};
use crate::units::units_halo1::{resting_screens, weapon_class};

const ANY: &str = "any";
const DUAL: &str = "dual";
const UNARMED: &str = "unarmed";
// Halo 2 Sapien 0xA28060: the base actions that turn weapon IK off (from
// 0xA281F7; the seat entries through 0x9EBF70's list), and the only overlays
// it stays on through (0xA2811D..0xA281E8).
const NO_IK_ACTIONS: &[&str] = &[
    "flying_front", "flying_back", "flying_left", "flying_right", "user_animation", "resurrect_front",
    "resurrect_back", "melee_continuous", "leap_start", "leap_airborne", "airborne_dead", "landing_dead",
    "exit", "h_ping", "enter", "enter_a", "enter_b", "enter_c", "enter_d",
];
const IK_OVERLAYS: &[&str] = &[
    "fire_1", "fire_2", "chamber_1", "chamber_2", "charged_1", "charged_2", "melee",
    "melee_1sthit", "melee_1sthit2idle", "melee_2ndhit", "melee_2ndhit2idle", "melee_3rdhit",
    "melee_airborne", "melee_back", "melee_dash", "melee_dash_airborne", "melee_flurry",
    "melee_lunge", "melee_lunge_airborne", "melee_off_hand", "melee_strike_1", "melee_strike_2",
    "melee_strike_3", "melee_strike_4", "melee_tackle", "leap_melee",
];

/// When a unit's weapon IK runs, Halo 3 and later
/// (`unit_animation_allows_weapon_ik`, called from the biped's node-matrix
/// postprocess): the primary impulse channel's impulse decides first (none,
/// or one of `impulses`, keeps it on; any other turns it off); then a unit
/// entering or leaving a seat turns it off; else its state may (`states_off`
/// off, `forced_state` on); then the playing clips' `disable weapon ik` turns
/// it off and `force weapon ik on` on. Lists by string-id name, resolved
/// through each Sapien's string table.
#[derive(Debug, Clone, Copy)]
struct WeaponIkRule {
    impulses: &'static [&'static str],
    entering: &'static [&'static str],
    exiting: &'static [&'static str],
    states_off: &'static [&'static str],
    forced_state: &'static str,
}

const IK_IMPULSES_HALO3: &[&str] = &[
    "chamber_1", "chamber_2", "fire_1", "fire_2", "charged_1", "charged_2", "melee", "melee_airborne",
    "leap_melee", "melee_1sthit", "melee_1sthit2idle", "melee_2ndhit", "melee_2ndhit2idle", "melee_3rdhit",
    "melee_lunge", "melee_lunge_airborne", "melee_lunge_unaimed", "melee_lunge_unaimed_airborne", "melee_back",
    "melee_left", "melee_right", "melee_dash", "melee_dash_airborne", "melee_strike_1", "melee_strike_2",
    "melee_strike_3", "melee_strike_4", "melee_off_hand", "melee_flurry", "melee_tackle",
];
const IK_IMPULSES_REACH: &[&str] = &[
    "chamber_1", "chamber_2", "fire_1", "fire_2", "charged_1", "charged_2", "melee", "melee_airborne",
    "leap_melee", "melee_1sthit", "melee_1sthit2idle", "melee_2ndhit", "melee_2ndhit2idle", "melee_3rdhit",
    "melee_strike_overheated", "melee_strike_vent", "melee_lunge", "melee_lunge_airborne", "melee_lunge_unaimed",
    "melee_lunge_unaimed_airborne", "melee_back", "melee_left", "melee_right", "melee_dash", "melee_dash_airborne",
    "melee_strike_1", "melee_strike_2", "melee_strike_3", "melee_strike_4", "melee_strike_dash",
    "melee_strike_dash_airborne", "melee_off_hand", "melee_flurry", "melee_tackle",
];
const SEAT_ENTERING: &[&str] = &["enter", "enter_a", "enter_b", "enter_c", "enter_d"];
const SEAT_EXITING: &[&str] = &["exit", "exit_a", "exit_b", "exit_c", "exit_d"];
const NO_IK_STATES_HALO3: &[&str] = &[
    "flying_front", "flying_back", "flying_left", "flying_right", "resurrect_front", "resurrect_back",
    "melee_continuous", "leap_start", "leap_airborne", "airborne_dead", "landing_dead", "exit", "h_ping",
    "user_animation",
];
const NO_IK_STATES_REACH: &[&str] = &[
    "flying_front", "flying_back", "flying_left", "flying_right", "resurrect_front", "resurrect_back",
    "melee_continuous", "leap_start", "leap_airborne", "airborne_dead", "landing_dead", "h_ping", "user_animation",
];

/// The names a unit plays on its primary impulse channel rather than as its
/// state: its actions and its animation impulses (Ares
/// `unit_animation_constants.h`, `_unit_action_*` and
/// `_unit_animation_impulse_*`, Halo 3). A previewed clip with one of these
/// actions plays as the impulse over the idle state; any other plays as the
/// state with no impulse. Every name is a string id of each game's global
/// table (MCC Sapien: Halo 3 0x140E67490, ODST 0x140F31610, Reach
/// 0x1418B06E0, Halo 4 0x141B65D40, Halo 2 Anniversary 0x141B667D0), but for
/// Halo 3 and ODST, which have no `melee_strike_overheated`,
/// `melee_strike_vent`, `melee_strike_dash` or `melee_strike_dash_airborne`.
const UNIT_IMPULSES: &[&str] = &[
    "disarm", "drop", "ready", "ready_overheated", "put_away", "reload_1", "reload_2", "disarm_left", "drop_left",
    "ready_left", "ready_left_overheated", "put_away_left", "reload_1_left", "reload_2_left", "overheat",
    "throw_grenade", "throw_overheated", "melee", "melee_back", "melee_left", "melee_right", "melee_1sthit",
    "melee_1sthit2idle", "melee_2ndhit", "melee_2ndhit2idle", "melee_3rdhit", "melee_strike_1", "melee_strike_2",
    "melee_strike_3", "melee_strike_4", "leap_melee", "melee_airborne", "melee_dash", "melee_lunge",
    "melee_lunge_unaimed", "melee_dash_airborne", "melee_lunge_airborne", "melee_lunge_unaimed_airborne",
    "melee_off_hand", "melee_tackle", "melee_flurry", "melee_strike_overheated", "melee_strike_vent",
    "melee_strike_dash", "melee_strike_dash_airborne", "fire_1", "fire_2", "charged_1", "charged_2", "chamber_1",
    "chamber_2", "fire_1_left", "fire_2_left", "charged_1_left", "charged_2_left", "chamber_1_left",
    "chamber_2_left", "overheating", "overheated", "o_h_exit", "overheating_left", "overheated_left",
    "o_h_exit_left", "berserk", "signal_move", "signal_attack", "warn", "surprise_front", "surprise_back",
    "evade_left", "evade_right", "evade_front", "evade_back", "dive_front", "dive_back", "dive_left",
    "dive_right", "celebrate", "panic", "brace", "point", "found", "order_attack", "order_search",
    "order_grenade", "sniff", "track", "shakefist",
];

impl WeaponIkRule {
    fn of(game: GameId) -> Option<Self> {
        match game {
            // Halo 3 MCC Sapien 0x1409A8490 (from the biped postprocess
            // 0x14098C870, `biped` type slot +0x128); ODST 0x140A48540 (from
            // 0x140A2B640). Seat entry: 0x1409ACD70 / 0x140A4D000.
            GameId::Halo3 | GameId::Halo3Odst => Some(Self {
                impulses: IK_IMPULSES_HALO3,
                entering: SEAT_ENTERING,
                exiting: &[],
                states_off: NO_IK_STATES_HALO3,
                forced_state: "exit_and_detach",
            }),
            // Reach MCC Sapien 0x1410D72B0 (from the biped postprocess
            // 0x1410EEDC0, slot +0x130); Halo 4 0x14123D290 (from 0x1411F33C0)
            // and Halo 2 Anniversary 0x14125AE00 (from 0x141222510), the
            // Halo 4 X360 debug build's `unit_animation_allows_weapon_ik`
            // 0x84067088. Seat entry and exit: Reach 0x1411156F0/0x141115770,
            // Halo 4 0x14123B490/0x14123B530, Halo 2 Anniversary
            // 0x141259000/0x1412590A0.
            GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => Some(Self {
                impulses: IK_IMPULSES_REACH,
                entering: SEAT_ENTERING,
                exiting: SEAT_EXITING,
                states_off: NO_IK_STATES_REACH,
                forced_state: "exit_and_detach",
            }),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
    }

    /// Whether weapon IK runs under `impulse` (`None`: the channel is empty)
    /// with the unit in `state`, the playing clips' flags `off` and `forced`.
    fn allows(self, impulse: Option<&str>, state: &str, off: bool, forced: bool) -> bool {
        let mut runs = impulse.is_none_or(|impulse| self.impulses.contains(&impulse));
        if self.entering.contains(&state) || self.exiting.contains(&state) || self.states_off.contains(&state) {
            runs = false;
        } else if state == self.forced_state {
            runs = true;
        }
        (runs && !off) || forced
    }

    /// [`Self::allows`] for a clip with `action` played by itself: as the
    /// primary impulse over the idle state when the unit plays the action as
    /// an impulse, else as the state.
    fn allows_clip(self, action: &str, off: bool, forced: bool) -> bool {
        if UNIT_IMPULSES.contains(&action) {
            self.allows(Some(action), "idle", off, forced)
        } else {
            self.allows(None, action, off, forced)
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GraphIk {
    pub mode: String,
    pub class: String,
    pub marker: String,
    pub attach_to: String,
}

#[derive(Debug, Clone)]
pub struct UnitHolds {
    game: GameId,
    options: Vec<Equippable>,
    dual: bool,
    eligible: Vec<Vec<Option<String>>>,
    ik: BTreeMap<String, BTreeMap<String, Vec<GraphIk>>>,
    nodes: Arc<[RenderModelPreviewNode]>,
    markers: Vec<ModelMarker>,
    held: [Option<HeldModel>; 2],
}

#[derive(Debug, Clone)]
struct HeldModel {
    option: Equippable,
    hold: WeaponHold,
    markers: Vec<ModelMarker>,
}

impl UnitHolds {
    pub fn read(unit: &ObjectDefinition, chain: &AnimationGraphChain, known: &[Equippable]) -> Self {
        let game = unit.game;
        let is_ce = game == GameId::HaloCe;
        let mut options: Vec<_> = known.iter().filter_map(|weapon| option_for(game, chain, weapon.clone())).collect();
        sort_equippables(&mut options);
        let mut exact = BTreeMap::<_, BTreeMap<_, _>>::new();
        let mut overlays = BTreeSet::new();
        let mut dual = false;
        for modes in hold_modes(chain, game) {
            for mode in modes {
                for class in &mode.weapon_classes {
                    // A parent's IK accompanies a whole inherited mode or
                    // class; a child class does not take its parent's IK.
                    exact.entry(mode.label.clone()).or_default().entry(class.label.clone()).or_insert_with(|| {
                        class.weapon_ik.iter().map(|point| GraphIk {
                            mode: mode.label.clone(),
                            class: class.label.clone(),
                            marker: point.marker.clone(),
                            attach_to: point.attach_to.clone(),
                        }).collect::<Vec<_>>()
                    });
                    for set in class.weapon_types.iter().flat_map(|kind| &kind.sets) {
                        overlays.extend(set.overlays.iter().map(|entry| entry.label.clone()));
                        dual |= !is_ce && class.label == DUAL && set.actions.iter().any(|action| action.label == "idle");
                    }
                }
            }
        }
        let mut ik = BTreeMap::new();
        let modes: BTreeSet<_> = exact.keys().map(String::as_str).chain([ANY]).collect();
        let classes: BTreeSet<_> = exact.values().flat_map(|mode| mode.keys().map(String::as_str)).chain([ANY]).collect();
        for mode in modes {
            let by_class = classes.iter().map(|&class| {
                // `animation_weapon_ik_iterator_next`: exact before `any`
                // in each dimension; the generic points are tried last.
                let mut entries = Vec::new();
                let mut tried = BTreeSet::new();
                for (mode, class) in [(mode, class), (mode, ANY), (ANY, class), (ANY, ANY)] {
                    if tried.insert((mode, class)) {
                        entries.extend(exact.get(mode).and_then(|by_class| by_class.get(class)).into_iter().flatten().cloned());
                    }
                }
                (class.to_owned(), entries)
            }).collect();
            ik.insert(mode.to_owned(), by_class);
        }
        let eligible = chain.graphs.iter().map(|graph| graph.clips.iter().map(|clip| {
            let name = clip.name.split('%').next().unwrap_or(&clip.name);
            let (mode, action) = clip_words(name, is_ce);
            let runs = if is_ce {
                !clip.weapon_ik_off && clip_runs_weapon_ik(name)
            } else if let Some(rule) = WeaponIkRule::of(game) {
                rule.allows_clip(action, clip.weapon_ik_off, clip.weapon_ik_forced)
            } else {
                !clip.weapon_ik_off
                    && !NO_IK_ACTIONS.contains(&action)
                    && (!overlays.contains(action) || action.starts_with("aim_") || IK_OVERLAYS.contains(&action))
            };
            runs.then(|| mode.to_owned())
        }).collect()).collect();
        Self {
            game, options, dual, eligible, ik,
            nodes: unit.model.as_ref().map(|model| Arc::clone(&model.nodes)).unwrap_or_default(),
            markers: unit.model.as_ref().map(|model| model.markers.clone()).unwrap_or_default(),
            held: [None, None],
        }
    }

    /// Bind the selected variant's marker rows and the actual held children
    /// once after object creation or a change of weapon, before decoding.
    pub(crate) fn with_objects(mut self, objects: &LevelObjects, chain: &AnimationGraphChain) -> Self {
        let root = ObjectIndex(0);
        if let (Some(row), Some(model)) = (objects.get(root), objects.model_of(root)) {
            self.markers = shown_markers(model, &row.permutations);
        }
        self.held = [None, None];
        for (index, row) in objects.iter().filter(|(_, row)| row.parent == Some(root)) {
            let ObjectOrigin::Held { hand } = row.origin else { continue };
            let Some(slot) = self.held.get_mut(usize::from(hand)) else { continue };
            let (Some(on), Some(definition)) = (row.attach.as_ref(), objects.definition_of(index)) else { continue };
            let ObjectRole::Weapon(weapon) = &definition.role else { continue };
            let own = Equippable {
                option: definition.tag.clone(), kind: weapon.label.clone(), class: weapon.class.clone(),
                dual: false, only_dual: false,
            };
            let option = self.options.iter().find(|option| option.option == own.option).cloned()
                .or_else(|| option_for(self.game, chain, own.clone())).unwrap_or(own);
            let markers = objects.model_of(index).map_or_else(Vec::new, |model| shown_markers(model, &row.permutations));
            *slot = Some(HeldModel { option, hold: WeaponHold::new(usize::from(on.node), &on.local, None), markers });
        }
        self
    }

    pub fn primaries(&self) -> Vec<&Equippable> {
        self.options.iter().filter(|weapon| !weapon.only_dual).collect()
    }

    pub fn secondaries(&self, primary: &Equippable) -> Vec<&Equippable> {
        self.options.iter().filter(|weapon| self.dual && primary.dual && !primary.only_dual && weapon.dual).collect()
    }

    pub fn ik(&self, clip: ClipRef, primary: Option<&Equippable>) -> &[GraphIk] {
        let Some(primary) = primary else { return &[] };
        let Some(mode) = self.eligible.get(usize::from(clip.graph)).and_then(|clips| clips.get(usize::from(clip.clip))).and_then(Option::as_deref) else {
            return &[];
        };
        let by_class = self.ik.get(mode).or_else(|| self.ik.get(ANY));
        by_class.and_then(|classes| classes.get(&primary.class).or_else(|| classes.get(ANY))).map(Vec::as_slice).unwrap_or_default()
    }

    pub fn play(&self, clips: &ObjectClips, chain: &Arc<AnimationGraphChain>, clip: ClipRef, primary: Option<&Equippable>, secondary: Option<&Equippable>) -> Result<ClipPlay, String> {
        let mut play = clips.play(chain, clip, &self.nodes)?;
        let primary = primary.or(self.held[0].as_ref().map(|held| &held.option));
        let secondary = secondary.or(self.held[1].as_ref().map(|held| &held.option));
        let mut layer = |id: ClipRef, mask: Option<bool>, center: Option<usize>| -> Result<(), String> {
            let overlay = clips.load(chain, id)?;
            let mut nodes = chain.node_map(id.graph, &self.nodes);
            if let Some(left) = mask
                && let Some(author) = chain.graphs.get(usize::from(id.graph))
            {
                let keep: Vec<_> = (0..usize::from(overlay.nodes)).map(|node| author.left_arm.get(node).copied().unwrap_or_default() == left).collect();
                nodes = Arc::new(nodes.masked(&keep));
            }
            let clock = center.map_or(PlaybackClock::Loop, |frame| {
                let last = usize::from(overlay.frames.saturating_sub(1)).max(1);
                PlaybackClock::Ratio(frame.min(last) as f32 / last as f32)
            });
            play.overlays.push(OverlayPlay { clip: overlay, nodes, clock, weight: 1.0, screen: None });
            Ok(())
        };
        if self.game == GameId::HaloCe {
            for (screen, frame) in resting_screens(chain, clip) {
                layer(screen, None, Some(frame))?;
            }
        } else if let Some(primary) = primary {
            let name = &chain.clip(clip).name;
            let (mode, _) = clip_words(name, false);
            let find = |class, kind, action| {
                chain.find_overlay([mode, class, kind], action).or_else(|| chain.find_action(mode, class, kind, action))
            };
            if let Some(secondary) = secondary {
                for action in ["arm_offsets", "grip"] {
                    for (weapon, left) in [(primary, false), (secondary, true)] {
                        if let Some(overlay) = find(DUAL, &weapon.kind, action) {
                            layer(overlay, Some(left), None)?;
                        }
                    }
                }
            } else if let Some(overlay) = find(&primary.class, &primary.kind, "grip") {
                let mask = (!self.ik_allowed(clip)).then_some(false);
                layer(overlay, mask, None)?;
            }
        }
        play.weapon_ik = self.bind_ik(clip, chain, &play, [primary, secondary]);
        Ok(play)
    }

    fn ik_allowed(&self, clip: ClipRef) -> bool {
        self.eligible.get(usize::from(clip.graph)).and_then(|clips| clips.get(usize::from(clip.clip))).is_some_and(Option::is_some)
    }

    fn bind_ik(&self, clip: ClipRef, chain: &AnimationGraphChain, play: &ClipPlay, selections: [Option<&Equippable>; 2]) -> Vec<WeaponIk> {
        let rules = GameRules::of(Some(self.game)).objects;
        let name = &chain.clip(clip).name;
        let mut markers: Vec<IkMarker> = ik_markers(&self.markers, IkHolder::Unit, None);
        let mut hands = Vec::new();
        let mut used = BTreeSet::new();
        let skeleton = rules.legacy_weapon_ik.then(|| SkeletonCache::of(&self.nodes));
        // A unit holding a weapon in each hand runs no weapon IK: the biped
        // postprocess clears it when both weapon slots are set (Halo 2 MCC
        // Sapien 0xA2977A -> 0x9EBEA0, Halo 3 0x14098C938 -> 0x140979170,
        // ODST 0x140A2B708 -> 0x140A16CF0, Reach 0x1410EEEB5 -> 0x1410BA270,
        // Halo 4 0x1411F34C9 -> 0x1411D1FC0, Halo 2 Anniversary 0x141222619
        // -> 0x141201120). Halo CE has no second hand.
        let dual = selections.iter().all(Option::is_some);
        for (index, (held, selection)) in self.held.iter().zip(selections).enumerate() {
            let (Some(held), Some(selection)) = (held, selection) else { continue };
            if held.option.option != selection.option {
                continue;
            }
            if rules.ik_markers_on_weapons {
                markers.extend(ik_markers(&held.markers, IkHolder::Weapon(index as u8 + 1), Some(&held.hold)));
            }
            if let Some(model) = &skeleton
                && !dual
                && self.ik_allowed(clip)
            {
                for entry in self.ik(clip, Some(selection)) {
                    if let Some(WeaponIk::Hand(hand)) = weapon_ik((model, &self.markers), &held.markers, &held.hold, &entry.class, &entry.marker, &entry.attach_to)
                        && (self.game != GameId::HaloCe || hand.runs_through(name))
                        && used.insert(hand.hand())
                    {
                        hands.push(WeaponIk::Hand(hand));
                    }
                }
            }
        }
        hands.extend(clip_ik(&play.clip.solvers, &markers, &play.nodes));
        hands
    }
}

fn option_for(game: GameId, chain: &AnimationGraphChain, mut weapon: Equippable) -> Option<Equippable> {
    if game == GameId::HaloCe {
        weapon.class.clone_from(&weapon_class(chain, &weapon.kind)?.label);
        return Some(weapon);
    }
    if weapon.class.is_empty() || weapon.class == UNARMED {
        return None;
    }
    let class = if weapon.only_dual { DUAL } else { &weapon.class };
    let idle = chain.find_action("combat", class, &weapon.kind, "idle")?;
    // A generic idle under an unrelated class cannot make a weapon usable.
    let exact = hold_modes(chain, game).any(|modes| has_idle(modes, class, &weapon.kind));
    (exact && chain.clip(idle).frame_count > 0).then_some(weapon)
}

fn hold_modes(chain: &AnimationGraphChain, game: GameId) -> impl Iterator<Item = &[GraphMode]> {
    let classic = matches!(game, GameId::HaloCe | GameId::Halo2);
    std::iter::once(chain.modes()).filter(move |_| !classic)
        .chain(chain.graphs.iter().filter(move |_| classic).map(|graph| graph.modes.as_slice()))
}

fn has_idle(modes: &[GraphMode], class: &str, kind: &str) -> bool {
    modes.iter().filter(|mode| mode.label == "combat").flat_map(|mode| &mode.weapon_classes)
        .filter(|entry| entry.label == class).flat_map(|entry| &entry.weapon_types)
        .filter(|entry| entry.label == kind || entry.label == ANY).flat_map(|entry| &entry.sets)
        .flat_map(|set| &set.actions).any(|action| action.label == "idle" && action.animation.index >= 0)
}

fn clip_words(name: &str, ce: bool) -> (&str, &str) {
    let delimiter = if ce { ' ' } else { ':' };
    (name.split(delimiter).next().unwrap_or(name), name.rsplit(delimiter).next().unwrap_or(name))
}

fn shown_markers(model: &ObjectModel, permutations: &[Option<u16>]) -> Vec<ModelMarker> {
    model.markers.iter().filter(|marker| {
        marker.region.is_none_or(|region| {
            permutations.get(usize::from(region)).copied().flatten().is_some_and(|drawn| {
                marker.permutation.is_none_or(|permutation| drawn == permutation)
            })
        })
    }).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::animation::{AnimationId, GraphAction, GraphSet, GraphWeaponClass, GraphWeaponType};

    #[test]
    fn generic_idle_does_not_offer_an_unrelated_weapon_class() {
        let class = |label: &str| GraphWeaponClass {
            label: label.to_owned(),
            weapon_types: vec![GraphWeaponType {
                label: ANY.to_owned(),
                sets: vec![GraphSet {
                    label: ANY.to_owned(),
                    actions: vec![GraphAction {
                        label: "idle".to_owned(),
                        animation: AnimationId { graph: 0, index: 1 },
                        ..GraphAction::default()
                    }],
                    ..GraphSet::default()
                }],
                ..GraphWeaponType::default()
            }],
            ..GraphWeaponClass::default()
        };
        let modes = [GraphMode { label: "combat".to_owned(), weapon_classes: vec![class(ANY), class("rifle")], ..GraphMode::default() }];
        assert!(has_idle(&modes, "rifle", "ar"));
        assert!(!has_idle(&modes, "pistol", "magnum"));
    }

    #[test]
    fn the_selected_region_permutation_supplies_the_hand_for_ik() {
        let marker = |node, permutation| ModelMarker {
            group: "left_hand".to_owned(), region: Some(0), permutation: Some(permutation),
            node, frame: [0.0; 12], local: [0.0; 12],
        };
        let model = ObjectModel { markers: vec![marker(1, 0), marker(2, 1)], ..ObjectModel::default() };
        assert_eq!(shown_markers(&model, &[Some(1)])[0].node, 2);
        assert!(shown_markers(&model, &[None]).is_empty());
    }

    /// Halo 3 and ODST (Sapien 0x1409A8490, 0x140A48540): the impulse decides
    /// first, so a reload turns weapon IK off and the melee impulses, the
    /// unaimed lunges and the side melees among them, leave it on; the state
    /// then turns it off (seat entry, `exit`, the flying and dying states) or
    /// on (`exit_and_detach`); the clip's flags decide last.
    #[test]
    fn halo3_weapon_ik_follows_the_impulse_then_the_state() {
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let rule = WeaponIkRule::of(game).expect("a Halo 3 rule");
            let runs = |action: &str| rule.allows_clip(action, false, false);
            assert!(runs("idle") && runs("move_front") && runs("airborne"), "{game:?}: states with no impulse");
            assert!(!runs("reload_1") && !runs("throw_grenade") && !runs("ready"), "{game:?}: other impulses");
            for kept in ["fire_1", "chamber_2", "melee", "melee_left", "melee_right", "melee_lunge_unaimed_airborne", "melee_tackle"] {
                assert!(runs(kept), "{game:?}: {kept}");
            }
            assert!(!runs("melee_strike_vent"), "{game:?}: not in Halo 3's list");
            for off in ["enter", "enter_c", "exit", "flying_left", "airborne_dead", "user_animation", "h_ping"] {
                assert!(!runs(off), "{game:?}: {off}");
            }
            assert!(runs("exit_a"), "{game:?}: only `exit` itself is a no-IK state");
            assert!(rule.allows(Some("reload_1"), "exit_and_detach", false, false), "{game:?}: the state forces it on");
            assert!(!rule.allows(Some("melee"), "enter", false, false), "{game:?}: seat entry wins");
            assert!(!rule.allows_clip("idle", true, false), "{game:?}: disable weapon ik");
            assert!(rule.allows_clip("reload_1", false, true), "{game:?}: force weapon ik on");
            assert!(rule.allows_clip("enter", true, true), "{game:?}: force wins over disable");
        }
    }

    /// Reach, Halo 4 and Halo 2 Anniversary (Sapien 0x1410D72B0, 0x14123D290,
    /// 0x14125AE00): Halo 3's rule with the overheated, vented and dash
    /// strikes among the impulses kept, and the seat exits beside the entries.
    #[test]
    fn reach_and_later_weapon_ik_also_keeps_the_strikes_and_drops_seat_exits() {
        for game in [GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            let rule = WeaponIkRule::of(game).expect("a rule");
            let runs = |action: &str| rule.allows_clip(action, false, false);
            assert!(runs("idle") && !runs("reload_1") && !runs("reload_2"), "{game:?}");
            for kept in ["melee_strike_overheated", "melee_strike_vent", "melee_strike_dash", "melee_strike_dash_airborne", "melee_left"] {
                assert!(runs(kept), "{game:?}: {kept}");
            }
            for off in ["enter_a", "exit", "exit_b", "exit_d", "resurrect_back", "landing_dead"] {
                assert!(!runs(off), "{game:?}: {off}");
            }
            assert!(runs("exit_and_detach") && rule.allows(Some("put_away"), "exit_and_detach", false, false), "{game:?}");
            assert!(rule.allows_clip("exit", false, true), "{game:?}: force weapon ik on");
        }
        assert!(WeaponIkRule::of(GameId::Halo2).is_none(), "Halo 2 keeps its own lists");
    }

    /// The Halo 3 kit's Master Chief: its clips, its graph and its holds, no
    /// weapon known.
    fn kit_chief() -> Option<(ObjectClips, Arc<AnimationGraphChain>, UnitHolds)> {
        let kit = crate::tag_files::test_kits::kit(GameId::Halo3)?;
        let tags = kit.tags();
        let path = r"objects\characters\masterchief\masterchief";
        let chief = tags.runtime::<ObjectDefinition>((b"bipd", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let clips = ObjectClips::new(&tags);
        let chain = clips.chain(&chief).expect("the chief's graph");
        let holds = UnitHolds::read(&chief, &chain, &[]);
        Some((clips, chain, holds))
    }

    fn held(class: &str, kind: &str) -> Equippable {
        Equippable {
            option: blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"weap")), path: kind.into() },
            kind: kind.into(), class: class.into(), dual: true, only_dual: false,
        }
    }

    /// Which arm an overlay was laid on: `None` the whole body, `Some(true)`
    /// the left arm alone, `Some(false)` all but the left arm.
    fn arm(layer: &OverlayPlay, left_arm: &[bool]) -> Option<bool> {
        let left = left_arm.iter().position(|&on| on).expect("a node of the left arm");
        let other = left_arm.iter().position(|&on| !on).expect("a node off the left arm");
        match (layer.nodes.node(left).is_some(), layer.nodes.node(other).is_some()) {
            (true, true) => None,
            (true, false) => Some(true),
            (false, true) => Some(false),
            (false, false) => panic!("an overlay laid on no node"),
        }
    }

    /// One weapon: its class and kind's grip lies over the clip, on the whole
    /// body while weapon IK runs and off the left arm while it does not
    /// (Halo 3 MCC Sapien 0x1409A8490: `reload_1` plays on the primary
    /// impulse channel and is not one of the impulses weapon IK stays on
    /// through, whichever block of the graph holds the clip). With nothing
    /// held, no grip. The Halo 3 kit's Master Chief.
    #[test]
    fn one_weapon_grips_with_the_whole_body_only_while_ik_runs() {
        let Some((clips, chain, holds)) = kit_chief() else { return };
        let clip = |name: &str| chain.find(name).unwrap_or_else(|| panic!("the chief has no {name}"));
        let magnum = held("pistol", "hp");
        let grip = clips.load(&chain, clip("combat:pistol:hp:grip")).unwrap_or_else(|error| panic!("{error}"));
        let left_arm = &chain.graphs[usize::from(clip("combat:pistol:hp:grip").graph)].left_arm;
        let (idle, reload) = (clip("combat:pistol:idle"), clip("combat:pistol:hp:reload_1"));
        assert!(holds.ik_allowed(idle), "the idle runs weapon IK");
        assert!(!holds.ik_allowed(reload), "a reload turns weapon IK off");
        for (played, whole_body) in [(idle, true), (reload, false)] {
            let play = holds.play(&clips, &chain, played, Some(&magnum), None).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(play.overlays.len(), 1, "{}: the grip alone", chain.clip(played).name);
            let layer = &play.overlays[0];
            assert!(Arc::ptr_eq(&layer.clip, &grip) || layer.clip.transforms == grip.transforms, "the magnum's grip");
            assert_eq!(arm(layer, left_arm), (!whole_body).then_some(false), "{}", chain.clip(played).name);
        }
        let bare = holds.play(&clips, &chain, idle, None, None).unwrap_or_else(|error| panic!("{error}"));
        assert!(bare.overlays.is_empty(), "nothing held, no grip");
    }

    /// Two weapons: the arm offsets of each, then the grip of each, each on
    /// its own side (the primary off the left arm, the secondary on it alone),
    /// each the nearest the graph has for its kind. The Halo 3 kit's Master
    /// Chief.
    #[test]
    fn two_weapons_each_lay_their_own_side_with_the_nearest_clip() {
        let Some((clips, chain, holds)) = kit_chief() else { return };
        let clip = |name: &str| chain.find(name).unwrap_or_else(|| panic!("the chief has no {name}"));
        let pose = |name: &str| clips.load(&chain, clip(name)).unwrap_or_else(|error| panic!("{error}"));
        let idle = clip("combat:dual:idle");
        let left_arm = &chain.graphs[usize::from(clip("combat:dual:hp:grip").graph)].left_arm;
        let laid = |primary: &Equippable, secondary: &Equippable| {
            holds.play(&clips, &chain, idle, Some(primary), Some(secondary)).unwrap_or_else(|error| panic!("{error}")).overlays
        };
        let check = |layers: &[OverlayPlay], want: &[(&str, bool)]| {
            for (layer, &(name, left)) in layers.iter().zip(want) {
                let pose = pose(name);
                assert!(Arc::ptr_eq(&layer.clip, &pose) || layer.clip.transforms == pose.transforms, "{name}");
                assert_eq!(arm(layer, left_arm), Some(left), "{name}");
            }
        };
        let (magnum, plasma) = (held("pistol", "hp"), held("pistol", "pp"));
        let layers = laid(&magnum, &plasma);
        assert_eq!(layers.len(), 4);
        check(&layers, &[
            ("combat:dual:hp:arm_offsets", false),
            ("combat:dual:pp:arm_offsets", true),
            ("combat:dual:hp:grip", false),
            ("combat:dual:pp:grip", true),
        ]);
        // A kind the graph has no rows of takes the class's own.
        let layers = laid(&magnum, &held("pistol", "unlisted"));
        assert!(layers.len() >= 2, "both arm offsets");
        check(&layers[..2], &[("combat:dual:hp:arm_offsets", false), ("combat:dual:arm_offsets", true)]);
    }

    /// A weapon in each hand turns weapon IK off (Halo 3 MCC Sapien
    /// 0x14098C938: the biped postprocess clears it when 0x140979170 finds
    /// both weapon slots set). The Halo 3 kit's Master Chief holding a plasma
    /// pistol, which its graph's pistol IK reaches for (`left_hand` to the
    /// pistol's `left_hand_cyborg`), then one in each hand.
    #[test]
    fn two_held_weapons_turn_weapon_ik_off() {
        use crate::objects::object_placement::{ObjectPicks, opened_object};
        use blam_tags_definitions::runtime::TagReference;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let named = |group: &[u8; 4], path: &str| TagReference { group: Some(u32::from_be_bytes(*group)), path: path.to_owned() };
        let chief_path = r"objects\characters\masterchief\masterchief";
        let pistol = named(b"weap", r"objects\weapons\pistol\plasma_pistol\plasma_pistol");
        let chief = tags.runtime::<ObjectDefinition>((b"bipd", chief_path), &()).unwrap_or_else(|error| panic!("{chief_path}: {error}"));
        let clips = ObjectClips::new(&tags);
        let chain = clips.chain(&chief).expect("the chief's graph");
        let hands = |secondary: Option<TagReference>, played: &str| {
            let picks = ObjectPicks { primary: Some(pistol.clone()), secondary, ..ObjectPicks::default() };
            let objects = opened_object(&named(b"bipd", chief_path), &picks, &tags).unwrap_or_else(|error| panic!("{error}"));
            let holds = UnitHolds::read(&chief, &chain, &[]).with_objects(&objects, &chain);
            assert!(holds.held[0].is_some() && holds.held[1].is_some() == picks.secondary.is_some(), "{played}: the pistols held");
            let clip = chain.find(played).unwrap_or_else(|| panic!("the chief has no {played}"));
            let play = holds.play(&clips, &chain, clip, None, None).unwrap_or_else(|error| panic!("{error}"));
            play.weapon_ik.iter().filter(|ik| matches!(ik, WeaponIk::Hand(_))).count()
        };
        assert!(hands(None, "combat:pistol:idle") > 0, "one pistol: the left hand reaches for it");
        assert_eq!(hands(Some(pistol.clone()), "combat:dual:idle"), 0, "two pistols: no weapon IK");
    }
}
