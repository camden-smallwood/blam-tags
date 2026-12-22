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
            let runs = !clip.weapon_ik_off && if is_ce {
                clip_runs_weapon_ik(name)
            } else {
                !NO_IK_ACTIONS.contains(&action)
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
        let mut play = ClipPlay {
            clip: clips.load(chain, clip)?, nodes: chain.node_map(clip.graph, &self.nodes),
            clock: PlaybackClock::Loop, time: 0.0, overlays: Vec::new(), muted: Arc::default(),
            root_movement: false, weapon_ik: Vec::new(), hand_pose: None,
        };
        let primary = primary.or(self.held[0].as_ref().map(|held| &held.option));
        let secondary = secondary.or(self.held[1].as_ref().map(|held| &held.option));
        let mut layer = |id: ClipRef, mask: Option<bool>, center: Option<usize>| -> Result<(), String> {
            let overlay = clips.load(chain, id)?;
            let mut nodes = chain.node_map(id.graph, &self.nodes);
            if let Some(left) = mask {
                if let Some(author) = chain.graphs.get(usize::from(id.graph)) {
                    let keep: Vec<_> = (0..usize::from(overlay.nodes)).map(|node| author.left_arm.get(node).copied().unwrap_or_default() == left).collect();
                    nodes = Arc::new(nodes.masked(&keep));
                }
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
        for (index, (held, selection)) in self.held.iter().zip(selections).enumerate() {
            let (Some(held), Some(selection)) = (held, selection) else { continue };
            if held.option.option != selection.option {
                continue;
            }
            if rules.ik_markers_on_weapons {
                markers.extend(ik_markers(&held.markers, IkHolder::Weapon(index as u8 + 1), Some(&held.hold)));
            }
            if let Some(model) = &skeleton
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
}
