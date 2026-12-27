//! Unit definitions, kit inventory, and the child objects units hold.

use std::sync::Arc;

use blam_tags::{TagFileName, TagLoadError, TagStruct, game::GameId};
use blam_tags_definitions::runtime::TagReference;

use crate::animations::animation_pose_solver::{JointLimit, read_joint_limits};
use crate::animations::clip_poses::ObjectClips;
use crate::items::weapons::weapon_labels;
use crate::models::models::VariantRoll;
use crate::objects::object_definitions::{ObjectDefinition, ObjectRole};
use crate::objects::object_markers::{MarkerFallback, MarkerRule};
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectOrigin, ObjectType};
use crate::objects::object_rules::HandMarkerRule;
use crate::objects::placed_state::Life;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{LoadedTag, Tags};
use crate::units::units_halo1::weapon_class;
use crate::units::units_halo4::{WeaponHand, weapon_specific_markers};
use crate::units::vehicle_type_human_jeep::JeepEngine;

pub use super::unit_animation::UnitHolds;

#[derive(Debug, Clone)]
pub struct UnitDefinition {
    pub weapons: Vec<TagReference>,
    pub hand_markers: [String; 2],
    pub seats_label: String,
    pub shows_readied_weapon: bool,
    pub team: u16,
    pub shield_vitality: f32,
    pub body_vitality: f32,
    pub jeep: Option<JeepEngine>,
    pub limits: Arc<[JointLimit]>,
    preferred_grip: String,
    weapon_hands: Vec<WeaponHand>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Equippable {
    pub option: TagReference,
    pub kind: String,
    pub class: String,
    pub dual: bool,
    pub only_dual: bool,
}

impl UnitDefinition {
    pub fn read(object: &LoadedTag, model: Option<&TagStruct<'_>>, kind: ObjectType, game: GameId, tags: &Tags) -> Self {
        let root = object.root();
        let unit = root.holder_of("weapons").unwrap_or(root);
        let weapons = unit.elements("weapons").iter().filter_map(|row| reference(row, "weapon")).collect();
        let marker = |name| root.holder_of(name).map(|holder| holder.string_id(name).to_owned()).unwrap_or_default();
        let seats_label = unit.elements("seats").iter().find_map(|seat| {
            let label = seat.read_string_id("label").or_else(|| seat.read_string("label"))?;
            (!label.is_empty()).then_some(label)
        }).unwrap_or_default();
        let physics = model.and_then(|model| reference(model, "physics_model").or_else(|| reference(model, "physics model")));
        let limits = physics.as_ref().and_then(|tag| tags.noted(tags.tag(tag)))
            .map(|physics| read_joint_limits(&physics, Some(game))).unwrap_or_default();
        let collision = (game == GameId::HaloCe).then(|| {
            let collision = reference(&root.holder_of("collision model")?, "collision model")?;
            tags.noted(tags.tag(&collision))
        }).flatten();
        let contents = collision.as_ref().map(|tag| tag.root());
        let (body_vitality, shield_vitality) = vitality(contents.as_ref().or(model), game);
        Self {
            weapons,
            hand_markers: [marker("right_hand_node"), marker("left_hand_node")],
            seats_label,
            shows_readied_weapon: !unit.has_flag("flags", "doesn't show readied weapon"),
            team: unit.int("default team") as u16,
            shield_vitality,
            body_vitality,
            jeep: (kind == ObjectType::Vehicle).then(|| JeepEngine::read(object)).flatten(),
            limits: limits.into(),
            preferred_grip: marker("preferred_gun_node"),
            weapon_hands: weapon_specific_markers(&root),
        }
    }
}

fn vitality(model: Option<&TagStruct<'_>>, game: GameId) -> (f32, f32) {
    let Some(model) = model else { return (0.0, 0.0) };
    match game {
        GameId::HaloCe => (model.real("maximum body vitality"), model.real("maximum shield vitality")),
        GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst => {
            model.elements("new damage info").first().map_or((0.0, 0.0), |damage| {
                let read = |field| damage.holder_of(field).map_or(0.0, |holder| holder.real(field));
                (read("maximum vitality"), read("maximum shield vitality"))
            })
        }
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => {
            model.descend("damage info").map_or((0.0, 0.0), |damage| {
                let maximum = damage.real("maximum vitality");
                let sections = damage.elements("damage sections");
                let body = sections.first().map_or(0.0, |section| maximum * section.real("vitality percentage"));
                let shield = sections.iter().find(|section| !section.string_id("shield material name").is_empty())
                    .map_or(0.0, |section| maximum * section.real("vitality percentage"));
                (body, shield)
            })
        }
    }
}

fn reference(holder: &TagStruct<'_>, field: &str) -> Option<TagReference> {
    let at = holder.reference(field)?;
    Some(TagReference { group: Some(at.group), path: at.name.to_owned() })
}

impl RuntimeTag for Equippable {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let skim = cx.own_skim()?;
        let root = skim.root();
        let holder = root.holder_of("magazines").unwrap_or(root);
        let game = cx.game().ok_or_else(|| TagLoadError::NotUsable {
            file: cx.key().name.as_str().to_owned(),
            why: "the game's weapon format is unknown".into(),
        })?;
        let (kind, class) = weapon_labels(&holder, game);
        let only_dual = holder.has_flag("flags", "can only be dual wielded");
        let dual = only_dual || holder.has_flag("flags", "can be dual wielded");
        let file = cx.file_name();
        let option = TagReference { group: Some(file.group_tag), path: file.name.clone() };
        Ok(Self { option, kind, class, dual, only_dual })
    }

    fn heap_bytes(&self) -> usize {
        self.option.path.capacity() + self.kind.capacity() + self.class.capacity()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

struct KitEquippables(Arc<[Equippable]>);

impl RuntimeTag for KitEquippables {
    type Params = Vec<String>;
    const LAYER: u8 = layer::CHAIN;

    fn build(cx: &BuildContext<'_>, paths: &Vec<String>) -> Result<Self, TagLoadError> {
        let mut weapons = Vec::new();
        for path in paths {
            match cx.runtime::<Equippable>(("weapon", path.as_str()), &()) {
                Ok(weapon) => weapons.push((*weapon).clone()),
                Err(error @ (TagLoadError::Changed { .. } | TagLoadError::Cancelled)) => return Err(error),
                Err(error) => cx.note(error.to_string()),
            }
        }
        sort_equippables(&mut weapons);
        Ok(Self(weapons.into()))
    }

    fn heap_bytes(&self) -> usize {
        std::mem::size_of_val(self.0.as_ref()) + self.0.iter().map(Equippable::heap_bytes).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self.0 == old.0
    }
}

/// Cache the loose kit's sorted catalogue and its individual headers. The
/// file set is part of the key so adding or deleting a weapon updates the list.
pub fn kit_equippables(tags: &Tags) -> Arc<[Equippable]> {
    let backend = tags.kit().store().backend();
    let root = backend.root_directory_path();
    if !root.is_dir() || backend.tag_file_path(&TagFileName::new(u32::from_be_bytes(*b"weap"), "weapon", "weapon"))
        .is_none_or(|file| !file.starts_with(root))
    {
        return Arc::default();
    }
    let mut pending = vec![root.to_path_buf()];
    let mut files = Vec::new();
    while let Some(folder) = pending.pop() {
        if tags.is_cancelled() {
            return Arc::default();
        }
        let Ok(entries) = std::fs::read_dir(folder) else { continue };
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                pending.push(path);
            } else if kind.is_file() && path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("weapon"))
                && let Ok(relative) = path.strip_prefix(root)
            {
                files.push(relative.with_extension("").to_string_lossy().replace('/', "\\"));
            }
        }
    }
    files.sort_unstable();
    let Some(anchor) = files.first() else { return Arc::default() };
    tags.noted(tags.runtime::<KitEquippables>(("weapon", anchor.as_str()), &files))
        .map_or_else(Arc::default, |catalogue| Arc::clone(&catalogue.0))
}

pub(super) fn sort_equippables(weapons: &mut [Equippable]) {
    weapons.sort_by(|a, b| a.class.cmp(&b.class)
        .then_with(|| blam_tags::paths::name(&a.option.path).cmp(blam_tags::paths::name(&b.option.path)))
        .then_with(|| a.option.path.cmp(&b.option.path)));
}

pub fn arm_unit(objects: &mut LevelObjects, unit: ObjectIndex, weapons: [Option<&TagReference>; 2], tags: &Tags) {
    let Some(row) = objects.get(unit) else { return };
    // Placement's death path deletes inventory, but does not kill a variant's
    // turret (H2 0x9ECB30, Reach 0x1410BC270, H4 0x1411D4000).
    if row.placed.life != Life::Alive {
        return;
    }
    let Some(definition) = objects.definition_of(unit).cloned() else { return };
    let ObjectRole::Unit(unit_definition) = &definition.role else { return };
    let game = definition.game;
    let graph = (game == GameId::HaloCe).then(|| ObjectClips::new(tags).chain(&definition)).flatten();
    let at_origin = MarkerRule { empty: MarkerFallback::Origin, missing: MarkerFallback::Origin, most: 1 };
    for (hand, weapon) in weapons.into_iter().enumerate() {
        let Some(weapon) = weapon.filter(|tag| !tag.path.is_empty()) else { continue };
        if objects.iter().any(|(_, row)| row.parent == Some(unit) && row.origin == (ObjectOrigin::Held { hand: hand as u8 })) {
            continue;
        }
        let Some(held) = tags.noted(tags.runtime::<ObjectDefinition>(weapon, &())) else { continue };
        let ObjectRole::Weapon(weapon_definition) = &held.role else { continue };
        if !unit_definition.shows_readied_weapon && !weapon_definition.extension_of_parent {
            continue;
        }
        let (marker, grip) = if let Some(graph) = &graph {
            weapon_class(graph, &weapon_definition.label).map_or(("", ""), |class| (class.hand_marker.as_str(), class.grip_marker.as_str()))
        } else {
            let unit_marker = unit_definition.hand_markers[hand].as_str();
            let marker = match tags.rules().objects.weapon_hand_marker {
                HandMarkerRule::UnitHands => unit_marker,
                HandMarkerRule::WeaponThenUnit => unit_definition.weapon_hands.iter()
                    .find_map(|entry| entry.marker(&weapon_definition.class, &weapon_definition.label, hand)).unwrap_or(unit_marker),
            };
            // `object_get_markers_by_string_id` filters the reference by its
            // region choices (H2 0x867EB0, Reach 0x140D3B0E0, H4 0x140E39E10).
            let preferred = unit_definition.preferred_grip.as_str();
            let shown = !preferred.is_empty() && held.model.as_ref().is_some_and(|model| {
                let variant = held.variant(&held.default_variant);
                let permutations = model.region_permutations(variant, VariantRoll::Likeliest);
                let no_fallback = MarkerRule { empty: MarkerFallback::None, missing: MarkerFallback::None, most: 1 };
                !model.find(unit, preferred, &permutations, &no_fallback).is_empty()
            });
            (marker, if shown { preferred } else { weapon_definition.grip.as_str() })
        };
        if let Some(at) = objects.marker_at_rest(unit, marker, &at_origin) {
            objects.add_held(unit, hand as u8, weapon, &at, grip, tags);
        }
    }
}
