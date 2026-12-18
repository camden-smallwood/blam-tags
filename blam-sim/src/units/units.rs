//! A unit's weapons: what its animations let it hold, and a held weapon
//! attached at its hand (Ares `units/units.cpp`, `unit_add_weapon_to_inventory`
//! and the readied weapon's attachment).

use crate::animations::animation_ik::solve::descendants;
use crate::animations::animation_ik::weapon::{WeaponIk, weapon_ik};
use crate::models::models::LoadedRenderModel;
use crate::models::render_models::render_model_geometry;
use crate::objects::object_markers::{MarkerFrame, attach_point, attach_vector};
use crate::objects::objects::{AttachedObject, AttachedTags, ObjectReader, fold_attached};
use crate::models::models::object_variant;
use crate::tag_files::tag_fields::holder_of;
use crate::tag_files::tag_loader::TagLoader;
use crate::units::unit_animation::{
    AIM_OVERLAY, ANY, ARM_OFFSETS, Arm, DUAL, Equippable, GRIP, GraphEntry, GraphIk, IK_OVERLAYS, NO_IK_ACTIONS,
    PoseLayer, UNARMED, clips_without_ik, graph_entries, graph_ik, graph_overlays, string_id_in, unit_graph,
};
use blam_tags::TagFile;
use std::collections::BTreeSet;

/// What a Halo 2 unit can hold, and which clips what it holds leaves out.
#[derive(Debug, Clone, Default)]
pub struct UnitWeapons {
    /// The kit's weapons the unit can hold: none until listed, which the
    /// weapon picker asks for when first opened (`list_unit_weapons`), as
    /// listing reads every weapon in the kit.
    pub equippable: Option<Vec<Equippable>>,
    pub graph: Vec<GraphEntry>,
    pub ik: Vec<GraphIk>,
    /// Clips that set `disable weapon ik`.
    pub ik_off: BTreeSet<String>,
    /// Every overlay label in the graph.
    pub overlays: BTreeSet<String>,
    /// Filled once the clips are listed.
    pub hidden_clips: BTreeSet<usize>,
}

impl UnitWeapons {
    /// Whether the unit's animations hold weapons at all, so it has a picker.
    pub fn can_hold(&self) -> bool {
        !self.graph.is_empty()
    }

    /// The listed weapons, none before they are.
    fn listed(&self) -> &[Equippable] {
        self.equippable.as_deref().unwrap_or_default()
    }

    /// What the right hand can hold, or `None` until the weapons are listed.
    pub fn primaries(&self) -> Option<Vec<&WeaponOption>> {
        let listed = self.equippable.as_deref()?;
        let usable = listed.iter().filter(|weapon| !weapon.only_dual);
        Some(usable.map(|weapon| &weapon.option).collect())
    }

    /// What can go in the left hand, as `unit_get_weapon_pickup_options` has
    /// it: only with a primary that can pair, and only what can pair with it.
    pub fn secondaries(&self, primary: Option<&str>) -> Vec<&WeaponOption> {
        let held = self.find(primary);
        if !held.is_some_and(|held| held.dual) || !self.has_dual() {
            return Vec::new();
        }
        let usable = self.listed().iter().filter(|weapon| weapon.dual);
        usable.map(|weapon| &weapon.option).collect()
    }

    /// Whether the graph has anything for two weapons.
    fn has_dual(&self) -> bool {
        self.graph
            .iter()
            .any(|entry| entry.class == DUAL && entry.has_idle)
    }

    fn find(&self, path: Option<&str>) -> Option<&Equippable> {
        self.listed()
            .iter()
            .find(|weapon| Some(weapon.option.path.as_str()) == path)
    }

    /// `animation_weapon_ik_iterator_next`: each mode's entries for `class`,
    /// then for `any`, then the same under the `any` mode.
    pub fn ik_of(&self, mode: &str, class: &str) -> Vec<&GraphIk> {
        let mut walked = Vec::new();
        for (mode, class) in [(mode, class), (mode, ANY), (ANY, class), (ANY, ANY)] {
            walked.extend(
                self.ik
                    .iter()
                    .filter(|ik| ik.mode == mode && ik.class == class),
            );
        }
        walked
    }

    pub fn modes(&self) -> BTreeSet<&str> {
        self.graph.iter().map(|entry| entry.mode.as_str()).collect()
    }

    /// `unit_weapon_ik_allowed`, for a clip of `mode` played on its own.
    pub fn ik_runs_through(&self, clip: &str, mode: &str) -> bool {
        let name = clip.split('%').next().unwrap_or(clip);
        let last = name.rsplit(':').next().unwrap_or(name);
        let overlay = self.overlays.contains(last)
            && !last.starts_with(AIM_OVERLAY)
            && !IK_OVERLAYS.contains(&last);
        name.split(':').next() == Some(mode)
            && !self.ik_off.contains(name)
            && !NO_IK_ACTIONS.contains(&last)
            && !overlay
    }

    /// `sub_616470`'s search, `sub_54FDE0` over `animation_search_path_iterator`
    /// (`sub_675570`): the first of the graph's `mode:class:type` entries with
    /// a slot labelled `last`, trying `any` for the type, then the class, then
    /// both, then the same under the `any` mode, and skipping a step that asks
    /// for `any` again. Its clip, if the preview has it: one in another graph
    /// still ends the search.
    pub fn find_clip(
        &self,
        clips: &[&str],
        mode: &str,
        class: &str,
        kind: &str,
        last: &str,
    ) -> Option<String> {
        for step in 0..8u8 {
            let anything = |bit: u8, value: &str| step & bit != 0 && value == ANY;
            if anything(4, mode) || anything(2, class) || anything(1, kind) {
                continue;
            }
            let mode = if step & 4 != 0 { ANY } else { mode };
            let class = if step & 2 != 0 { ANY } else { class };
            let kind = if step & 1 != 0 { ANY } else { kind };
            let entry = self
                .graph
                .iter()
                .find(|entry| entry.mode == mode && entry.class == class && entry.kind == kind);
            if let Some((_, clip)) =
                entry.and_then(|entry| entry.slots.iter().find(|(label, _)| label == last))
            {
                return clip
                    .as_deref()
                    .filter(|clip| clips.contains(clip))
                    .map(str::to_owned);
            }
        }
        None
    }

    /// The overlays `unit_animation_cache_overlays` leaves running over `clip`.
    /// One weapon's `grip` reaches the whole body while weapon IK blends in, and
    /// stops short of the left arm when it does not; two weapons each lay
    /// `arm_offsets`, then `grip`, on their own side.
    pub fn pose_layers(
        &self,
        clips: &[&str],
        clip: &str,
        primary: Option<&str>,
        secondary: Option<&str>,
    ) -> Vec<PoseLayer> {
        let name = clip.split('%').next().unwrap_or(clip);
        let mode = name.split(':').next().unwrap_or(name);
        let layer = |class: &str, kind: &str, last: &str, arm| {
            let clip = self.find_clip(clips, mode, class, kind, last)?;
            Some(PoseLayer { clip, arm })
        };
        match (self.find(primary), self.find(secondary)) {
            (Some(first), Some(second)) => {
                let right = (first.kind.as_str(), Arm::NotLeft);
                let left = (second.kind.as_str(), Arm::Left);
                [
                    (ARM_OFFSETS, right),
                    (ARM_OFFSETS, left),
                    (GRIP, right),
                    (GRIP, left),
                ]
                .into_iter()
                .filter_map(|(last, (kind, arm))| layer(DUAL, kind, last, Some(arm)))
                .collect()
            }
            (Some(held), None) => {
                let arm = (!self.ik_runs_through(clip, mode)).then_some(Arm::NotLeft);
                layer(&held.option.class, &held.kind, GRIP, arm)
                    .into_iter()
                    .collect()
            }
            _ => Vec::new(),
        }
    }

    /// The class and types `unit_animation_set_weapon` puts the unit in.
    pub fn held(
        &self,
        primary: Option<&str>,
        secondary: Option<&str>,
    ) -> (String, Vec<String>) {
        let (first, second) = (self.find(primary), self.find(secondary));
        match (first, second) {
            (Some(first), Some(second)) => (
                DUAL.to_owned(),
                vec![first.kind.clone(), second.kind.clone()],
            ),
            (Some(first), None) => (first.option.class.clone(), vec![first.kind.clone()]),
            _ => (UNARMED.to_owned(), Vec::new()),
        }
    }

    /// Clips of what is not held. A name leaves `any` out, as `combat:rifle:idle`
    /// beside `combat:rifle:pr:idle`, so its words are read against the graph.
    /// A mode with no clips for this class keeps all of its own, and what is
    /// under `any` is for anything, as the game's search falls through to it.
    /// With nothing held every clip stays.
    pub fn hidden(&self, clips: &[&str], class: &str, kinds: &[String]) -> BTreeSet<usize> {
        if class == UNARMED {
            return BTreeSet::new();
        }
        let in_graph = |mode: &str, class: &str| {
            self.graph
                .iter()
                .any(|entry| entry.mode == mode && entry.class == class)
        };
        let is_kind = |mode: &str, class: &str, kind: &str| {
            self.graph
                .iter()
                .any(|entry| entry.mode == mode && entry.class == class && entry.kind == kind)
        };
        let has_clips = |mode: &str| {
            let prefix = format!("{mode}:{class}:");
            clips.iter().any(|clip| clip.starts_with(&prefix))
        };
        // What the held weapon's own slots point at is its, by any name.
        let slotted: BTreeSet<&str> = self
            .graph
            .iter()
            .filter(|entry| entry.class == class && kinds.contains(&entry.kind))
            .flat_map(|entry| entry.slots.iter().filter_map(|(_, clip)| clip.as_deref()))
            .collect();
        let mut hidden = BTreeSet::new();
        for (index, clip) in clips.iter().enumerate() {
            if slotted.contains(clip) {
                continue;
            }
            let words: Vec<_> = clip.split(':').collect();
            let [mode, clip_class, rest @ ..] = words.as_slice() else {
                continue;
            };
            if !in_graph(mode, clip_class) || !has_clips(mode) {
                continue;
            }
            let of_kind = match rest {
                [kind, _, ..] if is_kind(mode, clip_class, kind) => Some(*kind),
                _ => None,
            };
            let held =
                of_kind.is_none_or(|kind| kind == ANY || kinds.iter().any(|held| held == kind));
            if (*clip_class != class && *clip_class != ANY) || !held {
                hidden.insert(index);
            }
        }
        hidden
    }
}

/// What a unit's animations let it hold, with the weapons `known` lists:
/// `known` is an earlier load's list, or none, which leaves the weapons to
/// `list_unit_weapons`.
pub fn unit_weapons(
    reader: &TagLoader,
    unit: &TagFile,
    known: Option<&[Equippable]>,
) -> UnitWeapons {
    let Some(tag) = unit_graph(reader, unit) else {
        return UnitWeapons::default();
    };
    let graph = graph_entries(&tag);
    UnitWeapons {
        equippable: known.map(<[_]>::to_vec),
        graph,
        ik: graph_ik(&tag),
        ik_off: clips_without_ik(&tag),
        overlays: graph_overlays(&tag),
        hidden_clips: BTreeSet::new(),
    }
}

/// One row of a weapon dropdown.
#[derive(Debug, Clone, PartialEq)]
pub struct WeaponOption {
    pub path: String,
    pub name: String,
    /// The class its row sits under.
    pub class: String,
}

/// The two markers `sub_88D990` hangs a readied weapon by, Halo 2 on: the
/// unit's hand marker (`rules`' own first, Halo 4's `weapon specific
/// markers`, else its `right_hand_node` / `left_hand_node`) and the
/// weapon's grip (the unit's `preferred_gun_node` when the weapon shows a
/// marker of that name, else the weapon's `handle node`).
///
/// `weapon_markers` are the names of the markers the weapon's model
/// variant shows ([`variant_marker_names`]): the game asks
/// `object_get_local_markers_by_string_id(weapon, preferred_gun_node)`
/// (Ares `unit_show_weapon_from_inventory`, `units.cpp:6528`), which looks
/// only among the markers of the weapon's current region permutations
/// (`internal_object_get_markers_by_string_id` → `render_model_get_markers_by_group_index`,
/// Ares `objects.cpp:2911`, `render_models.cpp:184`: a marker of a region
/// counts only under the permutation the object draws there). Every title
/// from Halo 2 on filters so: Halo 2 `halo2_tag_test`
/// `object_get_markers_by_string_id` `0x867EB0` → `0x6348A0` →
/// `render_model_get_markers_by_group_index` `0x6344B0`; Reach
/// `reach_tag_test` `0x140D3B0E0` → `0x1405C57F0` → `0x1405C5490`; Halo 4
/// `halo4_tag_test` `0x140E39E10` → `0x140594CD0` → `0x1405948E0`; H2AMP
/// `halo2a_tag_test` `0x140E38EC0` → `0x140591960` → `0x140591570` (each
/// passes the object's region permutations and keeps a marker whose region
/// is `0xFF` or whose permutation is its region's; [`unit_hand_markers`]
/// for the unit's side).
/// [`attach_weapon`] draws the weapon there; the sound plan mounts a held
/// weapon's sound owner there (`sound::sound_scene`, held weapons), both
/// with the same marker set.
pub fn readied_weapon_markers(
    rules: &crate::game::game_rules::LoadRules,
    unit: &TagFile,
    weapon: &TagFile,
    left_hand: bool,
    weapon_markers: &[&str],
) -> (String, String) {
    let own_hand = rules
        .weapon_hand_marker
        .and_then(|marker| marker(unit, weapon, left_hand));
    let hand = own_hand.unwrap_or_else(|| {
        string_id_in(
            unit,
            if left_hand {
                "left_hand_node"
            } else {
                "right_hand_node"
            },
        )
    });
    let preferred = string_id_in(unit, "preferred_gun_node");
    let shown = weapon_markers
        .iter()
        .any(|name| name.eq_ignore_ascii_case(&preferred));
    let grip = if !preferred.is_empty() && shown {
        preferred
    } else {
        string_id_in(weapon, "handle node")
    };
    (hand, grip)
}

/// The markers of `model` its variant `variant` (`None`: the base) shows,
/// in storage order, as the game finds an object's markers: a marker of no
/// single region and permutation always; any other only when its region
/// draws that permutation (`render_model_get_markers_by_group_index`, Ares
/// `render_models.cpp:184`: `region_permutation_indices[marker->region_index]
/// == marker->permutation_index`), the region's permutation chosen as the
/// drawing chooses it ([`crate::models::models::region_choice`]). A region
/// with no mesh in any permutation still has its permutation for markers
/// (the game's permutation index does not depend on geometry), though the
/// drawing leaves it out.
pub fn variant_markers<'m>(
    model: &'m LoadedRenderModel,
    variant: Option<&crate::models::models::ModelVariant>,
) -> Vec<&'m crate::models::render_model_markers::RenderModelPreviewMarker> {
    let drawn = |region: &str, permutation: &str| {
        let Some(found) = model.regions.iter().find(|r| r.name == region) else {
            return false;
        };
        let (enabled, chosen) = crate::models::models::region_choice(model, variant, found);
        let named = variant.is_some_and(|v| v.regions.contains_key(region));
        let hidden = variant.is_some_and(|v| v.hidden_regions.contains(region));
        let meshless = model.instances.empty_regions.contains(&found.name)
            && !named
            && !hidden
            && !found.permutations.is_empty();
        (enabled || meshless) && chosen == permutation
    };
    model
        .markers
        .iter()
        .filter(|marker| {
            marker
                .only_under
                .as_ref()
                .is_none_or(|(region, permutation)| drawn(region.as_str(), permutation.as_str()))
        })
        .collect()
}

/// The names of `markers`, for [`readied_weapon_markers`]'s
/// `weapon_markers`.
pub fn variant_marker_names<'m>(
    markers: impl IntoIterator<Item = &'m crate::models::render_model_markers::RenderModelPreviewMarker>,
) -> Vec<&'m str> {
    markers.into_iter().map(|marker| marker.name.as_str()).collect()
}

/// The unit's markers its hand marker is found among when a readied weapon
/// attaches: those its model variant shows ([`variant_markers`]), the
/// variant the unit is made as ([`object_variant`] of `variant`, the
/// placement's or the preview's selection by the shared rule
/// [`crate::models::models::choose_variant_index`]: `""` its `default model
/// variant`, else its model's first). The sound plan finds a held weapon's
/// hand among the same variant's markers
/// (`sound_scene::held_weapon_hand_markers`), so the two agree for a
/// non-default variant. The attach looks the
/// parent marker up with `internal_object_get_markers_by_string_id` (Ares
/// `objects.cpp:2911`, called from `object_attach_to_marker` at
/// `objects.cpp:3029` for the parent and the child alike), which passes the
/// object's region permutations to `render_model_get_markers_by_group_index`
/// (`render_models.cpp:184`); the same in Halo 2 (`halo2_tag_test`
/// `object_get_markers_by_string_id` `0x867EB0` → `0x6348A0` →
/// `render_model_get_markers_by_group_index` `0x6344B0`), Reach
/// (`reach_tag_test` `0x140D3B0E0` → `0x1405C57F0` → `0x1405C5490`), Halo
/// 4 (`halo4_tag_test` `0x140E39E10` → `0x140594CD0` → `0x1405948E0`) and
/// H2AMP (`halo2a_tag_test` `0x140E38EC0` → `0x140591960` →
/// `0x140591570`), each `region_permutation_indices[marker region] ==
/// marker permutation` for a marker with a region (`0xFF`: none, always
/// found). A unit whose model will not read keeps every marker (an object
/// with no region information passes no permutations: H4 `0x140E39E10`).
fn unit_hand_markers(
    loader: &TagLoader,
    unit: &TagFile,
    variant: &str,
    preview: &LoadedRenderModel,
) -> Vec<crate::models::render_model_markers::RenderModelPreviewMarker> {
    let model = holder_of(unit.root(), "model")
        .and_then(|holder| holder.read_tag_ref_path("model"))
        .and_then(|model| loader.load(&model, "model", *b"hlmt").ok());
    match model {
        Some(model) => {
            let variant = object_variant(unit, &model, variant, loader.game());
            variant_markers(preview, variant.as_ref()).into_iter().cloned().collect()
        }
        None => preview.markers.clone(),
    }
}

/// `sub_88D990`, attaching a readied weapon: the unit's hand, to the unit's
/// preferred gun marker if the weapon has one, or else its handle node
/// ([`readied_weapon_markers`]). `unit_variant` is the model variant the
/// unit is made as, by name (`""`: its default), whose regions decide which
/// of its markers the hand is found among ([`unit_hand_markers`]).
#[allow(clippy::too_many_arguments)]
pub fn attach_weapon<R: ObjectReader + ?Sized>(
    reader: &R,
    unit: &TagFile,
    unit_variant: &str,
    path: &str,
    left_hand: bool,
    owner: u8,
    ik: Option<&UnitWeapons>,
    preview: &mut LoadedRenderModel,
) -> Option<AttachedObject> {
    let loader: &TagLoader = reader.borrow();
    let weapon = loader.load(path, "weapon", *b"weap").ok()?;
    let model = holder_of(weapon.root(), "model")?.read_tag_ref_path("model")?;
    let model = loader.load(&model, "model", *b"hlmt").ok()?;
    let render = model.root().read_tag_ref_path("render model")?;
    let render = loader.load(&render, "render_model", *b"mode").ok()?;
    let attached = render_model_geometry(&render, loader.game()).ok()?;
    let rules = reader.load_rules();
    // Its default variant (`object_variant(.., "")`), whose regions decide
    // which of its markers the game finds ([`readied_weapon_markers`]).
    let chosen = object_variant(&weapon, &model, "", loader.game());
    let shown: Vec<_> = variant_markers(&attached, chosen.as_ref())
        .into_iter()
        .cloned()
        .collect();
    let (hand, grip) = readied_weapon_markers(
        rules,
        unit,
        &weapon,
        left_hand,
        &variant_marker_names(&shown),
    );
    // The hand among the markers the unit's own variant shows: the attach
    // reads the parent marker through the same region filter as the child's
    // ([`unit_hand_markers`]).
    let unit_shown = unit_hand_markers(loader, unit, unit_variant, preview);
    let parent = MarkerFrame::find(&unit_shown, &hand);
    // The grip among the same markers (`object_attach_to_marker_immediate`
    // reads the child marker through the same region filter, Ares
    // `objects.cpp`).
    let child = MarkerFrame::find(&shown, &grip);
    if rules.ik_markers_on_weapons {
        let place = |frame: &MarkerFrame| {
            (
                frame.axes.map(|axis| attach_vector(&parent, &child, axis)),
                attach_point(&parent, &child, frame.position),
            )
        };
        let holder = crate::animations::animation_ik::solve::IkHolder::Weapon(owner);
        let node = Some(parent.node.max(0) as usize);
        preview
            .gen3
            .ik_markers
            .extend(crate::animations::animation_ik::solve::ik_markers(
                &attached.markers, holder, place, node,
            ));
    }
    if let Some(weapons) = ik {
        let class = string_id_in(&weapon, "weapon class");
        for mode in weapons.modes() {
            let mut points: Vec<WeaponIk> = Vec::new();
            for entry in weapons.ik_of(mode, &class) {
                let Some(mut point) = weapon_ik(
                    (&preview.markers, &preview.nodes),
                    &attached.markers,
                    mode,
                    parent,
                    child,
                    &entry.marker,
                    &entry.attach_to,
                ) else {
                    continue;
                };
                // `unit_apply_ik_points` solves a node once.
                if points.iter().all(|other| other.hand() != point.hand()) {
                    point.carried = descendants(&preview.nodes, point.hand());
                    points.push(point);
                }
            }
            preview.weapon_ik.extend(points);
        }
    }
    let variant = chosen.map(|variant| variant.name).unwrap_or_default();
    let tags = AttachedTags {
        object: &weapon,
        model: &model,
        variant: &variant,
        name: blam_tags::paths::name(path),
    };
    fold_attached(reader, tags, attached, parent, child, owner, preview)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::models::ModelVariant;
    use crate::models::render_model_markers::{RenderModelPreviewMarker, RenderModelPreviewRegion};
    use std::collections::{HashMap, HashSet};

    fn marker(name: &str, only_under: Option<(&str, &str)>) -> RenderModelPreviewMarker {
        RenderModelPreviewMarker {
            name: name.to_owned(),
            only_under: only_under.map(|(r, p)| (r.to_owned(), p.to_owned())),
            ..RenderModelPreviewMarker::default()
        }
    }

    /// A weapon with a `body` region (`base`, `scoped`), a hidden-able
    /// `stock` region and a meshless `grips` region (markers only).
    fn weapon_model() -> LoadedRenderModel {
        let region = |name: &str, permutations: &[&str]| RenderModelPreviewRegion {
            name: name.to_owned(),
            permutations: permutations.iter().map(|p| (*p).to_owned()).collect(),
        };
        let mut model = LoadedRenderModel {
            regions: vec![region("body", &["base", "scoped"]), region("stock", &["base"]), region("grips", &["base"])],
            markers: vec![
                marker("primary_trigger", None),
                marker("left_hand", Some(("body", "base"))),
                marker("scope_grip", Some(("body", "scoped"))),
                marker("stock_grip", Some(("stock", "base"))),
                marker("grip_only", Some(("grips", "base"))),
            ],
            ..LoadedRenderModel::default()
        };
        model.instances.empty_regions.insert("grips".to_owned());
        model
    }

    fn names(model: &LoadedRenderModel, variant: Option<&ModelVariant>) -> Vec<String> {
        variant_marker_names(variant_markers(model, variant)).into_iter().map(str::to_owned).collect()
    }

    /// `render_model_get_markers_by_group_index` (Ares
    /// `render_models.cpp:184`): a marker of a region counts only under the
    /// permutation its object draws there; one of no region always counts;
    /// a meshless region still has its permutation for markers.
    #[test]
    fn a_weapons_markers_are_the_ones_its_variant_shows() {
        let model = weapon_model();
        assert_eq!(names(&model, None), ["primary_trigger", "left_hand", "stock_grip", "grip_only"], "the base: each region's first permutation");
        let scoped = ModelVariant {
            name: "scoped".to_owned(),
            regions: HashMap::from([("body".to_owned(), "scoped".to_owned())]),
            hidden_regions: HashSet::from(["stock".to_owned()]),
            muted_nodes: Vec::new(),
        };
        assert_eq!(names(&model, Some(&scoped)), ["primary_trigger", "scope_grip", "grip_only"], "the variant's permutation; its hidden region shows none");
        let unknown = ModelVariant {
            name: "odd".to_owned(),
            regions: HashMap::from([("body".to_owned(), "missing".to_owned())]),
            hidden_regions: HashSet::new(),
            muted_nodes: Vec::new(),
        };
        assert!(!names(&model, Some(&unknown)).iter().any(|n| n == "left_hand" || n == "scope_grip"), "a permutation the model lacks draws none");
    }

    /// The unit's hand marker is found among the markers its own variant
    /// shows, not among all of the model's (`object_attach_to_marker` reads
    /// the parent through `internal_object_get_markers_by_string_id`, Ares
    /// `objects.cpp:3029` / `2911`; Halo 2 `0x867EB0`, Reach `0x140D3B0E0`,
    /// Halo 4 `0x140E39E10`, H2AMP `0x140E38EC0`): two `right_hand` markers
    /// under the `arms` region's two permutations give the drawn one's frame.
    #[test]
    fn the_units_hand_marker_is_its_variants() {
        let region = |name: &str, permutations: &[&str]| RenderModelPreviewRegion {
            name: name.to_owned(),
            permutations: permutations.iter().map(|p| (*p).to_owned()).collect(),
        };
        let at = |name: &str, under: (&str, &str), x: f32| RenderModelPreviewMarker { position: [x, 0.0, 0.0], ..marker(name, Some(under)) };
        let unit = LoadedRenderModel {
            regions: vec![region("arms", &["base", "armored"])],
            markers: vec![at("right_hand", ("arms", "base"), 1.0), at("right_hand", ("arms", "armored"), 2.0)],
            ..LoadedRenderModel::default()
        };
        let armored = ModelVariant {
            name: "armored".to_owned(),
            regions: HashMap::from([("arms".to_owned(), "armored".to_owned())]),
            hidden_regions: HashSet::new(),
            muted_nodes: Vec::new(),
        };
        let shown: Vec<_> = variant_markers(&unit, Some(&armored)).into_iter().cloned().collect();
        assert_eq!(MarkerFrame::find(&shown, "right_hand").position, [2.0, 0.0, 0.0], "the armored arms' hand");
        assert_eq!(MarkerFrame::find(&unit.markers, "right_hand").position, [1.0, 0.0, 0.0], "all markers would give the first");
        let base: Vec<_> = variant_markers(&unit, None).into_iter().cloned().collect();
        assert_eq!(MarkerFrame::find(&base, "right_hand").position, [1.0, 0.0, 0.0], "the base variant's hand");
    }

    /// The drawing finds a held weapon's hand among the markers of the
    /// variant the unit is made as (`attach_unit_weapons`' `variant`), by
    /// the shared rule (`object_variant` → `choose_variant_index`), the
    /// variant and rule the sound plan uses (`sound_scene`
    /// `held_weapon_hand_markers`): for every variant of the Halo 3 Master
    /// Chief's model, [`unit_hand_markers`] is that variant's shown markers;
    /// `""` is the default's; an unknown name is the base on Halo 3 (no
    /// variant: every region at its first permutation).
    #[test]
    #[ignore = "reads the Halo 3 editing kit (BLAM_TEST_H3EK)"]
    fn kit_halo3_unit_hand_markers_follow_the_chosen_variant() {
        use crate::tag_files::test_kits::{kit_loader, kit_source};
        let Some(source) = kit_source(blam_tags::game::GameId::Halo3) else { return };
        let loader = kit_loader(&source);
        let path = "objects\\characters\\masterchief\\masterchief";
        let Ok(unit) = loader.load(path, "biped", *b"bipd") else {
            eprintln!("skip: {path} is not in the Halo 3 kit");
            return;
        };
        let model_path = holder_of(unit.root(), "model").and_then(|holder| holder.read_tag_ref_path("model")).expect("the biped names a model");
        let model = loader.load(&model_path, "model", *b"hlmt").expect("its model reads");
        let render_path = model.root().read_tag_ref_path("render model").expect("its model names a render model");
        let render = loader.load(&render_path, "render_model", *b"mode").expect("its render model reads");
        let preview = render_model_geometry(&render, loader.game()).expect("its geometry reads");
        let names = |markers: Vec<crate::models::render_model_markers::RenderModelPreviewMarker>| markers.into_iter().map(|m| (m.name, m.position)).collect::<Vec<_>>();
        let shown = |variant: Option<&ModelVariant>| names(variant_markers(&preview, variant).into_iter().cloned().collect());
        let variants = crate::models::models::read_model_variants(&model);
        assert!(!variants.is_empty(), "the Master Chief's model has variants");
        for variant in &variants {
            let chosen = object_variant(&unit, &model, &variant.name, loader.game());
            assert_eq!(chosen.as_ref().map(|v| v.name.as_str()), Some(variant.name.as_str()));
            assert_eq!(names(unit_hand_markers(&loader, &unit, &variant.name, &preview)), shown(chosen.as_ref()), "variant `{}`", variant.name);
        }
        let default = object_variant(&unit, &model, "", loader.game());
        assert_eq!(names(unit_hand_markers(&loader, &unit, "", &preview)), shown(default.as_ref()), "no name: its default");
        assert_eq!(names(unit_hand_markers(&loader, &unit, "no such variant", &preview)), shown(None), "Halo 3: an unknown name is the base");
    }
}
