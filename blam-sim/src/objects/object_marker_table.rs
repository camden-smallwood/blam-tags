//! A level object's model markers in the default pose, by name, as the
//! game finds them for an object at rest: Halo CE's gbxmodel markers under
//! the region permutations the placement's `desired permutation` draws
//! (`object_get_marker_by_name`: the lowest region, then permutation, then
//! node first), Halo 2 on the render model's marker groups under the
//! regions the object's model variant draws
//! ([`Halo3ObjectModel::region_permutations`], the first eligible marker of
//! a group in storage order: `render_model_get_markers_by_group_index`).
//!
//! The frames are in the object's own space; [`ObjectMarkerTable::world`]
//! composes them with the placement's transform. The sound plan's owners
//! carry the object-space frames (`sound_scene.rs`), the sound world
//! composes them with each owner's transform every update (a moved owner
//! moves its markers: ce-moving-marker.md #2), and a host that poses an
//! object sends posed markers instead. Both read through here, so a
//! scenario host and the plan agree on every marker (Baboon
//! `docs/preview-audio-research/composed-owners.md`, audit group 0 #9: "CE
//! markers must be looked up inside gbxmodel region permutations").
//!
//! Halo 2 on, the table also keeps each object's node zero in the default
//! pose ([`ObjectMarkerTable::node_zero_local`]): where Halo 2, Halo 3 and
//! ODST put a sound whose named marker cannot supply a transform
//! (family-lifetimes.md, "Native results": H2 "the marker routine filled the
//! node-zero matrix. The sound caller consumed its position even though the
//! named lookup returned no match"; H3 "supplied node zero from the
//! object's node array"; ODST "as in H3"). The sound world reads it from
//! `OwnerPose::node_zero` for those three titles only.

use std::collections::{HashMap, HashSet};

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{affine_inverse, compose, frame};
use blam_tags::RenderModel;
use blam_tags_definitions::runtime::TagReference;

use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::models::render_models::{node_world_transforms, transform_marker_axes, transform_marker_position};
use crate::objects::object_definitions::{Halo3ObjectDefinition, Halo3ObjectModel, ModelMarker, halo3_object_definition};
use crate::objects::object_definitions_halo1::ce_region_permutation;
use crate::objects::object_placement::placement_transform;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;
use crate::tag_files::tag_fields::object_reference;

/// Markers by name, the first of each name, as 3×4 frames (rows: forward,
/// left, up, then the position).
pub type MarkerFrames = Vec<(String, [f32; 12])>;

/// One gbxmodel marker instance.
#[derive(Debug, Clone, PartialEq)]
pub struct CeModelMarker {
    pub name: String,
    /// The region and permutation whose `markers` block holds it (a
    /// gbxmodel keeps every marker under one).
    pub region: Option<usize>,
    pub permutation: Option<usize>,
    pub node: i16,
    /// Object space, the default pose.
    pub frame: [f32; 12],
}

/// A Halo CE gbxmodel's markers and its regions' permutation names.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CeModelMarkers {
    /// Each region's permutation names, in region order.
    pub regions: Vec<Vec<String>>,
    pub markers: Vec<CeModelMarker>,
    /// Node zero's frame in object space at the default pose (3×4), the
    /// frame the object's `bounding offset` is in (`haloce_mcc_tag_test`
    /// `object_compute_node_matrices`); `None` for a model without nodes.
    pub node_zero: Option<[f32; 12]>,
}

impl CeModelMarkers {
    /// A gbxmodel's markers at its nodes' default pose.
    pub fn of_model(model: &RenderModel) -> Self {
        let nodes = node_world_transforms(&model.nodes);
        let markers = model
            .marker_groups
            .iter()
            .flat_map(|group| {
                let nodes = &nodes;
                group.markers.iter().map(move |m| CeModelMarker {
                    name: group.name.clone(),
                    region: usize::try_from(m.region_index).ok(),
                    permutation: usize::try_from(m.permutation_index).ok(),
                    node: m.node_index,
                    frame: frame(transform_marker_axes(m, nodes), transform_marker_position(m, nodes), 1.0),
                })
            })
            .collect();
        let node_zero = nodes.first().map(|(rotation, at)| {
            let axis = |i: f32, j: f32, k: f32| {
                let v = *rotation * blam_tags::math::RealVector3d { i, j, k };
                [v.i, v.j, v.k]
            };
            frame([axis(1.0, 0.0, 0.0), axis(0.0, 1.0, 0.0), axis(0.0, 0.0, 1.0)], [at.x, at.y, at.z], 1.0)
        });
        Self { regions: model.regions.iter().map(|r| r.permutations.iter().map(|p| p.name.clone()).collect()).collect(), markers, node_zero }
    }

    /// The gbxmodel `definition` (a Halo CE object tag) names: `Ok(None)`
    /// when it names none (nothing to look a marker up in).
    pub fn read(tags: &BackendTags, definition: &TagFile) -> Result<Option<Self>, String> {
        let Some(path) = object_reference(definition, "model").map(|p| p.trim().to_owned()).filter(|p| !p.is_empty()) else {
            return Ok(None);
        };
        let path = match path.rsplit_once('.') {
            Some((stem, ext)) if ext.eq_ignore_ascii_case("gbxmodel") => stem.to_owned(),
            _ => path,
        };
        let tag = tags.read_tag_shared("gbxmodel", &path).map_err(|e| format!("gbxmodel {path}: {e}"))?;
        let model = RenderModel::from_tag(&tag).map_err(|e| format!("gbxmodel {path}: {e}"))?;
        Ok(Some(Self::of_model(&model)))
    }

    /// The permutation each region draws for `variant` (a placement's
    /// `desired permutation`: [`ce_region_permutation`]).
    pub fn drawn(&self, variant: Option<i32>) -> Vec<Option<usize>> {
        self.regions.iter().map(|names| ce_region_permutation(names, variant).and_then(|chosen| names.iter().position(|n| n == chosen))).collect()
    }

    /// The first marker of each name under `variant`'s permutations, as
    /// `object_get_marker_by_name` walks them (`CeObjectMarkers::of_markers`:
    /// region, then permutation, then node; a marker of no region always
    /// counts), in first-name order.
    pub fn markers(&self, variant: Option<i32>) -> MarkerFrames {
        let drawn = self.drawn(variant);
        let shown = |m: &CeModelMarker| match m.region {
            Some(region) => drawn.get(region).copied().flatten().is_some_and(|p| m.permutation.is_none_or(|q| q == p)),
            None => true,
        };
        let rank = |m: &CeModelMarker| (m.region.unwrap_or(0), m.permutation.unwrap_or(0), m.node);
        // A marker's name, frame and rank.
        type Ranked = (String, [f32; 12], (usize, usize, i16));
        let mut out: Vec<Ranked> = Vec::new();
        for m in self.markers.iter().filter(|m| shown(m)) {
            match out.iter_mut().find(|(n, ..)| n.eq_ignore_ascii_case(&m.name)) {
                Some(best) if rank(m) < best.2 => {
                    best.1 = m.frame;
                    best.2 = rank(m);
                }
                Some(_) => {}
                None => out.push((m.name.clone(), m.frame, rank(m))),
            }
        }
        out.into_iter().map(|(n, f, _)| (n, f)).collect()
    }
}

/// A Halo CE placement's `desired permutation` (its `variant`, a number).
pub fn ce_variant(variant: &str) -> Option<i32> {
    variant.trim().parse().ok()
}

/// The first eligible marker of each group of `model` under the regions
/// `variant` draws (Halo 2 on; storage order, as the one-marker query takes
/// it: child-lifetime.md).
pub fn model_markers(definition: &Halo3ObjectDefinition, model: &Halo3ObjectModel, variant: &str) -> MarkerFrames {
    eligible_model_markers(definition, model, variant).map(|(_, marker)| (marker.group.clone(), marker.frame)).collect()
}

/// Includes the flattened render-model marker index for callers that need
/// the node the marker is attached to.
pub(crate) fn eligible_model_markers<'a>(
    definition: &Halo3ObjectDefinition,
    model: &'a Halo3ObjectModel,
    variant: &str,
) -> impl Iterator<Item = (usize, &'a ModelMarker)> {
    let permutations = model.region_permutations(definition.variant(variant));
    let mut groups = HashSet::new();
    model.markers.iter().enumerate().filter(move |(_, m)| {
        let drawn = match (m.region, m.permutation) {
            (Some(region), permutation) => {
                let drawn = permutations.get(usize::from(region)).copied().flatten();
                drawn.is_some() && (permutation.is_none() || drawn == permutation)
            }
            (None, _) => true,
        };
        drawn && groups.insert(m.group.to_ascii_lowercase())
    })
}

/// Node zero's frame in object space at the default pose (3×4, rows:
/// forward, left, up, then the position), from a render model's skeleton:
/// the inverse of node zero's inverse bind. `skeleton_nodes` builds that
/// inverse bind from `node_world_transforms`, the same node matrices the
/// markers above are composed with, so node zero and the markers agree.
/// `None` for a model without nodes.
pub fn node_zero_frame(nodes: &[RenderModelPreviewNode]) -> Option<[f32; 12]> {
    let r = nodes.first()?.inverse_bind;
    // Rows of the affine matrix to its columns (the frame's axes).
    let columns = [r[0][0], r[1][0], r[2][0], r[0][1], r[1][1], r[2][1], r[0][2], r[1][2], r[2][2], r[0][3], r[1][3], r[2][3]];
    Some(affine_inverse(&columns))
}

/// One definition's markers, read once: what [`DefinitionMarkers::markers`]
/// answers from for any variant.
#[derive(Clone)]
pub enum DefinitionMarkers {
    /// Halo CE: the gbxmodel's (none without one).
    Ce(Option<CeModelMarkers>),
    /// Halo 2 on: the definition (its model variants) and its render
    /// model (none without one).
    Model { definition: Box<Halo3ObjectDefinition>, model: Option<Halo3ObjectModel> },
}

impl DefinitionMarkers {
    /// `reference`'s markers for `game`; read failures land in `notes`.
    /// `None` when the definition itself would not read.
    pub fn read(tags: &BackendTags, game: GameId, reference: &TagReference, notes: &mut Vec<String>) -> Option<Self> {
        if reference.path.trim().is_empty() {
            return None;
        }
        if game == GameId::HaloCe {
            let tag = match tags.read_reference(reference) {
                Ok(tag) => tag,
                Err(error) => {
                    notes.push(format!("{}: {error}", reference.path));
                    return None;
                }
            };
            return Some(Self::Ce(CeModelMarkers::read(tags, &tag).unwrap_or_else(|why| {
                notes.push(why);
                None
            })));
        }
        let (definition, model) = halo3_object_definition(tags, reference, notes)?;
        Some(Self::Model { definition: Box::new(definition), model })
    }

    /// Whether a model was read: its markers are all there are, so a name
    /// it lacks is truly absent.
    pub fn known(&self) -> bool {
        match self {
            Self::Ce(model) => model.is_some(),
            Self::Model { model, .. } => model.is_some(),
        }
    }

    /// The first marker of each name under `variant` (Halo CE: the
    /// `desired permutation` number as text; later games: the variant name).
    pub fn markers(&self, variant: &str) -> MarkerFrames {
        match self {
            Self::Ce(model) => model.as_ref().map(|m| m.markers(ce_variant(variant))).unwrap_or_default(),
            Self::Model { definition, model } => model.as_ref().map(|m| model_markers(definition, m, variant)).unwrap_or_default(),
        }
    }

    /// The object's node zero in its own space at the default pose (Halo 2
    /// on: [`node_zero_frame`] of its render model); `None` without a
    /// model, and for Halo CE, whose named-marker miss allocates nothing
    /// (family-lifetimes.md: "A nonempty name that missed prevented
    /// allocation"), so no title reads it there.
    pub fn node_zero(&self) -> Option<[f32; 12]> {
        match self {
            Self::Ce(_) => None,
            Self::Model { model, .. } => node_zero_frame(&model.as_ref()?.nodes),
        }
    }

    /// The frame the definition's `bounding offset` is in: node zero at the
    /// default pose (Halo CE: its gbxmodel's first node,
    /// [`CeModelMarkers::node_zero`]; Halo 2 on: [`Self::node_zero`]).
    pub fn bounding_node_zero(&self) -> Option<[f32; 12]> {
        match self {
            Self::Ce(model) => model.as_ref()?.node_zero,
            Self::Model { .. } => self.node_zero(),
        }
    }

    /// Marker `name` under `variant`, object space, as a variant child's
    /// mount takes it (`Halo3ObjectModel::marker`: an empty name, and on
    /// Halo 3 a missing one, is the origin).
    pub fn marker(&self, name: &str, variant: &str) -> Option<[f32; 12]> {
        match self {
            Self::Ce(_) => {
                if name.is_empty() {
                    return Some(blam_tags::math::matrix_math::IDENTITY_TRANSFORM);
                }
                self.markers(variant).into_iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, f)| f)
            }
            Self::Model { definition, model } => model.as_ref()?.marker(name, &model.as_ref()?.region_permutations(definition.variant(variant))),
        }
    }
}

/// Every created object's markers in a level: the host's table of where a
/// CE or Halo 2 level object's markers are (Halo 3 on, too: the same rules
/// as `LevelObjects::marker_local`), so the sound plan and the host agree.
#[derive(Clone, Default)]
pub struct ObjectMarkerTable {
    /// By `Level::objects` index: object-space markers, `None` where the
    /// object's model could not be read (its markers are unknown).
    objects: Vec<Option<MarkerFrames>>,
    /// By `Level::objects` index: node zero in object space at the default
    /// pose ([`DefinitionMarkers::node_zero`]), `None` where the model has
    /// none or would not read (Halo CE: always `None`).
    node_zeros: Vec<Option<[f32; 12]>>,
    /// By `Level::objects` index: the placement's transform.
    transforms: Vec<[f32; 12]>,
    /// What would not read.
    pub notes: Vec<String>,
}

impl ObjectMarkerTable {
    /// Read every created object's markers once per definition and variant.
    pub fn build(level: &Level, tags: &BackendTags) -> Self {
        let game = tags.game();
        let mut definitions: HashMap<String, Option<DefinitionMarkers>> = HashMap::new();
        let mut table = Self::default();
        for created in &level.objects {
            let placement = level.scenario.placements.get(created.placement as usize);
            let transform = placement.map(placement_transform).unwrap_or(blam_tags::math::matrix_math::IDENTITY_TRANSFORM);
            let read = placement.and_then(|p| {
                let reference = p.definition.as_ref().filter(|r| !r.path.trim().is_empty())?;
                let key = format!("{}:{}", reference.group.unwrap_or(0), reference.path.to_ascii_lowercase());
                let read = definitions.entry(key).or_insert_with(|| DefinitionMarkers::read(tags, game, reference, &mut table.notes));
                let read = read.as_ref().filter(|d| d.known())?;
                Some((read.markers(p.variant.as_deref().unwrap_or_default()), read.node_zero()))
            });
            let (markers, node_zero) = match read {
                Some((markers, node_zero)) => (Some(markers), node_zero),
                None => (None, None),
            };
            table.objects.push(markers);
            table.node_zeros.push(node_zero);
            table.transforms.push(transform);
        }
        table
    }

    /// A table of given markers (tests, a host that read them itself); no
    /// node zeros ([`Self::with_node_zeros`] gives them).
    pub fn of(objects: Vec<(Option<MarkerFrames>, [f32; 12])>) -> Self {
        let (objects, transforms) = objects.into_iter().unzip();
        Self { objects, node_zeros: Vec::new(), transforms, notes: Vec::new() }
    }

    /// The same table with these object-space node zeros, by
    /// `Level::objects` index (tests, a host that read them itself).
    pub fn with_node_zeros(mut self, node_zeros: Vec<Option<[f32; 12]>>) -> Self {
        self.node_zeros = node_zeros;
        self
    }

    /// Object `index`'s node zero in its own space at the default pose;
    /// `None` when unknown (no model, no nodes, Halo CE).
    pub fn node_zero_local(&self, index: usize) -> Option<[f32; 12]> {
        self.node_zeros.get(index).copied().flatten()
    }

    /// Object `index`'s node zero composed with `transform` (where it
    /// stands now), as `OwnerPose::node_zero` takes it.
    pub fn node_zero_at(&self, index: usize, transform: &[f32; 12]) -> Option<[f32; 12]> {
        self.node_zero_local(index).map(|local| compose(transform, &local))
    }

    /// Object `index`'s markers in its own space; `None` when unknown.
    pub fn local(&self, index: usize) -> Option<&[(String, [f32; 12])]> {
        self.objects.get(index)?.as_deref()
    }

    /// Object `index`'s markers in the world, at its placement.
    pub fn world(&self, index: usize) -> MarkerFrames {
        match self.transforms.get(index) {
            Some(transform) => self.world_at(index, transform),
            None => Vec::new(),
        }
    }

    /// Object `index`'s markers composed with `transform` (a moved object).
    pub fn world_at(&self, index: usize, transform: &[f32; 12]) -> MarkerFrames {
        self.local(index).unwrap_or_default().iter().map(|(n, m)| (n.clone(), compose(transform, m))).collect()
    }

    pub fn len(&self) -> usize {
        self.objects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.objects.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32) -> [f32; 12] {
        [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, x, 0.0, 0.0]
    }

    fn marker(name: &str, region: usize, permutation: usize, node: i16, x: f32) -> CeModelMarker {
        CeModelMarker { name: name.into(), region: Some(region), permutation: Some(permutation), node, frame: at(x) }
    }

    /// A placement's desired permutation picks each region's `-<n>`
    /// permutation; only markers under drawn permutations count, the lowest
    /// region, then permutation, then node first.
    #[test]
    fn ce_markers_follow_the_drawn_permutations() {
        let model = CeModelMarkers {
            regions: vec![vec!["base".into(), "base-2".into()], vec!["top".into()]],
            markers: vec![
                marker("light", 0, 1, 0, 2.0),
                marker("light", 0, 0, 3, 1.0),
                marker("light", 0, 0, 1, 0.5),
                marker("Exhaust", 1, 0, 0, 7.0),
            ],
            node_zero: None,
        };
        // No variant: the first permutation; node 1 before node 3.
        let none = model.markers(None);
        assert_eq!(none, vec![("light".into(), at(0.5)), ("Exhaust".into(), at(7.0))]);
        // Variant 2 draws `base-2`.
        assert_eq!(model.markers(Some(2))[0], ("light".into(), at(2.0)));
        assert_eq!(ce_variant(" 2 "), Some(2));
        assert_eq!(ce_variant(""), None);
    }

    #[test]
    fn the_table_composes_with_the_placement() {
        let moved = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 5.0, 0.0];
        let table = ObjectMarkerTable::of(vec![(Some(vec![("m".into(), at(1.0))]), moved), (None, moved)]);
        assert_eq!(table.world(0), vec![("m".into(), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 11.0, 5.0, 0.0])]);
        // Unknown markers: none, and `local` says so.
        assert!(table.local(1).is_none());
        assert!(table.world(1).is_empty());
        assert!(table.world(7).is_empty());
        assert_eq!(table.len(), 2);
        // `of` gives no node zeros.
        assert!(table.node_zero_local(0).is_none());
    }

    /// A node with its default pose `(rotation, translation)` in object
    /// space, its inverse bind built as `skeleton_nodes` builds it.
    fn node(parent: i16, at: [f32; 3]) -> RenderModelPreviewNode {
        // A quarter turn about z, then `at`: x → y, y → −x.
        let world = [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, at[0], at[1], at[2]];
        let inverse = affine_inverse(&world);
        // Its columns back to the rows `inverse_bind` holds.
        let rows = [[inverse[0], inverse[3], inverse[6], inverse[9]], [inverse[1], inverse[4], inverse[7], inverse[10]], [inverse[2], inverse[5], inverse[8], inverse[11]]];
        // The parent-local bind is not read by `node_zero_frame`.
        RenderModelPreviewNode { name: "n".into(), parent, bind_rotation: [0.0, 0.0, 0.0, 1.0], bind_translation: at, inverse_bind: rows }
    }

    fn close(a: &[f32; 12], b: &[f32; 12]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
    }

    /// Node zero is the first node's default pose: the inverse of its
    /// inverse bind; a model without nodes has none.
    #[test]
    fn node_zero_is_the_first_nodes_default_pose() {
        let nodes = [node(-1, [1.0, 2.0, 3.0]), node(0, [9.0, 9.0, 9.0])];
        let zero = node_zero_frame(&nodes).expect("a node");
        assert!(close(&zero, &[0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0]), "{zero:?}");
        assert!(node_zero_frame(&[]).is_none());
        // Halo CE reads none: its named-marker miss allocates nothing.
        assert!(DefinitionMarkers::Ce(None).node_zero().is_none());
    }

    /// The table's node zero follows the object's transform; unknown
    /// objects and indices past the table have none.
    #[test]
    fn the_tables_node_zero_composes_with_where_the_object_stands() {
        let zero = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5];
        let moved = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 5.0, 0.0];
        let table = ObjectMarkerTable::of(vec![(Some(Vec::new()), moved), (None, moved)]).with_node_zeros(vec![Some(zero), None]);
        assert_eq!(table.node_zero_local(0), Some(zero));
        assert_eq!(table.node_zero_at(0, &moved), Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 5.0, 0.5]));
        assert!(table.node_zero_at(1, &moved).is_none());
        assert!(table.node_zero_at(7, &moved).is_none());
    }

    /// Halo 2 `elongation`: every object whose model read has its node zero
    /// in the table (family-lifetimes.md: H2's marker routine "filled the
    /// node-zero matrix" for a missed marker), finite, and moved with the
    /// placement.
    #[test]
    #[ignore = "reads the Halo 2 editing kit (BLAM_TEST_H2EK)"]
    fn kit_halo2_table_keeps_each_objects_node_zero() {
        use crate::objects::object_placement::CreationOptions;
        use crate::scenario::scenario_zone_state::level_load;
        use crate::tag_files::test_kits::{definitions_root, kit_source};
        let Some(source) = kit_source(GameId::Halo2) else { return };
        let tags = BackendTags::new(std::sync::Arc::new(source), GameId::Halo2, &definitions_root());
        let path = "scenarios\\multi\\elongation\\elongation";
        if !tags.tags().join(format!("{}.scenario", path.replace('\\', "/"))).is_file() {
            eprintln!("skip: {path} is not in the Halo 2 kit");
            return;
        }
        let level = level_load(&tags, path, None, &CreationOptions::default()).expect("elongation loads");
        let table = ObjectMarkerTable::build(&level, &tags);
        let mut known = 0;
        for index in 0..table.len() {
            if table.local(index).is_none() {
                assert!(table.node_zero_local(index).is_none(), "object {index}: no model, no node zero");
                continue;
            }
            let zero = table.node_zero_local(index).unwrap_or_else(|| panic!("object {index}: its model read, so its node zero is known"));
            assert!(zero.iter().all(|v| v.is_finite()), "object {index}");
            let placed = table.node_zero_at(index, &table.transforms[index]).expect("known");
            assert_eq!(placed, compose(&table.transforms[index], &zero));
            known += 1;
        }
        assert!(known > 0, "elongation places objects with models");
    }
}
