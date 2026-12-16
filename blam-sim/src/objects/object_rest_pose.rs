//! The pose a placed object rests in: the node orientations Sapien stored
//! with its placement, where the game keeps them
//! (`object_load_scenario_placement_matrices`, Ares `objects.cpp:8130`), and
//! the action a placed-dead biped without one freezes in. Halo 2's rest
//! poses are [`object_rest_pose_halo2`](super::object_rest_pose_halo2).

use std::collections::HashMap;
use std::sync::Arc;

use blam_tags::TagStruct;

use crate::geometry::geometry_sampling::object_struct;
use crate::models::render_model_markers::{RenderModelPreviewNode, skin_rows};
use crate::objects::object_definitions::{Halo3ObjectDefinition, Halo3ObjectModel, elements, tag_ref};
use crate::objects::object_placement::{LevelObject, ObjectType};
use crate::scenario::scenario::ScenarioModel;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// A placement's `object data/node orientations` element: the pose Sapien
/// stored for it (`store orientations`), as `object_load_scenario_placement_
/// matrices` decodes it (Ares `objects.cpp:8130`, G `0x1807E6E10`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredNodeOrientations {
    pub node_count: usize,
    /// Per node: its stored parent-local rotation (`i, j, k, w`, each
    /// `number / 32767`), when its bit is set.
    pub rotations: Vec<Option<blam_tags::math::RealQuaternion>>,
    /// Per node: its stored parent-local translation (each `number · 15 /
    /// 32767`), when its bit (`node_count` on) is set.
    pub translations: Vec<Option<blam_tags::math::RealVector3d>>,
}

impl StoredNodeOrientations {
    /// The game's walk: node by node, a set rotation bit takes the next
    /// four numbers, then a set translation bit the next three (bits
    /// low-first in each byte, the rotation bits first). `None` when the
    /// count is 0 or the bits or numbers run short.
    pub fn decode(node_count: usize, bits: &[u8], numbers: &[i16]) -> Option<Self> {
        use blam_tags::math::{RealQuaternion, RealVector3d};
        if node_count == 0 {
            return None;
        }
        let bit = |index: usize| bits.get(index >> 3).map(|byte| byte & (1 << (index & 7)) != 0);
        let (mut rotations, mut translations) = (Vec::with_capacity(node_count), Vec::with_capacity(node_count));
        let mut next = 0;
        let mut take = |count: usize| -> Option<Vec<f32>> {
            let slice = numbers.get(next..next + count)?;
            next += count;
            Some(slice.iter().map(|&n| f32::from(n) / f32::from(i16::MAX)).collect())
        };
        for node in 0..node_count {
            rotations.push(if bit(node)? {
                let q = take(4)?;
                Some(RealQuaternion { i: q[0], j: q[1], k: q[2], w: q[3] })
            } else {
                None
            });
            translations.push(if bit(node + node_count)? {
                let t = take(3)?;
                Some(RealVector3d { i: t[0] * 15.0, j: t[1] * 15.0, k: t[2] * 15.0 })
            } else {
                None
            });
        }
        Some(Self { node_count, rotations, translations })
    }

    /// The element's first `node orientations` entry (the game reads
    /// element 0 only).
    pub fn read(object_data: &TagStruct<'_>) -> Option<Self> {
        let entry = object_data.field("node orientations")?.as_block()?.element(0)?;
        let node_count = usize::try_from(entry.read_int_any("node count")?).ok()?;
        let bits: Vec<u8> = elements(&entry, "bit vector").iter().map(|e| e.read_int_any("data").unwrap_or(0) as u8).collect();
        let numbers: Vec<i16> = elements(&entry, "orientations").iter().map(|e| e.read_int_any("number").unwrap_or(0) as i16).collect();
        Self::decode(node_count, &bits, &numbers)
    }
}

/// The skinning rows (object space, three a node) of `nodes` posed by
/// `stored`: each node's stored rotation and translation, else its default
/// (`node->default_rotation`, `default_translation`), at scale 1, chained
/// to its parent (`matrix4x3_apply_orientation`; the root's onto the
/// object's world matrix, which the draw's transform applies). `None` when
/// the counts differ (the game loads nothing then).
pub fn stored_pose_rows(nodes: &[RenderModelPreviewNode], stored: &StoredNodeOrientations) -> Option<Vec<[f32; 4]>> {
    use blam_tags::math::{RealQuaternion, RealVector3d};
    if stored.node_count != nodes.len() {
        return None;
    }
    Some(skin_rows(nodes, |index, node| {
        let [i, j, k, w] = node.bind_rotation;
        let [x, y, z] = node.bind_translation;
        let rotation = stored.rotations[index].unwrap_or(RealQuaternion { i, j, k, w });
        let translation = stored.translations[index].unwrap_or(RealVector3d { i: x, j: y, k: z });
        (rotation, translation, 1.0)
    }))
}

/// Which placements keep the pose stored with them (`object_new` loads it
/// for every unparented scenario object whose block holds one,
/// `object_load_scenario_placement_matrices`, Ares `objects.cpp:8130`; what
/// keeps it is whether anything recomputes the node matrices before the
/// object is seen):
///
/// - a biped placed `dead` (`unit_place`, Ares `units.cpp:402`: it dies on
///   creation, `created_dead`; `unit_die_submit` finishes its relaxation at
///   once and `biped_relaxation_finish` freezes its node orientations). Its
///   placement's full rotation stands: `biped_fix_transform` (Ares
///   `bipeds.cpp:1740`) keeps a dead biped's up. A live unit's motor system
///   animates it (`motor_system.cpp:559` sets it moving), so it keeps none;
/// - a crate or weapon: nothing of theirs recomputes the matrices; only a
///   move does (`object_move`, for an object `requires motion`), and
///   physics then slams them from the rigid bodies made of this pose;
/// - scenery, unless its idle animation plays: `scenery_animation_start_idle`
///   starts the graph's `idle`, and `scenery_update` (Ares `scenery.cpp:238`)
///   moves it every tick when that animation has more than one frame;
/// - equipment without an animation graph (`equipment_update` moves an
///   animating one, `equipment.cpp:270`).
///
/// No other type keeps one (none of the H3 and ODST levels stores one for
/// another type but a live vehicle). `None`: keeps none; else the
/// placements' scenario block and its resource block.
///
/// Reach and Halo 4 load the pose the same way (`reach_tag_test`
/// `0x140D4A0E0`, `halo4_tag_test` `0x140E46FF0`; `object_new` skips its own
/// node computation when it loaded one, Reach `0x140D4B280`, H4
/// `0x140E48050`), and their dead bipeds freeze it (`biped_died` asks an
/// immediate death whose relaxation finish freezes the orientations, Reach
/// `0x140E797C0`, H4 `0x140FD8B40` → `0x140FA9E40`; `biped_fix_transform`
/// keeps a dead biped's up). Crates and weapons keep it as in Halo 3.
/// Scenery: Reach's `scenery_new` starts the graph's `idle` (found as
/// [`idle_frame_count`] finds it) and its update moves it while that clip
/// has more than one frame (`0x140E38DB0` → `0x140E38480`, `0x140E39A80`);
/// Halo 4's scenery starts no idle and has no update (its type table,
/// `0x1425D9950`), so it always keeps it. Equipment without a graph keeps it
/// in every game ([`keeps_stored_pose_with_graph`]).
pub fn stored_pose_block(game: blam_tags::game::GameId, kind: ObjectType, dead: bool) -> Option<(&'static str, &'static str)> {
    use blam_tags::game::GameId;
    if !matches!(game, GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp) {
        return None;
    }
    Some(match kind {
        ObjectType::Biped if dead => ("bipeds", "bipeds"),
        ObjectType::Crate => ("crates", "crates"),
        ObjectType::Weapon => ("weapons", "weapons"),
        ObjectType::Scenery => ("scenery", "scenerys"),
        ObjectType::Equipment => ("equipment", "equipments"),
        _ => return None,
    })
}

/// Whether a scenery or equipment object of `game` keeps its stored pose
/// ([`stored_pose_block`]); `graph`: none when its model has no animation
/// graph, else whether that graph's `idle` plays ([`idle_frame_count`] above
/// 1). Without a graph nothing animates it. Scenery: Halo 3, ODST and Reach
/// start the idle and move it while that clip plays; Halo 4 starts none.
/// Equipment with a graph: Halo 3's `equipment_update` moves an animating
/// one; Reach's and Halo 4's are not traced, so it keeps none.
pub fn keeps_stored_pose_with_graph(game: blam_tags::game::GameId, kind: ObjectType, graph: Option<bool>) -> bool {
    use blam_tags::game::GameId;
    match (game, kind, graph) {
        (_, _, None) => true,
        (GameId::Halo4 | GameId::Halo2Amp, ObjectType::Scenery, Some(_)) => true,
        (GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach, ObjectType::Scenery, Some(idle_plays)) => !idle_plays,
        _ => false,
    }
}

/// The animation graph of `definition`'s model, if it has one.
fn definition_animation_graph(p: &BackendTags, definition: &TagReference) -> Option<blam_tags::TagFile> {
    let tag = p.read_reference(definition).ok()?;
    let model = object_struct(tag.root(), 0).and_then(|object| tag_ref(&object, "model"))?;
    let model = p.read_reference(&model).ok()?;
    let graph = tag_ref(&model.root(), "animation")?;
    p.read_reference(&graph).ok()
}

/// The frame count of the `idle` animation `find_animation` finds from
/// `graph`: the graph's own animations by name, then each graph it inherits
/// in turn (`c_model_animation_graph::find_animation`, Ares
/// `animation_definitions.cpp:1392`; Reach `reach_tag_test` `0x14017D780`,
/// the same walk over the inheritance list, which the kit tags leave to the
/// `parent animation graph` chain the object preview follows). `None`: no
/// `idle` anywhere on the chain.
pub fn idle_frame_count(p: &BackendTags, graph: blam_tags::TagFile) -> Option<i64> {
    let mut seen: Vec<String> = Vec::new();
    let mut current = Some(graph);
    while let Some(tag) = current.take() {
        let animation = blam_tags::Animation::new(&tag).ok()?;
        if let Some(group) = animation.iter().find(|group| group.name.as_deref() == Some("idle")) {
            return Some(i64::from(group.frame_count));
        }
        let parent = animation.parent()?.to_owned();
        if seen.iter().any(|known| known.eq_ignore_ascii_case(&parent)) {
            return None;
        }
        seen.push(parent.clone());
        current = p.read_tag("model_animation_graph", &parent).ok();
    }
    None
}

/// Each placement's stored pose, where the game keeps it
/// ([`stored_pose_block`]), read from the tag the placement came from and
/// matched by `object id/unique id`.
pub(crate) fn stored_poses(m: &ScenarioModel, objects: &mut [LevelObject], definitions: &[Halo3ObjectDefinition], models: &[Halo3ObjectModel], p: &BackendTags, warnings: &mut Vec<String>) {
    use crate::scenario::scenario::PlacementSource;
    let game = p.game();
    // Per definition: whether it keeps its stored pose.
    let mut animated: HashMap<TagReference, bool> = HashMap::new();
    let mut by_source: Vec<(PlacementSource, Vec<usize>)> = Vec::new();
    for (index, object) in objects.iter().enumerate() {
        let Some(placement) = m.placements.get(object.placement as usize) else { continue };
        if stored_pose_block(game, object.kind, placement.flags.dead).is_none() || object.parent.is_some() || placement.parent.is_some() || object.model.is_none() {
            continue;
        }
        if matches!(object.kind, ObjectType::Scenery | ObjectType::Equipment) {
            let Some(definition) = object.definition.and_then(|d| definitions.get(d as usize)) else { continue };
            let kind = object.kind;
            let keeps = *animated.entry(definition.tag.clone()).or_insert_with(|| match definition_animation_graph(p, &definition.tag) {
                Some(graph) => {
                    let plays = idle_frame_count(p, graph).is_some_and(|frames| frames > 1);
                    keeps_stored_pose_with_graph(game, kind, Some(plays))
                }
                None => keeps_stored_pose_with_graph(game, kind, None),
            });
            if !keeps {
                continue;
            }
        }
        match by_source.iter_mut().find(|(source, _)| *source == placement.source) {
            Some((_, list)) => list.push(index),
            None => by_source.push((placement.source, vec![index])),
        }
    }
    for (source, indices) in by_source {
        let (group, path, resource) = match source {
            PlacementSource::Scenario => ("scenario".to_owned(), m.path.clone(), false),
            PlacementSource::Merged(k) => match m.merges.sources.get(k as usize) {
                Some(s) => (s.group.clone(), s.path.clone(), s.group != "scenario"),
                None => continue,
            },
        };
        let tag = match p.read_tag(&group, &path) {
            Ok(tag) => tag,
            Err(error) => {
                warnings.push(format!("stored poses: {group} {path}: {error}"));
                continue;
            }
        };
        let root = tag.root();
        for index in indices {
            let placement = &m.placements[objects[index].placement as usize];
            let Some((scenario_block, resource_block)) = stored_pose_block(game, objects[index].kind, placement.flags.dead) else { continue };
            let block_name = if resource { resource_block } else { scenario_block };
            let Some(object_data) = root
                .field(block_name)
                .and_then(|f| f.as_block())
                .and_then(|b| b.element(placement.block_index as usize))
                .and_then(|e| e.field("object data"))
                .and_then(|f| f.as_struct())
            else {
                continue;
            };
            let unique_id = object_data.field("object id").and_then(|f| f.as_struct()).and_then(|id| id.read_int_any("unique id"));
            if unique_id.map(|v| v as u32) != Some(placement.unique_id) {
                warnings.push(format!("stored poses: {block_name} {} of {path} is not the placement read (unique id)", placement.block_index));
                continue;
            }
            let Some(stored) = StoredNodeOrientations::read(&object_data) else { continue };
            let Some(model) = objects[index].model.and_then(|model| models.get(model as usize)) else { continue };
            match stored_pose_rows(&model.nodes, &stored) {
                Some(rows) => objects[index].pose = Some(Arc::from(rows)),
                None => warnings.push(format!(
                    "stored poses: {block_name} {} of {path} stores {} nodes, its model has {}",
                    placement.block_index,
                    stored.node_count,
                    model.nodes.len()
                )),
            }
        }
    }
}


/// The action a placed-dead biped with no stored pose freezes in: `unit_new`
/// sets mode and state `default:default` at 0 s (`units.cpp:546`,
/// `_allow_default_state`), which `internal_determine_goal_state`
/// (`animation_manager.cpp:1295`) makes `combat:unarmed:any:idle` and
/// `c_model_animation_graph::find_action` (`animation_definitions.cpp:946`,
/// `c_animation_search_path_iterator`: the type, the class, then the mode
/// falling back to `any`) finds; `object_new` computes the nodes from it, and
/// `unit_place` kills the unit, whose relaxation finish freezes them (see
/// [`stored_pose_block`]). Frame 0.
pub fn halo3_dead_rest_clip() -> crate::objects::object_rest_pose_halo2::Halo2RestPose {
    use crate::objects::object_rest_pose_halo2::{Halo2RestClip, Halo2RestFrame, Halo2RestPose};
    Halo2RestPose {
        clip: Halo2RestClip::UnitAction { mode: "combat".to_owned(), class: "unarmed".to_owned(), kind: "any".to_owned(), action: "idle" },
        frame: Halo2RestFrame::First,
    }
}

/// Whether `object` (of a level of `game`) is a placed-dead biped the stored
/// pose left unposed: it rests in [`halo3_dead_rest_clip`] (Halo 3 and ODST).
/// `placed_dead`: its placement's `dead` flag, with no parent named.
pub fn takes_dead_rest_pose(game: blam_tags::game::GameId, placed_dead: bool, object: &LevelObject) -> bool {
    use blam_tags::game::GameId;
    matches!(game, GameId::Halo3 | GameId::Halo3Odst) && placed_dead && object.kind == ObjectType::Biped && object.pose.is_none() && object.parent.is_none() && object.model.is_some()
}
