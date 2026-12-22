//! Halo CE's animation slots and forward orientation convention.

use blam_tags::animation::{AnimationClip, ModelAnimationGraph, Skeleton, SkeletonNode};

use super::model_animations::{AnimationGraphChain, ClipRef};
use crate::objects::object_placement::ObjectType;

pub(super) fn idle(chain: &AnimationGraphChain, kind: ObjectType) -> Option<ClipRef> {
    let graph = chain.graphs.first()?;
    match kind {
        // Scenery starts from the variation chain at animation zero (0x65E350).
        ObjectType::Scenery => {
            graph.clips.first().filter(|clip| clip.frame_count != 0)?;
            Some(ClipRef { graph: 0, clip: 0 })
        }
        // Unit creation enters the first animation of stand (0x547DDB).
        ObjectType::Biped | ObjectType::Vehicle => {
            let stand = graph.modes.iter().find(|mode| mode.label == "stand")?;
            stand.weapon_classes.iter().flat_map(|class| &class.weapon_types)
                .flat_map(|kind| &kind.sets).flat_map(|set| &set.actions)
                .find_map(|action| (action.label == "idle").then(|| chain.resolve(0, action.animation)).flatten())
        }
        ObjectType::Weapon | ObjectType::Equipment | ObjectType::Machine | ObjectType::Control
        | ObjectType::Terminal | ObjectType::SoundScenery | ObjectType::Crate | ObjectType::Creature
        | ObjectType::Giant | ObjectType::EffectScenery | ObjectType::LightFixture | ObjectType::ArgDevice
        | ObjectType::Dispenser | ObjectType::Spawner | ObjectType::Garbage | ObjectType::Projectile
        | ObjectType::Placeholder => None,
    }
}

/// The stored turn is used in the opposite direction to forward chaining.
/// Conjugate both the static and animated tracks before applying any overlay.
pub(super) fn invert_clip(clip: &mut AnimationClip) {
    for tracks in std::iter::once(&mut clip.static_tracks).chain(clip.animated_tracks.as_mut()) {
        for rotation in tracks.rotations.iter_mut().flatten() {
            *rotation = rotation.conjugate();
        }
    }
}

pub(super) fn skeleton(chain: &AnimationGraphChain, graph: &ModelAnimationGraph, clip: ClipRef) -> Result<Skeleton, String> {
    let entry = chain.get(clip).ok_or("The animation is no longer in the graph.")?;
    let count = usize::from(entry.node_count);
    if !chain.model_nodes.is_empty() {
        if count != chain.model_nodes.len() && graph.nodes.is_empty() {
            return Err(format!("{}: the animation and model have different node counts", entry.name));
        }
        if let Some(checksum) = chain.ce_model_checksum
            && checksum != entry.node_list_checksum
        {
            return Err(format!("{}: the animation and model node checksums differ", entry.name));
        }
    }
    if !graph.nodes.is_empty() {
        return Ok(graph.nodes.clone());
    }
    let nodes = if chain.ce_model_checksum == Some(entry.node_list_checksum) {
        chain.model_nodes.iter().map(|node| SkeletonNode {
            name: node.name.clone(), parent: node.parent, first_child: -1, next_sibling: -1,
        }).collect()
    } else if chain.model_nodes.is_empty() {
        // A direct sky graph's overlay contains deltas; its caller supplies the
        // model's base and checks the count before applying them.
        vec![SkeletonNode { name: String::new(), parent: -1, first_child: -1, next_sibling: -1 }; count]
    } else {
        return Err(format!("{}: model node checksum unavailable", entry.name));
    };
    Ok(Skeleton { nodes })
}

pub(super) fn idle_beneath(chain: &AnimationGraphChain, name: &str) -> Option<ClipRef> {
    let mut words = name.split_whitespace();
    let idle = format!("{} {} idle", words.next()?, words.next()?);
    chain.find(&idle).or_else(|| chain.find(&format!("{idle}%0")))
}

