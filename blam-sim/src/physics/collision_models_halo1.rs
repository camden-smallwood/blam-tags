//! Halo CE's object collision (Ares `physics/collision_models.cpp`): a
//! `model_collision_geometry`, whose nodes hold the BSPs and name the region
//! each belongs to. An object's collision goes by numbers, not by names: the
//! number of the permutation it draws of a region is the number of the BSP
//! at each of the region's nodes, the last one where a node has fewer
//! (0x5916B0, called by 0x591530 with the permutation numbers the drawing
//! reads, object +316, and the present node matrices; rays come from
//! 0x5438F0).

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::physics::collision_bsp::{CollisionBspModel, read_collision_bsp};
use crate::physics::collision_models::{CollisionModel, CollisionRegion, note_left_out, read_nodes};
use crate::tag_files::runtime_tag::BuildContext;

/// The tag in the shape of the later games: permutation `n` of a region has
/// BSP `n` of each of the region's nodes, the last one where a node has
/// fewer, up to the longest node's count. A node without a region, or
/// without BSPs, collides with nothing. A BSP that cannot be read is left
/// out with a note.
pub(super) fn read_collision_model_halo1(root: TagStruct<'_>, cx: &BuildContext<'_>) -> CollisionModel {
    let mut bsps: Vec<Arc<CollisionBspModel>> = Vec::new();
    // Per region, its nodes and the BSPs of each by number.
    let regions = root.elements("regions");
    let mut nodes_of: Vec<Vec<(u16, Vec<Option<u32>>)>> = vec![Vec::new(); regions.len()];
    for (node, element) in (0..=u16::MAX).zip(root.elements("nodes")) {
        let Some(nodes) = element.index("region").and_then(|region| nodes_of.get_mut(region)) else { continue };
        let numbered: Vec<Option<u32>> = element
            .elements("bsps")
            .into_iter()
            .map(|bsp| match read_collision_bsp(bsp, GameId::HaloCe, false) {
                Ok(model) => {
                    bsps.push(Arc::new(model));
                    Some(bsps.len() as u32 - 1)
                }
                Err(error) => {
                    note_left_out(cx, &error);
                    None
                }
            })
            .collect();
        nodes.push((node, numbered));
    }
    let regions = regions
        .iter()
        .zip(nodes_of)
        .map(|(region, nodes)| {
            let names = region.elements("permutations");
            let count = nodes.iter().map(|(_, bsps)| bsps.len()).max().unwrap_or(0);
            let permutations = (0..count).map(|number| {
                let own = nodes.iter().filter_map(|(node, bsps)| Some((*node, (*bsps.get(number).or(bsps.last())?)?)));
                (names.get(number).map_or("", |name| name.string_id("name")).to_owned(), own.collect())
            });
            CollisionRegion { name: region.string_id("name").to_owned(), permutations: permutations.collect() }
        })
        .collect();
    CollisionModel::assembled(regions, bsps, read_nodes(root))
}

/// What of the model collides while an object draws `permutations`, by
/// number: `(node, index in [`CollisionModel::bsps`])`. The game tests for no
/// hidden region here, so one without a number takes the first.
pub(super) fn drawn_by_number(model: &CollisionModel, permutations: &[Option<u16>]) -> Vec<(u16, u32)> {
    let mut out = Vec::new();
    for (index, region) in model.regions.iter().enumerate() {
        let number = usize::from(permutations.get(index).copied().flatten().unwrap_or(0));
        if let Some((_, bsps)) = region.permutations.get(number).or(region.permutations.last()) {
            out.extend_from_slice(bsps);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The permutation's number chooses, the last one for a number past the
    /// end; an object without permutations takes the first.
    #[test]
    fn the_drawn_number_chooses_the_bsp() {
        let region = |permutations: Vec<Vec<(u16, u32)>>| CollisionRegion {
            name: String::new(),
            permutations: permutations.into_iter().map(|bsps| (String::new(), bsps)).collect(),
        };
        let model = CollisionModel::assembled(
            vec![region(vec![vec![(0, 0), (2, 5)], vec![(0, 1), (2, 5)]]), region(Vec::new()), region(vec![vec![(1, 2)]])],
            Vec::new(),
            Vec::new(),
        );
        assert_eq!(drawn_by_number(&model, &[Some(1), Some(0), Some(0)]), [(0, 1), (2, 5), (1, 2)]);
        assert_eq!(drawn_by_number(&model, &[Some(7), None, Some(3)]), [(0, 1), (2, 5), (1, 2)]);
        assert_eq!(drawn_by_number(&model, &[]), [(0, 0), (2, 5), (1, 2)]);
    }

    /// With `BLAM_TEST_HCEEK`: a boulder's collision has a BSP for each of
    /// its shapes, and the drawn shape's number takes that one.
    #[test]
    fn a_boulder_collides_as_the_shape_it_draws() {
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let tag = (b"coll", "scenery\\rocks\\boulder_granite_medium\\boulder_granite_medium");
        if !tags.exists(tag) {
            return;
        }
        let model = tags.runtime::<CollisionModel>(tag, &()).expect("the boulder reads");
        let shapes = model.regions[0].permutations.len();
        assert!(shapes > 1, "a boulder has several shapes");
        let drawn: Vec<_> = (0..shapes as u16).map(|number| drawn_by_number(&model, &[Some(number)])).collect();
        assert!(drawn.windows(2).all(|pair| pair[0] != pair[1]), "{drawn:?}");
    }
}
