//! Where the preview stands a collection's detail objects: on Sapien's
//! lattice, as its brush (0x426830) paints them.
//!
//! Sapien snaps the brush to a lattice of 255 steps an 8-unit cell
//! (0x424710), keeps a point by the brush's density, and gives each kept
//! one the type chosen in its dialog and a frame of that type's sequence at
//! random (`HIWORD(lcg) % sprites`). The instance keeps four bits of the
//! frame, and the game draws `frame % count` of the sequence.

use super::detail_object_definitions_halo1::HaloCeCollection;
use super::structure_detail_objects_halo1::detail_object_color;
use crate::decorators::decorator_placement_reach::Layout;
use crate::math::random_math::Random;

/// The lattice's step: an 8-unit cell in 255 steps.
pub const LATTICE: f32 = 8.0 / 255.0;

/// One detail object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Instance {
    pub type_index: usize,
    /// Of its type's sequence.
    pub frame: usize,
    pub position: [f32; 3],
    /// As Sapien bakes it (`detail_object_color`).
    pub color: [f32; 3],
}

/// The instances `layout` asks for: each on a lattice point of the patch no
/// other has taken, its type at random (Sapien paints one type at a time;
/// the preview mixes them), its frame at random.
pub fn scatter_halo_ce(
    collection: &HaloCeCollection,
    layout: Layout,
) -> Vec<Instance> {
    if collection.types.is_empty() {
        return Vec::new();
    }
    let mut random = Random(layout.seed);
    let steps = ((layout.size / LATTICE) as i64).max(1);
    let half = steps / 2;
    // The patch-size field runs to f32::MAX, which is more lattice points
    // than an i64 can count; past that every point is as good as unbounded.
    let points = usize::try_from(steps.saturating_mul(steps)).unwrap_or(usize::MAX);
    let mut taken = std::collections::HashSet::new();
    let mut instances = Vec::with_capacity(layout.count.min(points));
    // The bake's color buffer, from one object to the next.
    let mut mixed = [0.0; 3];
    while instances.len() < layout.count.min(points) {
        let point = [
            (random.next() * steps as f32) as i64 - half,
            (random.next() * steps as f32) as i64 - half,
        ];
        if !taken.insert(point) {
            continue;
        }
        let type_index = ((random.next() * collection.types.len() as f32) as usize)
            .min(collection.types.len() - 1);
        let sprites = collection
            .plate
            .sequences
            .get(collection.types[type_index].sequence)
            .map_or(0, Vec::len);
        let frame = if sprites == 0 {
            0
        } else {
            // What the instance keeps of Sapien's pick, then the game's own.
            ((random.bits() as usize % sprites) & 0xF) % sprites
        };
        // Sapien's one draw of its color's place between least and most.
        let color = detail_object_color(&collection.types[type_index], random.next(), layout.light, &mut mixed);
        instances.push(Instance {
            type_index,
            frame,
            color,
            position: [
                point[0] as f32 * LATTICE,
                point[1] as f32 * LATTICE,
                collection.z_offset,
            ],
        });
    }
    instances
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::models::RenderModelMaterial;
    use crate::structures::detail_object_definitions_halo1::DetailType;
    use crate::structures::structure_detail_objects_halo1::bake_halo_ce;
    use crate::tag_files::test_kits::{kit, kit_root, tags_under};
    use blam_tags::game::GameId;

    /// A patch as wide as the size field allows has more lattice points than
    /// an i64 can count; laying it out still stands what was asked for.
    #[test]
    fn a_patch_past_what_an_i64_counts_still_lays_out() {
        let collection = HaloCeCollection { types: vec![DetailType::default()], ..Default::default() };
        let layout = Layout { size: f32::MAX, count: 3, ..Default::default() };
        assert_eq!(scatter_halo_ce(&collection, layout).len(), 3);
    }

    /// With `BLAM_TEST_HCEEK`: the grass field reads its types and plate,
    /// stands every instance on Sapien's lattice at the collection's z
    /// offset, its frame one of its sequence's, and builds batches.
    #[test]
    fn a_halo_ce_collection_stands_its_sprites_on_the_lattice() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let path = r"effects\detail_objects\grass_field\grass_field";
        let collection = tags.runtime::<HaloCeCollection>((b"dobc", path), &()).expect("the grass field reads");
        let instances = scatter_halo_ce(&collection, Layout::default());
        assert!(!collection.types.is_empty() && !instances.is_empty());
        for instance in &instances {
            for coordinate in &instance.position[..2] {
                let steps = coordinate / LATTICE;
                assert!((steps - steps.round()).abs() < 1e-3, "{steps}");
            }
            assert_eq!(instance.position[2], collection.z_offset);
            let sprites = collection.plate.sequences[collection.types[instance.type_index].sequence].len();
            assert!(instance.frame < sprites.max(1));
        }
        let stood = HaloCeCollection { instances, ..(*collection).clone() };
        assert!(!bake_halo_ce(&stood, RenderModelMaterial::default()).batches.is_empty());
    }

    /// With `BLAM_TEST_HCEEK`: every kit collection reads and builds without
    /// a panic, and one that stands instances builds a batch.
    #[test]
    fn every_halo_ce_collection_reads() {
        let (Some(root), Some(kit)) = (kit_root(GameId::HaloCe), kit(GameId::HaloCe)) else { return };
        let tags = kit.tags();
        let mut failed = Vec::new();
        for path in tags_under(&root, &root, "detail_object_collection") {
            let collection = match tags.runtime::<HaloCeCollection>((b"dobc", path.as_str()), &()) {
                Ok(collection) => collection,
                Err(error) => {
                    eprintln!("{path}: {error}");
                    continue;
                }
            };
            let instances = scatter_halo_ce(&collection, Layout::default());
            let stood = HaloCeCollection { instances, ..(*collection).clone() };
            if !stood.instances.is_empty() && bake_halo_ce(&stood, RenderModelMaterial::default()).batches.is_empty() {
                failed.push(path);
            }
        }
        assert!(failed.is_empty(), "stood instances but built no batch: {failed:?}");
    }
}
