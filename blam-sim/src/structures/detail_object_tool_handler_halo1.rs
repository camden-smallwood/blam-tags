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
