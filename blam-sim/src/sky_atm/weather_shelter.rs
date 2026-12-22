//! What roofs keep dry: the height of the highest surface over a level's
//! ground, for rain, snow and splashes that are stepped on the CPU.
//!
//! Halo 3's games draw a map of depths from above around the camera and hide
//! a flake below what the map holds (`render_weather_occlusion`, MCC
//! 0x1806F9220; `update_particle_state_collision`). This is the same map of
//! the whole level, cast once through its collision.

use blam_tags::math::real_math::Aabb;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::physics::collision_bsp::{CollisionSurface, CollisionTestFlags};
use crate::physics::collisions::{LevelCollision, LevelHit};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario_constants::BspMask;

/// How far below a surface something is before the surface covers it. Splashes
/// and drops at rest lie on the ground the map holds, give or take its cells.
const COVERING_DISTANCE: f32 = 0.1;

/// Sky surfaces one ray goes through before it is given up: one per BSP that
/// lies over another, and some to spare.
const SKIES_PER_RAY: usize = 16;

/// Height of the first surface under the sky over each cell, from above;
/// built once from the level's collision. Rain, snow and splashes ask it on
/// the CPU side.
#[derive(Debug, Clone)]
pub struct WeatherShelter {
    /// The lower x and y corner of the first cell.
    corner: [f32; 2],
    cell: [f32; 2],
    /// Cells a side.
    side: usize,
    /// Row after row of y, at the cells' centers. A cell with no hit has no roof.
    heights: Box<[Option<f32>]>,
}

impl WeatherShelter {
    /// A map of `cells` by `cells` over `bounds`, from all BSPs of
    /// `collision`.
    pub fn build(collision: &LevelCollision, bounds: Aabb, cells: u32) -> Self {
        let side = if bounds.is_empty() || bounds.max[0] <= bounds.min[0] || bounds.max[1] <= bounds.min[1] { 0 } else { cells as usize };
        let cell = [0, 1].map(|axis| (bounds.max[axis] - bounds.min[axis]) / side.max(1) as f32);
        let corner = [bounds.min[0], bounds.min[1]];
        let active = collision.bsps.iter().fold(BspMask::EMPTY, |mask, (index, _)| mask.with(*index));
        let rows: Vec<usize> = (0..side).collect();
        let heights = par_map(&rows, 0, |&row| {
            let y = corner[1] + (row as f32 + 0.5) * cell[1];
            let height = |column: usize| {
                let x = corner[0] + (column as f32 + 0.5) * cell[0];
                height_under_the_sky(collision, active, [x, y], bounds)
            };
            (0..side).map(height).collect::<Vec<_>>()
        });
        Self { corner, cell, side, heights: heights.into_iter().flatten().collect() }
    }

    /// Whether a surface lies over the point. Outside the map nothing does.
    pub fn covered(&self, at: [f32; 3]) -> bool {
        self.height(at[0], at[1]).is_some_and(|height| at[2] + COVERING_DISTANCE < height)
    }

    /// The map at a place, bilinear between the cells' centers and clamped at
    /// its edge, as the games sample theirs: ground that slopes across a cell
    /// does not cover itself.
    fn height(&self, x: f32, y: f32) -> Option<f32> {
        let axis = |value: f32, axis: usize| -> Option<(usize, usize, f32)> {
            let at = (value - self.corner[axis]) / self.cell[axis];
            if !(0.0..=self.side as f32).contains(&at) {
                return None;
            }
            let last = self.side.checked_sub(1)?;
            let from_center = (at - 0.5).max(0.0);
            let low = (from_center as usize).min(last);
            Some((low, (low + 1).min(last), from_center - low as f32))
        };
        let (x0, x1, along_x) = axis(x, 0)?;
        let (y0, y1, along_y) = axis(y, 1)?;
        let sample = |x, y| self.heights[y * self.side + x];
        let [Some(a), Some(b), Some(c), Some(d)] = [sample(x0, y0), sample(x1, y0), sample(x0, y1), sample(x1, y1)] else {
            // Across a gap use the nearest sample; no hit cannot contribute a
            // height to interpolate.
            let x = if along_x < 0.5 { x0 } else { x1 };
            let y = if along_y < 0.5 { y0 } else { y1 };
            return sample(x, y);
        };
        let top = a + (b - a) * along_x;
        let bottom = c + (d - c) * along_x;
        Some(top + (bottom - top) * along_y)
    }
}

/// The first surface a ray straight down meets, the sky's left out. The ray
/// starts above the bounds, in the solid around the level, so a ceiling is met
/// from behind.
fn height_under_the_sky(collision: &LevelCollision, active: BspMask, [x, y]: [f32; 2], bounds: Aabb) -> Option<f32> {
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::BACK_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let mut from = bounds.max[2] + 1.0;
    for _ in 0..SKIES_PER_RAY {
        let down = RealVector3d { i: 0.0, j: 0.0, k: bounds.min[2] - from };
        if down.k >= 0.0 {
            return None;
        }
        let hit = collision.test_vector(active, RealPoint3d { x, y, z: from }, down, flags)?;
        if !is_sky(collision, &hit) {
            return Some(hit.point.z);
        }
        from = hit.point.z - COVERING_DISTANCE;
    }
    None
}

/// The structure's sky surfaces are in its collision without a material.
fn is_sky(collision: &LevelCollision, hit: &LevelHit) -> bool {
    let surface = |hit: &LevelHit| collision.bsp(hit.bsp)?.structure.surfaces.get(hit.surface as usize).map(|surface: &CollisionSurface| surface.material);
    hit.instance.is_none() && surface(hit).is_some_and(|material| material < 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(heights: [f32; 4]) -> WeatherShelter {
        WeatherShelter { corner: [0.0; 2], cell: [2.0; 2], side: 2, heights: Box::new(heights.map(Some)) }
    }

    #[test]
    fn a_roof_covers_what_is_below_it_and_nothing_outside_the_map() {
        let roof = map([5.0; 4]);
        assert!(roof.covered([2.0, 2.0, 1.0]));
        assert!(!roof.covered([2.0, 2.0, 6.0]));
        assert!(!roof.covered([2.0, 2.0, 5.0]), "on it");
        assert!(!roof.covered([-1.0, 2.0, 1.0]));
    }

    /// Ground that rises 1 a unit: a splash anywhere on it stays in the rain.
    #[test]
    fn a_slope_does_not_cover_itself() {
        let slope = map([1.0, 3.0, 1.0, 3.0]);
        for x in [1.0f32, 1.5, 2.0, 2.9] {
            assert!(!slope.covered([x, 2.0, x]));
        }
    }

    #[test]
    fn a_level_without_collision_covers_nothing() {
        let bounds = Aabb { min: [0.0; 3], max: [4.0; 3] };
        let empty = WeatherShelter::build(&LevelCollision::default(), bounds, 4);
        assert!(!empty.covered([1.0, 1.0, 1.0]));
        assert!(!empty.covered([1.0, 1.0, -1.0]));
        assert!(!WeatherShelter::build(&LevelCollision::default(), Aabb::EMPTY, 4).covered([1.0, 1.0, 1.0]));
    }

    #[test]
    fn an_open_cell_does_not_make_a_roof() {
        let mut roof = map([5.0; 4]);
        roof.heights[1] = None;
        assert!(roof.covered([1.75, 1.0, 3.0]));
        assert!(!roof.covered([2.25, 1.0, 3.0]));
    }
}
