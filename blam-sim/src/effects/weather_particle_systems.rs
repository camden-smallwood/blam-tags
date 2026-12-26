//! Halo 3 and ODST weather tiles and the top-down weather occlusion shared with Reach.

use blam_tags::math::real_math::Aabb;

use crate::effects::surroundings::Surroundings;
use crate::render::render_view::View;

/// `render_setup_tiling_constants`' smallest vertical field of view
/// (`standard_vertical_field_of_view`, MCC `0x1821D88CC`), radians.
pub const TILE_SMALLEST_FOV_Y: f32 = 0.759_203_3;

/// The lens a weather tile is laid for: the view's vertical half-angle's
/// tangent and its width over its height.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileLens {
    pub tan_half_fov_y: f32,
    pub aspect: f32,
}

impl TileLens {
    /// `view`'s, read off its projection (`f / aspect`, `f` on the
    /// diagonal, `f = 1 / tan(fov_y / 2)`).
    pub fn of(view: &View) -> Self {
        let p = &view.projection;
        let f = p[1][1];
        let aspect = if p[0][0].abs() > 0.0 { f / p[0][0] } else { 1.0 };
        Self { tan_half_fov_y: if f.abs() > 0.0 { 1.0 / f } else { 1.0 }, aspect }
    }
}

/// A camera-attached system's tile (`render_setup_tiling_constants`, Ares
/// `render/render.cpp:543`, MCC `0x18066AAE0`): a box along the view from
/// `near` to `far` ahead, as wide and high as the view's frustum at `far`
/// (the field of view no narrower than [`TILE_SMALLEST_FOV_Y`]), in the
/// view's forward, left and up. `particle_update.hlsl`'s `wrap_to_tile`
/// puts each particle back inside it every update
/// (`frac(position · world_to_tile)` through `tile_to_world`), so the flakes
/// stay in the world and the ones the view leaves come round in front of it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherTile {
    /// The box's corner (`world_center`): `near` ahead, then right and down
    /// by half its width and height.
    pub corner: [f32; 3],
    /// Forward, left and up.
    pub axes: [[f32; 3]; 3],
    /// Its depth, width and height (`tile_size`).
    pub size: [f32; 3],
}

impl WeatherTile {
    /// The tile from `eye` looking along `forward` with `up`, for a system
    /// whose LOD runs from `near` to `far`.
    pub fn new(eye: [f32; 3], forward: [f32; 3], up: [f32; 3], [near, far]: [f32; 2], lens: TileLens) -> Self {
        use blam_tags::math::real_math::cross;
        let left = cross(up, forward);
        let length = (left[0] * left[0] + left[1] * left[1] + left[2] * left[2]).sqrt().max(1e-12);
        let left = left.map(|v| v / length);
        let half_height = lens.tan_half_fov_y.max((TILE_SMALLEST_FOV_Y * 0.5).tan()) * far;
        let half_width = lens.aspect * half_height;
        let size = [far - near, half_width * 2.0, half_height * 2.0];
        let corner = std::array::from_fn(|k| eye[k] + forward[k] * near - left[k] * half_width - up[k] * half_height);
        Self { corner, axes: [forward, left, up], size }
    }

    /// `wrap_to_tile`: `position` put back inside the box, moved by whole
    /// box sizes along its axes (a point inside stays where it is).
    pub fn wrap(&self, position: [f32; 3]) -> [f32; 3] {
        let away: [f32; 3] = std::array::from_fn(|k| position[k] - self.corner[k]);
        let mut out = self.corner;
        for (axis, size) in self.axes.iter().zip(self.size) {
            if size.abs() <= 0.0 {
                continue;
            }
            let along = (away[0] * axis[0] + away[1] * axis[1] + away[2] * axis[2]) / size;
            let wrapped = (along - along.floor()) * size;
            for k in 0..3 {
                out[k] += axis[k] * wrapped;
            }
        }
        out
    }
}
/// A view's weather projection. A GPU map can be reused while this box stays
/// put; CPU particles query the level's already-built roof table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherOcclusion {
    pub bounds: Aabb,
    /// Reach's rain depth reads one texel; Halo 3 and ODST filter four.
    pub point_sampled: bool,
}

impl WeatherOcclusion {
    pub const RESOLUTION: u32 = 512;

    /// `effect_update_weather_occlusion` (Halo 3 MCC 0x1806F9220):
    /// centered on the camera, 20 units high.
    pub fn halo3(camera: [f32; 3], lod_out_distance: f32) -> Self {
        Self::new(camera, lod_out_distance * 1.5, -10.0, 10.0, false)
    }

    /// `c_rain_occlusion_view::render` (Reach MCC 0x140878DF0):
    /// 160 units above the camera and 180 units deep.
    pub fn reach(camera: [f32; 3], cube_side: f32, sheet_min_distance: f32) -> Self {
        let half_width = cube_side.max(sheet_min_distance) * 2.03 * 0.5;
        Self::new(camera, half_width, -20.0, 160.0, true)
    }

    fn new([x, y, z]: [f32; 3], half: f32, bottom: f32, top: f32, point_sampled: bool) -> Self {
        let half = half.max(0.0005);
        let bounds = Aabb { min: [x - half, y - half, z + bottom], max: [x + half, y + half, z + top] };
        Self { bounds, point_sampled }
    }

    /// CPU fallback. Clamp the column at the edges of the projection, as the
    /// GPU sampler does, then ask the level for a roof over the particle. One
    /// above the projection is not in it.
    pub fn sheltered(&self, around: &dyn Surroundings, [x, y, z]: [f32; 3]) -> bool {
        let Aabb { min, max } = self.bounds;
        z < max[2] && around.sheltered([x.clamp(min[0], max[0]), y.clamp(min[1], max[1]), z], max[2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `wrap_to_tile`: a point inside the box stays put; one outside comes
    /// back inside, moved by whole box sizes along its axes; the box is the
    /// frustum's width and height at `far`, from `near` ahead, and a lens
    /// narrower than the game's smallest takes the smallest.
    #[test]
    fn weather_tile_wraps_into_the_view_box() {
        let lens = TileLens { tan_half_fov_y: 1.0, aspect: 2.0 };
        // Looking down +x, up +z: left is +y.
        let tile = WeatherTile::new([10.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 3.0], lens);
        assert_eq!(tile.size, [2.5, 12.0, 6.0]);
        assert_eq!(tile.axes[1], [0.0, 1.0, 0.0]);
        assert_eq!(tile.corner, [10.5, -6.0, -3.0]);
        let inside = [12.0, 1.0, -2.0];
        assert_eq!(tile.wrap(inside), inside, "a point inside stays");
        let behind = [9.0, 1.0, -2.0];
        let wrapped = tile.wrap(behind);
        assert!((wrapped[0] - 11.5).abs() < 1e-5 && wrapped[1] == 1.0 && wrapped[2] == -2.0, "behind the eye comes round one depth ahead: {wrapped:?}");
        let far_off = [10.0 + 100.0, -40.0, 33.0];
        let back = tile.wrap(far_off);
        for (k, (lo, hi)) in [(10.5, 13.0), (-6.0, 6.0), (-3.0, 3.0)].into_iter().enumerate() {
            assert!(back[k] >= lo - 1e-4 && back[k] <= hi + 1e-4, "axis {k}: {back:?}");
        }
        for (k, size) in [2.5, 12.0, 6.0].into_iter().enumerate() {
            let steps = (far_off[k] - back[k]) / size;
            assert!((steps - steps.round()).abs() < 1e-3, "moved by whole boxes on axis {k}");
        }
        // The control: another eye's box puts the same point elsewhere.
        let other = WeatherTile::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 3.0], lens);
        assert_ne!(other.wrap(behind), wrapped);
        let narrow = WeatherTile::new([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 3.0], TileLens { tan_half_fov_y: 0.01, aspect: 1.0 });
        assert!((narrow.size[2] - 2.0 * 3.0 * (TILE_SMALLEST_FOV_Y * 0.5).tan()).abs() < 1e-5, "no narrower than the game's smallest field of view");
    }

    #[test]
    fn rain_and_weather_keep_their_own_projection() {
        let halo3 = WeatherOcclusion::halo3([0.0, 0.0, 5.0], 4.0);
        assert_eq!(halo3.bounds.min, [-6.0, -6.0, -5.0]);
        assert_eq!(halo3.bounds.max, [6.0, 6.0, 15.0]);
        assert!(!halo3.point_sampled);
        let rain = WeatherOcclusion::reach([0.0, 0.0, 5.0], 2.0, 10.0);
        assert_eq!(rain.bounds.min[2], -15.0);
        assert_eq!(rain.bounds.max[2], 165.0);
        assert!((rain.bounds.max[0] - 10.15).abs() < 1e-5);
        assert!(rain.point_sampled);
    }
}
