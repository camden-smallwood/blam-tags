//! Halo 3's and ODST's weather particle systems (Ares `effects/weather_particle_systems`): the view tile weather
//! wraps into, and the shelter (occlusion map) that hides it under a roof.

use std::collections::HashMap;
use crate::render::render_view::View;
use blam_render::render_methods::render_method_submit::MaterialId;
use blam_render::render::render_scene::Scene;
use crate::math::real_math::cross as cross3;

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
        let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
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

/// `g_max_weather_occlusion_height` (MCC `0x18110FF50`): the weather
/// occlusion box's height, centred on the camera.
pub const WEATHER_OCCLUSION_HEIGHT: f32 = 20.0;

/// `k_shadow_resolution` (Ares `rasterizer_globals.cpp:174`): the weather
/// occlusion map's texels a side.
pub const WEATHER_OCCLUSION_RESOLUTION: usize = 512;

/// The grid the shelter's triangles are bucketed in, world units a side.
const SHELTER_CELL: f32 = 2.0;

/// What the weather occlusion view draws (`c_occlusion_view::render`,
/// MCC `0x1806F9220`): `c_structure_renderer::render_occlusions` (MCC
/// `0x180690F10`), every opaque instance and cluster part of the structure
/// (`render_cluster_parts` with the shadow-casting mask: a transparent
/// material's part carries no such bit; a water surface is skipped), no
/// objects (`_visibility_collection_ignore_objects_bit`). World-space
/// triangles, bucketed by x and y.
///
/// `[deviation]`: the game draws the parts its lightmap-shadow visibility
/// collection finds from the camera's cluster within the box's radius; this
/// takes every part of the level. The `shadow_generate` entry's alpha test
/// is not read: an alpha-tested grate shelters whole.
pub struct WeatherShelter {
    triangles: Vec<[[f32; 3]; 3]>,
    cells: HashMap<(i32, i32), Vec<u32>>,
}

impl WeatherShelter {
    /// The shelter of `triangles` (world space).
    pub fn from_triangles(triangles: Vec<[[f32; 3]; 3]>) -> Self {
        let mut cells: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let cell = |v: f32| (v / SHELTER_CELL).floor() as i32;
        for (index, t) in triangles.iter().enumerate() {
            // Seen from above, an upright triangle covers no texel.
            let area = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1]);
            if area.abs() < 1e-9 || t.iter().flatten().any(|v| !v.is_finite()) {
                continue;
            }
            let (x0, x1) = (t.iter().map(|v| v[0]).fold(f32::MAX, f32::min), t.iter().map(|v| v[0]).fold(f32::MIN, f32::max));
            let (y0, y1) = (t.iter().map(|v| v[1]).fold(f32::MAX, f32::min), t.iter().map(|v| v[1]).fold(f32::MIN, f32::max));
            for cx in cell(x0)..=cell(x1) {
                for cy in cell(y0)..=cell(y1) {
                    cells.entry((cx, cy)).or_default().push(index as u32);
                }
            }
        }
        Self { triangles, cells }
    }

    /// The structure's and instanced geometry's opaque triangles in `scene`
    /// (its instances tagged structure or instance, not water; parts drawn
    /// opaque; instanced streams left out).
    pub fn from_scene(scene: &Scene) -> Self {
        use blam_render::render::render_structure::mesh_vertex_position;
        use blam_render::render::render_instance::DrawableTags;
        use crate::math::bounds::transform_point;
        use blam_render::render::render_mesh::PartKind;
        let mut triangles = Vec::new();
        for instance in &scene.instances {
            if !instance.tags.intersects(DrawableTags(DrawableTags::STRUCTURE.0 | DrawableTags::INSTANCE.0)) || instance.tags.intersects(DrawableTags::WATER) {
                continue;
            }
            let Some(entry) = scene.meshes.get(instance.mesh.0 as usize) else { continue };
            let desc = &entry.desc;
            if desc.stream_instances().is_some() {
                continue;
            }
            for part in desc.parts.iter().filter(|part| part.kind == PartKind::Opaque) {
                let start = part.index_start as usize;
                let end = (start + part.index_count as usize).min(desc.indices.len());
                for tri in desc.indices.get(start..end).unwrap_or(&[]).as_chunks::<3>().0 {
                    triangles.push(std::array::from_fn(|k| transform_point(&instance.transform, mesh_vertex_position(desc, tri[k] as usize))));
                }
            }
        }
        Self::from_triangles(triangles)
    }

    /// The highest surface at `(x, y)` between `low` and `high` (the
    /// occlusion view's depth test, nearest the eye above, the box's planes
    /// clipping), if any.
    pub fn height_at(&self, x: f32, y: f32, low: f32, high: f32) -> Option<f32> {
        let key = ((x / SHELTER_CELL).floor() as i32, (y / SHELTER_CELL).floor() as i32);
        let mut best: Option<f32> = None;
        for &index in self.cells.get(&key).into_iter().flatten() {
            let [a, b, c] = self.triangles[index as usize];
            let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            let u = ((x - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (y - a[1])) / det;
            let v = ((b[0] - a[0]) * (y - a[1]) - (x - a[0]) * (b[1] - a[1])) / det;
            if u < 0.0 || v < 0.0 || u + v > 1.0 {
                continue;
            }
            let z = a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2]);
            if z >= low && z <= high && best.is_none_or(|h| z > h) {
                best = Some(z);
            }
        }
        best
    }
}

/// One view's weather occlusion map (`render_weather_occlusion` drawing
/// `c_occlusion_view`, sampled by `particle_update.hlsl`'s
/// `update_particle_state_collision`): an orthographic depth map looking
/// straight down (`effect_update_weather_occlusion`'s box: forward down,
/// up the world's forward) over a square `2 × half_width` a side centred on
/// the camera, [`WEATHER_OCCLUSION_RESOLUTION`] texels a side, its depth
/// running from [`WEATHER_OCCLUSION_HEIGHT`]/2 above the camera to as far
/// below; read bilinear, clamped. A particle is hidden where the map's depth
/// is nearer the top than its own (`occlusion_z < weather_space_pos.z`):
/// below the highest surface over it. A texel with nothing drawn holds the
/// far depth `[inferred: the shadow target's clear]`. Its texels are worked
/// out as particles read them.
pub struct OcclusionMap<'a> {
    shelter: &'a WeatherShelter,
    /// The box's lower x and y corner.
    corner: [f32; 2],
    texel: f32,
    low: f32,
    high: f32,
    heights: HashMap<(usize, usize), f32>,
}

impl<'a> OcclusionMap<'a> {
    /// The map around `camera` (world space), the box `half_width` out
    /// either side (`effect_update_weather_occlusion`: the widest occluding
    /// system's `LOD out distance × 1.5`).
    pub fn new(shelter: &'a WeatherShelter, camera: [f32; 3], half_width: f32) -> Self {
        let half_height = WEATHER_OCCLUSION_HEIGHT * 0.5;
        Self {
            shelter,
            corner: [camera[0] - half_width, camera[1] - half_width],
            texel: 2.0 * half_width / WEATHER_OCCLUSION_RESOLUTION as f32,
            low: camera[2] - half_height,
            high: camera[2] + half_height,
            heights: HashMap::new(),
        }
    }

    /// Texel `(i, j)`'s height: the surface drawn at its centre, else the
    /// box's floor (the far depth).
    fn texel_height(&mut self, i: usize, j: usize) -> f32 {
        let (corner, texel, low, high, shelter) = (self.corner, self.texel, self.low, self.high, self.shelter);
        *self.heights.entry((i, j)).or_insert_with(|| {
            let x = corner[0] + (i as f32 + 0.5) * texel;
            let y = corner[1] + (j as f32 + 0.5) * texel;
            shelter.height_at(x, y, low, high).unwrap_or(low)
        })
    }

    /// The map's height at `(x, y)`, bilinear between texel centres and
    /// clamped at its edges (the sampler's `clamp`, `bilinear`).
    pub fn height(&mut self, x: f32, y: f32) -> f32 {
        let last = WEATHER_OCCLUSION_RESOLUTION - 1;
        let axis = |v: f32, corner: f32, texel: f32| -> (usize, usize, f32) {
            let t = (v - corner) / texel - 0.5;
            let floor = t.floor();
            let fraction = t - floor;
            let at = |k: f32| (k.max(0.0) as usize).min(last);
            (at(floor), at(floor + 1.0), fraction)
        };
        let (i0, i1, fx) = axis(x, self.corner[0], self.texel);
        let (j0, j1, fy) = axis(y, self.corner[1], self.texel);
        let h00 = self.texel_height(i0, j0);
        let h10 = self.texel_height(i1, j0);
        let h01 = self.texel_height(i0, j1);
        let h11 = self.texel_height(i1, j1);
        let bottom = h00 + (h10 - h00) * fx;
        let top = h01 + (h11 - h01) * fx;
        bottom + (top - bottom) * fy
    }

    /// Whether a particle at `position` (world space) is hidden.
    pub fn sheltered(&mut self, position: [f32; 3]) -> bool {
        position[2] < self.height(position[0], position[1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::weather_halo1::WeatherSystemDefinition;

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
}
