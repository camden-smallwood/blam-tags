//! What Halo 4's decorator draw decides without the GPU
//! (`c_structure_renderer::render_decorators`, M `0x1408FA170`;
//! `c_decorator_lod_renderer::render`, M `0x1408F9E20`): the per-BSP sun the
//! decorators read, the fov scale and `S` the LOD distances are scaled by, a
//! block's cull, the LOD choice and how each level draws (stencil mode and
//! reference of `rasterizer_stipple_set_fade_byte`). The draw itself is
//! blam-render's `decorators::decorators_halo4`.

use crate::decorators::decorator_bake_reach::ReachDecoratorSetDefinition;
use crate::render::render_view::View;

/// The per-BSP sun the decorators read (module doc): `(direction with w,
/// intensity)`.
pub fn decorator_sun(baked: Option<([f32; 3], [f32; 3])>) -> ([f32; 4], [f32; 4]) {
    match baked {
        Some((d, i)) => {
            let dir = [-d[0], -d[1], -d[2]];
            let m = (i[0] + i[1] + i[2]) / 3.0 / std::f32::consts::PI;
            ([dir[0], dir[1], dir[2], 1.0 / dir[2].max(0.001)], [m, m, m, 0.0])
        }
        None => ([0.0, 0.0, 1.0, 1.0], [0.0; 4]),
    }
}

/// `rasterizer_camera_get_fov_pixel_linear_scale` for `view` (module doc):
/// the vertical fov from the projection (`1 / [1][1]` = tan(vfov/2)).
/// The game's `1080` and `1920` are the backbuffer's height and width
/// (MCC tag_test globals `0x14246EA74`, `n1280`: written at startup, 1080
/// and 1920 by default), divided by the camera window's: a whole-screen
/// view has 1 and 1 whatever the resolution, so the preview's view (the
/// whole screen of its game) takes 1 and 1. Dividing the literals by the
/// preview viewport's size gave 2 + 2 in a small panel (decorators gone at
/// half their distance) and 0 + 0 on a large one.
#[cfg(test)]
pub fn fov_pixel_linear_scale(view: &View) -> f32 {
    fov_pixel_linear_scale_of(1.0 / view.projection[1][1].max(1e-6))
}

/// `fov_pixel_linear_scale` of a view whose `tan(vfov/2)` is `tan_half`.
pub fn fov_pixel_linear_scale_of(tan_half: f32) -> f32 {
    let sum = WHOLE_SCREEN_WIDTH_RATIO + WHOLE_SCREEN_HEIGHT_RATIO;
    (tan_half * sum as f32 * 0.5).max(0.001)
}

/// `tan(vfov/2)` a decorator's LOD measures with: `lens` where the draws
/// have one (`blam_render::decorators::decorators_halo4::H4DecoratorWind::lens`, an object preview's), else
/// `view`'s, `1 / projection[1][1]` (a level's free camera). The object
/// preview's view is no such projection: its `[1][1]` is the clip offset
/// times the perspective (0 centred), which read as a lens measured every
/// block a million times as far, and culled every faded level.
pub fn decorator_tan_half_fov(lens: Option<f32>, view: &View) -> f32 {
    lens.unwrap_or_else(|| 1.0 / view.projection[1][1].max(1e-6))
}

/// Backbuffer over window width (an integer division) for a whole-screen view.
pub const WHOLE_SCREEN_WIDTH_RATIO: i32 = 1;
/// Backbuffer over window height for a whole-screen view.
pub const WHOLE_SCREEN_HEIGHT_RATIO: i32 = 1;

/// `S` (module doc) for throttle `t` and fov scale `f`.
pub fn lod_scale(t: f32, f: f32) -> f32 {
    t / (1.718_672_9 * f).max(0.785)
}

/// The LOD fields of one set: start and end of each level, early cull.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorLods {
    pub starts: [f32; 4],
    pub ends: [f32; 4],
    pub early_cull: f32,
}

impl DecoratorLods {
    pub fn of(definition: &ReachDecoratorSetDefinition, early_cull: f32) -> Self {
        DecoratorLods { starts: std::array::from_fn(|k| definition.lods[k].start), ends: std::array::from_fn(|k| definition.lods[k].end), early_cull }
    }
}

/// Whether a block at `distance` from the camera (its sphere's centre) is
/// culled: `(1 − early cull)(radius + S·end3)`, `end3` 0 never.
pub fn block_culled(lods: &DecoratorLods, radius: f32, distance: f32, s: f32) -> bool {
    let end = if s * lods.ends[3] == 0.0 { f32::MAX } else { s * lods.ends[3] };
    distance > (1.0 - lods.early_cull) * (radius + end)
}

/// `render_decorators`' LOD choice at `distance`: the level, its fade, and
/// whether the next level draws too (inverted); `None` past the last end.
pub fn decorator_lod(lods: &DecoratorLods, distance: f32, s: f32) -> Option<(usize, f32, bool)> {
    let mut n = 0;
    let end = loop {
        let end = s * lods.ends[n];
        if end == 0.0 && n == 0 {
            return Some((0, 1.0, false));
        }
        if end > distance {
            break end;
        }
        n += 1;
        if n > 3 {
            return None;
        }
    };
    let start = s * lods.starts[n];
    let fade = 1.0 - ((distance - start) / (end - start)).clamp(0.0, 1.0);
    Some((n, fade, distance > start && n < 3))
}

/// How LOD `level` draws for `choice` (`c_decorator_lod_renderer::render`):
/// `Some((inverted, reference))` for the chosen level (mode 16) and its next
/// (mode 20, inverted), the reference `0xA0 | (fade·255 >> 4)`
/// (`rasterizer_stipple_set_fade_byte(fade·255, 160, inverted)`); `None`
/// for any other level.
pub fn lod_draw(level: usize, choice: Option<(usize, f32, bool)>) -> Option<(bool, u32)> {
    let (n, fade, next) = choice?;
    let reference = 0xA0 | (((fade * 255.0) as i32).min(255) as u32 >> 4);
    if level == n {
        Some((false, reference))
    } else if next && level == n + 1 {
        Some((true, reference))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sun: the floating-shadow light reversed, its mean over π, `w` the
    /// inverse of z; without one, up and dark (the control).
    #[test]
    fn the_decorator_sun_follows_the_lightmap() {
        let (d, i) = decorator_sun(Some(([0.0, 0.0, -1.0], [3.0, 6.0, 9.0])));
        assert_eq!(d, [0.0, 0.0, 1.0, 1.0]);
        assert!((i[0] - 6.0 / std::f32::consts::PI).abs() < 1e-6 && i[0] == i[2]);
        let (low, _) = decorator_sun(Some(([1.0, 0.0, 0.0], [1.0; 3])));
        assert!((low[3] - 1000.0).abs() < 0.01, "w clamps at 1/0.001");
        assert_eq!(decorator_sun(None), ([0.0, 0.0, 1.0, 1.0], [0.0; 4]));
    }

    /// `render_decorators`' LOD choice: LOD 0 whole when its end is 0; else
    /// the first level whose scaled end is past the distance, its fade, the
    /// next level past its start; nothing past the last; the block cull (the
    /// controls: a nearer block keeps LOD 0, a closer one is not culled).
    #[test]
    fn lods_follow_render_decorators() {
        let mut lods = DecoratorLods::default();
        assert_eq!(decorator_lod(&lods, 1e6, 1.0), Some((0, 1.0, false)));
        lods.starts = [10.0, 30.0, 60.0, 90.0];
        lods.ends = [20.0, 50.0, 80.0, 100.0];
        assert_eq!(decorator_lod(&lods, 5.0, 1.0), Some((0, 1.0, false)));
        let (n, fade, next) = decorator_lod(&lods, 15.0, 1.0).unwrap();
        assert_eq!((n, next), (0, true));
        assert!((fade - 0.5).abs() < 1e-6);
        assert_eq!(decorator_lod(&lods, 40.0, 1.0).map(|c| (c.0, c.2)), Some((1, true)));
        assert_eq!(decorator_lod(&lods, 39.0, 2.0).map(|c| c.0), Some(0), "S 2 doubles every distance");
        assert_eq!(decorator_lod(&lods, 120.0, 1.0), None);
        assert!(block_culled(&lods, 2.0, 103.0, 1.0) && !block_culled(&lods, 2.0, 101.0, 1.0));
        lods.early_cull = 0.5;
        assert!(block_culled(&lods, 2.0, 52.0, 1.0));
        // At fade 0.5 (byte 127, nibble 7) LOD 0 draws in mode 16 and LOD 1
        // inverted in mode 20, both at 0xA7; LOD 2 not (the control).
        let half = decorator_lod(&DecoratorLods { starts: [10.0, 0.0, 0.0, 0.0], ends: [20.0, 0.0, 0.0, 0.0], early_cull: 0.0 }, 15.0, 1.0);
        assert_eq!(lod_draw(0, half), Some((false, 0xA7)));
        assert_eq!(lod_draw(1, half), Some((true, 0xA7)));
        assert_eq!(lod_draw(2, half), None);
        assert_eq!(lod_draw(0, Some((0, 1.0, false))), Some((false, 0xAF)));
        assert_eq!(lod_draw(1, Some((0, 1.0, false))), None);
        assert_eq!(lod_draw(0, None), None);
    }

    #[test]
    fn the_fov_scale_divides_as_integers() {
        let view = |w, h| crate::camera::flying_camera::FlyingCamera { fov_y: 78f32.to_radians(), ..Default::default() }.view([w, h]);
        let t = 39f32.to_radians().tan();
        assert!((fov_pixel_linear_scale(&view(1920, 1080)) - t).abs() < 1e-4);
        assert!((fov_pixel_linear_scale(&view(1280, 720)) - t).abs() < 1e-4);
        assert!((fov_pixel_linear_scale(&view(800, 600)) - t).abs() < 1e-4, "a small panel is still the whole screen");
        assert!((fov_pixel_linear_scale(&view(3840, 2160)) - t).abs() < 1e-4, "so is a large one");
        let literal = |w: i32, h: i32| t * (1080 / h + 1920 / w) as f32 * 0.5;
        assert!((literal(800, 600) - 1.5 * t).abs() < 1e-4, "control: the old rule");
        assert!((lod_scale(1.0, t) - 1.0 / (1.718_672_9 * t)).abs() < 1e-5);
        assert_eq!(lod_scale(1.0, 0.1), 1.0 / 0.785);
    }
}
