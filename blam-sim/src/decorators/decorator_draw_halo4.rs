//! What Halo 4's decorator draw decides without the GPU
//! (`c_structure_renderer::render_decorators`, M `0x1408FA170`;
//! `c_decorator_lod_renderer::render`, M `0x1408F9E20`): the per-BSP sun the
//! decorators read, the `S` the LOD distances are scaled by, a block's cull, the
//! LOD choice and how each level draws (stencil mode and reference of
//! `rasterizer_stipple_set_fade_byte`). The draw itself is blam-render's
//! `decorators::decorators_halo4`.

use crate::decorators::decorator_tag_definitions::DecoratorSetDefinition;

/// The per-BSP sun the decorators read: `(direction with w, intensity)` of the
/// `baked` floating-shadow light, its direction and color.
pub fn decorator_sun_term(baked: Option<([f32; 3], [f32; 3])>) -> ([f32; 4], [f32; 4]) {
    match baked {
        Some((d, i)) => {
            let dir = [-d[0], -d[1], -d[2]];
            let m = (i[0] + i[1] + i[2]) / 3.0 / std::f32::consts::PI;
            ([dir[0], dir[1], dir[2], 1.0 / dir[2].max(0.001)], [m, m, m, 0.0])
        }
        None => ([0.0, 0.0, 1.0, 1.0], [0.0; 4]),
    }
}

/// `S`, what every distance of a set is multiplied by: for the throttle's
/// `decorator fade dist scale` `t` and the tangent `f` of half the vertical
/// field of view.
pub fn lod_scale(t: f32, f: f32) -> f32 {
    t / (1.718_672_9 * f).max(0.785)
}

/// The LOD fields of one set: start and end of each level, 0 for a level it
/// does not have, and early cull. The fourth end is the one a block is culled
/// by, whatever the set's levels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorLods {
    pub starts: [f32; 4],
    pub ends: [f32; 4],
    pub early_cull: f32,
}

impl DecoratorLods {
    pub fn of(set: &DecoratorSetDefinition) -> Self {
        let mut lods = Self { early_cull: set.early_cull, ..Self::default() };
        for ((start, end), level) in lods.starts.iter_mut().zip(&mut lods.ends).zip(&set.levels) {
            (*start, *end) = (level.lod.start, level.lod.end);
        }
        lods.ends[3] = set.block_cull_end;
        lods
    }
}

/// Whether a block at `distance` from the camera (its sphere's center) is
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
    /// inverse of z; without one, up and dark.
    #[test]
    fn the_decorator_sun_follows_the_lightmap() {
        let (d, i) = decorator_sun_term(Some(([0.0, 0.0, -1.0], [3.0, 6.0, 9.0])));
        assert_eq!(d, [0.0, 0.0, 1.0, 1.0]);
        assert!((i[0] - 6.0 / std::f32::consts::PI).abs() < 1e-6 && i[0] == i[2]);
        let (low, _) = decorator_sun_term(Some(([1.0, 0.0, 0.0], [1.0; 3])));
        assert!((low[3] - 1000.0).abs() < 0.01, "w clamps at 1/0.001");
        assert_eq!(decorator_sun_term(None), ([0.0, 0.0, 1.0, 1.0], [0.0; 4]));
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

    /// Looking closer than the game's own view reaches no farther.
    #[test]
    fn the_distances_shrink_with_a_wider_view_only() {
        let wide = 39f32.to_radians().tan();
        assert!((lod_scale(1.0, wide) - 1.0 / (1.718_672_9 * wide)).abs() < 1e-5);
        assert_eq!(lod_scale(1.0, 0.1), 1.0 / 0.785);
    }

    /// A set of two levels chooses nothing past the second, and its blocks are
    /// still culled by the fourth end its tag stores.
    #[test]
    fn a_set_with_fewer_levels_keeps_its_cull_end() {
        use crate::decorators::decorator_tag_definitions::{DecoratorLevel, DecoratorLod, DecoratorType};
        let lod = |start, end| DecoratorLod { start, end, ..DecoratorLod::default() };
        let mut set = DecoratorSetDefinition::of_types(vec![DecoratorType::default()]);
        set.levels = vec![DecoratorLevel { model: Some(0), lod: lod(10.0, 13.0) }, DecoratorLevel { model: Some(1), lod: lod(19.0, 21.0) }];
        set.block_cull_end = 15.0;
        let lods = DecoratorLods::of(&set);
        assert_eq!((lods.starts, lods.ends), ([10.0, 19.0, 0.0, 0.0], [13.0, 21.0, 0.0, 15.0]));
        assert_eq!(decorator_lod(&lods, 15.0, 1.0).map(|choice| choice.0), Some(1));
        assert_eq!(decorator_lod(&lods, 22.0, 1.0), None);
        assert!(block_culled(&lods, 1.0, 17.0, 1.0) && !block_culled(&lods, 1.0, 15.5, 1.0));
    }
}
