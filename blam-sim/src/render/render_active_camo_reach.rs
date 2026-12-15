//! Reach's active camouflage: `globals`' curves, and the constant and blend
//! `c_render_active_camo::render_object_callback` draws an object with.

use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagFunction;

use crate::math::function_definitions::tag_function_at;

/// `active camo[0]`'s third person curves.
#[derive(Debug)]
pub struct ReachCamo {
    distortion: TagFunction,
    transparency: TagFunction,
}

/// How one object's camo draws.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachCamoDraw {
    /// `k_ps_active_camo_factor` and `k_vs_active_camo_factor`.
    pub factor: [f32; 4],
    /// Opaque, depth written, with no lit base under it.
    pub opaque: bool,
}

/// `read` of `globals`' `active camo[0]`, the element Reach's and Halo 4's
/// camo both draw by, with its curves' reader (`camo value to …`'s
/// `function`); None without the globals or the element.
pub fn read_active_camo<T>(
    reader: &TagLoader,
    read: impl FnOnce(blam_tags::TagStruct<'_>, &dyn Fn(&str) -> Option<TagFunction>) -> Option<T>,
) -> Option<T> {
    let globals = reader.load("globals\\globals", "globals", *b"matg").ok()?;
    let root = globals.root();
    let camo = crate::tag_files::tag_fields::elements(root, "active camo")
        .into_iter()
        .next()?;
    let curve = |name: &str| tag_function_at(&camo.descend(name)?, "function");
    read(camo, &curve)
}

impl ReachCamo {
    pub fn read(reader: &TagLoader) -> Option<Self> {
        read_active_camo(reader, |_, curve| {
            Some(Self {
                distortion: curve("camo value to distortion")?,
                transparency: curve("camo value to transparency")?,
            })
        })
    }

    /// The draw at camo `amount` (the unit's 0 to 1, a byte in the game):
    /// `t = pin(1.25a - 0.25)` through both curves. Distortion is scaled to
    /// the 1152 by 720 screen the shader's offsets assume, and its Y turned
    /// over for a picture that runs up.
    pub fn draw(&self, amount: f32) -> ReachCamoDraw {
        let t = curve_input(amount);
        draw_of(
            self.distortion.evaluate(t, 0.0),
            self.transparency.evaluate(t, 0.0),
        )
    }
}

/// `render_object_callback`'s curve input: the camo byte, past its first
/// fifth.
fn curve_input(amount: f32) -> f32 {
    let amount = (amount.clamp(0.0, 1.0) * 255.0).trunc() / 255.0;
    (1.25 * amount - 0.25).clamp(0.0, 1.0)
}

fn draw_of(distortion: f32, transparency: f32) -> ReachCamoDraw {
    ReachCamoDraw {
        factor: [
            transparency.clamp(0.0, 1.0),
            distortion / 64.0,
            -distortion / 36.0,
            0.0,
        ],
        opaque: transparency >= 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camo_below_a_fifth_reads_the_curves_at_zero() {
        assert_eq!(curve_input(0.2), 0.0);
        assert_eq!(curve_input(1.0), 1.0);
        let half = curve_input(0.6);
        assert!(
            (half - (1.25 * (153.0 / 255.0) - 0.25)).abs() < 1e-6,
            "{half}"
        );
    }

    #[test]
    fn only_full_transparency_draws_opaque() {
        let full = draw_of(3.0, 1.0);
        assert!(full.opaque);
        assert!((full.factor[1] - 3.0 / 64.0).abs() < 1e-6);
        assert!((full.factor[2] + 3.0 / 36.0).abs() < 1e-6, "Y turned over");
        let part = draw_of(3.0, 0.5);
        assert!(!part.opaque);
        assert_eq!(part.factor[0], 0.5);
    }
}
