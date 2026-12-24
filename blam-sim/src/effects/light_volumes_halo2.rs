//! Halo 2's `light_volume`: sprites strung along a marker's forward, each a
//! quad facing the screen, stretched along the axis as the view turns side on.

use blam_tags::{TagFunction, TagLoadError, TagStruct};
use blam_tags_definitions::runtime::TagReference;

use crate::math::function_definitions::function_of;
use crate::effects::effect_world::CarriedNow;
use crate::effects::light_volumes::VolumeQuad;
use crate::effects::tag_image::TagImage;
use crate::render::rasterizer_glow::read_glow;
use crate::render::render_view::ViewFrame;
use crate::tag_files::runtime_tag::BuildContext;
use blam_tags::math::real_math::dot;
use crate::render::render_quads::facing_quad;
use crate::render::render_quads::screen_axes;

/// `sprites[256]`.
pub const MOST_SPRITES: usize = 256;

/// `s_light_volume_aspect`: how far a sprite stretches as the axis turns away.
#[derive(Debug, Clone)]
pub struct VolumeAspect {
    pub along: TagFunction,
    pub across: TagFunction,
    pub parallel_scale: f32,
    pub threshold: f32,
    pub exponent: f32,
}

/// Where a volume's sprites lie along it, as tool's postprocess decides.
#[derive(Debug, Clone, PartialEq)]
pub enum Spacing {
    /// Runtime flag 2: `index / (count - 1)`.
    Linear,
    /// Runtime flag 1: sprites growing geometrically between the radius
    /// function's ends, at the offsets a linear radius would give them.
    Geometric,
    /// Each sprite's offset at range 0 and 1, from tool's solver.
    Table(Vec<[f32; 2]>),
    /// No flag and no table: every sprite at offset 0.
    Nowhere,
}

/// One of a `light_volume`'s `volumes`.
#[derive(Debug, Clone)]
pub struct H2Volume {
    pub count: usize,
    pub fuzzy: bool,
    pub spacing: Spacing,
    pub offset: TagFunction,
    pub radius: TagFunction,
    pub brightness: TagFunction,
    pub color: TagFunction,
    pub facing: TagFunction,
    pub aspect: Option<VolumeAspect>,
    pub image: Option<TagImage>,
}

/// A flag of the tag's first volume, which speaks for them all: read from
/// the tag, so a first volume that fails to read doesn't hand it on to the
/// second.
pub fn first_volume_flag(volumes: &[TagStruct<'_>], wanted: &str) -> bool {
    volumes
        .first()
        .is_some_and(|volume| volume.has_flag("flags", wanted))
}

/// What a `light_volume` tag gives each volume placed from it.
#[derive(Debug)]
pub struct H2VolumeDefinition {
    pub volumes: Vec<H2Volume>,
    pub falloff: [f32; 2],
    /// The first volume's `scaled by marker`.
    pub scaled_by_marker: bool,
    /// The first volume's `not scaled by event duration`.
    pub not_scaled_by_duration: bool,
}

/// The `light_volume` at `path`, its volumes read with the globals' glow
/// (read once, on the first tag that loads, into `glow`).
pub(super) fn read_light_volume_halo2(cx: &BuildContext<'_>) -> Result<H2VolumeDefinition, TagLoadError> {
    let tag = cx.own()?;
    let glow = read_glow(cx);
    let root = tag.root();
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let volumes = root.elements("volumes");
    let scaled_by_marker = first_volume_flag(&volumes, "scaled by marker");
    let not_scaled_by_duration = first_volume_flag(&volumes, "not scaled by event duration");
    let volumes: Vec<H2Volume> = volumes
        .iter()
        .filter_map(|volume| read_volume(*volume, glow.as_ref()))
        .collect();
    Ok(H2VolumeDefinition {
        volumes,
        falloff: [
            real("falloff distance from camera"),
            real("cutoff distance from camera"),
        ],
        scaled_by_marker,
        not_scaled_by_duration,
    })
}

pub(super) fn tag_image(holder: TagStruct<'_>, glow: Option<&TagImage>) -> Option<TagImage> {
    holder.reference("bitmap").map_or_else(
        || glow.cloned(),
        |bitmap| Some(TagImage { bitmap: TagReference { group: Some(bitmap.group), path: bitmap.name.to_owned() }, image: 0 }),
    )
}

fn read_volume(
    volume: TagStruct<'_>,
    glow: Option<&TagImage>,
) -> Option<H2Volume> {
    let flagged = |wanted: &str| volume.has_flag("flags", wanted);
    let aspect = volume.elements("aspect").first().and_then(|aspect| {
        Some(VolumeAspect {
            along: function_of(*aspect, "along axis")?,
            across: function_of(*aspect, "away from axis")?,
            parallel_scale: aspect.read_real("parallel scale")?,
            threshold: aspect.read_real("parallel threshold angle")?,
            exponent: aspect.read_real("parallel exponent")?,
        })
    });
    let image = tag_image(volume, glow);
    let count = volume
        .read_int_any("sprite count")?
        .clamp(4, MOST_SPRITES as i128) as usize;
    let radius = function_of(volume, "radius function")?;
    let setting = |name: &str| {
        volume
            .read_real(&format!("{name}*"))
            .or_else(|| volume.read_real(name))
            .unwrap_or(0.0)
    };
    let integer = |name: &str| {
        volume
            .read_int_any(&format!("{name}*"))
            .or_else(|| volume.read_int_any(name))
            .unwrap_or(0)
    };
    let solver = Solver {
        min_fraction: setting("radius frac min").clamp(0.00390625, 1.0),
        spacing: integer("x-buffer spacing").clamp(1, 256) as usize,
        min_iterations: integer("x-buffer min iterations").clamp(1, 256) as usize,
        max_iterations: 0,
        tolerance: setting("x-delta max error").clamp(0.001, 0.1),
    };
    let solver = Solver {
        // Clamped before the cast, as its neighbours are: a negative count
        // would otherwise wrap to the most iterations.
        max_iterations: (integer("x-buffer max iterations").clamp(1, 256) as usize)
            .max(solver.min_iterations),
        ..solver
    };
    let forced = |wanted: &str| flagged(wanted);
    Some(H2Volume {
        count,
        fuzzy: flagged("fuzzy"),
        spacing: postprocessed_spacing(
            &radius,
            count,
            [
                forced("force linear radius function"),
                forced("force linear offset"),
                forced("force differential evaluation"),
            ],
            &solver,
        ),
        offset: function_of(volume, "offset function")?,
        radius,
        brightness: function_of(volume, "brightness function")?,
        color: function_of(volume, "color function")?,
        facing: function_of(volume, "facing function")?,
        aspect,
        image,
    })
}

/// `(cutoff - distance) / (cutoff - falloff)`, or all of it with no range.
pub fn camera_fade([falloff, cutoff]: [f32; 2], distance: f32) -> f32 {
    if cutoff <= falloff {
        1.0
    } else {
        ((cutoff - distance) / (cutoff - falloff)).clamp(0.0, 1.0)
    }
}

/// `sub_94BE80`: how much of the aspect applies, by how side on the axis is.
pub fn aspect_amount(threshold_radians: f32, exponent: f32, facing_cosine: f32) -> f32 {
    let side_on =
        (facing_cosine.clamp(0.0, 1.0).acos() * 2.0 / std::f32::consts::PI).clamp(0.0, 1.0);
    let threshold = (threshold_radians * 2.0 / std::f32::consts::PI).clamp(0.0, 0.9999);
    let amount = ((side_on - threshold) / (1.0 - threshold)).clamp(0.0, 1.0);
    if amount > 0.0 && exponent > 0.0 {
        amount.powf(exponent)
    } else if amount > 0.0 {
        1.0
    } else {
        0.0
    }
}

/// The `x-buffer` settings of tool's offset solver.
#[derive(Debug, Clone, Copy)]
pub struct Solver {
    pub min_fraction: f32,
    pub spacing: usize,
    pub min_iterations: usize,
    pub max_iterations: usize,
    pub tolerance: f32,
}

/// Tool's `light_volume_volume_block` postprocess (`sub_B16260`), on the
/// radius function: `force differential evaluation` drops both forcing flags
/// and sets no runtime flag; else linear when forced or the radius cannot
/// space anything, geometric when forced or the radius is identity or linear.
/// The table is solved only when neither forcing flag stands.
pub fn postprocessed_spacing(
    radius: &TagFunction,
    count: usize,
    [linear_radius, linear_offset, differential]: [bool; 3],
    solver: &Solver,
) -> Spacing {
    let (linear_radius, linear_offset) = if differential {
        (false, false)
    } else {
        (linear_radius, linear_offset)
    };
    let h2 = radius.as_h2();
    let kind = h2.map(|h2| h2.function_type());
    let (low, high) = h2.map_or((0.0, 1.0), |h2| {
        (h2.clamp_range_min(), h2.clamp_range_max())
    });
    use blam_tags::tag_function::FunctionType;
    let flag = if differential {
        None
    } else if linear_offset
        || kind == Some(FunctionType::Constant)
        || low < 0.0
        || high < 0.0
        || low == high
        || solver.min_fraction == 1.0
        || count == 0
    {
        Some(Spacing::Linear)
    } else if linear_radius || matches!(kind, Some(FunctionType::Identity | FunctionType::Linear)) {
        Some(Spacing::Geometric)
    } else {
        None
    };
    // The renderer takes the flags first, and the table only without them.
    flag.unwrap_or_else(|| {
        if linear_radius || linear_offset {
            Spacing::Nowhere
        } else {
            Spacing::Table(solve_offsets(radius, count, solver, (low, high)))
        }
    })
}

/// The solver of `sub_B16260`: samples start even; each pass sizes them by the
/// radius function (normalized, at least `min_fraction`), then moves each to
/// its share of the running sum, until the largest move against its own
/// radius is under the tolerance past the minimum passes, or out of passes.
/// Every `spacing`th sample is a sprite's offset, at range 0 and range 1.
pub fn solve_offsets(
    radius: &TagFunction,
    count: usize,
    solver: &Solver,
    (low, high): (f32, f32),
) -> Vec<[f32; 2]> {
    let last = solver.spacing * (count - 1);
    let normal = if high > 0.0 || low > 0.0 {
        1.0 / high.max(low)
    } else {
        1.0
    };
    let mut table = vec![[0.0; 2]; count];
    for range in 0..2 {
        let (mut x, mut r, mut sum) = (
            vec![0.0f32; last + 1],
            vec![0.0f32; last + 1],
            vec![0.0f32; last + 1],
        );
        let mut solved = false;
        for pass in 0..solver.max_iterations {
            let mut worst = 0.0f32;
            let mut done = false;
            for at in 0..=last {
                if pass == 0 {
                    x[at] = at as f32 / last as f32;
                    continue;
                }
                let moved = sum[at] / sum[last];
                let change = (moved - x[at]).abs();
                x[at] = moved;
                worst = worst.max(change / r[at]);
                let finished = pass + 1 == solver.max_iterations
                    || (pass + 1 >= solver.min_iterations && solver.tolerance >= worst);
                if at == last && finished {
                    for (sprite, entry) in table.iter_mut().enumerate() {
                        entry[range] = x[sprite * solver.spacing];
                    }
                    done = true;
                }
            }
            if done {
                solved = true;
                break;
            }
            for at in 0..=last {
                let size = radius.evaluate(x[at], range as f32) * normal;
                r[at] = if solver.min_fraction <= size {
                    size.min(1.0)
                } else {
                    solver.min_fraction
                };
                sum[at] = r[at] + if at > 0 { sum[at - 1] } else { 0.0 };
            }
        }
        // One pass only lays the samples out even, and the finished check
        // is never reached, so they are the offsets as they stand.
        if !solved {
            for (sprite, entry) in table.iter_mut().enumerate() {
                entry[range] = x[sprite * solver.spacing];
            }
        }
    }
    table
}

/// `sub_94C8C0`'s geometric spacing for one frame: the radius function's ends
/// at this range, the smaller held to a 256th of the larger, and each sprite's
/// radius a step of `(r1 / r0)^(1 / (count - 1))` on, read back as the offset
/// a straight line from r0 to r1 gives it.
#[derive(Debug, Clone, Copy)]
pub struct Geometric {
    pub first: f32,
    pub ratio: f32,
    pub scale: f32,
    pub shift: f32,
}

impl Geometric {
    pub fn of(radius: &TagFunction, count: usize, range: f32) -> Self {
        let (mut r0, mut r1) = (radius.evaluate(0.0, range), radius.evaluate(1.0, range));
        if r1 <= r0 {
            if r1 <= r0 * 0.00390625 {
                r1 = r0 * 0.00390625;
            }
        } else if r0 <= r1 * 0.00390625 {
            r0 = r1 * 0.00390625;
        }
        let ratio = if r0.abs() >= 0.0001 {
            (r1 / r0).powf(1.0 / (count - 1) as f32)
        } else {
            1.0
        };
        let scale = if (r0 - r1).abs() < 0.0001 {
            1.0
        } else {
            1.0 / (r1 - r0)
        };
        Self {
            first: r0,
            ratio,
            scale,
            shift: -(r0 * scale),
        }
    }

    pub fn place(&self, sprite: usize) -> f32 {
        self.scale * self.first * self.ratio.powi(sprite as i32) + self.shift
    }
}

impl H2Volume {
    /// Where sprite `sprite` lies along the volume, at `range`.
    pub fn place_along(&self, sprite: usize, range: f32, geometric: Option<&Geometric>) -> f32 {
        match &self.spacing {
            Spacing::Linear => sprite as f32 / (self.count - 1) as f32,
            Spacing::Geometric => geometric.map_or(0.0, |geometric| geometric.place(sprite)),
            Spacing::Table(table) => table
                .get(sprite)
                .map_or(0.0, |[low, high]| (1.0 - range) * low + high * range),
            Spacing::Nowhere => 0.0,
        }
    }

    pub fn fuzzy(&self) -> bool {
        self.fuzzy
    }

}

impl H2VolumeDefinition {
    pub(super) fn heap_bytes(&self) -> usize {
        self.volumes.capacity() * (size_of::<H2Volume>() + 5 * 96)
            + self.volumes.iter().map(|volume| match &volume.spacing {
                Spacing::Table(table) => table.capacity() * size_of::<[f32; 2]>(),
                Spacing::Linear | Spacing::Geometric | Spacing::Nowhere => 0,
            }).sum::<usize>()
    }

    /// `rasterizer_light_volume_render`, as a quad a sprite.
    pub(super) fn quads(
        &self,
        now: &CarriedNow<'_>,
        progress: Option<f32>,
        view: &ViewFrame,
        quads: &mut Vec<VolumeQuad>,
    ) {
        let duration = if self.not_scaled_by_duration { 1.0 } else { 1.0 - progress.unwrap_or(0.0) };
        let tint = now.change_color.unwrap_or([1.0; 3]).map(|channel| channel * duration);
        let brightness = now.scales[0].or_zero() * if now.made_by_effect { now.scales[1].or_zero() } else { 1.0 };
        let axis = [now.frame[0], now.frame[1], now.frame[2]];
        let forward = blam_tags::math::real_math::clamped_unit(axis);
        let origin = [now.frame[9], now.frame[10], now.frame[11]];
        let scale = if !now.made_by_effect && self.scaled_by_marker { dot(axis, axis).sqrt() } else { 1.0 };
        let to_eye: [f32; 3] = std::array::from_fn(|axis| view.eye[axis] - origin[axis]);
        let distance = dot(to_eye, to_eye).sqrt();
        let unit_eye = to_eye.map(|axis| axis / distance.max(f32::EPSILON));
        let brightness = camera_fade(self.falloff, distance) * brightness;
        if brightness <= 0.0 {
            return;
        }
        let draw = VolumeDraw { origin, forward, marker_scale: scale, tint_by: tint, brightness, to_eye, unit_eye };
        for (image, volume) in (0..).zip(&self.volumes) {
            volume.quads(image, &draw, view, quads);
        }
    }
}

struct VolumeDraw {
    origin: [f32; 3],
    forward: [f32; 3],
    marker_scale: f32,
    tint_by: [f32; 3],
    brightness: f32,
    to_eye: [f32; 3],
    unit_eye: [f32; 3],
}

impl H2Volume {
    fn quads(&self, image: u16, draw: &VolumeDraw, view: &ViewFrame, quads: &mut Vec<VolumeQuad>) {
        let &VolumeDraw { origin, forward, marker_scale, tint_by, brightness, to_eye, unit_eye } = draw;
        let volume = self;
        let facing_cosine = dot(unit_eye, forward).abs();
        let facing = 1.0
            - volume
                .facing
                .evaluate((1.0 - facing_cosine).clamp(0.0, 1.0), 0.0);
        let amount = volume.aspect.as_ref().map_or(0.0, |aspect| {
            aspect_amount(aspect.threshold, aspect.exponent, facing_cosine)
        });
        // `light_volume_sprite_aspect`: only a volume stretching along its
        // axis turns its quads to lie along it, as the axis runs on the
        // screen (both ends projected; here the projection's derivative at
        // the origin, which points the same way).
        let (cos, sin) = if amount > 0.0 {
            let depth = dot(to_eye, view.forward).abs().max(f32::EPSILON);
            let toward = dot(forward, view.forward);
            let (x, y) = (-dot(to_eye, view.right), -dot(to_eye, view.up));
            let across = dot(forward, view.right) * depth - x * toward;
            let up = dot(forward, view.up) * depth - y * toward;
            let length = (across * across + up * up).sqrt();
            if length > 0.0 {
                (across / length, up / length)
            } else {
                (1.0, 0.0)
            }
        } else {
            (1.0, 0.0)
        };
        let (side, lift) = screen_axes(cos, sin, view);
        let geometric = (volume.spacing == Spacing::Geometric)
            .then(|| Geometric::of(&volume.radius, volume.count, facing));
        quads.extend((0..volume.count).filter_map(|sprite| {
                let along = volume.place_along(sprite, facing, geometric.as_ref());
                let offset = volume.offset.evaluate(along, facing) * marker_scale;
                let radius = volume.radius.evaluate(along, facing) * marker_scale;
                let shine = volume.brightness.evaluate(along, facing);
                let (wide, high) = volume.aspect.as_ref().map_or((1.0, 1.0), |aspect| {
                    let base = aspect.parallel_scale;
                    if amount <= 0.0 {
                        (base, base)
                    } else {
                        (
                            base - (base - aspect.along.evaluate(along, facing)) * amount,
                            base - (base - aspect.across.evaluate(along, facing)) * amount,
                        )
                    }
                });
                // `rasterizer_light_volume_draw_sprites` never draws a sprite
                // narrower along the axis than across it.
                let (half_wide, half_high) = ((radius * wide).max(radius * high), radius * high);
                if half_wide <= 0.0 || half_high <= 0.0 {
                    return None;
                }
                let alpha = (shine * brightness).clamp(0.0, 1.0);
                let color = volume.color.evaluate_color(along, facing);
                let tint = std::array::from_fn::<f32, 3, _>(|channel| {
                    [color.red, color.green, color.blue][channel].clamp(0.0, 1.0)
                        * tint_by[channel]
                        * alpha
                });
                let center: [f32; 3] =
                    std::array::from_fn(|axis| origin[axis] + forward[axis] * offset);
                // `widget_light_volume`'s pixel shader: colour by its alpha by the
                // map's colour, and an alpha of 0, so under `ONE, INV_SRC_ALPHA`
                // it only adds light and never darkens what is behind.
                let color = [tint[0], tint[1], tint[2], 0.0];
                Some(VolumeQuad { image, ..facing_quad(center, side, lift, [half_wide, half_high], color) })
            }));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;
    use blam_tags::tag_function::{FunctionType, H2Function};

    use crate::effects::light_volumes::light_volume_definitions::LightVolumeDefinition;
    use crate::tag_files::test_kits;

    /// With one pass the samples stay where they start, even, and those are
    /// the offsets, not a table left at 0.
    #[test]
    fn a_single_pass_solve_spaces_the_sprites_evenly() {
        let radius = TagFunction::from(H2Function::new(FunctionType::Identity));
        let solver = Solver { min_fraction: 0.25, spacing: 2, min_iterations: 1, max_iterations: 1, tolerance: 0.01 };
        let table = solve_offsets(&radius, 5, &solver, (0.0, 1.0));
        for (sprite, entry) in table.iter().enumerate() {
            let even = sprite as f32 / 4.0;
            assert!((entry[0] - even).abs() < 1e-6 && (entry[1] - even).abs() < 1e-6, "{table:?}");
        }
    }

    /// `sub_94C8C0`: geometric places run from 0 to 1, closer at the small end.
    #[test]
    fn geometric_sprites_run_from_the_start_to_the_end() {
        let geometric = Geometric { first: 0.5, ratio: 2.0f32.powf(1.0 / 3.0), scale: 2.0, shift: -1.0 };
        assert!(geometric.place(0).abs() < 1e-6);
        assert!((geometric.place(3) - 1.0).abs() < 1e-5, "r0 0.5 to r1 1.0 over four sprites");
        assert!(geometric.place(1) < 1.0 / 3.0, "the small end packs closer");
    }

    /// With `BLAM_TEST_H2EK`: every table tool's solver leaves a light volume
    /// climbs from the start toward the end, within 0 to 1.
    #[test]
    fn every_solved_table_climbs() {
        let Some(root) = test_kits::kit_root(GameId::Halo2) else { return };
        let Some(kit) = test_kits::kit(GameId::Halo2) else { return };
        let mut tables = 0;
        for name in test_kits::tags_under(&root, &root, "light_volume") {
            let Ok(definition) = kit.tags().runtime::<LightVolumeDefinition>((b"MGS2", name.as_str()), &()) else { continue };
            let LightVolumeDefinition::Halo2(definition) = &*definition else { panic!("{name}: not a Halo 2 volume") };
            for volume in &definition.volumes {
                let Spacing::Table(table) = &volume.spacing else { continue };
                tables += 1;
                for range in 0..2 {
                    let column: Vec<f32> = table.iter().map(|entry| entry[range]).collect();
                    assert!(column.windows(2).all(|pair| pair[1] >= pair[0] - 1e-5), "{name}: {column:?}");
                    assert!(column.iter().all(|x| (0.0..=1.0 + 1e-5).contains(x)), "{name}: {column:?}");
                }
            }
        }
        assert!(tables > 0, "no volume needed the solver");
    }

    /// Whole nearer than the falloff distance, gone past the cutoff, and
    /// between them in a line; no range is no fade.
    #[test]
    fn a_volume_goes_out_between_its_camera_distances() {
        assert_eq!(camera_fade([90.0, 100.0], 80.0), 1.0);
        assert_eq!(camera_fade([90.0, 100.0], 95.0), 0.5);
        assert_eq!(camera_fade([90.0, 100.0], 120.0), 0.0);
        assert_eq!(camera_fade([0.0, 0.0], 500.0), 1.0, "no range is no fade");
    }

    /// `sub_94BE80`: none end on, all side on, none short of the threshold, and
    /// the exponent on the share past it.
    #[test]
    fn the_aspect_comes_in_as_the_axis_turns_side_on() {
        assert_eq!(aspect_amount(0.0, 1.0, 1.0), 0.0, "end on, none");
        assert!((aspect_amount(0.0, 1.0, 0.0) - 1.0).abs() < 1e-5, "side on, all");
        assert_eq!(aspect_amount(std::f32::consts::FRAC_PI_4, 1.0, 0.9), 0.0, "short of the threshold");
        let half = aspect_amount(0.0, 2.0, std::f32::consts::FRAC_PI_4.cos());
        assert!((half - 0.25).abs() < 1e-5, "{half}");
    }
}
