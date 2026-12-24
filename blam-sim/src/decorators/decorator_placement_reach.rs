//! Where the preview stands a set's decorators: a patch of flat ground
//! filled the way the game's brush fills one.
//!
//! Reach's `place_randomized_decorator` (360 0x82796b70) and Halo 4's (360
//! 0x83a71e28) give each placement a random hover along the ground's normal,
//! motion in the type's wind range, a spin about the up axis when the type
//! rotates at random, a tilt in its range about a random level axis, a scale
//! in its range, a random mix of its three colors and a ground tint in its
//! range. Halo 3's placement is Sapien's, which no database here holds, and
//! its placements in the kit's levels land within the same ranges. The
//! ground here is flat, so aligning to its normal changes nothing, nor does
//! `rotate x axis down`, which turns the model's x down the ground's slope.
//! Reach's and Halo 4's `align random` turns up to a random direction.

use std::collections::HashMap;

use blam_tags::math::real_math::cross;

use super::decorator_placement::Placement;
use super::decorator_tag_definitions::DecoratorSetDefinition;
use crate::math::random_math::Random;

/// What the patch is filled with, and how its stand-ins for a level draw it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    /// The patch's edge, in world units, centered on the origin.
    pub size: f32,
    /// How many decorators it tries to stand.
    pub count: usize,
    pub seed: u32,
    /// Whether the game's fade with distance draws (the Distance card).
    pub fade: bool,
    /// How bright the light a level would bake into each decorator is, as a
    /// share of the stand-in's (the Lighting card).
    pub light: f32,
    /// Whether the wind sways what its shader sways (the Wind card).
    pub sway: bool,
    /// Reach's and Halo 4's level drawn whole while the fade is off, and by
    /// Solid and Textured: 0 the nearest (the Distance card).
    pub level: usize,
    /// The types left out of the patch (the Types card): their placements
    /// are neither packed nor drawn ([`shown_placements`]).
    pub hidden: TypeSet,
}

/// Some of a decorator set's types, by index. A set holds at most 254
/// (`global_decorator_type_block`, `BYTE_MAX-1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TypeSet([u64; 4]);

impl TypeSet {
    /// Adds `index`; one past what a set holds is not kept.
    pub fn insert(&mut self, index: usize) {
        if let Some(word) = self.0.get_mut(index / 64) {
            *word |= 1 << (index % 64);
        }
    }

    pub fn contains(&self, index: usize) -> bool {
        self.0.get(index / 64).is_some_and(|word| word & (1 << (index % 64)) != 0)
    }

    pub fn is_empty(&self) -> bool {
        self.0 == [0; 4]
    }
}

impl Default for Layout {
    fn default() -> Self {
        Self {
            size: 4.0,
            count: 250,
            seed: 1,
            fade: false,
            light: 1.0,
            sway: true,
            level: 0,
            hidden: TypeSet::default(),
        }
    }
}

/// Tries per decorator before the patch is called full: a spot too close to
/// another of its type is drawn again.
const TRIES: usize = 30;

/// The spots each type has taken, filed by a grid of its own spacing, so a
/// candidate is checked against the nine cells around it rather than every
/// placement of its type: anything nearer than the spacing is in one of them.
#[derive(Default)]
struct Spacing {
    cells: HashMap<(usize, i64, i64), Vec<[f32; 2]>>,
}

impl Spacing {
    fn cell(spacing: f32, spot: [f32; 2]) -> (i64, i64) {
        ((spot[0] / spacing).floor() as i64, (spot[1] / spacing).floor() as i64)
    }

    /// Whether `spot` keeps `spacing` from every spot its type has taken. No
    /// spacing keeps every spot clear, and files nothing.
    fn clear(&self, type_index: usize, spacing: f32, spot: [f32; 2]) -> bool {
        if spacing <= 0.0 {
            return true;
        }
        let (cx, cy) = Self::cell(spacing, spot);
        (cx - 1..=cx + 1).all(|x| {
            (cy - 1..=cy + 1).all(|y| {
                self.cells.get(&(type_index, x, y)).is_none_or(|spots| {
                    spots.iter().all(|other| {
                        let [dx, dy] = [other[0] - spot[0], other[1] - spot[1]];
                        dx * dx + dy * dy >= spacing * spacing
                    })
                })
            })
        })
    }

    fn take(&mut self, type_index: usize, spacing: f32, spot: [f32; 2]) {
        if spacing > 0.0 {
            let (x, y) = Self::cell(spacing, spot);
            self.cells.entry((type_index, x, y)).or_default().push(spot);
        }
    }
}

/// The placements of [`scatter`] whose types `layout` shows. A hidden type
/// still takes its draws, so the others keep their places.
pub fn shown_placements(set: &DecoratorSetDefinition, layout: Layout) -> Vec<Placement> {
    let mut placements = scatter(set, layout);
    if !layout.hidden.is_empty() {
        placements.retain(|placement| !layout.hidden.contains(placement.type_index));
    }
    placements
}

/// The placements `layout` asks for: each a type picked by its placement
/// weight (evenly where the types have none), kept `minimum distance between
/// decorators` from the others of its type.
pub fn scatter(set: &DecoratorSetDefinition, layout: Layout) -> Vec<Placement> {
    if set.types.is_empty() {
        return Vec::new();
    }
    let weights: Vec<f32> = set
        .types
        .iter()
        .map(|kind| kind.placement_weight.unwrap_or(1.0).max(0.0))
        .collect();
    let total: f32 = weights.iter().sum();
    let mut random = Random(layout.seed);
    let mut placements: Vec<Placement> = Vec::with_capacity(layout.count);
    let mut taken = Spacing::default();
    let half = layout.size * 0.5;
    for _ in 0..layout.count {
        let type_index = pick(&weights, total, &mut random);
        let kind = &set.types[type_index];
        let spacing = kind.minimum_distance.max(0.0);
        let spot = (0..TRIES).find_map(|_| {
            let spot = [random.range(-half, half), random.range(-half, half)];
            taken.clear(type_index, spacing, spot).then_some(spot)
        });
        let Some([x, y]) = spot else {
            continue;
        };
        taken.take(type_index, spacing, [x, y]);
        let hover = random.range(kind.hover[0], kind.hover[1]);
        let spin = if kind.random_rotation {
            random.range(0.0, std::f32::consts::TAU)
        } else {
            0.0
        };
        let tilt = random.range(kind.tilt[0], kind.tilt[1]).to_radians();
        let tilt_axis = random.range(0.0, std::f32::consts::TAU);
        let mut rotation = multiply(
            about([tilt_axis.cos(), tilt_axis.sin(), 0.0], tilt),
            about([0.0, 0.0, 1.0], spin),
        );
        // Then up turned to the ground's normal (on flat ground, up), or to
        // a random direction.
        if kind.align_random {
            rotation = multiply(up_to(random.direction()), rotation);
        }
        let scale = random.range(kind.scale[0], kind.scale[1]);
        let motion = random.range(kind.wind[0], kind.wind[1]);
        let tint = mix(kind.colors, &mut random);
        let ground_tint = random.range(kind.ground_tint[0], kind.ground_tint[1]);
        placements.push(Placement {
            type_index,
            position: [x, y, hover],
            rotation,
            scale,
            motion,
            tint,
            ground_tint,
        });
    }
    placements
}

/// A type by its weight, the first when no type has any.
fn pick(weights: &[f32], total: f32, random: &mut Random) -> usize {
    if total <= 0.0 {
        return 0;
    }
    let mut left = random.unit() * total;
    for (index, weight) in weights.iter().enumerate() {
        if left < *weight {
            return index;
        }
        left -= weight;
    }
    weights
        .iter()
        .rposition(|weight| *weight > 0.0)
        .unwrap_or(0)
}

/// A random point between three colors, each mix as likely as another.
fn mix(colors: [[f32; 3]; 3], random: &mut Random) -> [f32; 3] {
    let (mut u, mut v) = (random.unit(), random.unit());
    if u + v > 1.0 {
        (u, v) = (1.0 - u, 1.0 - v);
    }
    let w = 1.0 - u - v;
    std::array::from_fn(|channel| {
        colors[0][channel] * w + colors[1][channel] * u + colors[2][channel] * v
    })
}

/// The least turn of up onto the unit `direction`
/// (`quaternion_from_unit_vectors`); straight down, half a turn about x.
fn up_to(direction: [f32; 3]) -> [f32; 4] {
    let [x, y, z] = direction;
    // up × direction, and up · direction.
    let axis = [-y, x, 0.0];
    let length = (x * x + y * y).sqrt();
    if length < 1e-6 {
        return if z > 0.0 {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            about([1.0, 0.0, 0.0], std::f32::consts::PI)
        };
    }
    about(axis.map(|value| value / length), z.clamp(-1.0, 1.0).acos())
}

/// The turn by `angle` radians about the unit `axis`, `[x, y, z, w]`.
fn about(axis: [f32; 3], angle: f32) -> [f32; 4] {
    let (sin, cos) = (angle * 0.5).sin_cos();
    [axis[0] * sin, axis[1] * sin, axis[2] * sin, cos]
}

/// `a` after `b`: the turn that applies `b`, then `a`.
fn multiply(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

/// `vector` turned by the unit quaternion `rotation`.
pub fn rotate(rotation: [f32; 4], vector: [f32; 3]) -> [f32; 3] {
    let [x, y, z, w] = rotation;
    let q = [x, y, z];
    let t = cross(q, vector).map(|value| value * 2.0);
    let u = cross(q, t);
    std::array::from_fn(|axis| vector[axis] + w * t[axis] + u[axis])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_turn_about_up_spins_level_axes_and_keeps_up() {
        let quarter = about([0.0, 0.0, 1.0], std::f32::consts::FRAC_PI_2);
        let turned = rotate(quarter, [1.0, 0.0, 0.0]);
        assert!(
            (turned[0]).abs() < 1e-6 && (turned[1] - 1.0).abs() < 1e-6,
            "{turned:?}"
        );
        let up = rotate(quarter, [0.0, 0.0, 1.0]);
        assert!((up[2] - 1.0).abs() < 1e-6);
        // Applying `b` then `a` is one turn of both.
        let both = multiply(quarter, quarter);
        let half = rotate(both, [1.0, 0.0, 0.0]);
        assert!((half[0] + 1.0).abs() < 1e-5, "{half:?}");
    }

    #[test]
    fn a_mix_of_three_colors_stays_between_them() {
        let mut random = Random(7);
        let colors = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for _ in 0..1000 {
            let mixed = mix(colors, &mut random);
            assert!(mixed.iter().all(|channel| (0.0..=1.0).contains(channel)));
            assert!((mixed.iter().sum::<f32>() - 1.0).abs() < 1e-5);
        }
    }

    /// The grid answers what checking every taken spot of the type answers,
    /// for spots on cell edges and either side of zero, at several spacings.
    #[test]
    fn the_spacing_grid_answers_as_checking_every_spot_does() {
        let mut random = Random(11);
        for spacing in [0.0, 0.05, 0.5, 1.0, 3.0] {
            let mut grid = Spacing::default();
            let mut all: Vec<(usize, [f32; 2])> = Vec::new();
            for step in 0..2000 {
                let type_index = step % 2;
                let spot = if step % 7 == 0 {
                    // On a cell edge.
                    [spacing * (step % 5) as f32 - 2.0 * spacing, -spacing]
                } else {
                    [random.range(-4.0, 4.0), random.range(-4.0, 4.0)]
                };
                let brute = all.iter().filter(|(kind, _)| *kind == type_index).all(|(_, other)| {
                    let [dx, dy] = [other[0] - spot[0], other[1] - spot[1]];
                    dx * dx + dy * dy >= spacing * spacing
                });
                assert_eq!(grid.clear(type_index, spacing, spot), brute, "spacing {spacing}, {spot:?}");
                if brute {
                    grid.take(type_index, spacing, spot);
                    all.push((type_index, spot));
                }
            }
        }
    }

    #[test]
    fn types_are_picked_by_weight_and_kept_apart() {
        use crate::decorators::decorator_tag_definitions::DecoratorType;
        let kind = |weight: f32, spacing: f32| DecoratorType {
            scale: [1.0, 1.0],
            minimum_distance: spacing,
            placement_weight: Some(weight),
            ..Default::default()
        };
        let set = DecoratorSetDefinition::of_types(vec![kind(3.0, 0.5), kind(1.0, 0.0), kind(0.0, 0.0)]);
        let layout = Layout {
            size: 20.0,
            count: 400,
            seed: 3,
            ..Default::default()
        };
        let placements = scatter(&set, layout);
        let count = |type_index| {
            placements
                .iter()
                .filter(|placement| placement.type_index == type_index)
                .count()
        };
        assert_eq!(count(2), 0, "a type of no weight is never picked");
        assert!(count(0) > 2 * count(1), "{} against {}", count(0), count(1));
        let first: Vec<_> = placements
            .iter()
            .filter(|placement| placement.type_index == 0)
            .collect();
        for (index, a) in first.iter().enumerate() {
            for b in &first[index + 1..] {
                let distance = ((a.position[0] - b.position[0]).powi(2)
                    + (a.position[1] - b.position[1]).powi(2))
                .sqrt();
                assert!(distance >= 0.5, "{distance}");
            }
        }
        assert_eq!(
            scatter(&set, layout),
            placements,
            "a seed lays the same patch every time"
        );
    }

    /// A type hidden on the Types card is left out of the patch, and the
    /// others stand where they stood. The control: nothing hidden is the
    /// whole scatter.
    #[test]
    fn hidden_types_leave_the_patch_and_the_others_keep_their_places() {
        use crate::decorators::decorator_tag_definitions::DecoratorType;
        let kind = DecoratorType { scale: [1.0, 1.0], ..Default::default() };
        let set = DecoratorSetDefinition::of_types(vec![kind.clone(), kind.clone(), kind]);
        let layout = Layout { size: 10.0, count: 90, ..Default::default() };
        let all = scatter(&set, layout);
        assert_eq!(shown_placements(&set, layout), all, "control: nothing hidden");
        let mut hidden = TypeSet::default();
        hidden.insert(1);
        let shown = shown_placements(&set, Layout { hidden, ..layout });
        let kept: Vec<_> = all.iter().filter(|placement| placement.type_index != 1).copied().collect();
        assert!(kept.len() < all.len() && !kept.is_empty());
        assert_eq!(shown, kept);
        assert!(hidden.contains(1) && !hidden.contains(0) && !hidden.contains(255));
        hidden.insert(300);
        assert!(!hidden.contains(300), "past what a set holds");
    }

    /// Up turned onto a direction lands on it.
    #[test]
    fn up_turns_onto_any_direction() {
        let mut random = Random(5);
        for _ in 0..50 {
            let direction = random.direction();
            let length = direction
                .iter()
                .map(|value| value * value)
                .sum::<f32>()
                .sqrt();
            assert!((length - 1.0).abs() < 1e-4);
            let turned = rotate(up_to(direction), [0.0, 0.0, 1.0]);
            assert!(
                (0..3).all(|axis| (turned[axis] - direction[axis]).abs() < 1e-4),
                "{direction:?} {turned:?}"
            );
        }
        let down = rotate(up_to([0.0, 0.0, -1.0]), [0.0, 0.0, 1.0]);
        assert!((down[2] + 1.0).abs() < 1e-5);
    }

    /// `game`'s kit set at `path`, and the notes its read left.
    fn kit_set_noted(game: blam_tags::game::GameId, path: &str) -> Option<(DecoratorSetDefinition, Vec<std::sync::Arc<str>>)> {
        let kit = crate::tag_files::test_kits::kit(game)?;
        let tags = kit.tags();
        let set = tags.runtime::<DecoratorSetDefinition>((b"dctr", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        Some(((*set).clone(), tags.report().notes()))
    }

    fn kit_set(game: blam_tags::game::GameId, path: &str) -> Option<DecoratorSetDefinition> {
        kit_set_noted(game, path).map(|(set, _)| set)
    }

    /// With `BLAM_TEST_H3EK`: the Isolation dead grass reads by its option
    /// names, its four types each find their mesh, and the patch it lays
    /// stands every decorator in its type's ranges, its grass two-sided.
    #[test]
    fn a_halo_3_set_lays_its_types_on_the_ground() {
        let path = r"levels\shared\decorators\outskirts_tall_grass\isolation_deadgrass";
        let Some((set, notes)) = kit_set_noted(blam_tags::game::GameId::Halo3, path) else { return };
        assert!(notes.is_empty(), "{notes:?}");
        assert!(set.two_sided);
        assert_eq!(set.types.len(), 4);
        assert!((0..set.types.len()).all(|kind| set.mesh(0, kind).is_some()), "every type finds its mesh: {:?}", set.type_meshes);
        let placements = scatter(&set, Layout::default());
        assert!(!placements.is_empty());
        let within = |value: f32, [low, high]: [f32; 2]| value >= low.min(high) - 1e-5 && value <= low.max(high) + 1e-5;
        for placement in &placements {
            let kind = &set.types[placement.type_index];
            assert!(within(placement.scale, kind.scale) && within(placement.motion, kind.wind));
            assert!(within(placement.position[2], kind.hover));
        }
    }

    /// With `BLAM_TEST_HREK`: Reach's dark rocks align at random, so even
    /// untilted their placements' up points every way, and the arid grass,
    /// which aligns to the ground's normal, stays upright within its tilt.
    #[test]
    fn reach_types_that_align_at_random_tumble() {
        use blam_tags::game::GameId;
        let lowest_up = |placements: &[Placement]| {
            placements.iter().map(|placement| rotate(placement.rotation, [0.0, 0.0, 1.0])[2]).fold(1.0_f32, f32::min)
        };
        let Some(mut rocks) = kit_set(GameId::HaloReach, r"levels\multi\dlc\shared\decorators\dlc_dark_rocks\dlc_dark_rocks") else { return };
        assert!(rocks.types.iter().all(|kind| kind.align_random));
        // Their own tilt tumbles them too; with none, only the alignment can.
        for kind in &mut rocks.types {
            kind.tilt = [0.0; 2];
        }
        assert!(lowest_up(&scatter(&rocks, Layout::default())) < 0.0, "some rocks land upside down");
        for kind in &mut rocks.types {
            kind.align_random = false;
        }
        assert!(lowest_up(&scatter(&rocks, Layout::default())) > 0.999, "without it, untilted rocks stand upright");
        let grass = kit_set(GameId::HaloReach, r"levels\shared\decorators\grass_arid\grass_arid").expect("the kit has its arid grass");
        assert!(grass.types.iter().all(|kind| !kind.align_random));
        let tilt = grass.types.iter().map(|kind| kind.tilt[1]).fold(0.0_f32, f32::max);
        assert!(lowest_up(&scatter(&grass, Layout::default())) >= tilt.to_radians().cos() - 1e-4, "the grass keeps within its tilt");
    }
}
