//! Halo 2's placements, as its 24-byte record keeps them (`sub_94AE50`,
//! `sub_6B20A0`): what the brush picked, cut to the record's bits.
//!
//! - `internal data 1`: class (3 bits), permutation (6), yaw (4, of a whole
//!   turn), tint (3, between `tint 1` and `tint 2`), scale (4, between the
//!   permutation's least and most), and the ground's normal (4 bits an
//!   axis, `n / 15 · 2 − 1`);
//! - `compressed position`: the place within its 8-unit cell, 10 bits across
//!   each way and 12 up.

use crate::math::random_math::Random;
use crate::decorators::decorator_placement_reach::Layout;
use crate::decorators::decorator_tag_definitions_halo2::Halo2Set;

/// One placement, as its record's bits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Record {
    pub class: usize,
    pub permutation: usize,
    /// Fifteenths of a turn: 15 is a whole turn, the same as 0, as
    /// `sub_6AFBB0` decodes it.
    pub yaw: u8,
    /// Sevenths of the way from `tint 1` to `tint 2`.
    pub tint: u8,
    /// Fifteenths of the way from the least scale to the most.
    pub scale: u8,
    /// Each axis in fifteenths of the way from −1 to 1.
    pub normal: [u8; 3],
    /// Its 8-unit cell.
    pub cell: [i32; 3],
    /// Its place in the cell: 10, 10 and 12 bits.
    pub place: [u16; 3],
}

/// A cell's edge, in world units.
pub const CELL: f32 = 8.0;

/// The most each axis of a place counts to.
pub const PLACE_STEPS: [f32; 3] = [1023.0, 1023.0, 4095.0];

impl Record {
    /// Where the game draws it: its cell's corner and its place within.
    pub fn position(&self) -> [f32; 3] {
        std::array::from_fn(|axis| {
            self.cell[axis] as f32 * CELL + f32::from(self.place[axis]) * CELL / PLACE_STEPS[axis]
        })
    }

    /// The ground's normal, decoded (`sub_6AFC50`), unnormalized.
    pub fn normal(&self) -> [f32; 3] {
        self.normal.map(|bits| f32::from(bits) / 15.0 * 2.0 - 1.0)
    }

    pub fn yaw(&self) -> f32 {
        f32::from(self.yaw) / 15.0 * std::f32::consts::TAU
    }

    /// Its scale between the permutation's `scale` bounds.
    pub fn scale(&self, [least, most]: [f32; 2]) -> f32 {
        let along = f32::from(self.scale) / 15.0;
        (1.0 - along) * least + most * along
    }
}

/// Flat ground's normal, `(0, 0, 1)`, to the record's four bits an axis.
const FLAT: [u8; 3] = [8, 8, 15];

/// The records `layout` asks for: each permutation picked by its
/// `distribution weight` (evenly where none has one), its yaw, tint and
/// scale at random, stood on flat ground.
pub fn scatter_halo_2(set: &Halo2Set, layout: Layout) -> Vec<Record> {
    let choices: Vec<(usize, usize, f32)> = set
        .classes
        .iter()
        .enumerate()
        .flat_map(|(class, entry)| {
            entry
                .permutations
                .iter()
                .enumerate()
                .map(move |(permutation, entry)| (class, permutation, entry.distribution_weight))
        })
        .collect();
    if choices.is_empty() {
        return Vec::new();
    }
    let total: f32 = choices.iter().map(|(_, _, weight)| weight).sum();
    let mut random = Random(layout.seed);
    let half = layout.size * 0.5;
    (0..layout.count)
        .map(|_| {
            let (class, permutation) = pick(&choices, total, &mut random);
            let spot = [random.range(-half, half), random.range(-half, half), 0.0];
            let cell = spot.map(|value| (value / CELL).floor() as i32);
            let place = std::array::from_fn(|axis| {
                let within = spot[axis] - cell[axis] as f32 * CELL;
                (within / CELL * PLACE_STEPS[axis])
                    .round()
                    .clamp(0.0, PLACE_STEPS[axis]) as u16
            });
            Record {
                class,
                permutation,
                yaw: (random.next() * 16.0).min(15.0) as u8,
                tint: (random.next() * 8.0).min(7.0) as u8,
                scale: (random.next() * 16.0).min(15.0) as u8,
                normal: FLAT,
                cell,
                place,
            }
        })
        .collect()
}

fn pick(choices: &[(usize, usize, f32)], total: f32, random: &mut Random) -> (usize, usize) {
    if total <= 0.0 {
        let (class, permutation, _) =
            choices[(random.next() * choices.len() as f32) as usize % choices.len()];
        return (class, permutation);
    }
    let mut left = random.next() * total;
    for &(class, permutation, weight) in choices {
        if left < weight {
            return (class, permutation);
        }
        left -= weight;
    }
    let &(class, permutation, _) = choices
        .iter()
        .rev()
        .find(|(_, _, weight)| *weight > 0.0)
        .unwrap_or(&choices[0]);
    (class, permutation)
}

// What Halo 2's level decorator draw reads of a placement (MCC
// `halo2_tag_test`, `rasterizer_decorator_models_draw` M `0x94AE50`): word 0
// class 0–2, permutation 3–8, yaw 9–12, tint 13–15, scale 16–19, normal
// 20–31; word 1 the place in its 8 wu cell; words 2 and 3 the placement's own
// tint and lightmap colours; word 4 the light direction; word 5 the light's
// share. Moved from Baboon's next/games/halo2/decorators.

/// The octree's least corner: the root's centre (`grid origin`) less its
/// half-size. Every leaf's corner is this plus a whole number of cells.
pub fn root_corner(decorators: &super::Halo2Decorators) -> [f32; 3] {
    let half = decorators.root_half_size();
    decorators.grid_origin.map(|c| c - half)
}

/// `raw`, a placement of the leaf whose least corner is `corner`, as a [`Record`], its cell counted from `root` (`rasterizer_decorator_models_draw` M `0x94AE50`).
pub fn placement_record(raw: &super::RawPlacement, corner: [f32; 3], root: [f32; 3]) -> Record {
    let w0 = raw.internal;
    let w1 = raw.position;
    Record {
        class: (w0 & 0x7) as usize,
        permutation: ((w0 >> 3) & 0x3F) as usize,
        yaw: ((w0 >> 9) & 0xF) as u8,
        tint: ((w0 >> 13) & 0x7) as u8,
        scale: ((w0 >> 16) & 0xF) as u8,
        normal: [((w0 >> 20) & 0xF) as u8, ((w0 >> 24) & 0xF) as u8, ((w0 >> 28) & 0xF) as u8],
        cell: std::array::from_fn(|k| ((corner[k] - root[k]) / CELL).round() as i32),
        place: [(w1 & 0x3FF) as u16, ((w1 >> 10) & 0x3FF) as u16, ((w1 >> 20) & 0xFFF) as u16],
    }
}

/// `decorator_set_postprocess`' stand-ins for a 0 `lighting min/max scale`.
pub const DEFAULT_LIGHTING_MIN: f32 = 0.4;
pub const DEFAULT_LIGHTING_MAX: f32 = 2.0;

/// `decorator_placement_colors` (`rasterizer_decorator_models_draw` M `0x94AE50`): the permutation's `tints`,
/// its base map and lightmap tint percentages, the record's tint bits and
/// the placement's own tint and lightmap words, multiplied as the draw
/// multiplies the two.
pub fn placement_colour(tints: [[f32; 3]; 2], base_map_tint: f32, lightmap_tint: f32, tint_bits: u8, own_tint: u32, own_lightmap: u32) -> [f32; 3] {
    let held = |v: f32| if v >= 0.0 { v.min(1.0) } else { 0.0 };
    let (b, l) = (held(base_map_tint), held(lightmap_tint));
    let t = f32::from(tint_bits) * 0.142_857_15;
    let (tint, lightmap) = (super::rgb_of_word(own_tint), super::rgb_of_word(own_lightmap));
    std::array::from_fn(|c| {
        let mixed = (1.0 - t) * tints[0][c] + tints[1][c] * t;
        let base = mixed * (tint[c] * b + (1.0 - b));
        let light = lightmap[c] * l + (1.0 - l) * 0.5;
        base * light
    })
}

/// `decorator_set_postprocess`: the set's `lighting min scale` and the
/// reciprocal of its range (`rasterizer_decorator_models_draw` M `0x94AE50`).
pub fn lighting_terms(min: f32, max: f32) -> (f32, f32) {
    let min = if min.abs() < 1e-4 { DEFAULT_LIGHTING_MIN } else { min };
    let max = if max.abs() < 1e-4 { DEFAULT_LIGHTING_MAX } else { max };
    (min, 1.0 / (max - min).max(0.001))
}

/// A model's c203: its light direction (decoded, already negated where its
/// z ≥ 0) and `w`, its share past the set's least, held to 0..1 (a NaN
/// share is 0, as the draw's `>= 0` test reads it).
pub fn model_light_row(direction: [f32; 3], share: f32, (min, k): (f32, f32)) -> [f32; 4] {
    let w = (share - min) * k;
    let w = if w >= 0.0 { w.min(1.0) } else { 0.0 };
    [direction[0], direction[1], direction[2], w]
}

/// A model placement's transform `[forward·S | left·S | up·S | position]`
/// (`0x94AE50`): the axes a yaw about up, or, aligned to the ground, about
/// the record's normal (its perpendicular and their cross turned by the yaw).
pub fn model_transform(record: &Record, align_to_normal: bool, scale: f32, position: [f32; 3]) -> [f32; 12] {
    let (sin, cos) = record.yaw().sin_cos();
    let [forward, left, up]: [[f32; 3]; 3] = if align_to_normal {
        let n = record.normal();
        let length = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let up = if length != 0.0 { n.map(|c| c / length) } else { n };
        let along = blam_tags::math::real_math::perpendicular(up);
        let across = blam_tags::math::real_math::cross(up, along);
        [std::array::from_fn(|k| across[k] * sin + along[k] * cos), std::array::from_fn(|k| across[k] * cos - along[k] * sin), up]
    } else {
        [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]]
    };
    let s = |v: [f32; 3]| v.map(|c| c * scale);
    let [f, l, u] = [s(forward), s(left), s(up)];
    [f[0], f[1], f[2], l[0], l[1], l[2], u[0], u[1], u[2], position[0], position[1], position[2]]
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::RawPlacement;

    /// A record decodes as the game's `sub_6AFBB0` and `sub_6AFC50` do:
    /// flat ground's normal to its nearest steps, a place back within a
    /// step of where it was put.
    #[test]
    fn a_record_decodes_as_the_game_reads_it() {
        let record = Record {
            class: 0,
            permutation: 0,
            yaw: 15,
            tint: 0,
            scale: 15,
            normal: FLAT,
            cell: [-1, 0, 0],
            place: [1023, 512, 0],
        };
        assert_eq!(record.position(), [0.0, 512.0 * 8.0 / 1023.0, 0.0]);
        let [x, y, z] = record.normal();
        assert!((x - 1.0 / 15.0).abs() < 1e-6 && (y - 1.0 / 15.0).abs() < 1e-6 && z == 1.0);
        assert!(
            (record.yaw() - std::f32::consts::TAU).abs() < 1e-5,
            "the last of sixteen steps is a whole turn"
        );
        assert_eq!(record.scale([0.5, 2.0]), 2.0);
    }

    /// A record decodes as the draw reads it: class, permutation, yaw,
    /// tint, scale, normal and place by their bits; the cell counted from
    /// the root (the control: a leaf one cell over is one more).
    #[test]
    fn records_decode_as_the_game_reads_them() {
        let internal = 5 | (9 << 3) | (7 << 9) | (6 << 13) | (15 << 16) | (8 << 20) | (8 << 24) | (15 << 28);
        let position = 1023 | (512 << 10) | (4095 << 20);
        let raw = super::super::RawPlacement { internal, position, ..RawPlacement::default() };
        let root = [-480.0, -480.0, -32.0];
        let record = placement_record(&raw, [-472.0, -480.0, -32.0], root);
        assert_eq!((record.class, record.permutation, record.yaw, record.tint, record.scale), (5, 9, 7, 6, 15));
        assert_eq!(record.normal, [8, 8, 15]);
        assert_eq!(record.place, [1023, 512, 4095]);
        assert_eq!(record.cell, [1, 0, 0]);
        let next = placement_record(&raw, [-464.0, -480.0, -32.0], root);
        assert_eq!(next.cell, [2, 0, 0]);
        // The record's position is the engine's decode less the root.
        let g = super::super::DecoratorGroup::default();
        let decoded = super::super::decode_placement(0, &g, &raw, [-472.0, -480.0, -32.0]);
        let local = record.position();
        assert!((0..3).all(|k| (local[k] + root[k] - decoded.position[k]).abs() < 1e-3), "{local:?} {:?}", decoded.position);
    }

    /// `decorator_placement_colors`: tint bits 0 take tint 1, 7 tint 2; a
    /// base map percentage of 0 ignores the own tint and 1 takes it; a
    /// lightmap percentage of 0 gives ½ and 1 the own lightmap (the
    /// controls: each pair differs).
    #[test]
    fn colours_follow_the_game() {
        let tints = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let white = 0x00FF_FFFF;
        let first = placement_colour(tints, 0.0, 0.0, 0, white, white);
        assert_eq!(first, [0.5, 0.0, 0.0]);
        let second = placement_colour(tints, 0.0, 0.0, 7, white, white);
        assert!((second[1] - 0.5).abs() < 1e-5 && second[0].abs() < 1e-5, "{second:?}");
        let own_tint = 0x0000_0000;
        assert_eq!(placement_colour(tints, 0.0, 0.0, 0, own_tint, white), first, "base 0: own tint ignored");
        assert_eq!(placement_colour(tints, 1.0, 0.0, 0, own_tint, white), [0.0; 3], "base 1: own tint taken");
        let lit = placement_colour(tints, 0.0, 1.0, 0, white, 0x0080_8080);
        assert!((lit[0] - 128.0 / 255.0).abs() < 1e-5, "lightmap 1: the own lightmap");
        assert_eq!(placement_colour(tints, 0.0, 2.0, 0, white, 0x0080_8080), lit, "held to 1");
    }

    /// The light's share past the set's least, held to 0..1, NaN 0; the
    /// postprocess' defaults for 0 (the control: authored values differ).
    #[test]
    fn model_light_follows_the_postprocess() {
        let terms = lighting_terms(0.0, 0.0);
        assert!((terms.0 - 0.4).abs() < 1e-6 && (terms.1 - 1.0 / 1.6).abs() < 1e-6);
        assert_ne!(lighting_terms(0.5, 1.5), terms);
        assert!((model_light_row([0.0, 0.0, -1.0], 0.96, terms)[3] - 0.35).abs() < 1e-5);
        assert_eq!(model_light_row([0.0; 3], 0.1, terms)[3], 0.0);
        assert_eq!(model_light_row([0.0; 3], 9.0, terms)[3], 1.0);
        assert_eq!(model_light_row([0.0; 3], f32::NAN, terms)[3], 0.0);
    }

    /// A model's rows: a yaw of a quarter turn sends forward to +y, scaled;
    /// aligned to a level ground the up axis is the normal.
    #[test]
    fn model_rows_turn_by_the_yaw() {
        let record = placement_record(&super::super::RawPlacement { internal: (8 << 20) | (8 << 24) | (15 << 28), ..RawPlacement::default() }, [0.0; 3], [0.0; 3]);
        let t = model_transform(&Record { yaw: 0, ..record }, false, 2.0, [1.0, 2.0, 3.0]);
        assert_eq!(&t[..3], &[2.0, 0.0, 0.0]);
        assert_eq!(&t[9..], &[1.0, 2.0, 3.0]);
        let quarter = Record { yaw: 15, ..record };
        let full = model_transform(&quarter, false, 1.0, [0.0; 3]);
        assert!((full[0] - 1.0).abs() < 1e-5, "15 of 15 is a whole turn");
        let aligned = model_transform(&record, true, 1.0, [0.0; 3]);
        assert!(aligned[8] > 0.99, "up along the normal: {aligned:?}");
    }
}
