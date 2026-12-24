//! A sheet's grid, links, pins and spheres.

use crate::objects::cloth::rules::ClothRules;
use blam_tags::math::real_math::distance;
use crate::objects::cloth::wind::turned_about;
use blam_tags::math::real_math::{cross, dot, unit_or_unchanged};

/// `wind_exclude_from_pole`: `z` is cut off, and the rest shares what remains.
pub fn held_from_straight_up(vector: [f32; 3], angle: f32) -> [f32; 3] {
    let limit = angle.cos();
    let z = vector[2].clamp(-limit, limit);
    let flat = (vector[0] * vector[0] + vector[1] * vector[1]).sqrt();
    let [x, y] = if flat < 0.0001 || (vector[0].abs() < 0.01 && vector[1].abs() < 0.01) {
        [1.0, 0.0]
    } else {
        [vector[0] / flat, vector[1] / flat]
    };
    let across = (1.0 - z * z).max(0.0).sqrt();
    [x * across, y * across, z]
}

/// The bit trick that `cloth_constrain_positions` takes square roots by.
pub fn rough_sqrt(value: f32) -> f32 {
    f32::from_bits((value.to_bits() >> 1) + 532_676_608)
}

/// `real_vector3d_exclude_from_pole_by_angle`.
pub fn away_from_pole(pole: [f32; 3], angle: f32, vector: [f32; 3]) -> [f32; 3] {
    let length = dot(vector, vector).sqrt();
    let (pole, toward) = (unit_or_unchanged(pole), unit_or_unchanged(vector));
    let between = dot(pole, toward).clamp(-1.0, 1.0).acos();
    if angle <= f32::EPSILON || between >= angle {
        return vector;
    }
    let axis = unit_or_unchanged(cross(pole, toward));
    unit_or_unchanged(turned_about(toward, axis, angle - between)).map(|axis| axis * length)
}

/// The grid [`flag_grid`] builds from a tag's: the longer side gives way to
/// the game's vertex limit. Everything addressing the sheet's vertices by row
/// and column (the pins) has to use this, not the tag's own size.
pub fn grid_size(size: [usize; 2], rules: &ClothRules) -> [usize; 2] {
    let most = rules.most_vertices;
    let [mut wide, mut high] = size;
    if wide * high > most {
        if high > wide {
            high = most / wide;
        } else {
            wide = most / high;
        }
    }
    [wide, high]
}

/// `cloth_generate_flag_grid`: rows hang down from the top, and a square of
/// texture spans the longer side. Reach's `create_cloth_grid_data` (the 360's
/// 0x82C916E8, MCC's 0x140D994E0) spans the texture across each side by its
/// own step instead: `u = j / (wide - 1)`, `v = 1 - i / (high - 1)`.
pub fn flag_grid(
    size: [usize; 2],
    spacing: [f32; 2],
    rules: &ClothRules,
) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<usize>) {
    let [wide, high] = grid_size(size, rules);
    let (mut places, mut uvs, mut indices) = (Vec::new(), Vec::new(), Vec::new());
    if wide < 2 || high < 2 {
        return (places, uvs, indices);
    }
    let shared = ((wide - 1).max(high - 1) as f32).recip();
    let [across, down] = if rules.spans_texture_per_side {
        [
            ((wide - 1).max(1) as f32).recip(),
            ((high - 1).max(1) as f32).recip(),
        ]
    } else {
        [shared; 2]
    };
    for row in 0..high {
        for column in 0..wide {
            places.push([column as f32 * spacing[0], 0.0, -(row as f32) * spacing[1]]);
            uvs.push([
                column as f32 * across,
                (high - 1) as f32 * down - row as f32 * down,
            ]);
        }
    }
    for row in 0..high - 1 {
        for column in 0..wide - 1 {
            let at = column + wide * row;
            indices.extend([at, at + wide, at + 1, at + 1, at + wide, at + wide + 1]);
        }
    }
    (places, uvs, indices)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClothLink {
    pub ends: [usize; 2],
    pub length: f32,
}

/// The links as they are made, in order (relaxation runs them in it), with
/// each pair of ends kept beside them so asking for one is not a scan.
#[derive(Default)]
struct LinkSet {
    links: Vec<ClothLink>,
    by_ends: std::collections::HashMap<[usize; 2], usize>,
}

impl LinkSet {
    fn find(&self, a: usize, b: usize) -> Option<usize> {
        self.by_ends.get(&[a.min(b), a.max(b)]).copied()
    }

    /// `cloth_add_link`.
    fn add(&mut self, places: &[[f32; 3]], a: usize, b: usize) {
        self.by_ends.entry([a.min(b), a.max(b)]).or_insert(self.links.len());
        self.links.push(ClothLink {
            ends: [a, b],
            length: distance(places[a], places[b]),
        });
    }

    /// `cloth_add_link_if_short`: what stiffens the sheet, up to
    /// `longest_rod` of the link it grew from.
    fn add_short(&mut self, places: &[[f32; 3]], longest: f32, a: usize, b: usize, scale: f32) {
        if a != b
            && self.find(a, b).is_none()
            && longest >= distance(places[a], places[b]) * scale
        {
            self.add(places, a, b);
        }
    }
}

/// `cloth_generate_links`: an edge first met is a link, and one met again links
/// what lies across it. Then every link stiffens each of its two ends.
pub fn generate_links(
    places: &[[f32; 3]],
    indices: &[usize],
    longest: f32,
) -> Vec<ClothLink> {
    let mut links = LinkSet::default();
    for triangle in indices.as_chunks::<3>().0.iter() {
        for edge in 0..3 {
            let (a, b) = (triangle[edge], triangle[(edge + 1) % 3]);
            let Some(found) = links.find(a, b) else {
                links.add(places, a, b);
                continue;
            };
            let across = triangle[(edge + 2) % 3];
            let ClothLink {
                ends: [first, second],
                length,
            } = links.links[found];
            let other = indices.as_chunks::<3>().0.iter().find_map(|triangle| {
                (0..3).find_map(|at| {
                    let (near, far) = (triangle[at], triangle[(at + 1) % 3]);
                    let opposite = triangle[(at + 2) % 3];
                    let same = (near == first && far == second) || (near == second && far == first);
                    (same && opposite != across).then_some(opposite)
                })
            });
            if let Some(other) = other {
                links.add_short(places, longest, across, other, length.recip());
            }
        }
    }
    for at in 0..links.links.len() {
        let ClothLink {
            ends: [a, b],
            length,
        } = links.links[at];
        for (from, not) in [(a, b), (b, a)] {
            for triangle in indices.as_chunks::<3>().0.iter() {
                if triangle.contains(&from) && !triangle.contains(&not) {
                    for corner in triangle {
                        links.add_short(places, longest, from, *corner, length.recip());
                    }
                }
            }
        }
    }
    links.links
}

/// What pins the sheet: a vertex to a marker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ClothPin {
    pub vertex: usize,
    pub node: usize,
    pub position: [f32; 3],
}

/// `cloth_setup_attachments`: the markers in order along an axis, first to the
/// sheet's first corner and last to the far one of its first column. Reach
/// takes ten markers to the others' six, and pins no secondary: it would pin
/// the last vertex to a marker slot that is never filled.
pub(super) fn cloth_pins(
    mut markers: Vec<(usize, [f32; 3])>,
    secondary: Option<(usize, [f32; 3])>,
    size: [usize; 2],
    vertex_count: usize,
    top: bool,
    rules: &ClothRules,
) -> Vec<ClothPin> {
    let most = rules.most_attachments;
    // The game's result is undefined, and no kit tag sets one. [inferred]
    let secondary = secondary.filter(|_| rules.pins_secondary);
    markers.truncate(most);
    let axis = if top { 0 } else { 2 };
    markers.sort_by(|a, b| a.1[axis].total_cmp(&b.1[axis]));
    let count = markers.len();
    let [wide, high] = size;
    let increment = high as f32 / count.max(1) as f32;
    let mut pins: Vec<ClothPin> = markers
        .iter()
        .enumerate()
        .map(|(at, (node, position))| {
            let vertex = if at == 0 {
                0
            } else if at == count - 1 {
                (high - 1) * wide
            } else {
                // With fewer rows than half the markers, the step rounds up to
                // the row past the last, which the game would read beyond its
                // vertices. Held to the last row instead. [inferred]
                ((increment * at as f32).ceil() as usize).min(high.saturating_sub(1)) * wide
            };
            ClothPin {
                vertex,
                node: *node,
                position: *position,
            }
        })
        .collect();
    if let (true, Some((node, position))) = (pins.len() < most, secondary) {
        pins.push(ClothPin {
            vertex: vertex_count - 1,
            node,
            position,
        });
    }
    pins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::cloth::rules::ClothRules;
    use crate::objects::cloth::wind::HELD_WIND_POLE_ANGLE;

    fn has_link(links: &[ClothLink], a: usize, b: usize) -> bool {
        links.iter().any(|link| link.ends == [a, b] || link.ends == [b, a])
    }

    #[test]
    fn a_grid_hangs_down_from_its_first_row() {
        let (places, uvs, indices) = flag_grid([3, 2], [0.5, 0.25], &ClothRules::HALO3);
        assert_eq!(places, [
            [0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0],
            [0.0, 0.0, -0.25], [0.5, 0.0, -0.25], [1.0, 0.0, -0.25],
        ]);
        assert_eq!(uvs[0], [0.0, 0.5], "a square of texture spans the longer side");
        assert_eq!(uvs[5], [1.0, 0.0]);
        assert_eq!(indices[..6], [0, 3, 1, 1, 3, 4]);
        assert_eq!(indices.len(), 12);
    }

    /// `k_maximum_vertices_per_cloth` is 121 in Halo 3 (Sapien 0x1409E194E
    /// asserts it) and Reach, 128 in Halo 2 (its tag block's limit).
    #[test]
    fn a_grid_past_the_limit_gives_way_on_its_longer_side() {
        assert_eq!(grid_size([20, 20], &ClothRules::HALO3), [6, 20]);
        assert_eq!(grid_size([4, 40], &ClothRules::HALO3), [4, 30]);
        assert_eq!(flag_grid([20, 20], [1.0, 1.0], &ClothRules::HALO3).0.len(), 120);
        assert!(flag_grid([1, 5], [1.0, 1.0], &ClothRules::HALO3).0.is_empty());
    }

    #[test]
    fn halo_2_allows_the_larger_sheet() {
        assert_eq!(flag_grid([16, 8], [1.0, 1.0], &ClothRules::HALO2).0.len(), 128);
        assert_eq!(flag_grid([16, 8], [1.0, 1.0], &ClothRules::HALO3).0.len(), 120);
    }

    #[test]
    fn every_edge_is_a_link_once_and_each_keeps_its_length() {
        let (places, _, indices) = flag_grid([3, 3], [1.0, 1.0], &ClothRules::HALO3);
        let links = generate_links(&places, &indices, 0.5);
        let pairs: std::collections::BTreeSet<_> = links.iter()
            .map(|link| (link.ends[0].min(link.ends[1]), link.ends[0].max(link.ends[1])))
            .collect();
        assert_eq!(pairs.len(), links.len(), "no link twice");
        assert!(has_link(&links, 0, 3) && has_link(&links, 3, 1), "a side and a diagonal");
        for link in &links {
            assert!((link.length - distance(places[link.ends[0]], places[link.ends[1]])).abs() < 1e-6);
        }
    }

    #[test]
    fn a_longer_rod_allows_links_across_more_of_the_sheet() {
        let (places, _, indices) = flag_grid([4, 4], [1.0, 1.0], &ClothRules::HALO3);
        let short = generate_links(&places, &indices, 0.5).len();
        let long = generate_links(&places, &indices, 2.0).len();
        assert!(long > short, "{long} against {short}");
    }

    #[test]
    fn pins_take_the_markers_in_order_from_corner_to_corner() {
        let markers = vec![(1, [0.0, 0.0, 2.0]), (2, [0.0, 0.0, 0.0]), (3, [0.0, 0.0, 1.0])];
        let pins = cloth_pins(markers, Some((4, [9.0; 3])), [8, 8], 64, false, &ClothRules::HALO3);
        assert_eq!(pins.iter().map(|pin| pin.vertex).collect::<Vec<_>>(), [0, 24, 56, 63]);
        assert_eq!(pins[0].node, 2, "the lowest first");
        assert_eq!(pins[3].node, 4, "the secondary takes the last vertex");
    }

    /// Reach's `cloth_setup_attachments` takes ten markers, every one a pin
    /// down the first column from the lowest, and no secondary; Halo 3 keeps
    /// six and pins its secondary.
    #[test]
    fn reach_pins_all_ten_markers_and_no_secondary() {
        let markers: Vec<_> = (0..10).rev().map(|at| (at, [0.0, 0.0, 0.26 + 0.04 * at as f32])).collect();
        let secondary = Some((11, [9.0; 3]));
        let reach = cloth_pins(markers.clone(), secondary, [10, 10], 100, false, &ClothRules::REACH);
        assert_eq!(reach.iter().map(|pin| pin.vertex).collect::<Vec<_>>(), [0, 10, 20, 30, 40, 50, 60, 70, 80, 90]);
        assert_eq!(reach[0].node, 0, "row 0 on the lowest marker");
        let halo3 = cloth_pins(markers, secondary, [10, 10], 100, false, &ClothRules::HALO3);
        assert_eq!(halo3.len(), 6);
        assert_eq!(halo3.last().map(|pin| pin.vertex), Some(90), "the sixth ends the column");
        let fewer: Vec<_> = (0..3).map(|at| (at, [0.0, 0.0, at as f32])).collect();
        assert_eq!(cloth_pins(fewer.clone(), secondary, [10, 10], 100, false, &ClothRules::REACH).len(), 3);
        let halo3 = cloth_pins(fewer, secondary, [10, 10], 100, false, &ClothRules::HALO3);
        assert_eq!(halo3.last().map(|pin| (pin.vertex, pin.node)), Some((99, 11)), "Halo 3's secondary");
    }

    /// With fewer rows than half the markers, a middle pin's step rounds up
    /// past the last row; it is held to the last row instead of indexing off
    /// the sheet.
    #[test]
    fn a_middle_pin_on_a_short_sheet_stays_on_the_sheet() {
        for rules in [&ClothRules::HALO3, &ClothRules::REACH] {
            for high in 2..=4 {
                let markers = (0..rules.most_attachments).map(|at| (0, [0.0, 0.0, at as f32])).collect();
                for pin in cloth_pins(markers, None, [5, high], 5 * high, false, rules) {
                    assert!(pin.vertex < 5 * high, "{} attachments, {high} rows: pin {}", rules.most_attachments, pin.vertex);
                }
            }
        }
    }

    /// Reach's `create_cloth_grid_data` (`tag_test` 0x140D99651 and
    /// 0x140D9965D divide by each side's own count) spans the texture across
    /// each side; Halo 3's one square spans the longer side.
    #[test]
    fn a_reach_grid_spans_its_texture_across_each_side() {
        let (places, uvs, indices) = flag_grid([3, 2], [0.5, 0.25], &ClothRules::REACH);
        let (halo3_places, halo3_uvs, halo3_indices) = flag_grid([3, 2], [0.5, 0.25], &ClothRules::HALO3);
        assert_eq!(places, halo3_places, "the same sheet");
        assert_eq!(indices, halo3_indices);
        assert_eq!(uvs, [[0.0, 1.0], [0.5, 1.0], [1.0, 1.0], [0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]);
        assert_eq!(halo3_uvs[0], [0.0, 0.5], "Halo 3 keeps its square");
        // The kit's flag: 10 by 10, spaced 0.03 by 0.04.
        let (_, flag, _) = flag_grid([10, 10], [0.03, 0.04], &ClothRules::REACH);
        assert_eq!((flag[0], flag[99]), ([0.0, 1.0], [1.0, 0.0]), "corner to corner");
    }

    /// Halo 2's `cloth_constrain_positions` (Sapien 0xA532B6 adds
    /// 0x1FC00000 to the halved bits).
    #[test]
    fn the_rough_root_is_near_the_true_one() {
        for value in [0.01_f32, 0.25, 1.0, 4.0, 100.0] {
            assert!((rough_sqrt(value) / value.sqrt() - 1.0).abs() < 0.07, "{value}");
        }
        assert_ne!(rough_sqrt(2.0), 2.0_f32.sqrt(), "and is not the true one");
    }

    #[test]
    fn the_halo_2_wind_stays_a_unit_away_from_straight_up() {
        let limit = HELD_WIND_POLE_ANGLE.cos();
        let held = held_from_straight_up([0.0, 0.0, 1.0], HELD_WIND_POLE_ANGLE);
        assert!((held[2] - limit).abs() < 1e-6);
        assert!((dot(held, held) - 1.0).abs() < 1e-5);
        assert!(held[0] > 0.0, "with nothing level to keep, it goes to the front");
        let clear = unit_or_unchanged([1.0, 0.0, 0.2]);
        let kept = held_from_straight_up(clear, HELD_WIND_POLE_ANGLE);
        assert!(distance(kept, clear) < 1e-5, "{kept:?}");
    }

    #[test]
    fn the_wind_stays_out_of_the_straight_up_cone() {
        let up = [0.0, 0.0, 1.0];
        let moved = away_from_pole(up, 0.5, unit_or_unchanged([0.01, 0.0, 1.0]));
        assert!(dot(moved, up).acos() >= 0.499, "{moved:?}");
        let clear = unit_or_unchanged([1.0, 0.0, 0.2]);
        assert_eq!(away_from_pole(up, 0.5, clear), clear);
    }
}
