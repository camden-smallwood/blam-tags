//! A tree of bounding boxes: which of many things a ray or a sphere may reach.
//!
//! It only sorts out what is out of reach. Whoever asks tests the candidates
//! exactly, and gets them in index order, so that the rule for two hits at the
//! same distance stays the caller's: a later object wins, an earlier instance.

use blam_tags::math::real_math::{Aabb, BoundingSphere};

/// Boxes a leaf holds at most.
const LEAF: usize = 4;

/// How far the segment test reaches past both ends of the segment, as a share
/// of its length: the exact test's own rounding must never lose a candidate.
const SEGMENT_SLACK: f32 = 1e-4;

#[derive(Debug, Clone, Copy)]
struct Node {
    min: [f32; 3],
    max: [f32; 3],
    /// A leaf (`count` > 0): `order[first..first + count]`. An inner node: its
    /// children are the next node and node `first`.
    first: u32,
    count: u32,
}

/// The tree over a list of boxes. Empty boxes are not in it and are never
/// found.
#[derive(Debug, Clone, Default)]
pub struct BoxBvh {
    nodes: Vec<Node>,
    /// Indices into the list it was built from; each leaf is a run of them.
    order: Vec<u32>,
    /// The boxes in `order`'s order, tested one by one in a leaf.
    boxes: Vec<Aabb>,
}

impl BoxBvh {
    /// The tree over `boxes`, split at the median of the centers along the
    /// longest axis of their spread. The same list gives the same tree.
    pub fn build(boxes: &[Aabb]) -> Self {
        let mut order: Vec<u32> = (0..boxes.len() as u32).filter(|&index| usable(&boxes[index as usize])).collect();
        let mut nodes = Vec::with_capacity(2 * order.len() / LEAF + 1);
        if !order.is_empty() {
            let end = order.len();
            build_node(boxes, &mut order, 0, end, &mut nodes);
        }
        let boxes = order.iter().map(|&index| boxes[index as usize]).collect();
        Self { nodes, order, boxes }
    }

    /// Boxes a segment meets, `padding` grown, in index order. `out` is
    /// emptied first.
    pub fn segment(&self, from: [f32; 3], step: [f32; 3], padding: f32, out: &mut Vec<u32>) {
        self.collect(out, |min, max| segment_reaches(from, step, padding, min, max));
    }

    /// Boxes a sphere touches, in index order. `out` is emptied first.
    pub fn sphere(&self, sphere: &BoundingSphere, out: &mut Vec<u32>) {
        let reach = sphere.radius.max(0.0);
        self.collect(out, |min, max| {
            let away: f32 = (0..3)
                .map(|axis| {
                    let at = sphere.center[axis];
                    let off = (min[axis] - at).max(at - max[axis]).max(0.0);
                    off * off
                })
                .sum();
            away <= reach * reach
        });
    }

    /// Every box `reaches` says yes to, asked for whole branches first.
    fn collect(&self, out: &mut Vec<u32>, reaches: impl Fn(&[f32; 3], &[f32; 3]) -> bool) {
        out.clear();
        // An inner node's first child is the next node, so walking the list
        // forward and jumping over what is out of reach needs no stack but the
        // second children still to come. A median split halves the count at each
        // level: 32 levels hold every u32 index, 64 slots are never filled.
        let mut later = [0u32; 64];
        let mut waiting = 0usize;
        let mut next = if self.nodes.is_empty() { None } else { Some(0u32) };
        while let Some(index) = next {
            next = None;
            let node = &self.nodes[index as usize];
            if reaches(&node.min, &node.max) {
                if node.count > 0 {
                    let run = node.first as usize..(node.first + node.count) as usize;
                    for (index, bounds) in self.order[run.clone()].iter().zip(&self.boxes[run]) {
                        if reaches(&bounds.min, &bounds.max) {
                            out.push(*index);
                        }
                    }
                } else {
                    later[waiting] = node.first;
                    waiting += 1;
                    next = Some(index + 1);
                }
            }
            if next.is_none() && waiting > 0 {
                waiting -= 1;
                next = Some(later[waiting]);
            }
        }
        out.sort_unstable();
    }
}

/// Whether a box can be found at all: not empty, and without a NaN, which would
/// make every branch above it unreachable or always reached.
fn usable(bounds: &Aabb) -> bool {
    (0..3).all(|axis| bounds.min[axis] <= bounds.max[axis])
}

/// Builds the node of `order[start..end]` and all below it; returns its index.
fn build_node(boxes: &[Aabb], order: &mut [u32], start: usize, end: usize, nodes: &mut Vec<Node>) -> usize {
    let bounds = order[start..end].iter().fold(Aabb::EMPTY, |all, &index| all.union(boxes[index as usize]));
    let index = nodes.len();
    nodes.push(Node { min: bounds.min, max: bounds.max, first: start as u32, count: (end - start) as u32 });
    if end - start <= LEAF {
        return index;
    }
    let center = |index: u32, axis: usize| {
        let bounds = &boxes[index as usize];
        bounds.min[axis] * 0.5 + bounds.max[axis] * 0.5
    };
    let spread = |axis: usize| {
        let (low, high) = order[start..end].iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(low, high), &index| {
            let at = center(index, axis);
            (low.min(at), high.max(at))
        });
        high - low
    };
    let spreads = [spread(0), spread(1), spread(2)];
    let axis = (0..3).max_by(|&a, &b| spreads[a].total_cmp(&spreads[b])).unwrap_or(0);
    let half = (end - start) / 2;
    // Ties by index, so that the tree depends on the list alone.
    order[start..end].select_nth_unstable_by(half, |&a, &b| center(a, axis).total_cmp(&center(b, axis)).then(a.cmp(&b)));
    build_node(boxes, order, start, start + half, nodes);
    let second = build_node(boxes, order, start + half, end, nodes);
    nodes[index].first = second as u32;
    nodes[index].count = 0;
    index
}

/// Whether `from + t * step`, `t` in `[0, 1]`, meets the box grown by
/// `padding`: a slab test. Along an axis the segment does not move on, it has to
/// stand between the two planes.
fn segment_reaches(from: [f32; 3], step: [f32; 3], padding: f32, min: &[f32; 3], max: &[f32; 3]) -> bool {
    let (mut enter, mut leave) = (-SEGMENT_SLACK, 1.0 + SEGMENT_SLACK);
    for axis in 0..3 {
        let (low, high) = (min[axis] - padding, max[axis] + padding);
        if step[axis] == 0.0 {
            if from[axis] < low || from[axis] > high {
                return false;
            }
            continue;
        }
        let inverse = 1.0 / step[axis];
        let (a, b) = ((low - from[axis]) * inverse, (high - from[axis]) * inverse);
        enter = enter.max(a.min(b));
        leave = leave.min(a.max(b));
    }
    enter <= leave
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::random_math::Random;

    fn cube(center: [f32; 3], half: f32) -> Aabb {
        Aabb { min: center.map(|axis| axis - half), max: center.map(|axis| axis + half) }
    }

    fn scattered(count: usize) -> Vec<Aabb> {
        let mut random = Random(7);
        (0..count)
            .map(|_| {
                let center = std::array::from_fn(|_| random.real_random_range(-50.0, 50.0));
                cube(center, random.real_random_range(0.0, 4.0))
            })
            .collect()
    }

    /// The tree finds exactly the boxes a walk over the whole list finds, in
    /// index order.
    #[test]
    fn the_tree_finds_what_a_walk_over_the_list_finds() {
        let boxes = scattered(500);
        let tree = BoxBvh::build(&boxes);
        let mut random = Random(11);
        let mut found = Vec::new();
        let mut met = 0;
        for _ in 0..200 {
            let from: [f32; 3] = std::array::from_fn(|_| random.real_random_range(-60.0, 60.0));
            let step: [f32; 3] = std::array::from_fn(|_| random.real_random_range(-80.0, 80.0));
            tree.segment(from, step, 0.1, &mut found);
            let all: Vec<u32> = (0..boxes.len()).filter(|&at| segment_reaches(from, step, 0.1, &boxes[at].min, &boxes[at].max)).map(|at| at as u32).collect();
            assert_eq!(found, all);
            met += found.len();
            tree.sphere(&BoundingSphere { center: from, radius: 6.0 }, &mut found);
            assert!(found.windows(2).all(|pair| pair[0] < pair[1]));
            for (at, bounds) in boxes.iter().enumerate() {
                let off: f32 = (0..3).map(|axis| (bounds.min[axis] - from[axis]).max(from[axis] - bounds.max[axis]).max(0.0).powi(2)).sum();
                assert_eq!(found.contains(&(at as u32)), off <= 36.0, "box {at}");
            }
        }
        assert!(met > 0, "the rays met something");
    }

    /// A segment along an axis on the very face of a box, a segment of no
    /// length, equal boxes and empty boxes: no NaN of `0 * infinity` loses one.
    #[test]
    fn flat_and_empty_things_are_safe() {
        let mut boxes = vec![cube([0.0; 3], 1.0); 9];
        boxes.push(Aabb::EMPTY);
        boxes.push(cube([5.0, 0.0, 0.0], 0.0));
        let tree = BoxBvh::build(&boxes);
        let mut found = Vec::new();
        tree.segment([1.0, -3.0, 1.0], [0.0, 6.0, 0.0], 0.0, &mut found);
        assert_eq!(found, (0..9).collect::<Vec<u32>>());
        tree.segment([0.5, 0.5, 0.5], [0.0; 3], 0.0, &mut found);
        assert_eq!(found.len(), 9);
        tree.segment([4.0, 0.0, 0.0], [2.0, 0.0, 0.0], 0.0, &mut found);
        assert_eq!(found, [10]);
        BoxBvh::build(&[]).segment([0.0; 3], [1.0; 3], 1.0, &mut found);
        assert_eq!(found, [] as [u32; 0]);
    }
}
