//! The boxes over one mesh's triangles, so that a ray or a box looks at a few
//! of them instead of all.
//!
//! The tree holds triangle numbers and boxes only; the corners stay in the
//! mesh's buffers and are asked for. The answers are those of a walk over all
//! triangles, whatever the tree looks like.

use super::render_geometry::TriangleHit;
use crate::math::intersections::{line_box, line_triangle};
use crate::math::real_math::{Aabb, cross, dot, minus};

type Corners = [[f32; 3]; 3];

/// Made at the first question to a mesh.
#[derive(Debug)]
pub(crate) struct TriangleTree {
    /// The first is the root; a node's lower half follows it directly.
    nodes: Box<[Node]>,
    /// The numbers the leaves name.
    triangles: Box<[u32]>,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    bounds: Aabb,
    /// Of a leaf, how many triangles it has; 0 for a node with two halves.
    count: u32,
    /// Of a leaf, its first place in `triangles`; else the node of the upper
    /// half.
    at: u32,
}

/// As many triangles as are looked at faster than two more boxes.
const LEAF: usize = 4;

/// How far a ray may pass a box and still be tried on what is in it, as a part
/// of the greatest coordinate: the tests of box and triangle round
/// differently.
const SLACK: f32 = 1.0 / (1 << 18) as f32;

impl TriangleTree {
    /// Triangles with a corner that is no finite number are left out: nothing
    /// meets them.
    pub(crate) fn build(triangles: u32, corners: &dyn Fn(u32) -> [[f32; 3]; 3]) -> Self {
        let mut found: Vec<Leaf> = (0..triangles)
            .filter_map(|triangle| {
                let corners = corners(triangle);
                let is_finite = corners.as_flattened().iter().all(|value| value.is_finite());
                is_finite.then(|| Leaf { triangle, bounds: Aabb::from_points(corners) })
            })
            .collect();
        let mut nodes = Vec::with_capacity(found.len().div_ceil(LEAF) * 4);
        if !found.is_empty() {
            add_node(&mut nodes, &mut found, 0);
        }
        Self { nodes: nodes.into(), triangles: found.iter().map(|leaf| leaf.triangle).collect() }
    }

    /// The nearest triangle, seen from either side, with `0 <= t < longest`
    /// that `accept` takes; of several at the same distance the one with the
    /// lowest number. `accept` is asked only about triangles that would win.
    pub(crate) fn ray(
        &self,
        corners: &dyn Fn(u32) -> [[f32; 3]; 3],
        origin: [f32; 3],
        direction: [f32; 3],
        longest: f32,
        accept: &mut dyn FnMut(u32) -> bool,
    ) -> Option<TriangleHit> {
        let root = self.nodes.first()?;
        let reach = root.bounds.min.iter().chain(&root.bounds.max).chain(&origin).fold(0.0f32, |a, b| a.max(b.abs()));
        let mut ray = Ray { corners, origin, direction, slack: reach * SLACK, longest, accept, best: None };
        if ray.enters(root) {
            self.follow(0, &mut ray);
        }
        let (t, triangle) = ray.best?;
        let [u, v] = weights(origin, direction, corners(triangle));
        Some(TriangleHit { triangle, t, u, v })
    }

    /// Tries what is in `node`, the half that the ray enters first before the
    /// other.
    fn follow(&self, node: usize, ray: &mut Ray<'_>) {
        let Some(&Node { count, at, .. }) = self.nodes.get(node) else { return };
        if count > 0 {
            for triangle in self.leaf(count, at) {
                ray.try_triangle(*triangle);
            }
            return;
        }
        let mut halves = [node + 1, at as usize].map(|half| (half, self.nodes.get(half).and_then(|node| ray.entry(node))));
        if let [(_, Some(lower)), (_, Some(upper))] = halves
            && upper < lower
        {
            halves.reverse();
        }
        for (half, entry) in halves {
            if entry.is_some_and(|entry| ray.may_win(entry)) {
                self.follow(half, ray);
            }
        }
    }

    /// Triangles whose box meets this one, ascending. Boxes that only touch do.
    pub(crate) fn triangles_in(&self, corners: &dyn Fn(u32) -> [[f32; 3]; 3], bounds: [[f32; 3]; 2]) -> Vec<u32> {
        let [min, max] = bounds;
        let meets = |other: &Aabb| (0..3).all(|axis| other.min[axis] <= max[axis] && other.max[axis] >= min[axis]);
        let mut found = Vec::new();
        let mut open = vec![0];
        while let Some(at) = open.pop() {
            let Some(node) = self.nodes.get(at).filter(|node| meets(&node.bounds)) else { continue };
            if node.count > 0 {
                let leaf = self.leaf(node.count, node.at).iter().copied();
                found.extend(leaf.filter(|triangle| meets(&Aabb::from_points(corners(*triangle)))));
            } else {
                open.extend([at + 1, node.at as usize]);
            }
        }
        found.sort_unstable();
        found
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        size_of_val(&*self.nodes) + size_of_val(&*self.triangles)
    }

    fn leaf(&self, count: u32, at: u32) -> &[u32] {
        self.triangles.get(at as usize..at as usize + count as usize).unwrap_or_default()
    }
}

/// A triangle while the tree is made.
#[derive(Clone, Copy)]
struct Leaf {
    triangle: u32,
    bounds: Aabb,
}

/// Adds the node over `leaves` and all below it. They are put in the order of
/// the tree; `first` is the place of the first one in it. The halves have as
/// many triangles each, so the tree is never deeper than 32.
fn add_node(nodes: &mut Vec<Node>, leaves: &mut [Leaf], first: usize) {
    let bounds = leaves.iter().fold(Aabb::EMPTY, |bounds, leaf| bounds.union(leaf.bounds));
    let place = nodes.len();
    nodes.push(Node { bounds, count: leaves.len() as u32, at: first as u32 });
    if leaves.len() <= LEAF {
        return;
    }
    let centers = Aabb::from_points(leaves.iter().map(|leaf| leaf.bounds.center()));
    let size = minus(centers.max, centers.min);
    let axis = (1..3).fold(0, |widest, axis| if size[axis] > size[widest] { axis } else { widest });
    let middle = leaves.len() / 2;
    // The number decides between equal centers: the tree is the same each time.
    leaves.select_nth_unstable_by(middle, |a, b| {
        let [a_center, b_center] = [a, b].map(|leaf| leaf.bounds.center()[axis]);
        a_center.total_cmp(&b_center).then(a.triangle.cmp(&b.triangle))
    });
    let (lower, upper) = leaves.split_at_mut(middle);
    add_node(nodes, lower, first);
    let upper_node = nodes.len() as u32;
    add_node(nodes, upper, first + middle);
    nodes[place].count = 0;
    nodes[place].at = upper_node;
}

/// A ray on its way through the tree.
struct Ray<'q> {
    corners: &'q dyn Fn(u32) -> [[f32; 3]; 3],
    origin: [f32; 3],
    direction: [f32; 3],
    slack: f32,
    longest: f32,
    accept: &'q mut dyn FnMut(u32) -> bool,
    /// Distance and number of the nearest triangle so far.
    best: Option<(f32, u32)>,
}

impl Ray<'_> {
    /// Where the ray enters the node's box.
    fn entry(&self, node: &Node) -> Option<f32> {
        let Aabb { min, max } = node.bounds;
        let wider = Aabb { min: min.map(|value| value - self.slack), max: max.map(|value| value + self.slack) };
        line_box(self.origin, self.direction, 0.0, &wider)
    }

    fn enters(&self, node: &Node) -> bool {
        self.entry(node).is_some_and(|entry| self.may_win(entry))
    }

    /// Whether something that starts at `entry` can still be the nearest. At
    /// the distance of the best one a lower number can.
    fn may_win(&self, entry: f32) -> bool {
        match self.best {
            Some((nearest, _)) => entry <= nearest,
            None => entry < self.longest,
        }
    }

    fn try_triangle(&mut self, triangle: u32) {
        let Some((t, _)) = line_triangle(self.origin, self.direction, (self.corners)(triangle)) else { return };
        let is_nearer = match self.best {
            Some((nearest, number)) => t < nearest || (t == nearest && triangle < number),
            None => t < self.longest,
        };
        if t >= 0.0 && is_nearer && (self.accept)(triangle) {
            self.best = Some((t, triangle));
        }
    }
}

/// The weights of corners 1 and 2 where a ray meets the triangle, worked out as
/// [`line_triangle`] does.
fn weights(origin: [f32; 3], direction: [f32; 3], [a, b, c]: Corners) -> [f32; 2] {
    let (ab, ac) = (minus(b, a), minus(c, a));
    let p = cross(direction, ac);
    let determinant = dot(ab, p);
    let from_a = minus(origin, a);
    [dot(from_a, p) / determinant, dot(direction, cross(from_a, ab)) / determinant]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numbers that only look random.
    struct Numbers(u32);

    impl Numbers {
        /// In 0..1.
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        fn point(&mut self, size: f32) -> [f32; 3] {
            std::array::from_fn(|_| (self.next() - 0.5) * size)
        }
    }

    /// Small triangles all over a cube of 100.
    fn cloud(count: usize) -> Vec<Corners> {
        let mut numbers = Numbers(7);
        (0..count)
            .map(|_| {
                let center = numbers.point(100.0);
                std::array::from_fn(|_| {
                    let offset = numbers.point(12.0);
                    std::array::from_fn(|axis| center[axis] + offset[axis])
                })
            })
            .collect()
    }

    fn tree(triangles: &[Corners]) -> TriangleTree {
        TriangleTree::build(triangles.len() as u32, &|triangle| triangles[triangle as usize])
    }

    /// The ray over all triangles, without a tree.
    fn walked(triangles: &[Corners], origin: [f32; 3], direction: [f32; 3], longest: f32) -> Option<(f32, u32)> {
        let mut best: Option<(f32, u32)> = None;
        for (number, corners) in triangles.iter().enumerate() {
            let Some((t, _)) = line_triangle(origin, direction, *corners) else { continue };
            if t >= 0.0 && t < longest && best.is_none_or(|(nearest, _)| t < nearest) {
                best = Some((t, number as u32));
            }
        }
        best
    }

    #[test]
    fn a_ray_finds_what_a_walk_over_all_triangles_finds() {
        for count in [0, 1, LEAF, LEAF + 1, 700] {
            let triangles = cloud(count);
            let tree = tree(&triangles);
            let corners = |triangle: u32| triangles[triangle as usize];
            let mut numbers = Numbers(99);
            let mut hits = 0;
            for at in 0..400 {
                let origin = numbers.point(120.0);
                let mut direction = numbers.point(2.0);
                if at % 4 == 0 {
                    // Along an axis.
                    direction[at / 4 % 3] = 0.0;
                    direction[(at / 4 + 1) % 3] = 0.0;
                }
                let longest = if at % 2 == 0 { f32::INFINITY } else { 25.0 };
                let hit = tree.ray(&corners, origin, direction, longest, &mut |_| true);
                assert_eq!(hit.map(|hit| (hit.t, hit.triangle)), walked(&triangles, origin, direction, longest));
                if let Some(hit) = hit {
                    hits += 1;
                    let [a, b, c] = corners(hit.triangle);
                    for axis in 0..3 {
                        let on_ray = origin[axis] + direction[axis] * hit.t;
                        let in_triangle = a[axis] * (1.0 - hit.u - hit.v) + b[axis] * hit.u + c[axis] * hit.v;
                        assert!((on_ray - in_triangle).abs() < 0.05, "{on_ray} {in_triangle}");
                    }
                }
            }
            assert!(count < 700 || hits > 20);
        }
    }

    #[test]
    fn a_box_finds_the_triangles_whose_boxes_meet_it() {
        let triangles = cloud(500);
        let tree = tree(&triangles);
        let mut numbers = Numbers(3);
        for _ in 0..100 {
            let (center, size) = (numbers.point(110.0), numbers.next() * 30.0);
            let bounds = [center.map(|value| value - size), center.map(|value| value + size)];
            let expected: Vec<u32> = (0..500)
                .filter(|triangle| {
                    let of = Aabb::from_points(triangles[*triangle as usize]);
                    (0..3).all(|axis| of.min[axis] <= bounds[1][axis] && of.max[axis] >= bounds[0][axis])
                })
                .collect();
            assert_eq!(tree.triangles_in(&|triangle| triangles[triangle as usize], bounds), expected);
        }
        let all = [[f32::NEG_INFINITY; 3], [f32::INFINITY; 3]];
        assert_eq!(tree.triangles_in(&|triangle| triangles[triangle as usize], all).len(), 500);
    }

    #[test]
    fn of_equal_hits_the_lowest_number_wins_and_a_refused_one_is_passed() {
        // The same triangle twenty times at height 1 and at height 2.
        let level = |z: f32| [[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z]];
        let triangles: Vec<Corners> = (0..40).map(|at| level(if at < 20 { 2.0 } else { 1.0 })).collect();
        let tree = tree(&triangles);
        let ray = |longest: f32, accept: &mut dyn FnMut(u32) -> bool| {
            let corners = |triangle: u32| triangles[triangle as usize];
            tree.ray(&corners, [0.25, 0.5, 0.0], [0.0, 0.0, 1.0], longest, accept)
        };
        assert_eq!(ray(10.0, &mut |_| true), Some(TriangleHit { triangle: 20, t: 1.0, u: 0.25, v: 0.5 }));
        assert_eq!(ray(10.0, &mut |triangle| triangle % 20 > 3).map(|hit| hit.triangle), Some(24));
        assert_eq!(ray(10.0, &mut |triangle| triangle < 20).map(|hit| hit.triangle), Some(0));
        assert_eq!(ray(1.0, &mut |_| true), None, "`longest` itself is too far");
        assert_eq!(ray(10.0, &mut |_| false), None);
    }

    #[test]
    fn corners_that_are_no_numbers_are_never_met() {
        let mut triangles = cloud(60);
        triangles[7][1][2] = f32::NAN;
        triangles[8][0][0] = f32::INFINITY;
        let tree = tree(&triangles);
        let all = [[f32::NEG_INFINITY; 3], [f32::INFINITY; 3]];
        let found = tree.triangles_in(&|triangle| triangles[triangle as usize], all);
        assert_eq!(found, (0..60).filter(|triangle| !matches!(triangle, 7 | 8)).collect::<Vec<_>>());
        assert!(tree.heap_bytes() >= 58 * size_of::<u32>());
    }
}
