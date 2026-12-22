//! Draw ordering: sort layer, region, then distance.
//!
//! Transparents follow `c_transparency_renderer` (Ares
//! `render/render_transparents.cpp`): `add_element` (MCC `0x1806CCFD0`)
//! keys each element `z_sort = −dot(camera forward, centroid − camera) −
//! offset`, and `transparent_layer_and_z_sort_proc` (MCC `0x1806CE870`)
//! orders by sort layer ascending, then `z_sort` ascending: far first. The
//! engine's qsort is not stable; ties here keep submission order, as Halo 2's
//! comparator does.
//!
//! The offset is a distance added to the element's own, so a positive one
//! sorts it farther and it draws earlier. Every game counts it that way:
//! Halo 2 `0xA6FCB0`, Halo 3 `0x14084ADB0`, ODST `0x1408D6070`, Reach
//! `0x140BB51C0`, Halo 4 `0x140C77905`, Halo 2 Anniversary `0x140C75F75`.
//!
//! Then the default method (`_transparent_sort_method_bsp`) splits each
//! layer by the elements' planes ([`back_to_front_split`]): `sort`
//! (`0x1806CD620`) groups the layer's plane elements before its point
//! elements (`group_plane_and_point_of_sublist`, `0x1806CDEE0`) and
//! `sort_plane_and_point` (`0x1806CE070`) orders them about the most
//! important plane, recursively. Halo 3 and ODST supply structure planes,
//! and materials can queue a view-dependent plane for fog. A list with no
//! planes keeps the point order.

use blam_sim::render::render_view::View;
use blam_sim::render::render_view::mat_row;
use crate::render::render_mesh::SortPlane;
use blam_tags::math::real_math::Plane;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::length;
use blam_tags::math::real_math::unit_or_unchanged as normalize;
use blam_tags::math::real_math::plane_distance;
use blam_tags::math::real_math::minus as sub;
use crate::render_methods::render_method_submit::{MaterialSort, SortLayer};

/// Where an element sorts. Ascending by `layer`, then `region`, then farthest first; ties in the order given.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SortKey {
    pub layer: SortLayer,
    /// `MeshPart::sort_region` of the model, 0 when it has none. Only for a
    /// list of one model's parts: among other elements a region would put a
    /// part in front of what is nearer. There the games exchange the parts of
    /// one model after the sort (ODST `0x1408D7000`, Reach `0x140BB6890`,
    /// Halo 2 Anniversary `0x140C78300`), and the key's region stays 0.
    pub region: u8,
    /// `add_element`'s `z_sort`: smaller is farther.
    pub z_sort: f32,
}

impl SortKey {
    /// The key of an element that sorts from `center`, seen from `view`.
    /// `sort.offset` positive is **farther** in every game.
    pub fn new(view: &View, sort: &MaterialSort, region: u8, center: [f32; 3]) -> Self {
        Self { layer: sort.layer, region, z_sort: -dot(view.forward, sub(center, view.position)) - sort.offset }
    }

    /// The elements that sort among each other by distance and planes.
    fn group(&self) -> (SortLayer, u8) {
        (self.layer, self.region)
    }
}

/// The order to draw `keys` in: layer ascending, then region, then far to
/// near, ties in the order given.
pub fn back_to_front(keys: &[SortKey]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..keys.len()).collect();
    order.sort_by(|&a, &b| keys[a].group().cmp(&keys[b].group()).then(keys[a].z_sort.total_cmp(&keys[b].z_sort)));
    order
}

/// `k_transparent_plane_anchor_coords`: where a plane element's nine
/// anchors sit, in radii along the plane's two axes.
const ANCHORS: [[f32; 2]; 9] = [[0.0, 0.0], [-0.5, 0.5], [0.5, 0.5], [-0.5, -0.5], [0.5, -0.5], [-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];

/// `k_real_epsilon`.
const REAL_EPSILON: f32 = 0.0001;

/// A plane element as `add_element` keeps it: its plane turned to face the
/// camera, its importance, and its nine anchor points.
#[derive(Debug, Clone, Copy)]
struct PlaneElement {
    plane: Plane,
    importance: f32,
    anchors: [[f32; 3]; 9],
}

impl PlaneElement {
    /// `add_element`'s plane half for an element at `centroid` with
    /// `sort` (world space) seen from `view`; `None` where `use_plane` is
    /// false (a radius of `k_real_epsilon` or less, or a normal shorter than
    /// a half).
    fn new(view: &View, centroid: [f32; 3], sort: &SortPlane) -> Option<PlaneElement> {
        let given = sort.plane;
        let n = [given[0], given[1], given[2]];
        if !(sort.radius > REAL_EPSILON && length(n) > 0.5) {
            return None;
        }
        let plane = if plane_distance(&given, view.position) < 0.0 { given.map(|x| -x) } else { given };
        let area = sort.radius * sort.radius;
        #[allow(clippy::manual_clamp, reason = "max then min sends NaN to the lower bound; clamp would keep it NaN")]
        let angle = (-dot(view.forward, [plane[0], plane[1], plane[2]])).max(0.0).min(1.0);
        let importance = angle * area / length(sub(centroid, view.position));
        // The camera's up and left (the view matrix's second row and its
        // first, right, turned); the anchors are symmetric, so an axis's
        // sign does not move them.
        let up = row3(&view.view, 1);
        let left = row3(&view.view, 0).map(|x| -x);
        let x_axis = if dot(up, n).abs() < 0.9 { cross(up, n) } else { cross(left, n) };
        let y_axis = normalize(cross(n, x_axis));
        let x_axis = normalize(x_axis);
        let anchors = ANCHORS.map(|[u, v]| std::array::from_fn(|k| centroid[k] + x_axis[k] * u * sort.radius + y_axis[k] * v * sort.radius));
        Some(PlaneElement { plane, importance, anchors })
    }
}

fn row3(m: &blam_sim::render::render_view::Mat4, r: usize) -> [f32; 3] {
    let row = mat_row(m, r);
    [row[0], row[1], row[2]]
}

/// `plane_location_testing`: +1 for each of `test`'s anchors on or in
/// front of `reference`'s plane, −1 for each behind.
fn plane_location(test: &PlaneElement, reference: &PlaneElement) -> i32 {
    test.anchors.iter().map(|anchor| if plane_distance(&reference.plane, *anchor) >= 0.0 { 1 } else { -1 }).sum()
}

/// `sort_plane_and_point`'s test of whether `current` lies ahead of (on the
/// camera's side of) `splitter`.
fn plane_ahead(current: &PlaneElement, splitter: &PlaneElement) -> bool {
    const ALL: i32 = ANCHORS.len() as i32;
    let current_to_splitter = plane_location(current, splitter);
    if current_to_splitter == ALL {
        return true;
    }
    if current_to_splitter == -ALL {
        return false;
    }
    let splitter_to_current = plane_location(splitter, current);
    if splitter_to_current == ALL {
        return false;
    }
    if splitter_to_current == -ALL {
        return true;
    }
    let sum = current_to_splitter - splitter_to_current;
    if sum != 0 { sum > 0 } else { current_to_splitter > 0 }
}

fn most_important_plane<'a>(planes: impl Iterator<Item = &'a PlaneElement>) -> Option<usize> {
    let mut best = -1000.0;
    let mut split = None;
    for (at, plane) in planes.enumerate() {
        if plane.importance > best {
            best = plane.importance;
            split = Some(at);
        }
    }
    // The engine asserts a splitter is found (importances are at least 0).
    split
}

/// `sort_plane_and_point` over `order`, whose first `plane_count` entries
/// are plane elements and the rest points: the most important plane splits
/// the rest into what lies behind it (drawn first: planes, then points), it,
/// and what lies ahead (planes, then points), and each side is split again.
/// One buffer does for all splits: the near side is written backwards and
/// reversed before either side is visited.
fn sort_plane_and_point<'a>(
    mut order: &mut [usize],
    mut plane_count: usize,
    element: impl Fn(usize) -> &'a PlaneElement + Copy,
    centroids: &[[f32; 3]],
    scratch: &mut [usize],
) {
    while order.len() > 1 && plane_count != 0 {
        let Some(split) = most_important_plane(order[..plane_count].iter().copied().map(element)) else { return };
        let splitter = element(order[split]);
        let partition = &mut scratch[..order.len()];
        let mut left = 0;
        let mut right = order.len();
        let mut write = |left: &mut usize, right: &mut usize, index, ahead| {
            if ahead {
                *right -= 1;
                partition[*right] = index;
            } else {
                partition[*left] = index;
                *left += 1;
            }
        };
        for (at, &index) in order[..plane_count].iter().enumerate() {
            if at != split {
                write(&mut left, &mut right, index, plane_ahead(element(index), splitter));
            }
        }
        let (left_plane_count, right_plane_count) = (left, order.len() - right);
        for &index in &order[plane_count..] {
            write(&mut left, &mut right, index, plane_distance(&splitter.plane, centroids[index]) >= 0.0);
        }
        // Every entry except the splitter was written, leaving one slot.
        partition[left] = order[split];
        partition[right..].reverse();
        order.copy_from_slice(partition);

        // The two sides are independent. Recurse into the smaller one and
        // walk the larger one here, bounding the stack even for a long chain
        // of splitters with everything on one side.
        let (behind, ahead) = order.split_at_mut(left);
        let ahead = &mut ahead[1..];
        if behind.len() < ahead.len() {
            sort_plane_and_point(behind, left_plane_count, element, centroids, scratch);
            (order, plane_count) = (ahead, right_plane_count);
        } else {
            sort_plane_and_point(ahead, right_plane_count, element, centroids, scratch);
            (order, plane_count) = (behind, left_plane_count);
        }
    }
}

/// The order to draw `keys` in as the engine's default method does:
/// [`back_to_front`], then each sort layer and region of two or more elements
/// split by its elements' planes (`planes`: each element's world-space sorting
/// plane, `None` for a point; `centroids`: where each sorts from, which `keys`
/// were made at). With no plane element it is [`back_to_front`]'s order, and
/// so it is when the three lists are not of one length.
pub fn back_to_front_split(view: &View, keys: &[SortKey], centroids: &[[f32; 3]], planes: &[Option<SortPlane>]) -> Vec<usize> {
    let mut order = back_to_front(keys);
    let one_length = keys.len() == centroids.len() && keys.len() == planes.len();
    if order.len() < 2 || !one_length || planes.iter().all(Option::is_none) {
        return order;
    }
    let mut elements = Vec::new();
    let mut slots = Vec::new();
    let mut scratch = Vec::new();
    const POINT: usize = usize::MAX;
    let mut start = 0;
    while start < order.len() {
        let group = keys[order[start]].group();
        let end = start + order[start..].iter().take_while(|&&i| keys[i].group() == group).count();
        let list = &mut order[start..end];
        if list.len() >= 2 {
            // Build anchors only for valid planes in groups we can split.
            // Keep at most one group's anchors live; a point-only stage
            // never allocates a slot table or scratch space.
            elements.clear();
            for &index in list.iter() {
                if let Some(plane) = planes[index].as_ref().and_then(|plane| PlaneElement::new(view, centroids[index], plane)) {
                    if slots.is_empty() {
                        slots.resize(keys.len(), POINT);
                    }
                    slots[index] = elements.len();
                    elements.push(plane);
                }
            }
            let plane_count = elements.len();
            if plane_count != 0 {
                if scratch.len() < list.len() {
                    scratch.resize(list.len(), 0);
                }
                let scratch = &mut scratch[..list.len()];
                if plane_count < list.len() {
                    // Group planes before points without changing either
                    // group's order from the depth sort.
                    let (plane_slots, point_slots) = scratch.split_at_mut(plane_count);
                    let (mut plane_slots, mut point_slots) = (plane_slots.iter_mut(), point_slots.iter_mut());
                    for &index in list.iter() {
                        let side = if slots[index] == POINT { &mut point_slots } else { &mut plane_slots };
                        *side.next().expect("the plane and point counts match the group") = index;
                    }
                    list.copy_from_slice(scratch);
                }
                sort_plane_and_point(list, plane_count, |index| &elements[slots[index]], centroids, scratch);
            }
        }
        start = end;
    }
    order
}

/// The order to draw elements at `depths` (distance ahead of the eye) in:
/// near to far, ties in the order given.
#[cfg(any(test, feature = "test-support"))]
pub fn front_to_back(depths: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..depths.len()).collect();
    order.sort_by(|&a, &b| depths[a].total_cmp(&depths[b]));
    order
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;

    /// Looking down +x from the origin.
    fn ahead() -> View {
        FlyingCamera { speed: 1.0, ..FlyingCamera::default() }.view(&CameraRules::HALO3, [100, 100])
    }

    fn key(view: &View, layer: SortLayer, center: [f32; 3], offset: f32) -> SortKey {
        SortKey::new(view, &MaterialSort { layer, offset }, 0, center)
    }

    /// [`sort_plane_and_point`] written as the engine has it, with lists of
    /// its own at each split.
    fn split_lists(order: &mut [usize], plane_count: usize, planes: &[Option<PlaneElement>], centroids: &[[f32; 3]]) {
        if order.len() <= 1 || plane_count == 0 {
            return;
        }
        let element = |index: usize| planes[index].as_ref().expect("the list's first entries are plane elements");
        let Some(split) = most_important_plane(order[..plane_count].iter().copied().map(element)) else { return };
        let splitter = order[split];
        let (mut left_planes, mut left_points, mut right_planes, mut right_points) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (at, &index) in order[..plane_count].iter().enumerate() {
            if at == split {
                continue;
            }
            if plane_ahead(element(index), element(splitter)) {
                right_planes.push(index);
            } else {
                left_planes.push(index);
            }
        }
        for &index in &order[plane_count..] {
            if plane_distance(&element(splitter).plane, centroids[index]) >= 0.0 {
                right_points.push(index);
            } else {
                left_points.push(index);
            }
        }
        let (left_plane_count, left_len, right_plane_count) = (left_planes.len(), left_planes.len() + left_points.len(), right_planes.len());
        let written: Vec<usize> = left_planes.into_iter().chain(left_points).chain([splitter]).chain(right_planes).chain(right_points).collect();
        order.copy_from_slice(&written);
        let (left, right) = order.split_at_mut(left_len);
        split_lists(left, left_plane_count, planes, centroids);
        split_lists(&mut right[1..], right_plane_count, planes, centroids);
    }

    /// [`back_to_front_split`] over [`split_lists`].
    fn split_plainly(view: &View, keys: &[SortKey], centroids: &[[f32; 3]], planes: &[Option<SortPlane>]) -> Vec<usize> {
        let mut order = back_to_front(keys);
        let elements: Vec<Option<PlaneElement>> = planes.iter().zip(centroids).map(|(plane, &centroid)| plane.as_ref().and_then(|plane| PlaneElement::new(view, centroid, plane))).collect();
        if elements.iter().all(Option::is_none) {
            return order;
        }
        let mut start = 0;
        while start < order.len() {
            let group = keys[order[start]].group();
            let end = start + order[start..].iter().take_while(|&&i| keys[i].group() == group).count();
            if end - start >= 2 {
                // `group_plane_and_point_of_sublist`: planes first, then points,
                // each in the order they had.
                let list = &mut order[start..end];
                let grouped: Vec<usize> = list.iter().copied().filter(|&i| elements[i].is_some()).chain(list.iter().copied().filter(|&i| elements[i].is_none())).collect();
                let plane_count = grouped.iter().filter(|&&i| elements[i].is_some()).count();
                list.copy_from_slice(&grouped);
                split_lists(list, plane_count, &elements, centroids);
            }
            start = end;
        }
        order
    }

    #[test]
    fn transparents_sort_by_layer_then_far_to_near() {
        let view = ahead();
        let key = |layer, x: f32, offset| key(&view, layer, [x, 3.0, -2.0], offset);
        let keys = [
            key(SortLayer::NORMAL, 10.0, 0.0), // 0
            key(SortLayer::NORMAL, 50.0, 0.0), // 1: farther, first in its layer
            key(SortLayer::PRE, 5.0, 0.0),     // 2: an earlier layer beats distance
            key(SortLayer::POST, 100.0, 0.0),  // 3: a later layer draws last however far
            key(SortLayer::NORMAL, 10.0, 0.0), // 4: ties keep submission order
            key(SortLayer::NORMAL, 10.0, 45.0), // 5: an offset of 45 makes it sort as at 55
        ];
        assert_eq!(keys[0].z_sort, -10.0);
        assert_eq!(back_to_front(&keys), vec![2, 5, 1, 0, 4, 3]);
        // Plain distance, ignoring layers, would have put 3 first: the
        // layer is the first key.
        assert_ne!(back_to_front(&keys)[0], 3);
    }

    /// A positive offset is farther, in the key itself and in the order.
    #[test]
    fn a_positive_offset_draws_earlier() {
        let view = ahead();
        let at = |offset| key(&view, SortLayer::NORMAL, [10.0, 0.0, 0.0], offset);
        assert_eq!([at(-0.5), at(0.0), at(0.5)].map(|key| key.z_sort), [-9.5, -10.0, -10.5]);
        assert_eq!(back_to_front(&[at(-0.5), at(0.0), at(0.5)]), vec![2, 1, 0]);
    }

    /// The region orders within a layer, before distance and planes.
    #[test]
    fn a_region_sorts_after_the_layer_and_before_the_distance() {
        let view = ahead();
        let part = |layer, region, x| SortKey::new(&view, &MaterialSort { layer, offset: 0.0 }, region, [x, 0.0, 0.0]);
        let keys = [
            part(SortLayer::NORMAL, 2, 50.0),
            part(SortLayer::NORMAL, 1, 10.0),
            part(SortLayer::NORMAL, 1, 20.0),
            part(SortLayer::PRE, 3, 5.0),
            part(SortLayer::NORMAL, 0, 1.0),
        ];
        let expected = vec![3, 4, 2, 1, 0];
        assert_eq!(back_to_front(&keys), expected);
        // The wall of region 2 lies behind everything else and may not split
        // the other regions.
        let centroids = [[50.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [5.0, 0.0, 0.0], [1.0, 0.0, 0.0]];
        let wall = Some(SortPlane { plane: [-1.0, 0.0, 0.0, -50.0], radius: 2.0 });
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &[wall, None, None, None, None]), expected);
        assert_eq!(back_to_front_split(&view, &keys, &centroids[..2], &[wall]), expected, "lists of different lengths");
    }

    /// `sort_plane_and_point` within a layer: a wall facing the eye at 10
    /// and a point behind it that a sort bias of −5 brings nearer (`z_sort`
    /// −7 against −10). The split draws the point first, as it lies behind
    /// the wall's plane; a later layer stays last. The control: the same
    /// wall with a radius of `k_real_epsilon` is a point (`use_plane`
    /// false), and the distance order stands.
    #[test]
    fn a_plane_orders_its_layer_by_side_not_distance() {
        let view = ahead();
        let wall = |radius| Some(SortPlane { plane: [-1.0, 0.0, 0.0, -10.0], radius });
        let centroids = [[10.0, 0.0, 0.0], [12.0, 0.0, 0.0], [11.0, 0.0, 0.0]];
        let keys = [
            key(&view, SortLayer::NORMAL, centroids[0], 0.0),
            key(&view, SortLayer::NORMAL, centroids[1], -5.0),
            key(&view, SortLayer::POST, centroids[2], 0.0),
        ];
        assert_eq!(back_to_front(&keys), vec![0, 1, 2]);
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &[wall(2.0), None, None]), vec![1, 0, 2], "the point behind the wall draws first");
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &[wall(REAL_EPSILON), None, None]), vec![0, 1, 2], "the control: no radius, no plane");
        // A wall seen from its back faces the eye all the same: the plane
        // turns, and the point (now on the eye's side) draws after it.
        let behind = [[10.0, 0.0, 0.0], [8.0, 0.0, 0.0], [11.0, 0.0, 0.0]];
        let back = [key(&view, SortLayer::NORMAL, behind[0], 0.0), key(&view, SortLayer::NORMAL, behind[1], 5.0), keys[2]];
        assert_eq!(back_to_front(&back), vec![1, 0, 2], "by distance (a bias of 5 sorts it at 13) the point draws first");
        let facing_away = Some(SortPlane { plane: [1.0, 0.0, 0.0, 10.0], radius: 2.0 });
        assert_eq!(back_to_front_split(&view, &back, &behind, &[facing_away, None, None]), vec![0, 1, 2]);
    }

    /// Two planes: the more important one (facing the eye, so larger
    /// `angle`) splits; a plane wholly on the eye's side of it (all nine
    /// anchors in front) draws after it whatever their distances.
    #[test]
    fn the_most_important_plane_splits_the_other_planes() {
        let view = ahead();
        // 0: a wall facing the eye at 10. 1: a floor (z = -1) from 2 to 6
        // ahead, nearer by distance but sorted far by a bias of 20; wholly
        // on the eye's side of the wall.
        let centroids = [[10.0, 0.0, 0.0], [4.0, 0.0, -1.0]];
        let planes = [Some(SortPlane { plane: [-1.0, 0.0, 0.0, -10.0], radius: 2.0 }), Some(SortPlane { plane: [0.0, 0.0, 1.0, -1.0], radius: 2.0 })];
        let keys = [key(&view, SortLayer::NORMAL, centroids[0], 0.0), key(&view, SortLayer::NORMAL, centroids[1], 20.0)];
        assert_eq!(back_to_front(&keys), vec![1, 0], "the control: the bias puts the floor first");
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &planes), vec![0, 1]);
    }

    #[test]
    fn the_split_matches_the_plain_one_across_groups_and_mixed_planes() {
        let view = ahead();
        let mut keys = Vec::new();
        let mut centroids = Vec::new();
        let mut planes = Vec::new();
        for i in 0..96 {
            let x = (i % 13) as f32 - 6.0;
            let y = (i % 7) as f32 - 3.0;
            let layer = [SortLayer::PRE, SortLayer::NORMAL, SortLayer::POST][i % 3];
            let z_sort = [-4.0, -4.0, -0.0, 0.0, f32::INFINITY, f32::NAN][i / 3 % 6];
            let plane = match (i % 3, i / 3 % 6) {
                (1, 0) => Some(SortPlane { plane: [-1.0, 0.0, 0.0, -x], radius: 4.0 }),
                (1 | 2, 1) => Some(SortPlane { plane: [0.0, 1.0, 0.0, y], radius: 2.0 }),
                (1, 2) => Some(SortPlane { plane: [1.0, 0.0, 0.0, x], radius: REAL_EPSILON }),
                (2, 3) => Some(SortPlane { plane: [0.25, 0.0, 0.0, x * 0.25], radius: 3.0 }),
                _ => None,
            };
            keys.push(SortKey { layer, region: (i % 5 / 3) as u8, z_sort });
            centroids.push([x, y, 0.0]);
            planes.push(plane);
        }
        assert_eq!(
            back_to_front_split(&view, &keys, &centroids, &planes),
            split_plainly(&view, &keys, &centroids, &planes),
        );
        planes.fill(None);
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &planes), back_to_front(&keys));
    }

    #[test]
    fn a_one_sided_chain_of_equal_planes_keeps_submission_ties() {
        let view = ahead();
        let centroid = [8.0, 0.0, 0.0];
        let plane = SortPlane { plane: [-1.0, 0.0, 0.0, -8.0], radius: 2.0 };
        let keys = vec![key(&view, SortLayer::NORMAL, centroid, 0.0); 256];
        let centroids = vec![centroid; keys.len()];
        let planes: Vec<_> = (0..keys.len()).map(|i| (i % 2 == 0).then_some(plane)).collect();
        let expected: Vec<_> = (0..keys.len()).step_by(2).chain((1..keys.len()).step_by(2)).collect();
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &planes), expected);
        assert_eq!(split_plainly(&view, &keys, &centroids, &planes), expected);
    }

    #[test]
    fn a_plane_without_an_orderable_importance_still_groups_before_points() {
        let view = ahead();
        let keys = [SortKey { layer: SortLayer::NORMAL, region: 0, z_sort: 0.0 }; 2];
        let centroids = [view.position; 2];
        let planes = [None, Some(SortPlane { plane: [0.0, 1.0, 0.0, 0.0], radius: 1.0 })];
        // With the plane centered at the eye, importance is NaN. There is
        // no splitter, but grouping still puts the plane first.
        assert_eq!(back_to_front_split(&view, &keys, &centroids, &planes), vec![1, 0]);
        assert_eq!(split_plainly(&view, &keys, &centroids, &planes), vec![1, 0]);
    }

    #[test]
    fn front_to_back_is_near_first() {
        assert_eq!(front_to_back(&[5.0, 1.0, 3.0, 1.0]), vec![1, 3, 2, 0]);
    }
}
