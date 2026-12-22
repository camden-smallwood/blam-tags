//! Which of Reach's structure instances the last frames showed to be hidden.
//!
//! Every instance in view has its box drawn against the finished albedo depth
//! (`super::query_gpu`); the count of passing pixels comes back a frame later.
//! A count of nothing leaves the mesh out while the camera stands where it was
//! asked from. A small count only leaves it out of the depth prepass. MCC
//! retail 0x180293AB4 (admit), 0x180293400 (issue), 0x1802937CC (retrieve);
//! Tag Test 0x140869A90, 0x14086A4E0 and 0x140869FC0.
//!
//! One [`History`] belongs to one view. It starts anew with every other
//! [`ReachInstanceOrder`], and an instance starts anew when its row changed:
//! it is drawn until the answer for its new place is there.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use blam_sim::render::render_view::{Mat4, View, mat_vec};
use blam_sim::structures::structures::CompressionBounds;
use blam_tags::math::matrix_math::transform_point;

use super::query_gpu::QueryGpu;
use super::{InstanceSphere, MAX_QUERIES, ReachInstanceOrder};
use crate::rasterizer::Gpu;
use crate::render::render_instance::InstanceTable;
use crate::render::render_visibility::{OccluderFilter, SlotBits, VisibleSet};

type ClipBox = [[f32; 4]; 8];

/// Clip-space separating planes are linear, even before dividing by w.
/// Reject only a strict separation of the entire convex proxy. Keep a
/// small numerical margin at the rasterizer's clip boundary.
fn outside(corners: &ClipBox) -> bool {
    let mut common = 0x3f;
    for &[x, y, z, w] in corners {
        let edge = w + 1.0e-5 * w.abs().max(1.0);
        let code = u8::from(x < -edge)
            | u8::from(x > edge) << 1
            | u8::from(y < -edge) << 2
            | u8::from(y > edge) << 3
            | u8::from(z > edge) << 4
            | u8::from(z < -1.0e-5) << 5;
        common &= code;
        if common == 0 { return false; }
    }
    common != 0
}

/// The box that is drawn in an instance's place.
#[derive(Clone, Debug)]
pub(super) struct Proxy {
    /// The mesh's stored bounds, each axis `[min, max]`.
    bounds: [[f32; 2]; 3],
    sphere: InstanceSphere,
    /// Of the widened box in the world, wound outward.
    corners: [[f32; 3]; 8],
}

impl Proxy {
    /// `None`: the box has no volume, or the numbers are not finite.
    pub(super) fn new(bounds: &CompressionBounds, transform: &[f32; 12], sphere: InstanceSphere) -> Option<Self> {
        Self::placed(bounds.position, transform, sphere)
    }

    fn placed(bounds: [[f32; 2]; 3], transform: &[f32; 12], sphere: InstanceSphere) -> Option<Self> {
        if !bounds.iter().all(|[lo, hi]| hi > lo) || !sphere.radius.is_finite() || sphere.radius <= 0.0 {
            return None;
        }
        let m = transform;
        let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[3] * (m[1] * m[8] - m[2] * m[7]) + m[6] * (m[1] * m[5] - m[2] * m[4]);
        if !det.is_finite() || det == 0.0 {
            return None;
        }
        // Tag Test 0x140808330 initializes all three axes to [-.1, 1.1].
        let corners = std::array::from_fn(|i| {
            let bits = i ^ usize::from(det < 0.0);
            let point = std::array::from_fn(|j| {
                let [lo, hi] = bounds[j];
                lo + (hi - lo) * if bits & (1 << j) == 0 { -0.1 } else { 1.1 }
            });
            transform_point(m, point)
        });
        corners.iter().flatten().all(|v| v.is_finite()).then_some(Self { bounds, sphere, corners })
    }

    /// `None`: the eye is too near for the box to say anything.
    fn project(&self, view: &View, vp: &Mat4) -> Option<ClipBox> {
        let radius = 3.0_f32.sqrt() * self.sphere.radius;
        if self.sphere.distance_squared(view.position) < radius * radius {
            return None;
        }
        let projected = self.corners.map(|[x, y, z]| mat_vec(vp, [x, y, z, 1.0]));
        projected.iter().flatten().all(|x| x.is_finite()).then_some(projected)
    }
}

/// How the camera went from the last frame to this one: how far that frame's
/// answers still hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Motion {
    Still,
    /// On the spot: a turn uncovers things only at the edge of the picture.
    Turned,
    #[default]
    Moved,
}

impl Motion {
    fn between(before: Option<&View>, now: &View) -> Self {
        match before {
            Some(before) if before == now => Self::Still,
            Some(before) if before.position == now.position && before.projection == now.projection => Self::Turned,
            _ => Self::Moved,
        }
    }
}

/// One box that was drawn.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Asked {
    frame: u64,
    /// It lay wholly inside the picture.
    inside: bool,
}

/// What is known of one instance.
#[derive(Default, Debug)]
struct Entry {
    /// `InstanceTable::row_revision` of the row the box stands for.
    row: u64,
    /// The newest answer.
    samples: u32,
    /// Where that answer was 0: what it answers.
    zero: Option<Asked>,
    /// Frames until a visible instance is asked again.
    countdown: i8,
    /// Frames since it was asked last.
    age: u8,
    pending: Option<Asked>,
    /// Asked in the frame before [`Self::pending`]: a hidden instance is asked
    /// again without waiting for the answer.
    late: Option<Asked>,
    /// Its box lay beside the picture when it was last looked at.
    beside: bool,
}

impl Entry {
    /// An answer to a question the entry no longer waits for changes nothing.
    fn complete(&mut self, sent: u64, samples: u32) {
        let waiting = [&mut self.pending, &mut self.late].into_iter().find_map(|asked| asked.take_if(|asked| asked.frame == sent));
        if let Some(asked) = waiting {
            self.samples = samples;
            self.zero = (samples == 0).then_some(asked);
        }
    }

    /// One frame on. `false`: nobody saw it for so long that it is forgotten.
    fn tick(&mut self) -> bool {
        self.age = (self.age + 1).min(100);
        // An answer that never came, as when the commands were not submitted:
        // the game makes its query anew.
        if self.age > 4 {
            self.pending = None;
            self.late = None;
        }
        self.countdown = (self.countdown - 1).max(-100);
        self.countdown >= -1 || self.age <= 4
    }

    /// Whether to look at the box in this frame. What is hidden is asked every
    /// frame, what is seen the more seldom the more of it is seen.
    fn asks(&mut self, motion: Motion, rng: &mut u32) -> bool {
        if self.beside || (self.zero.is_some() && motion != Motion::Moved) {
            return true;
        }
        if self.countdown > 0 {
            return false;
        }
        // MCC 0x142059030[0]: a full single-player window. Every pane is one,
        // not a part of a split screen.
        const WINDOW: u64 = 2_073_600;
        let samples = u64::from(self.samples);
        *rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let skip = (3 * WINDOW + 120 * samples).min(20 * WINDOW + 5 * samples) / WINDOW;
        self.countdown = (skip + u64::from(*rng >> 31)).min(30) as i8;
        true
    }

    fn issue(&mut self, asked: Asked) {
        self.age = 0;
        self.late = self.pending.replace(asked);
    }

    /// An instance of few pixels costs the depth prepass more than it saves.
    fn allows_prepass(&self) -> bool {
        self.samples >= 2000
    }

    /// What the game does while its camera moves is not known (the producer of
    /// its per-window bypass was not found): a camera that moves draws
    /// everything, and one that turns draws what it may uncover.
    fn hidden(&self, frame: u64, motion: Motion) -> bool {
        self.zero.is_some_and(|asked| {
            asked.frame + 1 == frame
                && match motion {
                    Motion::Still => true,
                    Motion::Turned => asked.inside,
                    Motion::Moved => false,
                }
        })
    }
}

/// What a view asked and learned. It keeps no more than [`MAX_QUERIES`]
/// instances, the size of the game's pool.
#[derive(Default)]
pub(crate) struct History {
    /// Made on first use; `Some(None)`: this device cannot, so everything
    /// draws.
    device: Option<Option<QueryGpu>>,
    /// What the slots of `entries` mean.
    order: Weak<ReachInstanceOrder>,
    filter: OccluderFilter,
    entries: HashMap<u32, Entry>,
    /// Boxes of instances whose row is not as loaded, with the row's revision.
    moved: HashMap<u32, (u64, Option<Proxy>)>,
    /// The view of the last frame prepared, and how this one differs from the
    /// one before.
    previous: Option<View>,
    motion: Motion,
    /// Frames prepared.
    serial: u64,
    rng: u32,
    /// Boxes to draw this frame.
    queries: Vec<(u32, ClipBox)>,
    rejected: SlotBits,
    skip_depth: SlotBits,
    /// Instances whose answer of the last frame was not here yet.
    deferred: Vec<u32>,
}

/// The box of `slot` as it stands now.
fn proxy_of<'a>(order: &'a ReachInstanceOrder, moved: &'a HashMap<u32, (u64, Option<Proxy>)>, slot: u32) -> Option<&'a Proxy> {
    match moved.get(&slot) {
        Some((_, proxy)) => proxy.as_ref(),
        None => order.proxies.get(&slot),
    }
}

impl History {
    pub(crate) fn buffers(&self) -> impl Iterator<Item = &wgpu::Buffer> {
        self.device.iter().flatten().flat_map(QueryGpu::buffers)
    }

    /// Instances wait for an answer that [`Self::finish_selection`] may find.
    pub(crate) fn deferred(&self) -> bool {
        !self.deferred.is_empty()
    }

    /// Makes the shader and the buffers, so that the first frame shown does not
    /// have to.
    pub(crate) fn warm(&mut self, gpu: &Gpu) {
        self.device.get_or_insert_with(|| QueryGpu::new(gpu).ok());
    }

    /// Forgets every answer: after a frame that was drawn without the tests, or
    /// for another level.
    pub(crate) fn clear(&mut self) {
        if let Some(Some(device)) = &mut self.device {
            device.discard_pending();
        }
        self.previous = None;
        self.entries.clear();
        self.moved.clear();
        self.queries.clear();
        self.deferred.clear();
        self.rejected.clear();
        self.skip_depth.clear();
    }

    /// Before the draws of a frame are chosen: takes the answers that are here,
    /// decides what [`Self::keep`] says and which boxes [`Self::record`] draws.
    /// `visible`: the main camera's set.
    pub(crate) fn prepare(&mut self, gpu: &Gpu, order: &Arc<ReachInstanceOrder>, instances: &InstanceTable, view: &View, visible: &VisibleSet) {
        if !std::ptr::eq(self.order.as_ptr(), Arc::as_ptr(order)) {
            self.clear();
            self.order = Arc::downgrade(order);
        }
        self.follow_filter(&visible.occluder_filter);
        self.warm(gpu);
        let Some(Some(device)) = &mut self.device else { return };
        device.collect(gpu, |sent, slot, samples| {
            if let Some(entry) = self.entries.get_mut(&slot) {
                entry.complete(sent, samples);
            }
        });
        self.entries.retain(|_, entry| entry.tick());
        self.serial += 1;
        self.motion = Motion::between(self.previous.as_ref(), view);
        self.previous = Some(*view);
        self.queries.clear();
        self.rejected.clear();
        self.skip_depth.clear();
        self.deferred.clear();
        let vp = view.view_projection();
        for &(slot, alpha) in &visible.instances {
            if alpha <= 0.0 || !order.proxies.contains_key(&slot) || slot as usize >= instances.len() {
                continue;
            }
            let row = instances.row_revision(slot);
            self.follow(order, instances, slot, row);
            let Some(proxy) = proxy_of(order, &self.moved, slot) else { continue };
            if self.entries.len() >= MAX_QUERIES && !self.entries.contains_key(&slot) {
                continue;
            }
            let entry = self.entries.entry(slot).or_default();
            if entry.row != row {
                *entry = Entry { row, ..Entry::default() };
            }
            if !entry.allows_prepass() {
                self.skip_depth.insert(slot);
            }
            // The answer of the last frame can still come before the lighting.
            let waits = entry.pending.is_some_and(|asked| asked.frame + 1 == self.serial);
            if waits {
                self.deferred.push(slot);
            } else if entry.hidden(self.serial, self.motion) {
                self.rejected.insert(slot);
            }
            let asks = if waits { entry.zero.is_some() && self.motion != Motion::Moved } else { entry.asks(self.motion, &mut self.rng) };
            entry.beside = false;
            if asks && let Some(corners) = proxy.project(view, &vp) {
                if outside(&corners) {
                    entry.beside = true;
                    self.rejected.insert(slot);
                } else if corners.iter().all(|p| p[3] > 0.0 && p[2] < p[3]) {
                    self.queries.push((slot, corners));
                }
            }
        }
    }

    fn follow_filter(&mut self, filter: &OccluderFilter) {
        if self.filter != *filter {
            self.clear();
            self.filter = filter.clone();
        }
    }

    /// Places the box of a row that changed since the load.
    fn follow(&mut self, order: &ReachInstanceOrder, instances: &InstanceTable, slot: u32, row: u64) {
        if row == 0 || self.moved.get(&slot).is_some_and(|(known, _)| *known == row) {
            return;
        }
        let sphere = instances.sphere(slot);
        let sphere = InstanceSphere { center: sphere.center, radius: sphere.radius };
        let proxy = order.proxies.get(&slot).and_then(|loaded| Proxy::placed(loaded.bounds, &instances.get(slot).transform, sphere));
        self.moved.insert(slot, (row, proxy));
    }

    /// The last look for answers, in the same frame and without waiting: what
    /// they show to be hidden is left out of the stages still to come. Nothing
    /// for another order or camera than [`Self::prepare`] was given.
    pub(crate) fn finish_selection(&mut self, gpu: &Gpu, order: &ReachInstanceOrder, view: &View) {
        if !std::ptr::eq(self.order.as_ptr(), order) || self.previous.as_ref() != Some(view) {
            return;
        }
        let Some(Some(device)) = &mut self.device else { return };
        device.collect(gpu, |sent, slot, samples| {
            if let Some(entry) = self.entries.get_mut(&slot) {
                entry.complete(sent, samples);
            }
        });
        for slot in self.deferred.drain(..) {
            if self.entries.get(&slot).is_some_and(|entry| entry.hidden(self.serial, self.motion)) {
                self.rejected.insert(slot);
            }
        }
    }

    /// Whether a stage of the main camera draws `slot`; `prepass`: in the depth
    /// prepass. The walk's set, picking, shadows and other cameras do not ask.
    pub(crate) fn keep(&self, slot: u32, prepass: bool) -> bool {
        !self.rejected.contains(slot) && (!prepass || !self.skip_depth.contains(slot))
    }

    /// Draws this frame's boxes against the finished albedo depth.
    pub(crate) fn record(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, depth: &wgpu::Texture) {
        if let Some(Some(device)) = &mut self.device
            && device.encode(gpu, encoder, depth, self.serial, &self.queries)
        {
            for (slot, corners) in &self.queries {
                let inside = corners.iter().all(|p| p[0].abs() < p[3] && p[1].abs() < p[3]);
                if let Some(entry) = self.entries.get_mut(slot) {
                    entry.issue(Asked { frame: self.serial, inside });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    fn asked(frame: u64) -> Asked {
        Asked { frame, inside: true }
    }

    #[test]
    fn a_solo_change_discards_answers_for_unchanged_structure() {
        let mut history = History::default();
        let mut entry = Entry::default();
        entry.issue(asked(9));
        entry.complete(9, 0);
        history.entries.insert(3, entry);
        history.rejected.insert(3);
        history.follow_filter(&OccluderFilter::default());
        assert!(!history.keep(3, false));

        history.follow_filter(&OccluderFilter { only: Some(Arc::from([8])), ..OccluderFilter::default() });
        assert!(history.keep(3, false));
        assert!(history.entries.is_empty());
    }

    /// An answer hides in the frame after the question and in no later one, and
    /// what it hides is asked again at once.
    #[test]
    fn a_zero_hides_for_one_frame_and_is_asked_again() {
        let mut entry = Entry::default();
        let mut rng = 1;
        assert!(entry.asks(Motion::Moved, &mut rng));
        assert!((3..=4).contains(&entry.countdown));
        entry.issue(asked(9));
        assert!(!entry.hidden(10, Motion::Still), "nothing is known yet");
        entry.complete(9, 0);
        assert!(entry.tick() && entry.hidden(10, Motion::Still));
        assert!(entry.asks(Motion::Still, &mut rng));
        entry.issue(asked(10));
        assert!(!entry.hidden(11, Motion::Still), "the older answer is too old");
        entry.complete(10, 40);
        assert!(!entry.hidden(11, Motion::Still));
        assert!(!entry.asks(Motion::Still, &mut rng), "it is seen: the countdown rules again");
    }

    /// A hidden instance is asked in every frame although each answer comes only
    /// after the next question.
    #[test]
    fn an_answer_counts_after_the_next_question() {
        let mut entry = Entry::default();
        entry.issue(asked(9));
        entry.issue(asked(10));
        entry.complete(9, 0);
        assert!(entry.hidden(10, Motion::Still));
        assert_eq!((entry.pending, entry.late), (Some(asked(10)), None));
        entry.complete(8, 9999);
        assert_eq!(entry.samples, 0, "an answer nobody waits for changes nothing");
        for _ in 0..5 {
            entry.tick();
        }
        entry.complete(10, 9999);
        assert_eq!(entry.samples, 0, "nor does one that came too late");
    }

    #[test]
    fn sample_count_qualifies_depth_independently_of_query_readiness() {
        let mut entry = Entry::default();
        assert!(!entry.allows_prepass());
        entry.issue(asked(1));
        entry.complete(1, 1999);
        assert!(entry.zero.is_none() && !entry.allows_prepass());
        entry.issue(asked(2));
        entry.complete(2, 2000);
        entry.issue(asked(3));
        assert!(entry.allows_prepass());
        entry.complete(3, 5_000_000);
        assert!(entry.asks(Motion::Still, &mut 0));
        assert_eq!(entry.countdown, 30);
        for _ in 0..31 {
            assert!(entry.tick());
        }
        assert!(!entry.tick());
        let mut new = Entry::default();
        for _ in 0..4 {
            assert!(new.tick());
        }
        assert!(!new.tick());
    }

    #[test]
    fn a_moving_camera_reuses_no_answer() {
        let old = View::default();
        let turn = View { forward: [1.0, 0.0, 0.0], ..old };
        let step = View { position: [1.0, 0.0, 0.0], ..old };
        assert_eq!([&old, &turn, &step].map(|now| Motion::between(Some(&old), now)), [Motion::Still, Motion::Turned, Motion::Moved]);
        assert_eq!(Motion::between(None, &old), Motion::Moved);
        let at_the_edge = Entry { zero: Some(Asked { frame: 4, inside: false }), ..Entry::default() };
        assert!(at_the_edge.hidden(5, Motion::Still) && !at_the_edge.hidden(5, Motion::Turned));
        let inside = Entry { zero: Some(asked(4)), ..Entry::default() };
        assert!(inside.hidden(5, Motion::Turned) && !inside.hidden(5, Motion::Moved));
    }

    #[test]
    fn query_box_expands_local_bounds_before_placement_and_skips_close() {
        let sphere = InstanceSphere { center: [0.0; 3], radius: 1.0 };
        let bounds = CompressionBounds { position: [[0.0, 1.0]; 3], texcoord: [[0.0, 1.0]; 2] };
        let proxy = Proxy::new(&bounds, &IDENTITY_TRANSFORM, sphere).unwrap();
        assert_eq!(proxy.corners[0], [-0.1; 3]);
        assert_eq!(proxy.corners[7], [1.1; 3]);
        let view = View::default();
        assert!(proxy.project(&view, &view.view_projection()).is_none());
    }

    #[test]
    fn only_a_common_separating_plane_proves_zero_samples() {
        let mut corners = [[2.0, 0.0, 0.5, 1.0]; 8];
        assert!(outside(&corners));
        corners[3][0] = -2.0;
        assert!(!outside(&corners), "opposite outside corners span the screen");
        corners[3][0] = 1.0;
        assert!(!outside(&corners), "touching the edge is inconclusive");
        corners[3][0] = 0.99;
        assert!(!outside(&corners), "a newly exposed corner needs rasterization");
        assert!(outside(&[[0.0, 0.0, 0.01, -1.0]; 8]));
    }
}
