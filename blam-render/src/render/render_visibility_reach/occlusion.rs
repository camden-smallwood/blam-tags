//! Reach structure-instance history. MCC retail 0x180293AB4 (admit),
//! 0x180293400 (issue), 0x1802937CC (retrieve); Tag Test 0x140869A90,
//! 0x14086A4E0 and 0x140869FC0. The history belongs to a single viewport
//! and a single level, so the mapped scene ID uniquely identifies a BSP
//! instance. Never carry results across a level or device switch.

use super::{InstanceSphere, ReachInstanceOrder, query_gpu::QueryGpu};
use crate::rasterizer::{Gpu, SceneTargets};
use crate::render::render::FrameStats;
use crate::render::render_stages::FrameDesc;
use crate::render::render_visibility::VisibleSet;
use crate::render::views::render_player_view_reach::{ALBEDO, SINGLE_PASS, SINGLE_PASS_FAR, STATIC_LIGHTING, TRANSPARENT, Z_PREPASS};
use crate::rasterizer::rasterizer_stipple_reach::unfade;
use crate::structures::structure_instance_imposters_reach::{IMPOSTER, IMPOSTER_STENCIL_REFERENCE, imposter_stage};
use blam_sim::render::render_view::{DepthConvention, View};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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

#[derive(Clone, Debug)]
pub(super) struct Proxy {
    sphere: InstanceSphere,
    corners: [[f32; 3]; 8],
}

impl Proxy {
    pub(super) fn new(bounds: &blam_tags::geometry::CompressionBounds, transform: &blam_tags::math::RealMatrix4x3, sphere: InstanceSphere) -> Option<Self> {
        let lo = [bounds.px_min, bounds.py_min, bounds.pz_min];
        let hi = [bounds.px_max, bounds.py_max, bounds.pz_max];
        if !(0..3).all(|i| hi[i] > lo[i]) || !sphere.radius.is_finite() || sphere.radius <= 0.0 {
            return None;
        }
        let m = crate::render::render_structure::transform_of(transform);
        let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[3] * (m[1] * m[8] - m[2] * m[7]) + m[6] * (m[1] * m[5] - m[2] * m[4]);
        if !det.is_finite() || det == 0.0 { return None; }
        // Tag Test 0x140808330 initializes all three axes to [-.1, 1.1].
        let corners = std::array::from_fn(|i| {
            let bits = i ^ usize::from(det < 0.0);
            let point = std::array::from_fn(|j| lo[j] + (hi[j] - lo[j]) * if bits & (1 << j) == 0 { -0.1 } else { 1.1 });
            blam_tags::math::matrix_math::transform_point(&m, point)
        });
        corners.iter().flatten().all(|v| v.is_finite()).then_some(Self { sphere, corners })
    }

    fn project(&self, view: &View, vp: &blam_sim::render::render_view::Mat4) -> Option<ClipBox> {
        let radius = 3.0_f32.sqrt() * self.sphere.radius;
        if self.sphere.distance_squared(view.position) < radius * radius { return None; }
        let projected = self.corners.map(|[x, y, z]| {
            let mut p = blam_sim::render::render_view::mat_vec(vp, [x, y, z, 1.0]);
            if view.depth == DepthConvention::GlFixup { p[2] = (p[2] + p[3]) * 0.5; }
            p
        });
        projected.iter().flatten().all(|x| x.is_finite()).then_some(projected)
    }
}

#[derive(Default, Debug)]
struct Entry {
    samples: u32,
    countdown: i8,
    age: u8,
    pending: Option<u64>,
    zero: bool,
    inside: bool,
    clipped: bool,
}

impl Entry {
    fn complete(&mut self, sent: u64, samples: u32) {
        // A late map must not update a slot retired and reused in between.
        if self.pending == Some(sent) {
            self.samples = samples;
            self.zero = samples == 0;
            self.pending = None;
        }
    }

    fn tick(&mut self) -> bool {
        self.age = (self.age + 1).min(100);
        // Recover a dropped map without accepting a late completion for
        // its replacement. The native error path recreates its D3D query.
        if self.age > 4 { self.pending = None; }
        self.countdown = (self.countdown - 1).max(-100);
        self.countdown >= -1 || self.age <= 4
    }

    fn request(&mut self, reject: bool, rng: &mut u32) -> bool {
        if reject { return true; }
        if self.countdown > 0 { return false; }
        // MCC 0x142059030[0]: a full single-player window. Other editor
        // tabs are independent views, not split-screen player windows.
        const D: u64 = 2_073_600;
        let p = u64::from(self.samples);
        *rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let skip = (3 * D + 120 * p).min(20 * D + 5 * p) / D;
        self.countdown = (skip + u64::from(*rng >> 31)).min(30) as i8;
        true
    }

    fn issue(&mut self, frame: u64, inside: bool) {
        self.age = 0;
        self.zero = false;
        self.pending = Some(frame);
        self.inside = inside;
        self.clipped = false;
    }

    fn allows_prepass(&self) -> bool {
        self.samples >= 2000
    }

    fn hidden(&self, previous: Option<View>, view: &View) -> bool {
        // The per-window bypass producer is unresolved. For an editor
        // camera, fail open on translation and when a turn uncovers an edge.
        self.zero && self.age < 2 && previous.is_some_and(|old| {
            old == *view || (self.inside && old.position == view.position && old.projection == view.projection)
        })
    }
}

#[derive(Default)]
pub(crate) struct History {
    device: Option<Result<QueryGpu, String>>,
    entries: HashMap<u32, Entry>,
    previous: Option<View>,
    serial: u64,
    rng: u32,
    queries: Vec<(u32, ClipBox)>,
    clipped: Vec<u32>,
    after: usize,
    rejected: HashSet<u32>,
    skip_depth: HashSet<u32>,
    returned: usize,
    #[cfg(test)]
    pub(crate) delay_poll: bool,
    deferred: Vec<u32>,
    prior_view: Option<View>,
}

impl History {
    pub(crate) fn deferred(&self) -> bool { !self.deferred.is_empty() }

    pub(crate) fn ready(&self, gpu: &Gpu) -> bool {
        self.deferred() && matches!(&self.device, Some(Ok(device)) if device.ready(gpu, self.serial - 1))
    }

    pub fn len(&self) -> usize { self.entries.len() }

    pub fn rejects_meshes(&self) -> bool { !self.rejected.is_empty() }

    pub fn initialize(&mut self, gpu: &Gpu, out: &SceneTargets) {
        self.device.get_or_insert_with(|| QueryGpu::new(gpu, &out.depth.texture));
    }

    pub fn clear(&mut self) {
        if let Some(Ok(device)) = &mut self.device { device.discard_pending(); }
        self.previous = None;
        self.prior_view = None;
        self.entries.clear();
        self.queries.clear();
        self.clipped.clear();
        self.deferred.clear();
    }

    pub fn prepare(&mut self, gpu: &Gpu, out: &SceneTargets, order: &ReachInstanceOrder, view: &View,
        visible: &VisibleSet, capacity: usize) -> bool {
        self.initialize(gpu, out);
        let Some(Ok(device)) = &mut self.device else { return false };
        self.serial += 1;
        self.returned = 0;
        // An analytically empty query has the same issue age and lifetime
        // as a zero returned by the GPU. Never use it on the issuing frame.
        for id in self.clipped.drain(..) {
            if let Some(entry) = self.entries.get_mut(&id) {
                entry.complete(self.serial - 1, 0);
            }
        }
        #[cfg(any(test, feature = "test-support"))]
        let mut fresh = 0;
        #[cfg(test)]
        let poll_now = !self.delay_poll;
        #[cfg(not(test))]
        let poll_now = true;
        if poll_now {
            device.collect(gpu, |sent, id, samples| {
                if let Some(entry) = self.entries.get_mut(&id) {
                    #[cfg(any(test, feature = "test-support"))]
                    if entry.pending == Some(sent) && self.serial == sent + 1 { fresh += 1; }
                    if entry.pending == Some(sent) { self.returned += 1; }
                    entry.complete(sent, samples);
                }
            });
        }
        #[cfg(any(test, feature = "test-support"))]
        if poll_now { device.timing[3] = fresh; } else { device.timing = [0; 4]; }
        self.entries.retain(|_, entry| entry.tick());
        self.queries.clear();
        self.rejected.clear();
        self.skip_depth.clear();
        let vp = view.view_projection();
        self.deferred.clear();
        self.prior_view = self.previous;
        let late = !crate::render::render::frame_caches_off("query_latency");
        for &(id, alpha) in &visible.instances {
            if alpha <= 0.0 { continue; }
            let Some(proxy) = order.proxies.get(&id) else { continue };
            if self.entries.len() >= capacity.min(super::MAX_QUERIES) && !self.entries.contains_key(&id) { continue; }
            let entry = self.entries.entry(id).or_default();
            if late && entry.pending == Some(self.serial - 1) {
                // Keep this mesh eligible until the last nonblocking poll.
                self.deferred.push(id);
            } else {
                self.select(id, proxy, view, &vp);
            }
        }
        self.previous = Some(*view);
        true
    }

    fn select(&mut self, id: u32, proxy: &Proxy, view: &View, vp: &blam_sim::render::render_view::Mat4) {
        let entry = self.entries.get_mut(&id).expect("active query");
        let projected = (entry.clipped && entry.zero && entry.age < 2).then(|| proxy.project(view, vp)).flatten();
        let reject = if entry.clipped {
            projected.as_ref().is_some_and(outside)
        } else {
            entry.hidden(self.prior_view, view)
        };
        if reject { self.rejected.insert(id); }
        if !entry.allows_prepass() { self.skip_depth.insert(id); }
        if entry.request(reject, &mut self.rng) && entry.pending.is_none()
            && let Some(corners) = projected.or_else(|| proxy.project(view, vp))
        {
            if !crate::render::render::frame_caches_off("query_latency") && outside(&corners) {
                self.clipped.push(id);
            } else if corners.iter().all(|p| p[3] > 0.0 && p[2] < p[3]) {
                self.queries.push((id, corners));
            }
        }
    }

    /// Finalize the *same* frame after CPU preparation. No extra age tick
    /// and no wait. Older results may update sample counts but never reject.
    pub(crate) fn finish_selection(&mut self, gpu: &Gpu, order: &ReachInstanceOrder, view: &View) {
        let Some(Ok(device)) = &mut self.device else { return };
        #[cfg(any(test, feature = "test-support"))]
        let mut timing = device.timing;
        device.collect(gpu, |sent, id, samples| {
            if let Some(entry) = self.entries.get_mut(&id) && entry.pending == Some(sent) {
                self.returned += 1;
                #[cfg(any(test, feature = "test-support"))]
                if sent + 1 == self.serial { timing[3] += 1; }
                entry.complete(sent, samples);
            }
        });
        #[cfg(any(test, feature = "test-support"))]
        for (dst, value) in device.timing.iter_mut().zip(timing) { *dst += value; }
        let vp = view.view_projection();
        let mut pending = std::mem::take(&mut self.deferred);
        for id in pending.drain(..) {
            self.select(id, &order.proxies[&id], view, &vp);
        }
        self.deferred = pending;
    }

    pub(crate) fn keep(&self, id: u32, depth: bool) -> bool {
        !self.rejected.contains(&id) && (!depth || !self.skip_depth.contains(&id))
    }

    pub(crate) fn mesh_stage(entry: crate::render_methods::render_method_submit::EntryName) -> Option<bool> {
        let base = unfade(entry).0;
        matches!(base, ALBEDO | STATIC_LIGHTING | SINGLE_PASS | SINGLE_PASS_FAR | Z_PREPASS | TRANSPARENT)
            .then_some(base == Z_PREPASS)
    }

    /// Apply to private copies of the already-filtered main camera lists.
    /// The editor's walk, picking, shadows and other views stay independent.
    pub fn filter(&mut self, frame: &mut FrameDesc, visible: &mut VisibleSet, order: &ReachInstanceOrder, view: &View) {
        if self.rejects_meshes() {
            visible.instances.retain(|(i, _)| !self.rejected.contains(i));
        }
        for stage in &mut frame.stages {
            let Some(depth) = Self::mesh_stage(stage.entry) else { continue };
            if !self.rejects_meshes() && !depth { continue; }
            if let Some(own) = &mut stage.view && own.view == *view && let Some(set) = Arc::make_mut(own).visible.as_mut() {
                set.instances.retain(|(id, _)| self.keep(*id, depth));
            }
        }
        if !self.deferred() {
            self.select_cards(frame, order, view);
        } else if !frame.stages.iter().any(|s| s.entry == IMPOSTER && s.stencil_reference == IMPOSTER_STENCIL_REFERENCE)
            && let Some(i) = frame.stages.iter().position(|s| s.entry == IMPOSTER || s.entry == SINGLE_PASS)
        {
            // Reserve the stage in native order. Its draw list will be
            // built once the pending visibility decisions are available.
            frame.stages.insert(i, imposter_stage(view, Vec::new()));
        }
        self.after = frame.stages.iter().rposition(|s| unfade(s.entry).0 == ALBEDO).unwrap_or(usize::MAX);
    }

    pub(crate) fn select_cards(&self, frame: &mut FrameDesc, order: &ReachInstanceOrder, view: &View) {
        // A zero mesh alpha takes the existing inverse-fade branch. Move
        // partially faded replacements to level zero instead of drawing twice.
        let cards: HashSet<_> = self.rejected.iter().filter_map(|id| order.replacements.get(id).copied()).collect();
        if !cards.is_empty() {
            let mut target = None;
            for (i, stage) in frame.stages.iter_mut().enumerate().filter(|(_, s)| s.entry == IMPOSTER) {
                if stage.stencil_reference == IMPOSTER_STENCIL_REFERENCE { target = Some(i); }
                if let Some(own) = &mut stage.view && let Some(set) = Arc::make_mut(own).visible.as_mut() {
                    set.instances.retain(|(id, _)| !cards.contains(id));
                }
            }
            let mut add: Vec<_> = cards.into_iter().map(|id| (id, 1.0)).collect();
            add.sort_unstable_by_key(|p| p.0);
            if let Some(i) = target {
                if let Some(own) = &mut frame.stages[i].view && let Some(set) = Arc::make_mut(own).visible.as_mut() {
                    set.instances.extend(add);
                }
            } else if let Some(i) = frame.stages.iter().position(|s| s.entry == IMPOSTER || s.entry == SINGLE_PASS) {
                frame.stages.insert(i, imposter_stage(view, add));
            }
        }
    }

    pub(crate) fn records_after(&self, stage: usize) -> bool {
        stage == self.after
    }

    pub fn record(&mut self, stage: usize, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, out: &SceneTargets, stats: &mut FrameStats) {
        if stage != self.after { return; }
        stats.occlusion_rejected = self.rejected.len() as u32;
        stats.occlusion_returned = self.returned as u32;
        stats.occlusion_clipped = self.clipped.len() as u32;
        for id in &self.clipped {
            if let Some(entry) = self.entries.get_mut(id) {
                entry.issue(self.serial, false);
                entry.clipped = true;
            }
        }
        #[cfg(any(test, feature = "test-support"))]
        if let Some(Ok(device)) = &self.device {
            stats.query_timing = device.timing;
        }
        if self.queries.is_empty() { return; }
        if let Some(Ok(device)) = self.device.as_mut()
            && device.encode(gpu, encoder, &out.depth.texture, self.serial, &self.queries)
        {
            stats.occlusion_issued = self.queries.len() as u32;
            for (id, corners) in &self.queries {
                let inside = corners.iter().all(|p| p[0].abs() < p[3] && p[1].abs() < p[3]);
                if let Some(e) = self.entries.get_mut(id) { e.issue(self.serial, inside); }
            }
        }
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn keep_all_meshes(&mut self) {
        self.rejected.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_zero_retests_immediately_but_a_late_zero_cannot_hide() {
        let mut entry = Entry::default();
        let view = View::default();
        let mut rng = 1;
        assert!(entry.request(false, &mut rng));
        assert!((3..=4).contains(&entry.countdown));
        entry.issue(9, true);
        entry.complete(9, 0);
        assert!(entry.tick() && entry.hidden(Some(view), &view));
        assert!(entry.request(true, &mut rng));
        entry.issue(10, true);
        assert!(!entry.hidden(Some(view), &view));
        entry.tick();
        entry.complete(10, 0);
        entry.tick();
        assert!(!entry.hidden(Some(view), &view));
        entry.issue(11, true);
        entry.complete(10, 9999);
        assert_eq!(entry.pending, Some(11));
        assert_eq!(entry.samples, 0);
    }

    #[test]
    fn sample_count_qualifies_depth_independently_of_query_readiness() {
        let mut entry = Entry::default();
        assert!(!entry.allows_prepass());
        entry.issue(1, true);
        entry.complete(1, 1999);
        assert!(!entry.zero && !entry.allows_prepass());
        entry.issue(2, true);
        entry.complete(2, 2000);
        entry.issue(3, true);
        assert!(entry.allows_prepass());
        entry.complete(3, 5_000_000);
        assert!(entry.request(false, &mut 0));
        assert_eq!(entry.countdown, 30);
        for _ in 0..31 { assert!(entry.tick()); }
        assert!(!entry.tick());
        let mut new = Entry::default();
        for _ in 0..4 { assert!(new.tick()); }
        assert!(!new.tick());
    }

    #[test]
    fn camera_motion_cannot_reuse_a_clipped_miss() {
        let mut entry = Entry { zero: true, age: 1, ..Default::default() };
        let old = View::default();
        let turn = View { forward: [1.0, 0.0, 0.0], ..old };
        assert!(!entry.hidden(Some(old), &turn));
        entry.inside = true;
        assert!(entry.hidden(Some(old), &turn));
        assert!(!entry.hidden(Some(old), &View { position: [1.0, 0.0, 0.0], ..old }));
    }

    #[test]
    fn query_box_expands_local_bounds_before_placement_and_skips_close() {
        let sphere = InstanceSphere { center: [0.0; 3], radius: 1.0 };
        let mut m = blam_tags::math::RealMatrix4x3 { scale: 1.0, ..Default::default() };
        m.forward.i = 1.0;
        m.left.j = 1.0;
        m.up.k = 1.0;
        let bounds = blam_tags::geometry::CompressionBounds::identity();
        let proxy = Proxy::new(&bounds, &m, sphere).unwrap();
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
