//! CE's per-gather structure receiver list (`0x8951B0`). Candidate order
//! matters at the cap; the rasterizer sorts the selected IDs afterward.

use blam_sim::structures::structures_halo1::Halo1SurfaceVisibility;
use blam_tags::math::real_math::{Aabb, BoundingSphere};

/// The native receiver allocation holds at most this many surfaces.
pub const MAX_SURFACES: usize = 4096;

#[derive(Debug, Clone, Copy)]
pub(crate) struct ReceiverVolume {
    pub(crate) sphere: BoundingSphere,
    pub(crate) bounds: Aabb,
    /// Outward-facing planes; positive distance is outside.
    pub(crate) planes: Option<[[f32; 4]; 6]>,
}

impl ReceiverVolume {
    pub(crate) fn sphere(sphere: BoundingSphere) -> Self {
        let bounds = Aabb {
            min: sphere.center.map(|coordinate| coordinate - sphere.radius),
            max: sphere.center.map(|coordinate| coordinate + sphere.radius),
        };
        Self { sphere, bounds, planes: None }
    }

    pub(crate) fn planes(&self) -> &[[f32; 4]] {
        self.planes.as_ref().map_or(&[], |planes| planes.as_slice())
    }

    pub(crate) fn meets_box(&self, bounds: &Aabb) -> bool {
        (0..3).all(|axis| self.bounds.min[axis] <= bounds.max[axis] && self.bounds.max[axis] >= bounds.min[axis])
            && self.planes().iter().all(|plane| {
                let nearest = (0..3).map(|axis| {
                    plane[axis] * if plane[axis] >= 0.0 { bounds.min[axis] } else { bounds.max[axis] }
                }).sum::<f32>();
                nearest <= plane[3]
            })
    }
}

/// Temporary storage for one window's gathers. Epochs avoid clearing the
/// whole BSP's marks for each light or caster.
pub(crate) struct ReceiverGather {
    reuse: bool,
    epoch: u8,
    seen: Vec<u8>,
    selected: Vec<u32>,
}

impl ReceiverGather {
    pub(crate) fn new() -> Self {
        Self::with_reuse(!crate::render::render::frame_caches_off("campaign_ce"))
    }

    fn with_reuse(reuse: bool) -> Self {
        Self { reuse, epoch: 0, seen: Vec::new(), selected: Vec::new() }
    }

    /// Finish one BSP's list. `traverse` calls `append` in authored
    /// traversal order and stops when it returns false.
    pub(crate) fn gather(&mut self, surface_count: usize, visible: Option<&[bool]>,
        traverse: impl FnOnce(&mut dyn FnMut(u32) -> bool)) -> &[u32] {
        if !self.reuse {
            let all;
            let visible = match visible {
                Some(bits) => bits,
                None => {
                    all = vec![true; surface_count];
                    &all
                }
            };
            self.selected = gather_fresh(visible, traverse);
            return &self.selected;
        }

        let count = visible.map_or(surface_count, |bits| bits.len());
        if self.seen.len() < count {
            self.seen.resize(count, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.seen.fill(0);
            self.epoch = 1;
        }
        self.selected.clear();
        let marks = &mut self.seen[..count];
        let epoch = self.epoch;
        collect(&mut self.selected, traverse, |index| {
            index < count && visible.is_none_or(|bits| bits[index])
                && std::mem::replace(&mut marks[index], epoch) != epoch
        });
        &self.selected
    }
}

fn gather_fresh(visible: &[bool], traverse: impl FnOnce(&mut dyn FnMut(u32) -> bool)) -> Vec<u32> {
    let mut seen = vec![false; visible.len()];
    let mut selected = Vec::new();
    collect(&mut selected, traverse, |index| visible.get(index) == Some(&true) && !std::mem::replace(&mut seen[index], true));
    selected
}

fn collect(selected: &mut Vec<u32>, traverse: impl FnOnce(&mut dyn FnMut(u32) -> bool),
    mut accept: impl FnMut(usize) -> bool) {
    traverse(&mut |id| {
        if selected.len() == MAX_SURFACES {
            return false;
        }
        if accept(id as usize) {
            selected.push(id);
        }
        selected.len() < MAX_SURFACES
    });
    selected.sort_unstable();
}

/// Visit subclusters in the supplied cluster order, then in tag order, as
/// in `0x8953F0`. Test their bounds before visiting any of their surface IDs.
pub(crate) fn traverse_clusters(
    data: &Halo1SurfaceVisibility,
    clusters: impl IntoIterator<Item = u16>,
    volume: ReceiverVolume,
    append: &mut dyn FnMut(u32) -> bool,
) {
    for cluster in clusters {
        let Some(subclusters) = data.subclusters.get(usize::from(cluster)) else { continue };
        for subcluster in subclusters {
            if volume.meets_box(&Aabb { min: subcluster.lower, max: subcluster.upper }) {
                for &id in &subcluster.surface_ids {
                    if !append(id) {
                        return;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::structures::structures_halo1::Halo1Subcluster;

    #[test]
    fn receiver_cap_applies_to_visible_unique_ids_before_sorting() {
        let high = MAX_SURFACES as u32 + 2;
        let mut visible = vec![true; high as usize + 1];
        visible[1] = false;
        let mut visited = 0;
        let mut scratch = ReceiverGather::with_reuse(true);
        let selected = scratch.gather(visible.len(), Some(&visible), |append| {
            for id in [1, high, high].into_iter().chain((0..high).rev()) {
                visited += 1;
                if !append(id) {
                    break;
                }
            }
        });
        assert_eq!(selected.len(), MAX_SURFACES);
        assert_eq!(selected.first(), Some(&3));
        assert_eq!(selected.last(), Some(&high));
        assert_eq!(visited, MAX_SURFACES + 2);
    }

    #[test]
    fn receiver_clusters_keep_authored_order_and_test_current_box_and_planes() {
        let subcluster = |lower, upper, surface_ids| Halo1Subcluster {
            lower: [lower, -0.1, -0.1], upper: [upper, 0.1, 0.1], surface_ids,
        };
        let data = Halo1SurfaceVisibility {
            subclusters: vec![
                vec![subcluster(0.0, 0.1, vec![4, 2]), subcluster(0.5, 0.6, vec![0])],
                vec![subcluster(-0.3, -0.1, vec![3, 2]), subcluster(-1.0, -0.9, vec![1])],
            ],
            ..Default::default()
        };
        let mut volume = ReceiverVolume::sphere(BoundingSphere { center: [0.0; 3], radius: 0.8 });
        volume.planes = Some([[1.0, 0.0, 0.0, 0.2]; 6]);
        let mut seen = Vec::new();
        traverse_clusters(&data, [1, 0], volume, &mut |id| { seen.push(id); true });
        assert_eq!(seen, [3, 2, 4, 2]);

        let small = ReceiverVolume::sphere(BoundingSphere { center: [0.0; 3], radius: 0.05 });
        let mut scratch = ReceiverGather::with_reuse(true);
        let selected = scratch.gather(5, Some(&[true, true, true, true, false]), |append| traverse_clusters(&data, [1, 0], small, append));
        assert_eq!(selected, [2]);
    }

    #[test]
    fn receiver_scratch_matches_fresh_gathers_across_bsps_and_epoch_wrap() {
        let mut scratch = ReceiverGather::with_reuse(true);
        let mut fresh = ReceiverGather::with_reuse(false);
        let visibility = [true, false, true, false, true];
        for iteration in 0..520 {
            let (count, visible) = match iteration % 3 {
                0 => (8, Some(visibility.as_slice())),
                1 => (12, None),
                _ => (3, None),
            };
            let traverse = |append: &mut dyn FnMut(u32) -> bool| {
                for id in [4, 0, 2, 3, 0, 1, 10, 10, u32::MAX] {
                    assert!(append(id));
                }
            };
            assert_eq!(scratch.gather(count, visible, traverse), fresh.gather(count, visible, traverse));
        }
    }
}
