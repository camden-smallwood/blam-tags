//! Halo 2's view-local light suppression (Sapien `0x8136B0`).

use blam_sim::render::render_light_suppression_halo2::{Halo2SuppressionCandidate, Halo2SuppressionTracker};

/// `render_lights` draws a light the tracker leaves above this.
const LEAST_STRENGTH: f32 = 0.07;

/// The receiver's level is a value of the view, never of its material.
pub(super) fn light_levels(
    tracker: &mut Halo2SuppressionTracker,
    candidates: &[Halo2SuppressionCandidate],
    time: f64,
    dt: f32,
) -> Vec<f32> {
    tracker.lights(candidates, time, dt).into_iter().zip(candidates).map(|(strength, candidate)| {
        if strength > LEAST_STRENGTH { strength * candidate.alpha } else { 0.0 }
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_fade_and_suppression_belong_to_the_view() {
        let candidate = |key, alpha, size| Halo2SuppressionCandidate { key, alpha, size, ..Halo2SuppressionCandidate::default() };
        let nearby = [candidate(1, 1.0, 20.0), candidate(2, 1.0, 10.0), candidate(3, 0.5, 5.0), candidate(4, 1.0, 2.0)];
        let farther = [candidate(1, 0.05, 20.0)];
        let mut first = Halo2SuppressionTracker::default();
        let mut second = Halo2SuppressionTracker::default();
        assert_eq!(light_levels(&mut first, &nearby, 0.0, 0.0), [1.0, 1.0, 0.25, 0.0]);
        assert_eq!(light_levels(&mut second, &farther, 0.0, 0.0), [0.0]);
        assert_eq!(light_levels(&mut first, &nearby, 0.0, 0.0), [1.0, 1.0, 0.25, 0.0]);
    }
}
