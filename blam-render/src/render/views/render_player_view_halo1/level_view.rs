//! What a view takes from the cluster its camera is in: the sky, how far the
//! visibility walk sees, and what the picture is cleared to.
//!
//! `render_window_setup_camera` (`0x504B40`) finds the leaf and with it the
//! cluster; outside of every leaf it stays with the last good one, so nothing
//! here changes while the camera is outside.

use blam_sim::render::render_fog_halo1::FogEase;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_level_assembly_halo1::Halo1LevelAssembly;
use blam_sim::structures::structure_bsp_constants::ClusterReference;

use crate::render::render_visibility::WalkLimit;

/// The sky a camera in `cluster` sees, by its index in the scenario, when it has
/// a model: the game draws no other (`0x673290`).
pub(super) fn visible_sky(assembly: &Halo1LevelAssembly, cluster: ClusterReference) -> Option<u16> {
    let bsp = assembly.bsp(cluster.bsp)?;
    let sky = bsp.clusters.get(usize::from(cluster.cluster))?.sky?;
    let shown = assembly.skies.get(usize::from(sky))?.as_ref()?;
    shown.model.is_some().then_some(sky)
}

/// The far plane of the camera the walk is made with, and of a mirror's: 1024,
/// or the distance at which the fog of the camera's cluster hides everything
/// (`0x504B40`). The picture's own camera keeps 1024, or things would be cut
/// where the fog is not opaque yet: it eases to a new cluster's, and this does
/// not.
pub(super) fn walk_far(assembly: &Halo1LevelAssembly, cluster: ClusterReference, view: &View) -> f32 {
    FogEase::default().step(assembly, Some(cluster), view).z_far
}

/// How far the walk sees from `cluster`. Its portals stop there too, unless the
/// cluster sees a sky with a model (`0x896530`): the sky is drawn whatever the
/// fog, and the walls before it with it.
pub(super) fn walk_limit(assembly: &Halo1LevelAssembly, cluster: ClusterReference, view: &View) -> WalkLimit {
    WalkLimit { far: Some(walk_far(assembly, cluster, view)), portals: visible_sky(assembly, cluster).is_none() }
}

/// The color `_rasterizer_window_begin` (MCC `0x83F2A0`) clears to when no fog
/// has said another: the atmosphere's of the cluster.
pub(super) fn atmosphere_color(assembly: &Halo1LevelAssembly, cluster: Option<ClusterReference>) -> [f32; 3] {
    assembly.atmospheric_fog(cluster).0.color
}

#[cfg(test)]
mod tests {
    use super::*;

    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::render::render_fog_halo1::{AtmosphericFog, Halo1ViewFog, PlanarFogState};
    use blam_sim::scenario::scenario_level_assembly_halo1::Halo1Sky;

    fn level(indoor_fog: AtmosphericFog) -> Halo1LevelAssembly {
        let sky = Halo1Sky {
            tag: Default::default(),
            model: None,
            animation_graph: None,
            outdoor_fog: AtmosphericFog::default(),
            indoor_fog,
            indoor_fog_screen: None,
            animations: Vec::new(),
            lights: Vec::new(),
        };
        Halo1LevelAssembly { skies: vec![Some(sky)], ..Default::default() }
    }

    const CLUSTER: ClusterReference = ClusterReference { bsp: 0, cluster: 0 };

    /// Only a fog that hides everything ends the walk, and the walk never ends at
    /// the camera.
    #[test]
    fn the_walk_ends_where_the_fog_is_opaque() {
        let fog = AtmosphericFog { color: [0.25; 3], maximum_density: 1.0, start_distance: 0.0, opaque_distance: 100.0 };
        let view = View::default();
        let far = CameraRules::HALO1.far;
        assert_eq!(walk_far(&level(fog), CLUSTER, &view), 100.0);
        assert_eq!(Some(walk_far(&level(AtmosphericFog { maximum_density: 0.5, ..fog }), CLUSTER, &view)), far, "one can see through it");
        assert_eq!(Some(walk_far(&level(AtmosphericFog { opaque_distance: 0.0, ..fog }), CLUSTER, &view)), far, "no fog");
        assert_eq!(walk_far(&level(AtmosphericFog { opaque_distance: 0.005, ..fog }), CLUSTER, &view), CameraRules::HALO1.near + 0.01);
        let limit = walk_limit(&level(fog), CLUSTER, &view);
        assert!(limit.portals && limit.far == Some(100.0), "no sky in view: the portals stop too");
        assert_eq!(atmosphere_color(&level(fog), None), [0.25; 3]);
    }

    /// The real camera chooses the fog, the reflected one measures it.
    #[test]
    fn a_mirrored_view_measures_the_real_cameras_fog_from_the_mirror() {
        let planar = PlanarFogState { mode: 0, plane: [0.0; 4], color: [1.0; 3], maximum_density: 0.0, opaque_distance: 1.0, opaque_depth: 1.0 };
        let real = Halo1ViewFog {
            eye: [0.0; 3],
            forward: [0.0, 1.0, 0.0],
            z_far: 100.0,
            atmospheric_color: [0.5; 3],
            atmospheric_density: 1.0,
            atmospheric_start: 0.0,
            atmospheric_end: 100.0,
            planar,
            atmosphere_dominant: false,
        };
        // A mirror square across the view, 10 units in front of the camera.
        let reflected = real.seen_from([0.0, 20.0, 0.0], [0.0, -1.0, 0.0]);
        assert_eq!((reflected.z_far, reflected.atmospheric_end), (real.z_far, real.atmospheric_end));
        // 30 units behind the camera is 50 in front of the reflected one.
        let clear = |fog: &Halo1ViewFog| fog.object_fog_constants([0.0, -30.0, 0.0])[0][3];
        assert_eq!(clear(&real), 1.0);
        assert!((clear(&reflected) - 0.5).abs() < 1e-3);
    }
}
