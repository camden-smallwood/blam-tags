//! A Halo CE level's per-view values: the camera's cluster (kept when the
//! camera leaves the BSP, as the game keeps its last leaf), and from it the
//! view's fog (CE-E's `Halo1LevelAssembly::view_fog`) and the sky the
//! cluster sees. The level view sets the real camera each frame
//! ([`CeLevelView::update`]); a mirror takes the fog that camera chose,
//! measured from its own reflected camera.
//!
//! The game (1-ce §1.1, §4.2, §5): `render_player_frame` (MCC `0x826C30`)
//! finds the camera's leaf, cluster and sky (`structure_visibility_find_camera`
//! MCC `0x896040`), computes the fog and clamps `z_far` to it, and
//! `_rasterizer_window_begin` (MCC `0x83F2A0`) clears to the atmospheric fog
//! colour.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use blam_sim::render::render_fog_halo1::Halo1ViewFog;
use blam_sim::scenario::scenario_level_assembly_halo1::{Halo1LevelAssembly, halo1_camera_cluster};
use blam_sim::scenario::scenario_zone_state::Level;
use blam_sim::structures::structure_bsp_constants::ClusterReference;

use blam_sim::render::render_view::View;
use blam_sim::camera::flying_camera::FLYING_CAMERA_NEAR;

/// The far distance the view's fog clamps from. The player camera's own
/// `z_far` was not read in the research (`render_player_frame` only pulls
/// it in to the fog's opaque distances, 1-ce §5.3); the sky's lens flares
/// sit at 1023.875 (1-ce §4.4), so the world is drawn to about 1024. It
/// only matters where a fog has no opaque distance or is a region's.
pub const CE_Z_FAR: f32 = 1024.0;

/// What the level view last set.
#[derive(Debug, Clone, Copy)]
pub struct CeViewValues {
    /// The camera's cluster: the last one found while the camera has been
    /// in a leaf.
    pub cluster: Option<ClusterReference>,
    /// The view the level view drew last.
    pub view: View,
}

/// A CE level's per-view state, shared by its materials and frame.
pub struct CeLevelView {
    pub assembly: Arc<Halo1LevelAssembly>,
    current: RwLock<Option<CeViewValues>>,
    /// The `Level::objects` indices the view rendered this frame (the
    /// walk's culled set); `None` until a walk sets it.
    rendered: RwLock<Option<Arc<HashSet<u32>>>>,
    /// Objects take their fog constants (on unless a control turns it off).
    object_fog: AtomicBool,
}

impl CeLevelView {
    pub fn new(assembly: Arc<Halo1LevelAssembly>) -> Self {
        Self { assembly, current: RwLock::new(None), rendered: RwLock::new(None), object_fog: AtomicBool::new(true) }
    }

    /// The camera of this frame: its cluster found in `level` (the last
    /// one kept when it is in no leaf).
    pub fn update(&self, level: &Level, view: &View) {
        let found = halo1_camera_cluster(level, view.position);
        let mut current = self.current.write().unwrap_or_else(PoisonError::into_inner);
        let cluster = found.or_else(|| current.as_ref().and_then(|values| values.cluster));
        *current = Some(CeViewValues { cluster, view: *view });
    }

    /// Set the camera's cluster and view as given (tests and shots).
    #[cfg(any(test, feature = "test-support"))]
    pub fn set(&self, cluster: Option<ClusterReference>, view: &View) {
        *self.current.write().unwrap_or_else(PoisonError::into_inner) = Some(CeViewValues { cluster, view: *view });
    }

    /// The objects the view renders this frame (`render_objects` MCC
    /// `0x830B60`: `structure_visibility_find_objects` `0x896430` over the
    /// visible clusters' object partitions, each object's sphere in that
    /// cluster's frustum), which the object shadows also iterate
    /// (`render_object_shadows` `0x830AD0` → `render_object` `0x82FDE0`).
    /// `None`: no walk ran, every object counts as rendered.
    pub fn set_rendered_objects(&self, rendered: Option<Arc<HashSet<u32>>>) {
        *self.rendered.write().unwrap_or_else(PoisonError::into_inner) = rendered;
    }

    pub fn rendered_objects(&self) -> Option<Arc<HashSet<u32>>> {
        self.rendered.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Turn the objects' fog on or off (the gate's control).
    pub fn set_object_fog(&self, on: bool) {
        self.object_fog.store(on, Ordering::Relaxed);
    }

    pub fn object_fog_on(&self) -> bool {
        self.object_fog.load(Ordering::Relaxed)
    }

    pub fn values(&self) -> Option<CeViewValues> {
        *self.current.read().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn cluster(&self) -> Option<ClusterReference> {
        self.values().and_then(|values| values.cluster)
    }

    /// The fog of a window drawn from `view`. The real camera chooses it,
    /// and `view` (in a mirror, the reflected camera) measures it
    /// ([`Halo1ViewFog::seen_from`]). Before the first update `view` does
    /// both, with the fallback indoor fog of `skies[0]`.
    pub fn fog(&self, view: &View) -> Halo1ViewFog {
        let values = self.values().unwrap_or(CeViewValues { cluster: None, view: *view });
        self.assembly
            .view_fog(values.cluster, values.view.position, values.view.forward, FLYING_CAMERA_NEAR, CE_Z_FAR)
            .seen_from(view.position, view.forward)
    }

    /// The clear colour: the atmospheric fog colour of the last view
    /// (black before the first).
    pub fn clear_color(&self) -> [f32; 3] {
        self.values().map_or([0.0; 3], |values| self.fog(&values.view).clear_color())
    }

    /// The sky the camera's cluster sees (`render.visible_sky_index`), when
    /// it has a model: the game draws no other.
    pub fn visible_sky(&self) -> Option<u16> {
        let cluster = self.cluster()?;
        let bsp = self.assembly.bsp(cluster.bsp)?;
        let sky = bsp.clusters.get(usize::from(cluster.cluster))?.sky?;
        let shown = self.assembly.skies.get(usize::from(sky))?.as_ref()?;
        shown.model.is_some().then_some(sky)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::views::render_player_view_halo1::mirror_view;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::render::render_fog_halo1::AtmosphericFog;
    use blam_sim::scenario::scenario_level_assembly_halo1::Halo1Sky;

    #[test]
    fn a_mirrored_view_measures_the_real_cameras_fog_from_the_mirror() {
        let sky = Halo1Sky {
            tag: Default::default(),
            model: None,
            animation_graph: None,
            outdoor_fog: AtmosphericFog::default(),
            indoor_fog: AtmosphericFog { color: [0.5; 3], maximum_density: 1.0, start_distance: 0.0, opaque_distance: 100.0 },
            indoor_fog_screen: None,
            animations: Vec::new(),
            lights: Vec::new(),
        };
        let level_view = CeLevelView::new(Arc::new(Halo1LevelAssembly { skies: vec![Some(sky)], ..Default::default() }));
        let main = FlyingCamera::default().view([640, 480]);
        let [i, j, k] = main.forward;
        let along = |distance: f32| [0, 1, 2].map(|axis| main.position[axis] + main.forward[axis] * distance);
        // A mirror square across the view, 10 units in front of the camera.
        let [x, y, z] = along(10.0);
        let mirrored = mirror_view(&main, [i, j, k, i * x + j * y + k * z]);
        level_view.set(None, &main);

        let (real, reflected) = (level_view.fog(&main), level_view.fog(&mirrored));
        assert_eq!((real.eye, real.forward), (main.position, main.forward));
        assert_eq!((reflected.eye, reflected.forward), (mirrored.position, mirrored.forward));
        assert_eq!((reflected.z_far, reflected.atmospheric_end), (real.z_far, real.atmospheric_end));
        // 30 units behind the camera is 50 in front of the reflected one.
        let clear = |fog: &Halo1ViewFog| fog.object_fog_constants(along(-30.0))[0][3];
        assert_eq!(clear(&real), 1.0);
        assert!((clear(&reflected) - 0.5).abs() < 1e-3);
    }
}
