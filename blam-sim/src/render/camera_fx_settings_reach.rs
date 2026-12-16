//! Reach's camera effects by view: per cluster, its palette entry's camera
//! effects over the cluster's, the scenario's and the globals' tags, and
//! its stored atmosphere index (`setup_camera_fx_parameters`,
//! `sample_atmosphere`).

use crate::render::camera_fx_settings::{CameraFxLayer, CameraFxValues, PaletteOverride, camera_fx_values};
use crate::scenario::scenario_level_assembly_reach::{ReachLevelAssembly, reach_bloom_override_applies};
use crate::structures::structure_bsp_constants::ClusterReference;

/// Per cluster, what a view in it takes (`setup_camera_fx_parameters`,
/// `sample_atmosphere`): the camera effects of its palette entry (one set a
/// palette index) and its stored atmosphere index.
#[derive(Debug, Clone, Default)]
pub struct ReachViewTable {
    /// The cluster the starting camera is in.
    pub start: Option<ClusterReference>,
    /// The camera effects of a view in no cluster.
    pub outside: CameraFxValues,
    /// Per palette index (`None`: a cluster with none), its camera effects.
    pub by_palette: Vec<(Option<u16>, CameraFxValues)>,
    /// Per `(bsp, cluster)`: its palette index and stored atmosphere index.
    pub clusters: std::collections::HashMap<(u8, u16), (Option<u16>, Option<i16>)>,
}

impl ReachViewTable {
    /// Every active BSP's clusters over `assembly`.
    pub fn build(assembly: &ReachLevelAssembly, start: Option<ClusterReference>) -> Self {
        let mut out = Self { start, outside: reach_camera_fx(assembly, None), ..Self::default() };
        for bsp in &assembly.bsps {
            let count = bsp.camera_fx.len().max(bsp.atmosphere.len());
            for c in 0..count {
                let palette = bsp.camera_fx.get(c).copied().flatten();
                let atmosphere = bsp.atmosphere.get(c).copied().flatten();
                let cluster = ClusterReference { bsp: bsp.index, cluster: c as u16 };
                if !out.by_palette.iter().any(|(p, _)| *p == palette) {
                    out.by_palette.push((palette, reach_camera_fx(assembly, Some(cluster))));
                }
                out.clusters.insert((bsp.index, c as u16), (palette, atmosphere));
            }
        }
        out
    }

    /// The camera effects of a view in `cluster`.
    pub fn camera_fx(&self, cluster: Option<ClusterReference>) -> CameraFxValues {
        let Some(c) = cluster else { return self.outside };
        let palette = self.clusters.get(&(c.bsp, c.cluster)).and_then(|(p, _)| *p);
        self.by_palette.iter().find(|(p, _)| *p == palette).map_or(self.outside, |(_, v)| *v)
    }

    /// The stored atmosphere index of `cluster`.
    pub fn atmosphere(&self, cluster: Option<ClusterReference>) -> Option<i16> {
        cluster.and_then(|c| self.clusters.get(&(c.bsp, c.cluster))).and_then(|(_, a)| *a)
    }
}

/// The camera effects a view in `cluster` holds: each parameter over the
/// cluster's, the scenario's and the globals' tags, then the cluster
/// palette entry's overrides, its bloom override by Reach's rule.
pub fn reach_camera_fx(assembly: &ReachLevelAssembly, cluster: Option<ClusterReference>) -> CameraFxValues {
    let chain = assembly.camera_fx_chain(cluster);
    let layer = |settings: Option<&crate::render::camera_fx_settings::CameraFxSettings>| settings.map(CameraFxLayer::from_tag);
    let (own, scenario, default) = (layer(chain.cluster), layer(chain.scenario), layer(chain.default));
    let palette = chain.palette_entry.map(|e| PaletteOverride {
        force_exposure: e.force_exposure,
        force_auto_exposure: e.force_auto_exposure,
        override_exposure_bounds: e.override_exposure_bounds,
        override_inherent_bloom: reach_bloom_override_applies(e),
        forced_exposure: e.forced_exposure,
        exposure_min: e.exposure_bounds.0,
        exposure_max: e.exposure_bounds.1,
        inherent_bloom: e.inherent_bloom,
        bloom_intensity: e.bloom_intensity,
    });
    camera_fx_values(own.as_ref(), scenario.as_ref(), default.as_ref(), palette.as_ref())
}
