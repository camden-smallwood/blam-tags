//! The geometry a light or shadow redraws is a property of one window.
//! The reflected window has its own visible-surface flags and light list.

use super::*;
use crate::render::render_lightmap_shadows_halo1::SHADOW_RECEIVE;
use crate::render::render_structure_halo1::receiver_surfaces::{ReceiverGather, ReceiverVolume, traverse_clusters};
use crate::render::render_structure_halo1::receivers::ReceiverMesh;
use blam_sim::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};

impl CePart {
    /// A representative shadow for the private warm-up targets. The
    /// receiver shader and corner-fade texture are shared by all casters.
    /// Use a real gather: a static receiver slot contains no index bytes.
    pub(crate) fn warm_shadow(&self, view: &View) -> Option<[StageDesc; 3]> {
        let blur = self.shadows.blur.as_ref()?;
        let mut scratch = ReceiverGather::new();
        self.shadows.casters.iter().find_map(|caster| {
            let mut receivers = ReceiverView::default();
            if !self.gather_receivers(None, caster.volume(), None, &caster.receiver, &mut receivers, &mut scratch) {
                return None;
            }
            let [map, filter, mut receive] = ce_shadow_stages(caster, view, blur);
            receive.kind = StageKind::CeReceivers(Arc::new(receivers));
            Some([map, filter, receive])
        })
    }

    fn gather_receivers(
        &self,
        window: Option<&WindowVisibility>,
        volume: ReceiverVolume,
        linked: Option<&[ClusterReference]>,
        mesh: &ReceiverMesh,
        out: &mut ReceiverView,
        scratch: &mut ReceiverGather,
    ) -> bool {
        let Some(geometry) = &self.surfaces else { return false };
        let mut added = false;
        for bsp in &self.view.assembly.bsps {
            let data = &bsp.surface_visibility;
            // An unwalked shot or explicit All Clusters mode has no mask.
            let visible = window.and_then(|w| w.flags.get(usize::from(bsp.index)))
                .filter(|bits| !bits.is_empty()).map(Vec::as_slice);
            let ids = scratch.gather(data.surface_count, visible, |append| {
                // MCC 0x8951B0: small spheres use the collision tree even
                // when the light supplies cluster links. An unlocated
                // projected volume also falls back to that tree.
                let sphere = volume.sphere;
                if sphere.radius >= 2.0 && data.subclusters.first().is_some_and(|s| !s.is_empty()) {
                    let discovered;
                    let clusters = if linked.is_some() {
                        linked
                    } else if let Some(cluster) = bsp.receiver_bsp.cluster_at(sphere.center) {
                        let seed = ClusterReference { bsp: bsp.index, cluster };
                        discovered = structure_clusters_in_sphere(&self.receiver_portals, seed, engine_point(sphere.center), sphere.radius, 512);
                        Some(discovered.as_slice())
                    } else { None };
                    if let Some(clusters) = clusters {
                        let order = clusters.iter().filter(|c| c.bsp == bsp.index).map(|c| c.cluster);
                        traverse_clusters(data, order, volume, append);
                        return;
                    }
                }
                bsp.receiver_bsp.gather(sphere, volume.bounds, volume.planes(), append);
            });
            added |= out.add(geometry, mesh, bsp.index, ids);
        }
        added
    }

    pub(super) fn set_receivers(&self, tables: &CeTables<'_>, stages: &mut Vec<StageDesc>, view: View, window: Option<&WindowVisibility>,
        lights: &crate::render::render_lights_halo1::CeLightSelection<'_>, time: f32) {
        let mut empty = Vec::new();
        let mut scratch = ReceiverGather::new();
        for (i, stage) in stages.iter_mut().enumerate() {
            let mut receivers = ReceiverView::default();
            let mut instances = Vec::new();
            match stage.entry {
                LIGHT_DIFFUSE | LIGHT_SPECULAR => {
                    let specular = stage.entry == LIGHT_SPECULAR;
                    let meshes = if specular { &tables.specular.receiver_meshes } else { &tables.lights.receiver_meshes };
                    for &light in lights.indices() {
                        let Some(Some(mesh)) = meshes.get(light) else { continue };
                        let Some((volume, links)) = lights.receivers(light, time, specular) else { continue };
                        if self.gather_receivers(window, volume, links, mesh, &mut receivers, &mut scratch) {
                            instances.push((mesh.instance, 1.0));
                        }
                    }
                }
                SHADOW_RECEIVE => {
                    let id = stage.view.as_ref().and_then(|v| v.visible.as_ref()).and_then(|v| v.instances.first()).map(|p| p.0);
                    if let Some(caster) = tables.shadows.casters.iter().find(|c| Some(c.receiver.instance) == id)
                        && self.gather_receivers(window, caster.volume(), None, &caster.receiver, &mut receivers, &mut scratch)
                    {
                        instances.push((caster.receiver.instance, 1.0));
                    }
                }
                _ => continue,
            }
            if instances.is_empty() {
                // ce_shadow_stages emits a private map, blur and receive
                // triple. Neither producer is needed for an empty gather.
                let begin = if stage.entry == SHADOW_RECEIVE { i - 2 } else { i };
                empty.push(begin..=i);
                continue;
            }
            stage.kind = StageKind::CeReceivers(Arc::new(receivers));
            stage.view = Some(Arc::new(StageView { view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: None }));
        }
        for range in empty.into_iter().rev() {
            stages.drain(range);
        }
    }
}
