//! Reach's lens flares on the wgpu renderer (stage 16), through Halo 3's
//! flare layer (`halo3::flares`: the occlusion resolve, a texel per flare,
//! and reflection 0's draw), which B-7's `Halo3LightingRig` carries. Where
//! they are and what each is are the engine's
//! (`blam_sim::render::render_lens_flares_reach`).

use std::sync::Arc;

use blam_sim::render::render_lens_flares_reach::{FlareRide, flare_drawn};

use crate::render::views::render_player_view_reach::ALBEDO_TARGET;
use crate::render::views::render_player_view_reach::NORMAL_TARGET;
use crate::render::views::render_player_view_reach::ReachSlot;
use blam_sim::render::render_view::View;
use crate::render::render_lens_flares::FLARE;
use blam_sim::render::render_lens_flares::{Halo3Flares, MAX_FLARES};
use crate::render::views::render_player_view::Halo3Layer;
use crate::render::views::render_player_view::Halo3Slot;
use blam_sim::render::render_lights::LightCaps;
use blam_sim::objects::lights::Halo3Lights;
use crate::render::render_objects::Halo3LevelObjects;
use crate::render::render_lightmap_shadows::Halo3LightingRig;
use crate::render::render_lightmap_shadows::RigFrame;
use crate::render::render_lightmap_shadows::RigTargets;
use blam_sim::render::render_lightmap_shadows::ShadowSettings;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_stages::StageDesc;
use crate::render::render_stages::StageView;
use crate::render::render_stages::TargetDesc;
use crate::render::render_stages::TargetRef;

/// Halo 3's slot for a rig stage in Reach's table (flares at stage 16).
pub fn reach_rig_slot(slot: Halo3Slot) -> ReachSlot {
    match slot {
        Halo3Slot::Shadows => ReachSlot::ShadowMask,
        Halo3Slot::Lights => ReachSlot::Lights,
        _ => ReachSlot::Flares,
    }
}

/// The rig's targets over Reach's frame (`base` own targets before them).
pub fn reach_rig_targets(base: u32) -> RigTargets {
    RigTargets { base, depth: TargetRef::Depth, albedo: Some(ALBEDO_TARGET), normal: Some(NORMAL_TARGET), lit: vec![TargetRef::Hdr] }
}

/// The level's flares in the scene and each view's stages.
pub struct ReachFlares {
    pub flares: Halo3Flares,
    pub riding: Vec<Option<FlareRide>>,
    rig: Halo3LightingRig,
    /// The scene index of the rig layer's first instance.
    pub base: u32,
    objects: Halo3LevelObjects,
    lights: Halo3Lights,
}

impl ReachFlares {
    /// The rig over no casters, no lights and only these flares (its layer
    /// then holds the flare quads alone, source `k` its instance `k`); the
    /// layer to add to the scene at `base`.
    pub fn new(flares: Halo3Flares, riding: Vec<Option<FlareRide>>, source: &blam_tags::tag_file_backends::TagSource, frame_targets: u32, base: u32) -> (Self, Halo3Layer) {
        let (objects, lights) = (Halo3LevelObjects::default(), Halo3Lights::default());
        let mut rig = Halo3LightingRig::new(&Scene::default(), &objects, &lights, &flares, source, reach_rig_targets(frame_targets));
        let layer = rig.take_layer();
        (Self { flares, riding, rig, base, objects, lights }, layer)
    }

    /// The view's `ILLUM_EXPOSURE` the flares draw by: Reach's
    /// `g_alt_exposure.y` at the view's stops
    /// (`render_exposure::stops_alt_exposure`).
    pub fn set_exposure_stops(&self, stops: f32) {
        self.rig.flare_exposure.set(blam_sim::render::render_exposure::stops_alt_exposure(stops)[1]);
    }

    /// The flare quads built.
    pub fn quads(&self) -> usize {
        self.rig.stats.flares
    }

    /// The rig's three targets, after the frame's own.
    pub fn targets() -> Vec<TargetDesc> {
        RigTargets::descs()
    }

    /// The scene instances of the flares `view` draws.
    pub fn drawn(&self, view: &View) -> Vec<u32> {
        (0..self.flares.sources.len().min(MAX_FLARES).min(self.quads()))
            .filter(|&k| flare_drawn(self.riding.get(k).and_then(Option::as_ref), view))
            .map(|k| self.base + k as u32)
            .collect()
    }

    /// This view's resolve and draw (stage 16), the `stli` lights' flares
    /// past their fade out distance and the object lights' the view does not
    /// list left out.
    pub fn stages(&self, view: &View) -> Vec<(ReachSlot, StageDesc)> {
        let drawn = self.drawn(view);
        if drawn.is_empty() {
            return Vec::new();
        }
        let shadows = ShadowSettings::default();
        let caps = LightCaps::default();
        let frame = RigFrame { objects: &self.objects, lights: &self.lights, view, shadows: &shadows, caps: &caps, flares: true };
        self.rig
            .frame_stages(self.base, &frame)
            .into_iter()
            .filter(|(_, stage)| stage.select.tags.intersects(FLARE))
            .map(|(slot, mut stage)| {
                if let Some(own) = stage.view.clone() {
                    let instances: Vec<(u32, f32)> = own.visible.as_ref().map_or(Vec::new(), |v| v.instances.iter().copied().filter(|(i, _)| drawn.contains(i)).collect());
                    stage.view = Some(Arc::new(StageView { view: own.view, visible: Some(VisibleSet { instances, objects: Vec::new() }), viewport: own.viewport }));
                }
                (reach_rig_slot(slot), stage)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rig's flare stages land at stage 16 in Reach's table, and its
    /// targets follow the frame's own.
    #[test]
    fn rig_stages_take_reachs_slots() {
        assert_eq!(reach_rig_slot(Halo3Slot::AfterTransparents), ReachSlot::Flares);
        assert_eq!(reach_rig_slot(Halo3Slot::Lights), ReachSlot::Lights);
        let targets = reach_rig_targets(5);
        assert_eq!(targets.flare_occlusion(), TargetRef::Frame(7));
        assert_eq!(ReachFlares::targets().len(), 3);
    }
}
