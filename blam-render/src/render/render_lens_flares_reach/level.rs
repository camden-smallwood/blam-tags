//! Reach's lens flares on the wgpu renderer (stage 16), through Halo 3's
//! flare layer (`halo3::flares`: the occlusion resolve, a texel per flare,
//! and every reflection's draw), which B-7's `Halo3LightingRig` carries.
//! Where they are and what each is are the engine's
//! (`blam_sim::render::render_lens_flares_reach`).

use blam_sim::render::render_lens_flares_reach::{FlareRide, flare_drawn};

use crate::render::views::render_player_view_reach::ALBEDO_TARGET;
use crate::render::views::render_player_view_reach::NORMAL_TARGET;
use crate::render::views::render_player_view_reach::ReachSlot;
use blam_sim::render::render_view::View;
use blam_sim::render::render_lens_flares::Halo3Flares;
use crate::render::views::render_player_view::Halo3Layer;
use crate::render::views::render_player_view::Halo3Slot;
use blam_sim::objects::lights::Halo3Lights;
use blam_sim::objects::object_edits::ObjectEdits;
use blam_sim::visibility::hidden_objects::HiddenObjects;
use crate::render::render_objects::Halo3LevelObjects;
use crate::render::render_lightmap_shadows::Halo3LightingRig;
use crate::render::render_lightmap_shadows::RigTargets;
use crate::render::render_scene::Scene;
use crate::render::render_stages::StageDesc;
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
    /// then holds the flare quads alone); the layer to add to the scene at
    /// `base`. `hidden`: the level's hidden objects, whose flares do not
    /// draw.
    pub fn new(flares: Halo3Flares, riding: Vec<Option<FlareRide>>, source: &blam_tags::tag_file_backends::TagSource, frame_targets: u32, base: u32, hidden: HiddenObjects) -> (Self, Halo3Layer) {
        let (mut objects, lights) = (Halo3LevelObjects::default(), Halo3Lights::default());
        objects.hidden = hidden;
        let mut rig = Halo3LightingRig::new(&Scene::default(), &objects, &lights, &flares, source, reach_rig_targets(frame_targets));
        let layer = rig.take_layer();
        (Self { flares, riding, rig, base, objects, lights }, layer)
    }

    /// These flares after an edit of the level's objects, their quads in
    /// `scene` set to match: a moved object's follow it (the sphere its
    /// light is listed by too), and the rig draws none of one that is gone.
    pub fn edited(&self, scene: &mut Scene, edits: &ObjectEdits) -> Self {
        let flares = self.flares.edited(edits, &self.lights);
        let mut riding = self.riding.clone();
        for (ride, source) in riding.iter_mut().zip(&flares.sources) {
            if let (Some(ride), Some(by)) = (ride, edits.moved(source.owner.owner_object(&self.lights))) {
                *ride = ride.moved(&by);
            }
        }
        let rig = self.rig.edited(scene, self.base, edits, &self.objects, &self.lights, &flares);
        Self { flares, riding, rig, base: self.base, objects: self.objects.clone(), lights: self.lights.clone() }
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

    /// [`Self::stages`] for every flare, whatever a view draws: what a
    /// loading card prepares.
    pub(crate) fn warm_stages(&self, view: &View) -> Vec<(Halo3Slot, StageDesc)> {
        crate::render::render_lens_flares::flare_stages(&self.rig, self.base, view, self.rig.flare_quads.iter().copied())
    }

    /// The rig's three targets, after the frame's own.
    pub fn targets() -> Vec<TargetDesc> {
        RigTargets::descs()
    }

    /// This view's resolve and draw (stage 16) for the flares it draws
    /// ([`flare_drawn`]), `sky` the sky it draws.
    pub fn stages(&self, view: &View, sky: Option<u16>) -> Vec<(ReachSlot, StageDesc)> {
        let hidden = self.objects.hidden.current();
        let drawn = self.rig.shown_flare_quads(&hidden, sky).filter(|quad| {
            let riding = self.riding.get(quad.source as usize).and_then(Option::as_ref);
            flare_drawn(quad.owner, riding, view, sky)
        });
        let stages = crate::render::render_lens_flares::flare_stages(&self.rig, self.base, view, drawn);
        stages.into_iter().map(|(slot, stage)| (reach_rig_slot(slot), stage)).collect()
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
