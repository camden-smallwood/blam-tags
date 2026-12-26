//! The opened object's lightmap shadow.

use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::render::render_lightmap_shadows_halo4::{DIRECT_FLOOR, DOWN};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterSet, ShadowDraw};
use crate::render::render_stages::TargetDesc;
use crate::render::render_world::WorldKind;
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};

use super::{H4Casters, Receiver, SELF_MAP, family_box, object_shadow_mode};

pub const SHADOWED_LIGHTMAP_SCALE: [f32; 4] = [0.0, DIRECT_FLOOR, 0.0, 0.0];

pub struct H4SelfShadow {
    casters: CasterSet,
    blob: bool,
    receiver: Receiver,
}

impl H4SelfShadow {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        // Sapien's separate FirstPerson pass needs the output user's unit
        // (Halo 4 0x140C3A200/0x140C3A340, H2A 0x140C340B0/0x140C341F0).
        // A level preview has a free camera; there is no unit to submit.
        if cx.kind != WorldKind::Object {
            return Ok(None);
        }
        let Some(object) = cx.object else { return Ok(None) };
        let Some(caster) = object.objects.definition_of(ObjectIndex(0)).and_then(|definition| definition.shadow.caster) else { return Ok(None) };
        let Some(receiver) = Receiver::load(cx, sink, SELF_MAP)? else { return Ok(None) };
        let casters = CasterSet::load(cx, sink, &H4Casters, false);
        Ok(Some(Self { casters, blob: caster.blob, receiver }))
    }
}

impl FrameFeature<Halo4Game> for H4SelfShadow {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo4ViewState, out: &mut Halo4View) {
        if !cx.input.studio.as_ref().is_some_and(|studio| studio.switches.self_shadow) {
            return;
        }
        let root = ObjectIndex(0);
        let objects = cx.world.objects;
        if objects.is_empty() || !objects.row(root).shown {
            return;
        }
        let mut casters = Vec::new();
        self.casters.of_family(objects, root, &mut casters);
        if casters.is_empty() {
            return;
        }
        let bounds = family_box(objects, root, DOWN, false);
        let (mode, _, side) = object_shadow_mode(cx.input.view.sphere_pixels(&objects.row(root).sphere), 1.0, self.blob, false, false);
        let bias = ShadowRules::HALO4.apply.caster;
        out.shadows.own.push(ShadowDraw { object: Some(root), slot: 0, view: bias.map_camera(bounds.camera(side)), side, bounds, alpha: 1.0, mode, casters });
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        self.receiver.targets(cx, out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(view) = cx.game.halo4() {
            self.receiver.stages(cx, &view.shadows.own, Halo4Slot::SelfShadows, out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.casters.edited(cx.world.instances, edit);
    }
}
