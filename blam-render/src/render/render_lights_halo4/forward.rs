//! Artistic spots whose materials shade their receivers again (`0x140C607E0`).

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::structures::structure_lighting_info_halo4::{H4ForwardSpot, draws_forward};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_screen::{LightVolume, light_bounds, screen_light_state};
use crate::render::render_receivers::{ReceiverKinds, ReceiverQuery, draw_again};
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOrder, DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageView, StippleDraw, StippleMode, TargetRef, TargetSet, TextureSlot};
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::gen3_entries::SPOTLIGHT;
use crate::render_methods::render_method_submit::MaterialTexture;

use super::{LightList, LightNow, adds, has_runnable_lights, lights_are_off};

const SURFACE_REFERENCE: u32 = 0x0f;
const GOBO: &str = "ps_dynamic_light_texture";

/// The data required to rerender receivers under a single lamp.
pub(super) struct ForwardSpot {
    spot: H4ForwardSpot,
    gobo: Option<MaterialTexture>,
    pub subtract: bool,
}

impl ForwardSpot {
    pub(super) fn of(now: &LightNow<'_>) -> Option<(Self, LightVolume)> {
        if !draws_forward(now.light) || now.light.colour.iter().any(|channel| !channel.is_finite()) {
            return None;
        }
        let subtract = !adds(now.light.colour);
        let mut spot = if now.light.colour.iter().any(|channel| *channel < 0.0) {
            let mut absolute = now.light.clone();
            absolute.colour = absolute.colour.map(f32::abs);
            H4ForwardSpot::of(&absolute)?
        } else {
            H4ForwardSpot::of(now.light)?
        };
        if !subtract {
            spot.colour = now.light.colour;
        }
        let volume = LightVolume::cone(spot.position, spot.forward, spot.end, spot.outer)?;
        if now.gobo.is_none() {
            spot.gobo = None;
        }
        let gobo = now.gobo.map(|gobo| gobo.texture.clone());
        Some((Self { spot, gobo, subtract }, volume))
    }

    pub(super) fn stage(&self, cx: &FrameContext<'_>, fade: f32, volume: &LightVolume) -> Option<StageDesc> {
        let bounds = light_bounds(&cx.input.view, volume)?;
        let want = ReceiverKinds { structure: true, instances: true, objects: !self.spot.ignore_objects, transparents: false };
        // The lamp's set is independent of the camera (`0x140C5CA20`).
        let mut reached = draw_again(&ReceiverQuery { world: cx.world, visible: None, sphere: self.spot.sphere(), planes: None, want });
        reached.instances.retain(|&(slot, _)| {
            cx.input.layers.shown(cx.world.instance(slot).layer)
                && cx.input.shows(cx.world, slot)
                && self.spot.reaches(&cx.world.sphere(slot))
        });
        if reached.instances.is_empty() {
            return None;
        }
        let bytes: Vec<_> = reached.instances.iter().filter_map(|&(slot, _)| {
            let row = cx.world.instance(slot);
            row.tags.intersects(DrawableTags::OBJECT).then(|| {
                let sphere = cx.world.sphere(slot);
                let fade = row.fade.drawn(&cx.input.view, &sphere);
                (slot, (fade * 255.0).round() as u8)
            }).filter(|(_, byte)| *byte != 255)
        }).collect();
        let stipple = (!bytes.is_empty()).then(|| StippleDraw { mode: StippleMode::Halo4 { inverted: false }, bytes: bytes.into() });
        let mut overrides = DrawOverrides::default();
        overrides.values.push((None, "ps_dynamic_lights", OverrideValue::Rows(Arc::new(self.spot.registers(fade)))));
        overrides.values.push((None, "ps_dynamic_light_shadowing", OverrideValue::Int(0)));
        overrides.values.push((None, "ps_dynamic_light_gobo", OverrideValue::Int(i32::from(self.gobo.is_some()))));
        if let Some((gobo, texture)) = self.spot.gobo.as_ref().zip(self.gobo.as_ref()) {
            let rotation = std::array::from_fn(|i| if i % 4 == 3 { 0.0 } else { gobo.rows[i % 4][i / 4] });
            overrides.values.push((None, "ps_dynamic_light_gobo_rotation", OverrideValue::Matrix(rotation)));
            overrides.textures.push((None, TextureSlot::Name(GOBO), texture.clone()));
        }
        let state_override = self.subtract.then(|| crate::rasterizer::rasterizer_states::PassState {
            blend: screen_light_state(true).blend,
            depth_write: false,
            write_mask: [wgpu::ColorWrites::COLOR.bits() as u8; 4],
            ..crate::rasterizer::rasterizer_states::PassState::opaque()
        });
        let select = Select { tags: DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT), pass: PassFilter::Opaque };
        let id = if self.subtract { StageId::ForwardLightsSubtract } else { StageId::ForwardLights };
        let mut stage = StageDesc::draw(id, DrawStage {
            select, entry: SPOTLIGHT, order: DrawOrder::AsListed, state_override, parts: Some(reached.parts), stipple,
            overrides: Some(Arc::new(overrides)), ..DrawStage::default()
        });
        stage.view = Some(Arc::new(StageView { view: cx.input.view, visible: Some(VisibleSet::new(reached.instances, Vec::new())), viewport: None }));
        stage.targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        stage.reads = [TargetId::Albedo, TargetId::Normal, TargetId::ShadowMask].map(|target| (TargetRef::Frame(target), Read::Material)).into();
        stage.scissor = Some(bounds.scissor);
        stage.stencil_reference = SURFACE_REFERENCE;
        stage.depth_read_only = true;
        Some(stage)
    }
}

/// Forward lamp budget and current spots. Normally owned by the combined
/// screen/forward feature so both kinds can draw in the same listed order.
pub struct H4ForwardLights {
    spots: Vec<ForwardSpot>,
    pub(super) limit: usize,
    list: LightList,
}

impl H4ForwardLights {
    pub fn load(cx: &LoadCx<'_>, _sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if lights_are_off(cx) || cx.level.is_none() && !has_runnable_lights(cx) {
            return Ok(None);
        }
        let mut feature = Self { spots: Vec::new(), limit: cx.level.map_or(20, |level| level.throttles.forward_lights), list: LightList::load(cx)? };
        feature.update(0.0, None, cx.effects);
        Ok(Some(feature))
    }

    fn update(&mut self, seconds: f64, eye: Option<[f32; 3]>, effects: &EffectWorld) {
        self.spots.clear();
        let spots = &mut self.spots;
        self.list.step(seconds, eye, effects, &mut |now| {
            let (spot, volume) = ForwardSpot::of(&now)?;
            spots.push(spot);
            Some(volume)
        });
    }
}

impl LayerOutput for H4ForwardLights {
    fn rebase(&mut self, _at: SceneBase) {}
}

impl FrameFeature<Halo4Game> for H4ForwardLights {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        self.update(cx.moment.time, cx.views.first().map(|view| view.position), &sim.effects);
    }

    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo4ViewState, out: &mut Halo4View) {
        out.lights.forward = self.list.choose(cx, self.limit, &mut state.light.forward_budget, |_| true).into_iter()
            .map(|(light, fade, _)| (light, fade, self.spots[light as usize].subtract)).collect();
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(view) = cx.game.halo4() else { return };
        for (subtract, slot) in [(false, Halo4Slot::ShadowedLights), (true, Halo4Slot::LightsSubtract)] {
            for &(light, fade, _) in view.lights.forward.iter().filter(|(_, _, negative)| *negative == subtract) {
                if let Some(stage) = self.spots.get(light as usize).and_then(|spot| spot.stage(cx, fade, &self.list.shining[light as usize].volume)) {
                    out.push(slot, stage);
                }
            }
        }
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        self.list.gobos.images(visit);
    }

    fn edited(&mut self, _cx: &StepContext<'_>, _edit: &EditReport) {
        self.list.edited();
    }
}
