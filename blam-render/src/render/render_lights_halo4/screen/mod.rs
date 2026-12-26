//! Halo 4 and Halo 2 Anniversary screen lights, for levels and object views.

mod bounds;

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::EffectWorld;
use blam_sim::objects::object_lights_halo4::{H4LitLight, gobo_rows};
use blam_sim::render::render_lights_halo4::screen_light;
use blam_sim::render::render_view::{View, mat_row};
use blam_sim::structures::structure_lighting_info_halo4::draws_forward;
use blam_tags::math::matrix_math::{IDENTITY_TRANSFORM, Rows, rows_product};
use blam_tags::math::real_math::minus;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lightmap_shadows_halo4::H4Casters;
use crate::render::render_lights_screen::{LightBounds, LightVolume, ScreenLight, screen_light_stage, screen_light_state};
use crate::render::render_rules::RenderRules;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shadow_pass::{CasterSet, ShadowDraw};
use crate::render::render_stages::{DrawOverrides, OverrideValue, Read, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet, TextureSlot};
use crate::render::render_volume_meshes::{light_cone_mesh, light_sphere_mesh};
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};

use super::forward::{ForwardSpot, H4ForwardLights};
use super::light_programs::{GOBO, LIGHT_ROWS, LightProgram, SHADOW_INFO, SHADOW_MAP, SHADOW_TAPS, TRANSFORM, light_material};
use super::shadows::{H4LampShadows, LampShadow, poisson_info, poisson_taps};
use super::{DRAW_LIST_LIMIT, LightLimit, LightList, LightNow, adds, lights_are_off, view_exposure};

/// A screen light's rows before the camera and its brightness are known.
pub struct H4ScreenLight {
    light: H4LitLight,
    program: LightProgram,
    gobo: Option<([[f32; 4]; 3], MaterialTexture)>,
    lamp: Option<LampShadow>,
    volume: LightVolume,
}

impl H4ScreenLight {
    fn of(now: &LightNow<'_>, shadows: Option<&H4LampShadows>) -> Option<(Self, LightVolume)> {
        let light = screen_light(now.light)?;
        let volume = bounds::light_volume(&light)?;
        let gobo = now.gobo.filter(|_| light.spot).map(|gobo| (gobo_rows(now.light), gobo.texture.clone()));
        let lamp = shadows.filter(|_| now.casts && light.spot && !light.physical).and_then(|shadows| {
            let aspect = now.gobo.map_or(1.0, |gobo| gobo.aspect);
            LampShadow::of(now.light, aspect, shadows.rules())
        });
        let program = LightProgram::of(&light, gobo.is_some(), lamp.is_some());
        Some((Self { light, program, gobo, lamp, volume }, volume))
    }
}

/// What each position of `LightList` points to. The list contains both kinds
/// so intersecting adding/subtracting volumes follow one stable order.
#[derive(Clone, Copy)]
enum LightKind {
    Screen(usize),
    Forward(usize),
}

pub struct H4ScreenLights {
    pub lights: Vec<H4ScreenLight>,
    list: LightList,
    kinds: Vec<LightKind>,
    sphere: u32,
    cone: u32,
    lamps: Option<H4LampShadows>,
    screen_limit: LightLimit,
    forward_limit: Option<LightLimit>,
    forward_spots: Vec<ForwardSpot>,
}

impl H4ScreenLights {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if lights_are_off(cx) || cx.level.is_none() && !super::has_runnable_lights(cx) {
            return Ok(None);
        }
        let list = LightList::load(cx)?;
        let rules = RenderRules::of(cx.game).shadows.lamp;
        let allow_shadows = cx.level.is_none_or(|level| !level.throttles.set.flags.disable_dynamic_light_shadows);
        let lamps = rules.filter(|_| allow_shadows).map(H4LampShadows::new);
        let material = match light_material(cx.materials()?, lamps.is_some()) {
            Ok(material) => material,
            Err(why) => {
                cx.note(format!("the lights over the picture are left out: {why}"));
                return Ok(None);
            }
        };
        let material = sink.material(MaterialEntry { passes: material, origin: None, wants_scope_camera: false });
        let sphere_mesh = sink.mesh(light_sphere_mesh(material));
        let cone_mesh = sink.mesh(light_cone_mesh(material));
        let mut pool = |mesh| {
            let row = Instance {
                mesh,
                transform: IDENTITY_TRANSFORM,
                lighting: InstanceLighting::None,
                cubemap: None,
                fade: Default::default(),
                cluster: None,
                tags: DrawableTags::LIGHT_VOLUME,
                object: None,
                pick: PickId::NONE,
                parts: PartChoice::All,
                layer: Layer::Lights,
            };
            let first = sink.instance(row.clone());
            for _ in 1..DRAW_LIST_LIMIT {
                sink.instance(row.clone());
            }
            first
        };
        let sphere = pool(sphere_mesh);
        let cone = pool(cone_mesh);
        let mut feature = Self {
            lights: Vec::new(), list, kinds: Vec::new(), sphere, cone, lamps,
            screen_limit: LightLimit::screen(cx.level.map(|level| &*level.throttles)),
            forward_limit: None,
            forward_spots: Vec::new(),
        };
        feature.update(0.0, &[], cx.effects);
        Ok(Some(feature))
    }

    /// The forward rerender belongs to the same ordered list as screen lights.
    pub fn set_forward(&mut self, forward: &H4ForwardLights, effects: &EffectWorld) {
        self.forward_limit = Some(forward.limit);
        self.update(0.0, &[], effects);
    }

    /// After layer merge, the shared caster table has its final slot IDs.
    pub fn set_casters(&mut self, casters: CasterSet) {
        if let Some(lamps) = &mut self.lamps {
            lamps.set_casters(casters);
        }
    }

    /// Installs the lamp caster table over the final world. If the object's
    /// shadows made mirror instances first, `CasterSet` reuses their slots.
    pub fn finish_casters(&mut self, cx: &LoadCx<'_>, scene: &mut Scene) -> Result<(), LoadError> {
        if self.lamps.is_some() {
            let casters = SceneSink::over(scene, |sink| Ok(CasterSet::load(cx, sink, &H4Casters, true)))?;
            self.set_casters(casters);
        }
        Ok(())
    }

    fn update(&mut self, seconds: f64, views: &[View], effects: &EffectWorld) {
        self.lights.clear();
        self.kinds.clear();
        let lights = &mut self.lights;
        let kinds = &mut self.kinds;
        let lamps = self.lamps.as_ref();
        self.forward_spots.clear();
        let forward = &mut self.forward_spots;
        let draws_forward_lights = self.forward_limit.is_some();
        self.list.step(seconds, views, effects, &mut |now| {
            if draws_forward(now.light) {
                if !draws_forward_lights {
                    return None;
                }
                let (spot, volume) = ForwardSpot::of(&now)?;
                kinds.push(LightKind::Forward(forward.len()));
                forward.push(spot);
                Some(volume)
            } else {
                let (light, volume) = H4ScreenLight::of(&now, lamps)?;
                kinds.push(LightKind::Screen(lights.len()));
                lights.push(light);
                Some(volume)
            }
        });
    }

    fn volume_stage(view: &View, chosen: &[ScreenLight], program: LightProgram, subtract: bool) -> StageDesc {
        let id = if subtract { StageId::ScreenLightsSubtract } else { StageId::ScreenLights };
        let targets = TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let mut stage = screen_light_stage(id, program.entry(), view, chosen, targets);
        // The draw planner cannot infer per-technique reads from the shared light material.
        stage.reads = [TargetRef::Depth, TargetRef::Frame(TargetId::Albedo), TargetRef::Frame(TargetId::Normal)]
            .into_iter().map(|target| (target, Read::Sample)).collect();
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.state_override = Some(screen_light_state(subtract));
        }
        stage
    }

    fn stage(&self, cx: &FrameContext<'_>, view: &Halo4View, chosen: &[ScreenLight], program: LightProgram, subtract: bool, matrix: &Rows<4>) -> StageDesc {
        let mut stage = Self::volume_stage(&cx.input.view, chosen, program, subtract);
        let exposure = view_exposure(cx, view);
        let mut overrides = DrawOverrides::default();
        for chosen in chosen {
            let light = &self.lights[chosen.light as usize];
            let instance = Some(chosen.instance);
            let relative = relative_world(matrix, minus(cx.input.view.position, light.light.position));
            let mut rows = light.light.constants(&relative, cx.input.view.position, exposure * chosen.fade);
            if let Some((gobo, texture)) = &light.gobo {
                rows[7..10].copy_from_slice(gobo);
                overrides.textures.push((instance, TextureSlot::Name(GOBO), texture.clone()));
            }
            if let Some(map) = chosen.shadow.and_then(|slot| view.lights.shadows.get(slot as usize)) {
                if let Some(lamp) = &light.lamp {
                    lamp.lay(&mut rows);
                }
                let target = TargetRef::Frame(TargetId::LightShadowMap);
                stage.reads.push((target, Read::Sample));
                overrides.textures.push((instance, TextureSlot::Name(SHADOW_MAP), MaterialTexture::frame(target, SamplerState::point_clamp())));
                overrides.values.push((instance, SHADOW_TAPS, OverrideValue::Rows(Arc::new(poisson_taps(map.side)))));
                overrides.values.push((instance, SHADOW_INFO, OverrideValue::Vec4(poisson_info(map.side))));
            }
            overrides.values.push((instance, LIGHT_ROWS, OverrideValue::Rows(Arc::new(rows))));
            let transform = light.volume.transform();
            let transform: [[f32; 4]; 3] = std::array::from_fn(|r| std::array::from_fn(|c| transform[c * 3 + r]));
            overrides.values.push((instance, TRANSFORM, OverrideValue::Rows(Arc::new(transform))));
        }
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.overrides = Some(Arc::new(overrides));
        }
        stage
    }
}

impl LayerOutput for H4ScreenLights {
    fn rebase(&mut self, at: SceneBase) {
        self.sphere += at.instance;
        self.cone += at.instance;
    }
}

impl FrameFeature<Halo4Game> for H4ScreenLights {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        self.update(cx.moment.time, cx.views, &sim.effects);
    }

    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo4ViewState, out: &mut Halo4View) {
        let chosen = self.list.choose(cx, self.screen_limit, &mut state.light.light_budget, |at| matches!(self.kinds[at as usize], LightKind::Screen(_)));
        let lamps = self.lamps.as_ref().filter(|lamps| lamps.has_casters() && cx.input.layers.shown(Layer::Shadows));
        let objects = lamps.map(|lamps| lamps.objects(cx)).unwrap_or_default();
        let mut sphere = 0;
        let mut cone = 0;
        let mut maps = Vec::new();
        let mut lights = Vec::new();
        for (light, fade, bounds) in chosen {
            let LightKind::Screen(at) = self.kinds[light as usize] else { continue };
            let row = &self.lights[at];
            let (first, next) = match self.list.shining[light as usize].volume {
                LightVolume::Sphere { .. } => (self.sphere, &mut sphere),
                LightVolume::Cone { .. } => (self.cone, &mut cone),
            };
            let instance = first + *next;
            *next += 1;
            let shadow = lamps.zip(row.lamp.as_ref()).and_then(|(lamps, lamp)| lamps.draw(lamp, &objects)).map(|map| {
                let at = maps.len();
                maps.push(map);
                at
            });
            lights.push((ScreenLight { light: at as u32, instance, fade, bounds, subtract: !adds(row.light.color), shadow: None }, shadow));
        }
        for (slot, map) in maps.iter_mut().enumerate() {
            map.slot = slot as u32;
        }
        out.lights.screen = lights.into_iter().map(|(mut light, shadow)| {
            light.shadow = shadow.map(|at| maps[at].slot);
            light
        }).collect();
        out.lights.shadows = maps;
        if let Some(limit) = self.forward_limit {
            out.lights.forward = self.list.choose(cx, limit, &mut state.light.forward_budget, |at| matches!(self.kinds[at as usize], LightKind::Forward(_)))
                .into_iter().filter_map(|(light, fade, _)| {
                    let LightKind::Forward(at) = self.kinds[light as usize] else { return None };
                    Some((at as u32, fade, self.forward_spots[at].subtract))
                }).collect();
        }
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if let Some(lamps) = &self.lamps
            && cx.game.halo4().is_some_and(|view| !view.lights.shadows.is_empty())
        {
            out.push(lamps.target());
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Some(view) = cx.game.halo4() else { return };
        let matrix = pixel_to_camera(&cx.input.view);
        let mut screen = vec![None; self.lights.len()];
        for light in &view.lights.screen {
            screen[light.light as usize] = Some(light);
        }
        let mut forwarded = vec![None; self.forward_spots.len()];
        if !forwarded.is_empty() {
            for &(light, fade, subtract) in &view.lights.forward {
                forwarded[light as usize] = Some((fade, subtract));
            }
        }
        let listed = self.list.collect(Some(cx.visible), &cx.input.view);
        for (subtract, slot) in [(false, Halo4Slot::ShadowedLights), (true, Halo4Slot::LightsSubtract)] {
            let mut batch: Vec<ScreenLight> = Vec::new();
            let mut program = None;
            let flush = |batch: &mut Vec<ScreenLight>, program: &mut Option<LightProgram>, out: &mut StageList<Halo4Game>| {
                if let Some(program) = program.take() {
                    out.push(slot, self.stage(cx, view, batch, program, subtract, &matrix));
                    batch.clear();
                }
            };
            for &place in &listed {
                match self.kinds[place as usize] {
                    LightKind::Screen(at) => {
                        let Some(light) = screen[at].filter(|light| light.subtract == subtract) else { continue };
                        if let Some((lamps, map)) = self.lamps.as_ref().zip(light.shadow.and_then(|slot| view.lights.shadows.get(slot as usize))) {
                            flush(&mut batch, &mut program, out);
                            let shadowed = self.lights[at].program.shadowed(true);
                            let apply = |_: &ShadowDraw| self.stage(cx, view, std::slice::from_ref(light), shadowed, subtract, &matrix);
                            lamps.stages(cx, std::slice::from_ref(map), slot, &apply, out);
                        } else {
                            let bare = self.lights[at].program.shadowed(false);
                            if program.is_some_and(|last| last != bare) {
                                flush(&mut batch, &mut program, out);
                            }
                            program = Some(bare);
                            batch.push(light.clone());
                        }
                    }
                    LightKind::Forward(at) => {
                        if let Some((fade, _)) = forwarded[at].filter(|(_, negative)| *negative == subtract)
                            && let Some(stage) = self.forward_spots[at].stage(cx, fade, &self.list.shining[place as usize].volume)
                        {
                            flush(&mut batch, &mut program, out);
                            out.push(slot, stage);
                        }
                    }
                }
            }
            flush(&mut batch, &mut program, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.stages(cx, out);
        // The opening view's budget and frustum can exclude whole techniques.
        // Even a shadowed lamp can lose its casters and use its bare pass.
        let [width, height] = cx.input.view.size;
        let bounds = LightBounds { scissor: [0, 0, width, height], covered: 1.0 };
        // Effect lights first exist after a simulation tick, but the editor
        // prepares its frame at time zero. Use the pool's mesh directly.
        let mut programs = std::collections::BTreeSet::from([(LightProgram::POINT, false, self.sphere)]);
        for row in &self.lights {
            let instance = if row.light.spot { self.cone } else { self.sphere };
            programs.insert((row.program.shadowed(false), !adds(row.light.color), instance));
        }
        for (program, subtract, instance) in programs {
            let light = ScreenLight { light: 0, instance, bounds, fade: 1.0, subtract, shadow: None };
            let slot = if subtract { Halo4Slot::LightsSubtract } else { Halo4Slot::ShadowedLights };
            out.push(slot, Self::volume_stage(&cx.input.view, &[light], program, subtract));
        }
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        self.list.gobos.images(visit);
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        self.list.edited();
        if let Some(lamps) = &mut self.lamps {
            lamps.edited(cx, edit);
        }
    }
}

/// The renderer turns clip y once, and texture row zero is the bottom.
fn pixel_to_camera(view: &View) -> Rows<4> {
    let matrix = view.relative_world();
    std::array::from_fn(|row| mat_row(&matrix, row))
}

fn relative_world(pixel_to_camera: &Rows<4>, [x, y, z]: [f32; 3]) -> Rows<4> {
    let translate: Rows<4> = [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, y], [0.0, 0.0, 1.0, z], [0.0, 0.0, 0.0, 1.0]];
    rows_product(translate, *pixel_to_camera)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_tags::math::RealPoint3d;

    #[test]
    fn lamp_rows_reconstruct_a_point_relative_to_the_light() {
        let camera = FlyingCamera { position: RealPoint3d { x: 30.0, y: -15.0, z: 17.0 }, yaw: 1.1, pitch: -0.3, ..FlyingCamera::default() };
        let view = camera.view(&CameraRules::HALO4, [192, 108]);
        let world = [34.0, -7.0, 19.0];
        let lamp = [50.0, -20.0, 10.0];
        let [x, y, z, w] = view.clip(world);
        let sample = [(x / w + 1.0) * 96.0, (y / w + 1.0) * 54.0, z / w, 1.0];
        let relative = relative_world(&pixel_to_camera(&view), minus(view.position, lamp));
        let mapped = relative.map(|row| row.iter().zip(sample).map(|(a, b)| a * b).sum::<f32>());
        for axis in 0..3 {
            assert!((mapped[axis] / mapped[3] - (world[axis] - lamp[axis])).abs() < 1e-3);
        }
    }
}
