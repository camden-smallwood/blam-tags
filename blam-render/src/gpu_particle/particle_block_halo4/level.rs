//! Native particle submission from the world shared by levels and object previews.

use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::effects::particles::LiveEmitter;
use blam_sim::effects::particles::particle_definitions_halo4::{DEPTH_FADE, NEW_SCHOOL_FRAMES, SPHERE_WARP};
use blam_sim::game::game_clock::{TimeWrap, game_time_input};
use blam_sim::objects::object_states::ObjectLight;
use blam_sim::render::render_exposure::effect_lighting_constants;
use blam_tags::game::GameId;
use blam_tags::render_method::AlphaBlendMode;

use crate::effects::effect_feed::{DefinitionId, EffectStage};
use crate::gpu_particle::particle_emitter_gpu_halo4::{
    EffectBatch, EffectRoute, NativeConstants, NativeEffect, billboard_indices, model_indices,
    native_instance, owner_shown, part_seen, sort_key, storage_of,
};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_scene_sink::SceneSink;
use crate::render::views::game_views::Halo4Game;
use crate::render_methods::material_build::SurfaceInputs;
use crate::render_methods::render_method_submit::StorageData;

use super::{H4ParticleModel, custom_vert_registers, pack_particle_state};

/// One placeholder per runnable system definition, regardless of how often
/// the system is started or what the loading camera sees.
#[derive(Clone)]
pub struct H4Particles {
    looks: HashMap<DefinitionId, ParticleDraw>,
}

#[derive(Clone, Copy)]
struct ParticleDraw {
    instance: u32,
    model: bool,
    vertices: u32,
    edge: [f32; 2],
    route: EffectRoute,
}

const RANGE: usize = 0;
const GAME_TIME: usize = 1;
const NEAR_FADE: usize = 2;
const TRANSFORM: usize = 3;
const BLACK_OR_WHITE: usize = 7;
const LIGHTING: usize = 8;
const DRAW_ROWS: usize = 12;

impl H4Particles {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        if !matches!(cx.known_game()?, GameId::Halo4 | GameId::Halo2Amp) {
            return Ok(None);
        }
        let mut looks = HashMap::new();
        for definition in &cx.effects.runnable().particles {
            let look = &definition.look;
            let Some(native) = &look.halo4 else {
                cx.note("Halo 4 particle has no native render state");
                continue;
            };
            let model = native.model.as_deref().and_then(H4ParticleModel::of);
            if native.model.is_some() && model.is_none() {
                cx.note("Halo 4 particle has no drawable model strip");
                continue;
            }
            let vertices = model.as_ref().map_or(4, |model| model.vertex_count);
            if vertices < 3 {
                continue;
            }
            let route = if look.shader.distortion.is_some() {
                EffectRoute::Distortion
            } else if matches!(look.shader.blend, AlphaBlendMode::Opaque | AlphaBlendMode::OpaqueAlphaBlend) {
                EffectRoute::Solid
            } else {
                EffectRoute::Sorted
            };
            let [main, appearance, animation] = native.flags.map(|flags| flags as f32);
            let mut constants = NativeConstants::empty();
            constants.value("vsRenderState.flags_main_appearance_animation", [main, appearance, animation, 0.0]);
            constants.value("vsRenderState.firstPerson_fadeDepthMultiplier", [0.0, 1.0, 0.0, 0.0]);
            constants.value("vsRenderState.curvature_cameraOffset", [look.curvature, definition.camera_offset, 0.0, 0.0]);
            constants.value("vsRenderState.billboardType", scalar(native.billboard as f32));
            constants.value("vsRenderState.vertexCount", scalar(vertices as f32));
            constants.value("vsRenderState.fade.farRange_farCutoff", [definition.far_fade[0], definition.far_fade[1], 0.0, 0.0]);
            constants.value("vs_sprite_offset_and_scale", native.sprite);
            constants.value("vs_sprite_list_count_and_max", scalar(native.sprites.len().max(1) as f32));
            constants.fixed.push(("vs_sprite_list_sprites".to_owned(), native.sprites.to_vec()));
            constants.value("psTintFactor", scalar(native.tint_factor));
            constants.value("psDepthFadeEnabled", scalar(f32::from(u8::from(native.flags[1] & DEPTH_FADE != 0))));
            constants.value("psSphereWarpEnabled", scalar(f32::from(u8::from(native.flags[1] & SPHERE_WARP != 0))));
            constants.value("psNewSchoolFrameIndex", scalar(f32::from(u8::from(native.flags[1] & NEW_SCHOOL_FRAMES != 0))));
            for (register, row) in custom_vert_registers(&native.custom_verts).into_iter().enumerate() {
                constants.value(format!("vsRenderState.customVerts[{}].customVertex{}", register / 2, register % 2), row);
            }

            if let Some(model) = &model {
                constants.value("vsMeshVariantList.m_meshVariantList_count_maxSize", model.variants[0]);
                for (index, &variant) in model.variants[1..].iter().enumerate() {
                    constants.value(format!("vsMeshVariantList.m_meshVariants[{index}].m_data"), variant);
                }
                constants.value("vs_mesh_position_compression_scale", model.position[0]);
                constants.value("vs_mesh_position_compression_offset", model.position[1]);
                constants.value("vs_mesh_uv_compression_scale_offset", model.texcoord);
            }
            constants.row("particle_index_range", RANGE);
            constants.row("vsRenderState.gameTime", GAME_TIME);
            constants.row("vsRenderState.fade.nearRange_nearCutoff_edgeRange_edgeCutoff", NEAR_FADE);
            constants.draw.push(("vs_emitter_to_world_matrix".to_owned(), TRANSFORM..TRANSFORM + 3));
            constants.row("psBlackOrWhitePointEnabled", BLACK_OR_WHITE);
            for (index, name) in ["BrightDirection", "BrightColor", "DarkColor", "Ambient"].into_iter().enumerate() {
                constants.row(format!("vsLighting{name}"), LIGHTING + index);
                constants.row(format!("psLighting{name}"), LIGHTING + index);
            }
            let inputs = SurfaceInputs {
                storage: model.as_ref().map(|model| ("mesh_vertices", storage_of(&model.vertices))).into_iter().collect(),
                ..SurfaceInputs::default()
            };
            let instance = match native_instance(cx, sink, &look.shader, NativeEffect::Particle { model: model.is_some() }, route, constants, inputs) {
                Ok(instance) => instance,
                Err(error) => {
                    cx.note(format!("Halo 4 particle material: {error}"));
                    continue;
                }
            };
            let edge = look.edge_fade.unwrap_or([30.0f32.to_radians().recip(), 0.0]);
            looks.insert(DefinitionId::of(definition), ParticleDraw { instance, model: model.is_some(), vertices, edge, route });
        }
        Ok((!looks.is_empty()).then_some(Self { looks }))
    }
    fn gather(&self, cx: &FrameContext<'_>, distorting: bool) -> ([EffectBatch; 2], StorageData) {
        let view = &cx.input.view;
        let world = &cx.sim.effects.particles;
        let mut packed = Vec::new();
        let mut batches = [EffectBatch::default(), EffectBatch::default()];
        let mut emitters = Vec::new();
        for part in world.parts() {
            let Some(draw) = self.looks.get(&DefinitionId::of(part.definition)) else { continue };
            if (draw.route == EffectRoute::Distortion) != distorting
                || !owner_shown(cx, part.now.object)
                || !part_seen(cx, &part)
            {
                continue;
            }
            let [.., x, y, z] = part.now.frame;
            let sort = sort_key(view, part.definition.look.shader.sort_layer, part.definition.sort.offset(), [x, y, z]);
            let lighting = effect_lighting_constants(part.now.object.and_then(|owner| {
                if let ObjectLight::Halo4(light) = &cx.world.objects.row(owner).light { light.sample.as_ref() } else { None }
            }));
            let batch = match draw.route {
                EffectRoute::Sorted | EffectRoute::Distortion => &mut batches[0],
                EffectRoute::Solid => &mut batches[1],
            };
            world.live(part.key, view, &mut emitters);
            for emitter in emitters.drain(..) {
                let count = emitter.particles.len() as u32;
                if count == 0 {
                    continue;
                }
                #[cfg(test)]
                crate::harness::drawn_parts::note(crate::harness::drawn_parts::DrawnKind::Particles, part.key);
                let base = packed.len() as u32;
                let rows = emitter_rows(draw, &emitter, base, part.now.time, lighting);
                packed.extend(emitter.particles.iter().map(pack_particle_state));
                if draw.model {
                    batch.add(draw.instance, sort, part.now.object, rows, model_indices(count, draw.vertices));
                } else {
                    batch.add(draw.instance, sort, part.now.object, rows, billboard_indices(count));
                }
            }
        }
        (batches, storage_of(&packed))
    }

    /// Appended to the one distortion map before its copy and apply.
    pub(crate) fn distortion(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        let ([distortion, _], storage) = self.gather(cx, true);
        distortion.stage(cx, storage)
    }

    fn warm_route(&self, cx: &FrameContext<'_>, route: EffectRoute) -> Option<Arc<EffectStage>> {
        EffectBatch::warm_stage(cx, self.looks.values().filter(|draw| draw.route == route).map(|draw| draw.instance))
    }

    /// Warm the native distortion materials under the distortion map's formats.
    pub(crate) fn warm_distortion(&self, cx: &FrameContext<'_>) -> Option<Arc<EffectStage>> {
        self.warm_route(cx, EffectRoute::Distortion)
    }

    pub(crate) fn has_distortion(&self) -> bool {
        self.looks.values().any(|look| look.route == EffectRoute::Distortion)
    }
}

impl FrameFeature<Halo4Game> for H4Particles {
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let ([sorted, solid], storage) = self.gather(cx, false);
        sorted.push(cx, out, EffectRoute::Sorted, storage.clone());
        solid.push(cx, out, EffectRoute::Solid, storage);
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        for route in [EffectRoute::Sorted, EffectRoute::Solid] {
            if let Some(batch) = self.warm_route(cx, route) {
                route.push(out, batch);
            }
        }
    }
}

fn scalar(value: f32) -> [f32; 4] { [value, 0.0, 0.0, 0.0] }

fn emitter_rows(draw: &ParticleDraw, emitter: &LiveEmitter, base: u32, time: f64, lighting: [[f32; 4]; 4]) -> Vec<[f32; 4]> {
    let mut rows = vec![[0.0; 4]; DRAW_ROWS];
    // particle.fxh adds x to the vertex ID before it divides by vertexCount.
    // The element address is therefore in vertices, not particles or bytes.
    rows[RANGE] = [(base * draw.vertices) as f32, if draw.model { draw.vertices as f32 } else { 0.0 }, 0.0, 0.0];
    // S 0x1409B60E0 and 0x140C769F0: particles take the signed seconds row.
    rows[GAME_TIME] = scalar(game_time_input(TimeWrap::Seconds7200, time));
    rows[NEAR_FADE] = [emitter.near[0].max(1e-4), emitter.near[1], draw.edge[0], draw.edge[1]];
    // `float3x4 vs_emitter_to_world_matrix` (particle_parameters.fxh): a row an
    // axis of the world, the emitter's place its last column.
    for (axis, row) in rows[TRANSFORM..TRANSFORM + 3].iter_mut().enumerate() {
        *row = emitter.to_world.map(|column| column[axis]);
    }
    rows[BLACK_OR_WHITE] = scalar(f32::from(u8::from(emitter.black_or_white)));
    rows[LIGHTING..].copy_from_slice(&lighting);
    rows
}

impl LayerOutput for H4Particles {
    fn rebase(&mut self, at: SceneBase) {
        for draw in self.looks.values_mut() {
            draw.instance += at.instance;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_draw_offsets_use_vertex_units_and_wrap_signed_seconds() {
        let mut draw = ParticleDraw { instance: 0, model: false, vertices: 4, edge: [0.0; 2], route: EffectRoute::Sorted };
        let emitter = LiveEmitter {
            to_world: [[0.0; 3]; 4], particles: Vec::new(), near: [0.0; 2], black_or_white: false,
            center: [0.0; 3], bucketed: false, scroll: [0.0; 2], lighting: None,
        };
        let billboard = emitter_rows(&draw, &emitter, 19, 7200.25, [[0.0; 4]; 4]);
        assert_eq!(billboard[RANGE], [76.0, 0.0, 0.0, 0.0]);
        assert_eq!(billboard[GAME_TIME][0], -7199.75);
        draw.model = true;
        draw.vertices = 13;
        assert_eq!(emitter_rows(&draw, &emitter, 19, 0.0, [[0.0; 4]; 4])[RANGE], [247.0, 13.0, 0.0, 0.0]);
    }

    /// `mul(vs_emitter_to_world_matrix, float4(position, 1))` with a
    /// `float3x4`: a register for each world axis, the place in its fourth
    /// column. A local system stood at the level's origin with it as columns.
    #[test]
    fn an_emitters_matrix_is_a_register_for_each_world_axis() {
        let draw = ParticleDraw { instance: 0, model: false, vertices: 4, edge: [0.0; 2], route: EffectRoute::Sorted };
        let emitter = LiveEmitter {
            to_world: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [10.0, 20.0, 30.0]],
            particles: Vec::new(), near: [0.0; 2], black_or_white: false,
            center: [0.0; 3], bucketed: false, scroll: [0.0; 2], lighting: None,
        };
        let rows = emitter_rows(&draw, &emitter, 0, 0.0, [[0.0; 4]; 4]);
        let place = [2.0, 3.0, 4.0, 1.0];
        let world: [f32; 3] = std::array::from_fn(|axis| rows[TRANSFORM + axis].iter().zip(place).map(|(a, b)| a * b).sum());
        assert_eq!(world, [7.0, 22.0, 34.0]);
    }
}
