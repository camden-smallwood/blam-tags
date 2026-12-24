//! Halo CE's dynamic diffuse and specular draws over the visible surfaces.

mod admission;
pub mod receivers;
mod specular;

use std::{collections::BTreeMap, sync::Arc};

use blam_shade::interface::TextureKind;
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::lights_halo1::point::point_light_rows;
use blam_sim::objects::object_attachments_halo1::{
    halo1_diffuse_light_constants, halo1_specular_light_constants, halo1_specular_spot_light_constants,
};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_tags::math::color_math::rgb_brightness_halo1;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_lights_screen::ClassicLights;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, DrawStage, OverrideValue, PassFilter, Select, StageDesc, TargetRef, TargetSet};
use crate::render::render_structure_halo1::{ReceiverGather, ReceiverVolume};
use crate::render::render_structure_halo1::surfaces::SurfaceGeometry;
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::{Halo1Game, Halo1View, Halo1ViewState};
use crate::render_methods::dx9_material::CE_POINT_ROWS;
use crate::render_methods::render_method_submit::MaterialTexture;

use receivers::{CeReceiverKind, CeReceiverMaterial};
use crate::rasterizer::rasterizer_sampler_state_cache::{Filter, SamplerState};

const GEL_SAMPLER: SamplerState = SamplerState { filter: Filter::Trilinear, ..SamplerState::LINEAR_CLAMP };

pub struct Halo1Lights {
    walls: Option<Arc<SurfaceGeometry>>,
    gels: Vec<(TagReference, MaterialTexture)>,
    in_level: bool,
    lists: admission::CeLightAdmission,
}

impl Halo1Lights {
    pub fn load(cx: &LoadCx<'_>, _sink: &mut SceneSink, walls: Option<&Arc<SurfaceGeometry>>) -> Result<Option<Self>, LoadError> {
        let build = cx.materials()?;
        let definitions = cx.carried.lights.iter().map(|light| &light.definition).chain(&cx.effects.runnable().lights);
        let mut gels = Vec::new();
        for light in definitions {
            let LightDefinition::Halo1(light) = &**light else { continue };
            for tag in light.gel.iter().chain(&light.secondary_gel) {
                if !gels.iter().any(|(known, _)| known == tag) {
                    let texture = build.textures.bitmap(cx.tags, Some(tag), DefaultImage::White, TextureKind::Cube, GEL_SAMPLER);
                    gels.push((tag.clone(), texture));
                }
            }
        }
        let in_level = cx.level.is_some();
        let mut lists = admission::CeLightAdmission::default();
        lists.update(&cx.effects.lights, in_level);
        Ok(Some(Self { walls: walls.cloned(), gels, in_level, lists }))
    }

    pub fn classic(&self, cx: &ViewContext<'_>) -> Arc<ClassicLights> {
        Arc::new(admission::select(cx, &self.lists, None))
    }
}

/// Model stages share these rows across opacity passes. Sapien `0x7F94E0`
/// chooses from the receiver's cluster, so a light listed on the other side
/// of an opaque portal cannot enter either of the model's two slots.
pub fn point_overrides(cx: &FrameContext<'_>, classic: &ClassicLights) -> Arc<DrawOverrides> {
    use blam_sim::objects::object_states::ObjectLight;

    let world = &cx.sim.effects.lights;
    let store: Vec<_> = world.iter().collect();
    let lights = classic.drawn.iter().filter_map(|chosen| {
        let row = store.get(chosen.light as usize)?;
        let LitLight::Halo1(light) = row.lit.as_ref()? else { return None };
        Some((chosen, *row, light))
    }).collect::<Vec<_>>();
    if lights.is_empty() {
        return Arc::default();
    }
    let mut rows = BTreeMap::new();
    let mut overrides = DrawOverrides::default();
    for &(slot, _) in &cx.visible.set.instances {
        let row = cx.world.instance(slot);
        let Some(object) = row.object.filter(|_| row.tags.intersects(DrawableTags::OBJECT)) else { continue };
        let (center, radius, cluster) = {
            let state = cx.world.objects.row(object);
            let ObjectLight::Halo1(light) = &state.light else { continue };
            (light.sphere.0, light.sphere.1, state.cluster)
        };
        let rows = rows.entry(object).or_insert_with(|| {
            let listed = lights.iter().filter_map(|(chosen, running, light)| {
                if let Some(clusters) = &chosen.clusters && cluster.is_none_or(|cluster| !clusters.contains(&cluster)) {
                    return None;
                }
                if running.object == Some(object) && !running.made_by_effect
                    && world.definition(running.key).is_some_and(|definition| definition.spares_own_object(false))
                {
                    return None;
                }
                Some(*light)
            });
            Arc::<[[f32; 4]]>::from(point_light_rows(listed, center, radius))
        });
        overrides.values.push((Some(slot), CE_POINT_ROWS, OverrideValue::Rows(Arc::clone(rows))));
    }
    Arc::new(overrides)
}

impl FrameFeature<Halo1Game> for Halo1Lights {
    fn step(&mut self, _cx: &StepContext<'_>, sim: &mut SimWorld) {
        self.lists.update(&sim.effects.lights, self.in_level);
    }

    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo1ViewState, out: &mut Halo1View) {
        out.lights.lights = match state.reflected_visibility.as_deref() {
            Some(reflection) => Arc::new(admission::select(cx, &self.lists, Some(reflection))),
            None => self.classic(cx),
        };
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for (_, texture) in &self.gels {
            visit(texture.clone(), TextureKind::Cube);
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let (Some(view), Some(walls)) = (cx.game.halo1(), &self.walls) else { return };
        let world = &cx.sim.effects.lights;
        let running: Vec<_> = world.iter().collect();
        let mut gather = ReceiverGather::default();
        let mut push = |bounds, slot, id, material: CeReceiverMaterial, rows: [[f32; 4]; 5], color, gel: Option<&TagReference>| {
            let receivers = walls.receivers(&ReceiverVolume::sphere(bounds), view.surfaces.as_deref(), &mut gather);
            if receivers.indices.runs.is_empty() {
                return;
            }
            let gel = gel.and_then(|gel| self.gels.iter().find(|(tag, _)| tag == gel)).map(|(_, texture)| texture.clone());
            let overrides = material.draw(rows, color, gel);
            out.push(slot, StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                depth_read_only: true,
                ..StageDesc::draw(id, DrawStage {
                    entry: material.entry(), select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Opaque },
                    indices: Some(receivers.indices), overrides: Some(Arc::new(overrides)), ..DrawStage::default()
                })
            });
        };
        for chosen in &view.lights.lights.drawn {
            let Some(running) = running.get(chosen.light as usize) else { continue };
            let Some(LitLight::Halo1(light)) = &running.lit else { continue };
            let Some(LightDefinition::Halo1(definition)) = world.definition(running.key).map(Arc::as_ref) else { continue };
            let [r, g, b] = light.color;
            let rows = halo1_diffuse_light_constants(light.position, light.radius, &definition.gel_basis(light));
            push(chosen.dynamic, Halo1Slot::DynamicLights, StageId::DynamicLights,
                CeReceiverMaterial { kind: CeReceiverKind::Diffuse, spot: false }, rows, [r, g, b, 1.0], light.gel.as_ref());
            if let Some(bounds) = chosen.specular {
                let spot = specular::is_spot(definition);
                let (rows, gel) = if spot {
                    (halo1_specular_spot_light_constants(light.position, light.forward, light.up, light.radius),
                        light.gel.as_ref().or(definition.secondary_gel.as_ref()))
                } else {
                    (halo1_specular_light_constants(light.position, light.radius), None)
                };
                push(bounds, Halo1Slot::ReflectionMask, StageId::SpecularLights,
                    CeReceiverMaterial { kind: CeReceiverKind::Specular, spot }, rows, [rgb_brightness_halo1(light.color); 4], gel);
            }
        }
    }

    /// Every receiver entry over every opaque surface of the level: the opening
    /// camera may see no light, and the first to come into view would wait for
    /// its pipelines.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo1Game>) {
        let Some(runs) = cx.game.halo1().and_then(|view| view.surfaces.as_ref()).filter(|_| self.walls.is_some()) else { return };
        let indices = runs.indices(crate::render_methods::render_method_submit_halo1::LIGHTMAP);
        for (slot, id, material) in [
            (Halo1Slot::DynamicLights, StageId::DynamicLights, CeReceiverMaterial { kind: CeReceiverKind::Diffuse, spot: false }),
            (Halo1Slot::ReflectionMask, StageId::SpecularLights, CeReceiverMaterial { kind: CeReceiverKind::Specular, spot: false }),
            (Halo1Slot::ReflectionMask, StageId::SpecularLights, CeReceiverMaterial { kind: CeReceiverKind::Specular, spot: true }),
        ] {
            let overrides = material.draw([[0.0; 4]; 5], [0.0; 4], None);
            out.push(slot, StageDesc {
                targets: TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
                depth_read_only: true,
                ..StageDesc::draw(id, DrawStage {
                    entry: material.entry(), select: Select { tags: DrawableTags::STRUCTURE, pass: PassFilter::Opaque },
                    indices: Some(Arc::clone(&indices)), overrides: Some(Arc::new(overrides)), ..DrawStage::default()
                })
            });
        }
    }
}

impl LayerOutput for Halo1Lights {
    fn rebase(&mut self, _at: SceneBase) {}
}
