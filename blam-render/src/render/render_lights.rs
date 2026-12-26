//! Halo 3 and ODST light selection and material redraws.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::effects::effect_world::PartKey;
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::light_locations::{LightListing, LightPartition};
use blam_sim::objects::light_world::LightWorld;
use blam_sim::objects::lights::{Halo3Light, LightGeometry};
use blam_sim::objects::object_lights_halo3::H3LightDefinition;
use blam_sim::render::camera_fx_settings::{CameraFxValues, ExposureStops, SelfIllum};
use blam_sim::render::render_lights::{FadeWithoutPlaces, LightFalloff, SIMPLE_LIGHT_SLOTS, SimpleLightRows, halo3_gives_light, halo3_light_priority, simple_light_rows};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage};
use blam_sim::scenario::scenario_level_assembly::{LevelLight, LevelLightDefinition, LevelLightKind};
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, SphereTest, cross, distance, dot, minus, plus_scaled, sphere_test, unit_or_unchanged};
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_light_patterns::{LightImage, LightPattern, RerenderLight, RerenderRules, light_camera, rerender_stages, rerender_with_casters};
use crate::render::render_lights_reach::{carrier_shown, world_throttles};
use crate::render::render_lights_screen::{InlineLights, LightVolume, light_bounds};
use crate::render::render_mesh::PartKind;
use crate::render::render_receivers::{DrawAgain, ReceiverKinds, ReceiverQuery, draw_again};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_shadow_pass::CasterSet;
use crate::render::render_stages::TargetDesc;
use crate::render::render_view_features::{CollectedLight, CollectedLights, Halo3LightsView};
use crate::render::render_world::SimWorld;
use crate::render::shadow_rules::ShadowRules;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};
use crate::render_methods::gen3_entries::DYNAMIC_LIGHT;
use crate::render_methods::render_method_submit::MaterialTexture;

const SIMPLE_LIGHTS: usize = 6;
const EXPENSIVE_LIGHTS: usize = 2;
const MAP_SIDE: u32 = 512;

struct Placed {
    light: LevelLight,
    definition: Arc<LightDefinition>,
    geometry: LightGeometry,
    target: [f32; 3],
}

/// The placed lights and the walked-cluster index shared by the view's
/// simple-light rows and the material redraws.
pub struct Halo3Lights {
    placed: Vec<Placed>,
    listings: Option<Vec<Option<LightListing>>>,
    running: Vec<(PartKey, u32)>,
    live_ids: BTreeMap<PartKey, u32>,
    next_id: u32,
    revision: u64,
    partition: LightPartition,
    gels: HashMap<TagReference, MaterialTexture>,
    white: MaterialTexture,
    simple: usize,
    expensive: usize,
    shadows: bool,
    casters: Option<Arc<CasterSet>>,
    without_places: FadeWithoutPlaces,
}

impl Halo3Lights {
    pub fn load(cx: &LoadCx<'_>, _sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let throttles = world_throttles(cx);
        if throttles.set.flags.disable_dynamic_lights {
            return Ok(None);
        }
        let mut placed = Vec::new();
        let mut listings = cx.level.map(|_| Vec::new());
        if let Some(level) = cx.level {
            for light in &level.assembly.lights.lights {
                let LevelLightDefinition::Tag(tag) = &light.definition else { continue };
                if light.kind != LevelLightKind::Placed || light.cinematic_only {
                    continue;
                }
                let Some(definition) = cx.tags.noted(cx.tags.runtime::<LightDefinition>(tag, &())) else { continue };
                if !matches!(&*definition, LightDefinition::Halo3(_)) {
                    continue;
                }
                let (geometry, target) = light.halo3_shape(&level.level.scenario);
                placed.push(Placed { light: light.clone(), definition, geometry, target });
                if let Some(listings) = &mut listings {
                    listings.push(LightListing::of_level(&level.level, &light.search));
                }
            }
        }
        let definitions = cx.carried.lights.iter().map(|light| &light.definition).chain(&cx.effects.runnable().lights);
        if cx.level.is_none() && definitions.clone().all(|definition| !matches!(&**definition, LightDefinition::Halo3(_))) {
            return Ok(None);
        }
        let textures = cx.materials()?.textures;
        let sampler = SamplerState::bilinear_clamp();
        let white = textures.bitmap(cx.tags, None, DefaultImage::White, TextureKind::D2, sampler);
        let mut gels = HashMap::new();
        for definition in definitions.chain(placed.iter().map(|light| &light.definition)) {
            let LightDefinition::Halo3(light) = &**definition else { continue };
            let Some(gel) = &light.gel else { continue };
            gels.entry(gel.bitmap.clone()).or_insert_with(|| {
                let keyed = cx.tags.key(&gel.bitmap).ok().and_then(|tag| textures.get(cx.tags, &BitmapUse::Tag(tag), gel.image, TextureKind::D2, sampler));
                keyed.unwrap_or_else(|| textures.bitmap(cx.tags, Some(&gel.bitmap), DefaultImage::White, TextureKind::D2, sampler))
            });
        }
        let mut feature = Self {
            next_id: placed.len() as u32,
            placed,
            listings,
            running: Vec::new(),
            live_ids: BTreeMap::new(),
            revision: 0,
            partition: LightPartition::default(),
            gels,
            white,
            simple: throttles.inline_lights.min(SIMPLE_LIGHTS),
            expensive: throttles.rerender_lights.min(EXPENSIVE_LIGHTS),
            shadows: !throttles.set.flags.disable_dynamic_light_shadows,
            casters: None,
            without_places: if cx.game == Some(GameId::Halo3Odst) { FadeWithoutPlaces::FadeOut } else { FadeWithoutPlaces::Hold },
        };
        feature.list(&cx.effects.lights);
        Ok(Some(feature))
    }

    /// Called after merging the scene, when stand-ins have their final slots.
    pub(crate) fn use_casters(&mut self, casters: Arc<CasterSet>) {
        self.casters = Some(casters);
    }

    fn list(&mut self, world: &LightWorld) {
        self.revision = world.list_revision();
        let mut previous = std::mem::take(&mut self.live_ids);
        self.running.clear();
        let mut running = Vec::new();
        for light in world.iter() {
            let id = previous.remove(&light.key).unwrap_or_else(|| {
                let next = self.next_id;
                self.next_id = next.wrapping_add(1);
                next
            });
            self.live_ids.insert(light.key, id);
            self.running.push((light.key, id));
            running.push(light.listing.clone());
        }
        self.partition = self.listings.as_ref().map_or_else(
            || LightPartition::everywhere(self.running.len() as u32),
            |placed| LightPartition::new(placed.iter().cloned().chain(running)),
        );
    }

    fn listed(&self, cx: &ViewContext<'_>) -> Vec<u32> {
        let mut found = Vec::new();
        if let Some(walk) = cx.visible.and_then(|visible| visible.walk.as_deref()) {
            use blam_sim::visibility::visibility_projections_and_volumes::{self as volumes, visibility_volume_test_sphere};
            let clusters: Vec<_> = walk.region.clusters.iter().map(|reached| reached.cluster).collect();
            self.partition.collect(&clusters, &|at, sphere| {
                let center = blam_sim::structures::cluster_partitions::engine_point(sphere.center);
                walk.region.cluster_volumes(&walk.region.clusters[at]).iter().any(|volume| {
                    visibility_volume_test_sphere(volume, center, sphere.radius) != volumes::SphereTest::Outside
                })
            }, &mut found);
        } else {
            found.extend((0..(self.placed.len() + self.running.len()) as u32).filter(|&light| self.partition.is_located(light)));
        }
        found
    }

    /// The lights that shine in the view, in the order in which the game collects
    /// them. What a light cannot be drawn for still
    /// leaves it its place and its flare.
    fn collected<'a>(&'a self, cx: &'a ViewContext<'_>, scale: f32) -> Vec<(CollectedLight, Shining<'a>)> {
        self.listed(cx)
            .into_iter()
            .filter_map(|index| Some((self.identity(index)?, self.shining(cx, index, scale)?)))
            .collect()
    }

    fn identity(&self, index: u32) -> Option<CollectedLight> {
        match self.placed.get(index as usize) {
            Some(placed) => Some(CollectedLight::Level(placed.light.source)),
            None => self.running.get(index as usize - self.placed.len()).map(|&(key, _)| CollectedLight::Running(key)),
        }
    }

    fn shining<'a>(&'a self, cx: &'a ViewContext<'_>, index: u32, scale: f32) -> Option<Shining<'a>> {
        if let Some(placed) = self.placed.get(index as usize) {
            let LightDefinition::Halo3(definition) = &*placed.definition else { return None };
            let light = &placed.light;
            let lit = Halo3Light {
                position: light.position,
                forward: light.forward,
                up: light.up,
                target: placed.target,
                geometry: placed.geometry,
                color: definition.color_at(cx.time as f32),
                gel: definition.gel.clone(),
            };
            return Shining::new(index, definition, lit, light.casts_shadow, scale, &cx.input.view);
        }
        let &(key, id) = self.running.get(index as usize - self.placed.len())?;
        let light = cx.sim.effects.lights.get(key)?;
        if light.object.is_some_and(|owner| !carrier_shown(cx.input, cx.world.objects.objects(), owner)) {
            return None;
        }
        let (Some(LitLight::Halo3(lit)), LightDefinition::Halo3(definition)) =
            (&light.lit, &**cx.sim.effects.lights.definition(key)?) else { return None };
        Shining::new(id, definition, lit.clone(), !light.policy.no_shadow, scale, &cx.input.view)
    }

    fn redraw(&self, cx: &ViewContext<'_>, light: &Shining<'_>, strength: f32) -> Option<RerenderLight> {
        let color = light.color(strength);
        let lit = &light.lit;
        let shape = lit.geometry;
        let orthographic = shape.field_of_view < 0.0001;
        let half_angle = if orthographic { 0.0 } else { 0.5 * shape.field_of_view };
        let tangent = half_angle.tan();
        let aspect = if shape.height_scale > 0.0 { shape.height_scale } else { 1.0 };
        let width = shape.near_width.max(0.0001);
        let tip = if orthographic { 0.0 } else { width * 0.5 / tangent };
        let delta = minus(lit.target, lit.position);
        let ahead = dot(lit.forward, delta);
        let skew = if ahead > 1e-6 { delta.map(|axis| axis / ahead) } else { lit.forward };
        let apex = plus_scaled(lit.position, skew, -tip);
        let reach = shape.cutoff + tip;
        if reach <= 0.0 || !reach.is_finite() {
            return None;
        }
        // The redraw covers the authored frustum; it isn't a light-volume mesh,
        // so the closed cone mesh's minimum angle does not apply.
        let volume = LightVolume::Cone { apex, axis: lit.forward, reach, half_angle };
        let sphere = light.bounds;
        let scissor = light_bounds(&cx.input.view, &LightVolume::sphere(sphere.center, sphere.radius)?)?.scissor;
        let image = lit.gel.as_ref().and_then(|gel| self.gels.get(&gel.bitmap)).unwrap_or(&self.white).clone();
        let scale = if orthographic { width * 0.5 } else { tangent };
        let rows = projection_rows(apex, lit.forward, lit.up, skew, scale, aspect, orthographic);
        let pattern = LightPattern { image: LightImage::Flat(image), rows, scroll: [0.0; 2] };
        let want = ReceiverKinds { structure: !light.definition.only_objects, instances: !light.definition.only_objects, objects: true, transparents: false };
        let mut redraw = RerenderLight {
            light: light.id,
            color,
            volume,
            scissor,
            receivers: Arc::new(DrawAgain::default()),
            pattern: Some(Arc::new(pattern)),
            shadow: (self.shadows && light.casts_shadow && cx.input.layers.shown(Layer::Shadows)).then_some(u32::from(light.definition.only_objects)),
            constants: light.rows_at(strength, apex, unit_or_unchanged(skew), shape),
        };
        let planes = light_camera(&redraw, &self.rules(), true).and_then(|view| view.frustum().try_into().ok());
        let mut receivers = draw_again(&ReceiverQuery { world: cx.world, visible: cx.visible, sphere, planes: planes.as_ref(), want });
        receivers.instances.retain(|&(slot, _)| cx.input.shows(cx.world, slot));
        redraw.receivers = Arc::new(receivers);
        Some(redraw)
    }

    fn rules(&self) -> RerenderRules {
        let lamp = ShadowRules::HALO3.lamp;
        RerenderRules {
            entry: DYNAMIC_LIGHT,
            // The budget controls admission; lights already fading out and
            // those marked never-culled still draw.
            cap: usize::MAX,
            map_side: MAP_SIDE,
            near: lamp.map_or(0.001, |rule| rule.near),
            bias: lamp.map_or(0.0, |rule| rule.bias),
        }
    }
}

impl LayerOutput for Halo3Lights {
    fn rebase(&mut self, _at: SceneBase) {}
}

/// How bright every light of a view is, however it is drawn: as
/// self-illumination, so a light does not rise with the exposure of a dark
/// place (Halo 3 Sapien `0x1407EDE80` sets it, ODST Sapien `0x140878479`,
/// Reach Sapien `0x140B991D0`; Halo 3's `0x14083E640` and `0x14083F310` and
/// Reach's `0x140B956D0` multiply a light's color by it). Halo 4 sets it as
/// well (`0x140C7F5D0`), but nothing there reads it.
pub(crate) fn light_scale(stops: f32, effects: &CameraFxValues) -> f32 {
    ExposureStops { stops, illum: SelfIllum { preferred: effects.self_illum_preferred, scale: effects.self_illum_scale } }.illum_scale()
}

struct Shining<'a> {
    id: u32,
    definition: &'a H3LightDefinition,
    lit: Halo3Light,
    casts_shadow: bool,
    bounds: BoundingSphere,
    priority: f32,
    distance_fade: f32,
    /// [`light_scale`].
    scale: f32,
}

impl<'a> Shining<'a> {
    fn new(id: u32, definition: &'a H3LightDefinition, lit: Halo3Light, casts_shadow: bool, scale: f32, view: &View) -> Option<Self> {
        let sphere = lit.size_sphere();
        let (priority, distance_fade) = halo3_light_priority(definition.priority, &sphere, view);
        (!definition.first_person_only
            && halo3_gives_light(lit.color, distance_fade)
            && sphere.radius > 1e-4)
            .then_some(Self { id, definition, lit, casts_shadow, bounds: sphere, priority, distance_fade, scale })
    }

    /// One with its own shadow map and gel is drawn through a camera, which only a
    /// cone narrower than half a turn gives.
    fn drawable(&self) -> bool {
        !self.definition.allow_shadows_and_gels || (self.lit.geometry.frustum && self.lit.geometry.field_of_view < std::f32::consts::PI - 1e-4)
    }

    /// `never priority cull` spares a light the ranking, not its fade by
    /// distance (Halo 3 Sapien `0x14083EBAA`, ODST Sapien `0x1408C6E2C`).
    fn color(&self, strength: f32) -> [f32; 3] {
        let fade = self.distance_fade * strength;
        self.lit.color.map(|value| value * fade * fade * self.scale)
    }

    fn expensive(&self) -> bool {
        self.definition.allow_shadows_and_gels && self.lit.geometry.frustum
    }

    fn rows(&self, strength: f32) -> [[f32; 4]; 5] {
        let tag = self.definition;
        self.rows_at(strength, self.lit.position, self.lit.forward, tag.shape)
    }

    fn rows_at(&self, strength: f32, position: [f32; 3], direction: [f32; 3], shape: LightGeometry) -> [[f32; 4]; 5] {
        let tag = self.definition;
        simple_light_rows(position, direction, self.color(strength), LightFalloff {
            size: tag.diffusion,
            max_distance: shape.cutoff,
            cone: if shape.frustum { shape.field_of_view } else { std::f32::consts::TAU },
            smoothness: tag.smoothness,
            spherical: tag.spherical,
        })
    }
}

fn projection_rows(
    apex: [f32; 3], forward: [f32; 3], up: [f32; 3], skew: [f32; 3], scale: f32, aspect: f32, orthographic: bool,
) -> [[f32; 4]; 3] {
    let axis = |v: [f32; 3]| [v[0], v[1], v[2], -dot(v, apex)];
    let left = unit_or_unchanged(cross(up, forward));
    let up = unit_or_unchanged(cross(forward, left));
    let sheared = |across| plus_scaled(across, forward, -dot(across, skew));
    let along = if orthographic { [0.0, 0.0, 0.0, 1.0] } else { axis(forward) };
    let [left, up] = [sheared(left), sheared(up)].map(axis);
    let row = |axis: [f32; 4], scale: f32| std::array::from_fn(|i| 0.5 * (along[i] - axis[i] / scale));
    [row(left, scale), row(up.map(|axis| -axis), scale * aspect), along]
}

impl FrameFeature<Halo3Game> for Halo3Lights {
    fn step(&mut self, _cx: &StepContext<'_>, sim: &mut SimWorld) {
        if sim.effects.lights.list_revision() != self.revision {
            self.list(&sim.effects.lights);
        }
    }

    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        let frustum = cx.input.view.frustum();
        let scale = light_scale(cx.exposure.stops, &out.camera_effects);
        let lights = self.collected(cx, scale);
        let collected = Some(CollectedLights::new(lights.iter().map(|&(light, _)| light)));
        if cx.input.studio.as_ref().is_some_and(|studio| !studio.switches.lights) {
            out.lights.collected = collected;
            return;
        }
        let lights: Vec<_> = lights
            .into_iter()
            .map(|(_, light)| light)
            .filter(|light| light.drawable() && sphere_test(&frustum, &light.bounds) != SphereTest::Outside)
            .collect();
        let mut records = InlineLights::default();
        let mut simple = SimpleLightRows::default();
        let mut rerender = Vec::new();
        let mut strengths = BTreeMap::new();
        for (expensive, cap) in [(false, self.simple), (true, self.expensive)] {
            if cap == 0 {
                continue;
            }
            let list = || lights.iter().filter(|light| light.expensive() == expensive);
            let mut chosen: Vec<_> = list().filter(|light| light.definition.never_priority_cull).map(|light| (light.id, 1.0)).collect();
            let places = cap.saturating_sub(chosen.len());
            let ranked: Vec<_> = list().filter(|light| !light.definition.never_priority_cull).map(|light| (light.id, light.priority)).collect();
            state.light.fades.frame(&ranked, places, self.without_places, cx.dt, &mut chosen);
            for (id, fade) in chosen {
                let Some(light) = lights.iter().find(|light| light.id == id) else { continue };
                if expensive {
                    strengths.insert(id, fade);
                    if let Some(draw) = self.redraw(cx, light, fade) {
                        rerender.push(draw);
                    }
                } else if records.rows.len() < SIMPLE_LIGHT_SLOTS {
                    records.rows.push(light.rows(fade));
                }
            }
        }
        simple.count = records.rows.len() as u32;
        for (destination, source) in simple.rows.as_chunks_mut::<5>().0.iter_mut().zip(&records.rows) {
            *destination = *source;
        }
        if let Some(visible) = cx.visible {
            let own = records.rows.len();
            for &(slot, _) in &visible.set.instances {
                let row = cx.world.instance(slot);
                if row.object.is_none() || !cx.world.mesh(row.mesh).desc.parts.iter().any(|part| part.kind != PartKind::Opaque) {
                    continue;
                }
                let sphere = cx.world.sphere(slot);
                let extra: Vec<_> = lights.iter().filter_map(|light| {
                    let fade = *strengths.get(&light.id)?;
                    let bounds = light.bounds;
                    (distance(bounds.center, sphere.center) <= bounds.radius + sphere.radius).then(|| light.rows(fade))
                }).take(SIMPLE_LIGHT_SLOTS - own).collect();
                if !extra.is_empty() {
                    let first = records.rows.len();
                    records.rows.extend_from_within(..own);
                    records.rows.extend(extra);
                    records.by_slot.push((slot, first as u32, (records.rows.len() - first) as u8));
                }
            }
            records.by_slot.sort_unstable();
        }
        out.lights = Halo3LightsView { collected, simple, inline: Arc::new(records), rerender: rerender.into() };
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if self.shadows && self.expensive > 0 {
            out.push(TargetDesc::sized(TargetId::LightShadowMap, wgpu::TextureFormat::Depth32Float, [MAP_SIDE; 2]));
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let Some(view) = cx.game.halo3() else { return };
        if let Some(casters) = &self.casters {
            rerender_with_casters(cx, &view.lights.rerender, &self.rules(), Halo3Slot::Lights, out, |light, view, slots| {
                casters.of_redraw(cx.world, &view.frustum(), light.shadow == Some(1), slots);
            });
        } else {
            rerender_stages(cx, &view.lights.rerender, &self.rules(), Halo3Slot::Lights, out);
        }
    }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        if let Some(casters) = &mut self.casters {
            Arc::make_mut(casters).edited(cx.world.instances, edit);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        if self.expensive == 0 {
            return;
        }
        use crate::render::render_instance::DrawableTags;
        let geometry = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE).union(DrawableTags::OBJECT);
        let receivers = cx.visible.set.instances.iter().copied()
            .filter(|&(slot, _)| cx.world.instance(slot).tags.intersects(geometry)).collect();
        let [width, height] = cx.input.view.size;
        let light = RerenderLight {
            light: 0,
            color: [0.0; 3],
            volume: LightVolume::Cone { apex: cx.input.view.position, axis: cx.input.view.forward, reach: 1.0, half_angle: 0.5 },
            scissor: [0, 0, width, height],
            receivers: Arc::new(DrawAgain { instances: receivers, parts: Arc::default() }),
            pattern: None,
            shadow: self.shadows.then_some(0),
            constants: [[0.0; 4]; 5],
        };
        rerender_with_casters(cx, &[light], &self.rules(), Halo3Slot::Lights, out, |_, _, slots| {
            slots.extend(cx.world.instances.iter().filter_map(|(slot, row)| row.tags.intersects(crate::render::render_instance::DrawableTags::SHADOW_CASTER).then_some(slot)));
        });
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        visit(self.white.clone(), TextureKind::D2);
        let mut entries: Vec<_> = self.gels.iter().collect();
        entries.sort_by(|(a, _), (b, _)| a.path.cmp(&b.path));
        for (_, texture) in entries {
            visit(texture.clone(), TextureKind::D2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gel_covers_a_rectangular_frustum() {
        let rows = projection_rows([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 0.5, 2.0, false);
        let at = |p| rows.map(|[x, y, z, w]| dot([x, y, z], p) + w);
        assert_eq!(at([5.0, 2.0, 3.0]), [2.0, 2.0, 4.0]);
        assert_eq!(at([5.0, 4.0, 7.0]), [0.0, 4.0, 4.0]);
        assert_eq!(at([5.0, 0.0, -1.0]), [4.0, 0.0, 4.0]);
    }

    #[test]
    fn a_skewed_lights_authored_ray_stays_in_the_middle_of_the_gel() {
        let rows = projection_rows([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.25, -0.5], 0.5, 2.0, false);
        let at = |p| rows.map(|[x, y, z, w]| dot([x, y, z], p) + w);
        assert_eq!(at([4.0, 1.0, -2.0]), [2.0, 2.0, 4.0]);
    }

    #[test]
    fn a_parallel_beams_picture_keeps_the_same_size_with_distance() {
        let rows = projection_rows([0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], 1.0, 2.0, true);
        let at = |p| rows.map(|[x, y, z, w]| dot([x, y, z], p) + w);
        assert_eq!(at([4.0, 1.0, -2.0]), [0.0, 0.0, 1.0]);
        assert_eq!(at([8.0, 1.0, -2.0]), [0.0, 0.0, 1.0]);
    }
}
