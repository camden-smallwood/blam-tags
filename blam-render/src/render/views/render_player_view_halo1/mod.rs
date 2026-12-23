//! The Halo CE frame shared by levels and the object studio.

mod color_correction;
mod level_view;
mod mirror;
mod receiver_window;

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_sim::visibility::visibility_portal_traversal_halo1::CeVisibility;
use blam_tags::game::GameId;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_render_targets::{DEPTH_CLEAR, LDR_FORMAT};
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo1Slot;
use crate::render::render_game_frame::{ExposureRule, FrameContext, FrameFeature, GameFrame, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, PartChoice};
use crate::render::render_layer_filter::{AvailableLayers, FeatureList, Layer, available, hide_layers};
use crate::render::render_lights_halo1::point_overrides;
use crate::render::render_mesh::{MeshEntry, MeshPart};
use crate::render::render_object_layer::{ObjectLayer, ObjectView};
use crate::render::render_objects_halo1::CeModelRules;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::{EditReport, WorldEditor};
use crate::render::render_stages::{
    ClearValues, DrawOrder, DrawStage, FrameDesc, PassFilter, Read, Select, StageDesc, StageKind, StageParts, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_structure_halo1::surfaces::{SurfaceFlags, SurfaceGeometry, SurfaceRuns};
use crate::render::render_studio::Backdrop;
use crate::render::render_transparents_halo1::RIPPLE_TARGET;
use crate::render::render_visibility::{VisibleLevel, WalkLimit, walk_level};
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::views::game_views::{Halo1Game, Halo1View, MirrorView};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_view_frame::{ExposureValue, GameView, GameViewState};
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};
use crate::render_methods::render_method_submit_halo1::{CAMOUFLAGE, CAMOUFLAGE_DEPTH, DECAL, OPAQUE, TRANSPARENT};

use self::color_correction::ColorCorrection;
use self::mirror::Mirrors;

type Objects = ObjectLayer<CeModelRules>;
const BEHIND: TargetRef = TargetRef::Frame(TargetId::Behind);

#[derive(Default)]
pub(super) struct Halo1Features {
    list: FeatureList<Halo1Game>,
    layers: Vec<Layer>,
}

impl Halo1Features {
    pub(super) fn push(&mut self, layer: Option<Layer>, feature: Option<impl FrameFeature<Halo1Game> + 'static>) {
        if let Some(feature) = feature {
            self.layers.extend(layer);
            self.list.push(layer, feature);
        }
    }
}

pub(super) struct FrameParts {
    pub level: Option<LoadedLevel>,
    pub surfaces: Option<Arc<SurfaceGeometry>>,
    pub objects: Option<Objects>,
    pub skies: Option<Objects>,
    pub features: Halo1Features,
    pub editor: Option<Arc<dyn WorldEditor>>,
}

pub struct Halo1Frame {
    parts: FrameParts,
    mirrors: Option<Mirrors>,
    color_correction: Option<ColorCorrection>,
    available: AvailableLayers,
    camo_materials: Vec<bool>,
}

impl Halo1Frame {
    pub(super) fn new(cx: &LoadCx<'_>, scene: &Scene, mut parts: FrameParts) -> Self {
        let mirrors = parts.level.as_ref().and_then(|level| Mirrors::load(level, scene, cx.states));
        parts.features.layers.extend(mirrors.as_ref().map(|_| Layer::Mirrors));
        let available = Self::available(&parts.features, scene.instances.iter());
        let color_correction = ColorCorrection::of(cx);
        let camo_materials = scene.materials.iter().map(camo_material).collect();
        Self { parts, mirrors, color_correction, available, camo_materials }
    }

    fn available<'a>(features: &Halo1Features, instances: impl Iterator<Item = &'a Instance>) -> AvailableLayers {
        available(Some(GameId::HaloCe), instances.map(|row| row.layer).chain(features.layers.iter().copied()))
    }

    fn surface_runs(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, previous: Option<&Arc<SurfaceRuns>>) -> Option<Arc<SurfaceRuns>> {
        let geometry = self.parts.surfaces.as_ref()?;
        let level = self.parts.level.as_ref()?;
        let flags = if cx.input.all_clusters {
            SurfaceFlags::default()
        } else {
            let seen = visible.walk.as_ref().and_then(|walk| {
                let far = walk.far.or(CameraRules::HALO1.far)?;
                Some(CeVisibility::from_region(&walk.region, &walk.projection, far))
            }).unwrap_or_default();
            SurfaceFlags::of(level, &seen)
        };
        Some(geometry.visible(&flags, previous))
    }

    fn stages(&self, cx: &FrameContext<'_>, warm: bool) -> FrameDesc {
        let mut stages = StageList::<Halo1Game>::new();
        stages.push(Halo1Slot::Clear, self.clear(cx));
        let mut targets = self.parts.features.list.targets(cx);

        if self.parts.objects.is_some() && (warm || cx.input.layers.shown(Layer::Objects)) {
            let objects = DrawableTags::OBJECT;
            stages.push(Halo1Slot::Objects, picture_draw(StageId::Objects, OPAQUE, objects, PassFilter::Opaque, DrawOrder::StateSorted));
            stages.push(Halo1Slot::ObjectDecals, picture_draw(StageId::ObjectDecals, DECAL, objects, PassFilter::All, DrawOrder::AsListed));
            let camouflaged = self.camouflaged(cx, warm);
            if !camouflaged.is_empty() {
                targets.push(TargetDesc::full(TargetId::Behind, LDR_FORMAT));
                stages.push(Halo1Slot::FrameCopy, StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, BEHIND));
                let parts = Some(Arc::new(StageParts(camouflaged)));
                let camo = |entry| DrawStage {
                    select: Select { tags: objects, pass: PassFilter::Opaque },
                    entry,
                    parts: parts.clone(),
                    order: DrawOrder::AsListed,
                    ..DrawStage::default()
                };
                stages.push(Halo1Slot::Transparents, StageDesc {
                    targets: picture(),
                    ..StageDesc::draw(StageId::CamoDepth, camo(CAMOUFLAGE_DEPTH))
                });
                stages.push(Halo1Slot::Transparents, StageDesc {
                    targets: picture(),
                    reads: vec![(BEHIND, Read::Material)],
                    ..StageDesc::draw(StageId::Camo, camo(CAMOUFLAGE))
                });
            }
        }

        self.parts.features.list.stages(cx, warm, &mut stages);
        // The ripple picture shares the Sky slot and must be ready before any
        // sky shader samples it.
        if self.parts.skies.is_some() && (warm || cx.input.layers.shown(Layer::Sky)) {
            let sky = sky_camera(cx.input.view);
            let draw = picture_draw(StageId::Sky, TRANSPARENT, DrawableTags::SKY, PassFilter::All, DrawOrder::AsListed);
            stages.push(Halo1Slot::Sky, StageDesc {
                view: Some(Arc::new(StageView { view: sky, visible: None, viewport: None })),
                ..draw
            });
        }
        let mut stages = join_transparents(stages.finish());
        if stages.iter().any(|stage| stage.id == StageId::RippleSlope) {
            for stage in &mut stages {
                if matches!(stage.id, StageId::Sky | StageId::StructureTransparent | StageId::Water | StageId::Transparents) {
                    // The DX9 material binds this through an extern, which
                    // the planner's preloaded image list cannot discover.
                    stage.reads.push((RIPPLE_TARGET, Read::Sample));
                }
            }
        }
        if let Some(view) = cx.game.halo1() {
            let points = point_overrides(cx, &view.lights.lights);
            if !points.values.is_empty() {
                for stage in &mut stages {
                    let StageKind::Draw(draw) = &mut stage.kind else { continue };
                    if !draw.select.tags.intersects(DrawableTags::OBJECT) || !matches!(draw.entry, OPAQUE | DECAL | TRANSPARENT | CAMOUFLAGE) {
                        continue;
                    }
                    if let Some(overrides) = &mut draw.overrides {
                        Arc::make_mut(overrides).values.extend(points.values.iter().cloned());
                    } else {
                        draw.overrides = Some(Arc::clone(&points));
                    }
                }
            }
        }
        FrameDesc { targets, stages, ..FrameDesc::default() }
    }

    fn clear(&self, cx: &FrameContext<'_>) -> StageDesc {
        let color = match cx.input.studio.as_deref().map(|studio| studio.backdrop) {
            Some(Backdrop::Theme([r, g, b])) => [r, g, b, 1.0].map(f64::from),
            Some(Backdrop::Clear) => [0.0; 4],
            None => {
                let rgb = if cx.input.layers.shown(Layer::Fog) {
                    cx.game.halo1().map(|game| game.fog.clear_color())
                } else {
                    None
                }.or_else(|| {
                    let ce = self.parts.level.as_ref()?.assembly.halo1()?;
                    Some(level_view::atmosphere_color(ce, cx.visible.start))
                }).unwrap_or_default();
                [rgb[0], rgb[1], rgb[2], 1.0].map(f64::from)
            }
        };
        StageDesc {
            targets: picture(),
            clear: Some(ClearValues { color: Some(color), depth: Some(DEPTH_CLEAR), stencil: Some(0) }),
            ..StageDesc::clear(StageId::Clear)
        }
    }

    fn active_camo(&self, cx: &FrameContext<'_>, row: &Instance, warm: bool) -> bool {
        row.tags.intersects(DrawableTags::OBJECT) && row.object.is_some_and(|object| {
            warm || cx.input.studio.as_deref().map_or_else(|| cx.world.objects.row(object).camo > 0.0, |studio| studio.switches.camo)
        })
    }

    /// Only parts that answer camouflage may read the copy. Checking the
    /// visible part choice first avoids a copy for an absent LOD/permutation.
    fn camouflaged(&self, cx: &FrameContext<'_>, warm: bool) -> Vec<(u32, Arc<[u16]>)> {
        let mut parts: Vec<_> = cx.visible.set.instances.iter().filter_map(|&(slot, _)| {
            let row = cx.world.instance(slot);
            if !self.active_camo(cx, row, warm) {
                return None;
            }
            let selected = matching_parts(cx.world, cx.visible, slot, |part| {
                PassFilter::Opaque.admits(part.kind) && self.has_camo(part.material.0)
            });
            (!selected.is_empty()).then(|| (slot, Arc::from(selected)))
        }).collect();
        parts.sort_unstable_by_key(|(slot, _)| *slot);
        parts
    }

    fn has_camo(&self, material: u32) -> bool {
        self.camo_materials.get(material as usize).copied().unwrap_or(false)
    }

    fn compose(&self, cx: &FrameContext<'_>, warm: bool) -> FrameDesc {
        let mut frame = self.stages(cx, warm);
        if let Some(game) = cx.game.halo1()
            && let Some(reflected) = game.mirror.as_deref()
            && let Some(rectangle) = self.mirrors.as_ref().and_then(|mirrors| {
                if warm {
                    let [width, height] = cx.input.view.size;
                    Some([0, 0, width.max(1), height.max(1)])
                } else {
                    mirrors.rectangle(&cx.input.view, game)
                }
            })
        {
            let input = mirror::reflected_input(cx.input, reflected.view);
            let view = receiver_window::reflected_view(cx, &input, reflected, game.sky, &self.parts.features.list);
            let mirror_cx = FrameContext { input: &input, visible: &reflected.visible, game: &view, ..*cx };
            let mut reflection = self.stages(&mirror_cx, warm);
            frame.targets.extend(mirror::targets(cx.caps.depth));
            for target in reflection.targets {
                if !frame.targets.contains(&target) {
                    frame.targets.push(target);
                }
            }
            frame.shaders.append(&mut reflection.shaders);
            let mut stages = StageList::<Halo1Game>::new();
            stages.push(Halo1Slot::MirrorViews, mirror::clear(reflected.fog.clear_color()));
            for stage in mirror::stages(reflected, rectangle, reflection.stages) {
                stages.push(Halo1Slot::MirrorViews, stage);
            }
            frame.stages.splice(..0, stages.finish());
        }
        if let Some(correction) = &self.color_correction {
            correction.append(&mut frame);
        }
        frame
    }
}

impl GameFrame for Halo1Frame {
    fn step(&mut self, cx: &StepContext<'_>, sim: &mut SimWorld) {
        for layer in [&mut self.parts.skies, &mut self.parts.objects].into_iter().flatten() {
            FrameFeature::<Halo1Game>::step(layer, cx, sim);
        }
        self.parts.features.list.step(cx, sim);
        if let (Some(mirrors), Some(level)) = (&mut self.mirrors, &self.parts.level) {
            mirrors.step(level, cx.world.objects);
        }
    }

    fn visible(&self, cx: &ViewContext<'_>, cluster: &mut CameraClusterState, state: &mut GameViewState) -> VisibleLevel {
        let assembly = self.parts.level.as_ref().and_then(|level| level.assembly.halo1());
        let mut visible = walk_level(cx, cluster, |start| {
            assembly.map_or(WalkLimit::default(), |ce| level_view::walk_limit(ce, start, &cx.input.view))
        });
        if let Some(skies) = &self.parts.skies {
            let sky = assembly.zip(visible.start).and_then(|(ce, start)| level_view::visible_sky(ce, start));
            skies.show_sky(&mut visible, sky);
        }
        if let Some(state) = state.halo1_mut() {
            if let Some(objects) = &self.parts.objects {
                state.objects = ObjectView::choose(cx, objects, &state.objects, &mut visible);
            }
            state.surfaces = self.surface_runs(cx, &visible, state.surfaces.as_ref());
        }
        hide_layers(&mut visible, cx.world, cx.input.layers);
        visible
    }

    fn view(&self, cx: &ViewContext<'_>, visible: &VisibleLevel, state: &mut GameViewState, _exposure: ExposureValue) -> GameView {
        let mut out = Halo1View { color_correction: self.color_correction.is_some(), ..Halo1View::default() };
        if let Some(state) = state.halo1_mut() {
            out.objects = state.objects.clone();
            if cx.input.layers.shown(Layer::Structure) {
                out.surfaces = state.surfaces.clone().or_else(|| self.surface_runs(cx, visible, None));
            }
            if let Some(assembly) = self.parts.level.as_ref().and_then(|level| level.assembly.halo1()) {
                out.sky = visible.start.and_then(|start| level_view::visible_sky(assembly, start));
            }
            self.parts.features.list.view(cx, state, &mut out);
            if cx.input.layers.shown(Layer::Mirrors)
                && let (Some(mirrors), Some(level), Some(surfaces)) = (&self.mirrors, &self.parts.level, &self.parts.surfaces)
            {
                out.mirror = mirrors.reflect(cx, level, surfaces, self.parts.objects.as_ref(), &out);
            }
        }
        GameView::Halo1(Box::new(out))
    }

    fn frame(&self, cx: &FrameContext<'_>) -> FrameDesc {
        match cx.input.color {
            Some(color) if color != DebugColor::Game => plain_level_frame(cx, color),
            Some(_) | None => self.compose(cx, false),
        }
    }

    fn warm(&self, cx: &FrameContext<'_>, images: &mut dyn FnMut(MaterialTexture, TextureKind)) -> FrameDesc {
        self.parts.features.list.images(cx, images);
        if self.mirrors.is_some() && cx.game.halo1().is_some_and(|game| game.mirror.is_none()) {
            let warm = ViewContext {
                grain_frame: 0,
                world: cx.world, sim: cx.sim, input: cx.input, time: f64::from(cx.time), dt: 0.0, visible: Some(cx.visible), exposure: cx.exposure,
            };
            let mut state = self.new_view_state();
            let mut game = self.view(&warm, cx.visible, &mut state, cx.exposure);
            if let GameView::Halo1(out) = &mut game
                && out.mirror.is_none()
                && let Some(surfaces) = &out.surfaces
            {
                // The load has mirrors even when the opening camera cannot
                // see one. Prepare their pipelines using the uncut warm set.
                out.mirror = Some(Arc::new(MirrorView {
                    view: cx.input.view,
                    far: CameraRules::HALO1.far.unwrap_or(out.fog.z_far),
                    visible: cx.visible.clone(),
                    lighting_visibility: None,
                    surfaces: Arc::clone(surfaces),
                    objects: out.objects.clone(),
                    fog: out.fog,
                }));
            }
            return self.compose(&FrameContext { game: &game, ..*cx }, true);
        }
        self.compose(cx, true)
    }

    fn exposure_rule(&self) -> Option<Box<dyn ExposureRule>> { None }

    fn new_view_state(&self) -> GameViewState { GameViewState::Halo1(Box::default()) }

    fn editor(&self) -> Option<Arc<dyn WorldEditor>> { self.parts.editor.clone() }

    fn layers(&self) -> AvailableLayers { self.available }

    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        for layer in [&mut self.parts.skies, &mut self.parts.objects].into_iter().flatten() {
            FrameFeature::<Halo1Game>::edited(layer, cx, edit);
        }
        self.parts.features.list.edited(cx, edit);
        if !edit.moved_only {
            self.available = Self::available(&self.parts.features, cx.world.instances.iter().map(|(_, row)| row));
            self.camo_materials = cx.world.assets.materials.iter().map(camo_material).collect();
        }
        if let (Some(mirrors), Some(level)) = (&mut self.mirrors, &self.parts.level) {
            mirrors.edited(cx.world, level, !edit.materials.is_empty());
        }
    }

    fn notes(&self) -> Vec<String> { Vec::new() }
}

/// The surface stage supplies the BSP indices, including mirror glass, and
/// the sprite features supply their packed records. The planner sorts the
/// records alongside the mesh parts only when they share a draw stage.
fn join_transparents(mut stages: Vec<StageDesc>) -> Vec<StageDesc> {
    let Some(first) = stages.iter().position(|stage| {
        stage.id == StageId::Transparents && matches!(&stage.kind, StageKind::Draw(draw) if draw.entry == TRANSPARENT && draw.select.tags != DrawableTags::default())
    }) else { return stages };
    let (before, after) = stages.split_at_mut(first + 1);
    let picture = &mut before[first];
    let StageKind::Draw(surface) = &mut picture.kind else { return stages };
    let mut merged = 0;
    for stage in after.iter_mut() {
        let StageKind::Draw(sprites) = &mut stage.kind else { break };
        if stage.id != StageId::Transparents || stage.targets != picture.targets || sprites.entry != surface.entry || sprites.select.tags != DrawableTags::default() {
            break;
        }
        surface.effects.append(&mut sprites.effects);
        picture.reads.append(&mut stage.reads);
        merged += 1;
    }
    stages.drain(first + 1..first + 1 + merged);
    stages
}

pub(crate) fn matching_parts(world: WorldRef<'_>, visible: &VisibleLevel, slot: u32, matches: impl Fn(&MeshPart) -> bool) -> Vec<u16> {
    let row = world.instance(slot);
    let Some(MeshEntry { desc, .. }) = world.assets.meshes.get(row.mesh.0 as usize) else { return Vec::new() };
    let accepts = |part: &u16| desc.parts.get(usize::from(*part)).is_some_and(&matches);
    if let Some(parts) = visible.set.parts_of(slot) {
        return parts.iter().copied().filter(accepts).collect();
    }
    match &row.parts {
        PartChoice::All => (0..desc.parts.len()).filter_map(|number| u16::try_from(number).ok()).filter(accepts).collect(),
        PartChoice::Some(parts) => parts.iter().copied().filter(accepts).collect(),
        PartChoice::None => Vec::new(),
    }
}

fn camo_material(material: &MaterialEntry) -> bool {
    let mut found = false;
    material.passes.passes(&mut |entry, _, _| found |= entry == CAMOUFLAGE);
    found
}

fn picture() -> TargetSet {
    TargetSet { color: vec![TargetRef::Ldr], depth: Some(TargetRef::Depth), inputs: Vec::new() }
}

fn picture_draw(id: StageId, entry: EntryName, tags: DrawableTags, pass: PassFilter, order: DrawOrder) -> StageDesc {
    let draw = DrawStage { select: Select { tags, pass }, entry, order, ..DrawStage::default() };
    StageDesc { targets: picture(), ..StageDesc::draw(id, draw) }
}

fn sky_camera(view: View) -> View {
    // The CE material already places the sky around this eye at 1/1024 scale
    // (Sapien 0x673290). Keep the view transform and only change the planes.
    let (near, far) = CameraRules::HALO1.sky_planes;
    view.with_planes(near, far)
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::render_view::{look_along, reversed_projection};

    use crate::effects::effect_feed::EffectStage;
    use crate::render::render_transparents_halo1::ce_effect_stage;
    use crate::render_methods::render_method_submit::StorageData;

    #[test]
    fn mesh_transparency_weather_and_effects_share_one_sorted_stage() {
        let effect = || ce_effect_stage(Arc::new(EffectStage::new(
            Vec::new(), Vec::new(), StorageData::new(Arc::from([])), Default::default(), &View::default(),
        )));
        let draws = picture_draw(StageId::Transparents, TRANSPARENT, DrawableTags::OBJECT, PassFilter::Transparent, DrawOrder::BackToFront);
        let stages = join_transparents(vec![draws, effect(), effect(), StageDesc::clear(StageId::FogScreen)]);
        assert_eq!(stages.len(), 2);
        let StageKind::Draw(draw) = &stages[0].kind else { panic!("transparent mesh draw") };
        assert_eq!(draw.effects.len(), 2);
        assert_eq!(draw.select.tags, DrawableTags::OBJECT);
        assert_eq!(draw.order, DrawOrder::BackToFront);
        assert_eq!(stages[1].id, StageId::FogScreen);
    }

    #[test]
    fn the_sky_uses_its_own_planes_without_reapplying_the_model_scale() {
        let forward = [0.0, 1.0, 0.0];
        let position = [20.0, 100.0, 7.0];
        let camera = View {
            projection: reversed_projection(1.0, 1.0, CameraRules::HALO1.near, CameraRules::HALO1.far),
            view: look_along(position, forward, [0.0, 0.0, 1.0]),
            position, forward, ..View::default()
        };
        let sky = sky_camera(camera);
        let depth = |distance| {
            // The material's world transform has already placed the vertex.
            let [x, y, z, w] = sky.clip([position[0], position[1] + distance, position[2]]);
            assert_eq!((x, y), (0.0, 0.0));
            z / w
        };
        assert!((depth(1.0 / 256.0) - 1.0).abs() < 1e-5);
        assert!(depth(4096.0).abs() < 1e-5);
        assert_eq!(sky.view, camera.view);
    }
}
