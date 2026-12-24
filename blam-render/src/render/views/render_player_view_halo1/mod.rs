//! The Halo CE frame shared by levels and the object studio.

mod color_correction;
mod level_view;
mod mirror;
mod receiver_window;

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::objects::object_placement::ObjectIndex;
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
    ClearValues, DrawOrder, DrawOverrides, DrawStage, FrameDesc, PassFilter, Read, Select, SortedGroup, StageDesc, StageKind, StageParts, StageView, TargetDesc, TargetRef, TargetSet,
};
use crate::render::render_structure_halo1::surfaces::{SurfaceFlags, SurfaceGeometry, SurfaceRuns};
use crate::render::render_studio::Backdrop;
use crate::render::render_transparents_halo1::RIPPLE_TARGET;
use crate::render::render_visibility::{VisibleLevel, WalkLimit, walk_level};
use crate::render::render_world::{SimWorld, WorldRef};
use crate::render::views::game_views::{Halo1Game, Halo1View, MirrorView};
use crate::render::views::render_plain_frame::plain_level_frame;
use crate::render::views::render_player_view::only;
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

        let points = cx.game.halo1().map(|view| point_overrides(cx, &view.lights.lights)).filter(|points| !points.values.is_empty());
        let mut camouflaged = Vec::new();
        let mut queued = None;
        if self.parts.objects.is_some() && (warm || cx.input.layers.shown(Layer::Objects)) {
            let objects = DrawableTags::OBJECT;
            camouflaged = self.camouflaged(cx, warm);
            queued = (!warm && !camouflaged.is_empty()).then(|| queued_parts(&camouflaged));
            let mut solid = picture_draw(StageId::Objects, OPAQUE, objects, PassFilter::Opaque, DrawOrder::StateSorted);
            if let (Some(queued), StageKind::Draw(draw)) = (&queued, &mut solid.kind) {
                draw.parts = Some(Arc::clone(queued));
            }
            stages.push(Halo1Slot::Objects, solid);
            stages.push(Halo1Slot::ObjectDecals, picture_draw(StageId::ObjectDecals, DECAL, objects, PassFilter::All, DrawOrder::AsListed));
        }
        if !camouflaged.is_empty() {
            targets.push(TargetDesc::full(TargetId::Behind, LDR_FORMAT));
        }

        self.parts.features.list.stages(cx, warm, &mut stages);
        // One list sorts them with the glass, the particles and the weather.
        // Without its layer they are all there is of it.
        let is_list = |stage: &StageDesc| stage.id == StageId::Transparents
            && matches!(&stage.kind, StageKind::Draw(draw) if draw.entry == TRANSPARENT && draw.select.tags != DrawableTags::default());
        let has_list = stages.find_mut(is_list).is_some();
        let mut groups: Vec<_> = camouflaged.into_iter().map(|family| {
            let mut group = camouflage_group(cx, family, warm, has_list);
            if let Some(points) = &points {
                add_points(&mut group.stages, points);
            }
            group
        }).collect();
        if let Some(StageDesc { kind: StageKind::Draw(list), .. }) = stages.find_mut(is_list) {
            list.sorted_groups = groups.into();
            // Their see-through parts are drawn with them, not on their own.
            if let Some(queued) = &queued {
                list.parts = Some(Arc::clone(queued));
            }
        } else {
            let depth = |group: &SortedGroup| cx.input.view.depth_of(group.center);
            groups.sort_by(|a, b| depth(b).total_cmp(&depth(a)));
            for stage in groups.into_iter().flat_map(|group| group.stages) {
                stages.push(Halo1Slot::Transparents, stage);
            }
        }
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
        if let Some(points) = &points {
            add_points(&mut stages, points);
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
            warm || cx.input.camouflage(cx.world.objects.row(object)) > 0.0
        })
    }

    /// The camouflaged objects in view, each with what hangs on it. Checking the
    /// visible part choice first avoids a copy for an absent LOD/permutation. A
    /// loading frame needs every pass once, so all go in one.
    fn camouflaged(&self, cx: &FrameContext<'_>, warm: bool) -> Vec<Camouflaged> {
        let mut families: BTreeMap<ObjectIndex, Camouflaged> = BTreeMap::new();
        for &(slot, fade) in &cx.visible.set.instances {
            let row = cx.world.instance(slot);
            let Some(object) = row.object.filter(|_| self.active_camo(cx, row, warm)) else { continue };
            let selected = matching_parts(cx.world, cx.visible, slot, |part| self.is_covered(part));
            if selected.is_empty() {
                continue;
            }
            let state = cx.world.objects.row(object);
            let owner = if warm {
                ObjectIndex(0)
            } else if cx.input.camouflaged() {
                cx.world.objects.objects().get(object).map_or(object, |row| row.root)
            } else {
                state.camo_from.unwrap_or(object)
            };
            let see_through = matching_parts(cx.world, cx.visible, slot, |part| PassFilter::Transparent.admits(part.kind) && !self.has_camo(part.material.0));
            let family = families.entry(owner).or_insert_with(|| Camouflaged {
                center: cx.world.objects.row(owner).sphere.center,
                is_whole: cx.input.camouflage(state) >= 1.0,
                slots: Vec::new(),
                parts: Vec::new(),
                see_through: Vec::new(),
            });
            family.slots.push((slot, fade));
            family.parts.push((slot, Arc::from(selected)));
            if !see_through.is_empty() {
                family.see_through.push((slot, Arc::from(see_through)));
            }
        }
        families.into_values().collect()
    }

    /// The solid parts that camouflage takes the place of.
    fn is_covered(&self, part: &MeshPart) -> bool {
        PassFilter::Opaque.admits(part.kind) && self.has_camo(part.material.0)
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

/// An object under camouflage and what hangs on it.
struct Camouflaged {
    /// Where the object sorts from.
    center: [f32; 3],
    /// Nothing of its own look is left.
    is_whole: bool,
    /// Its instances in view, with their fades.
    slots: Vec<(u32, f32)>,
    /// The parts that camouflage covers.
    parts: Vec<(u32, Arc<[u16]>)>,
    /// Its see-through parts, drawn after the camouflage.
    see_through: Vec<(u32, Arc<[u16]>)>,
}

/// No part of a camouflaged object is drawn with the scene or by the list on
/// its own: under camouflage every part, whatever its shader, is only queued
/// (MCC Sapien 0x6204E0 to 0x620890). A `shader_model` part sorts as the
/// object's camouflage, the others wait in a list of their own (0x62099F)
/// that the object's group draws ([`camouflage_group`]).
fn queued_parts(camouflaged: &[Camouflaged]) -> Arc<StageParts> {
    let nothing: Arc<[u16]> = Arc::from([]);
    let mut parts: Vec<(u32, Arc<[u16]>)> = camouflaged.iter().flat_map(|family| &family.slots).map(|&(slot, _)| (slot, Arc::clone(&nothing))).collect();
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    Arc::new(StageParts(parts))
}

/// What the transparent list draws for one of them: the picture is copied before
/// it (MCC Sapien 0x75430A, once for all parts of an object), then either only
/// its depth goes down or, where some of its own look is left, all of it
/// (0x62DCE4), and the camouflage covers that. Last, after the object's last
/// camouflaged part, its see-through parts are drawn with their own shaders
/// (0x754343 to 0x754369 marks the last one, 0x755BB2 to 0x755BF8 draws the
/// list of 0x62099F whose source object is this one). A `shader_environment`
/// part of it is refused there (0x755B17) and never drawn. `transparents`:
/// whether the scene's see-through parts show at all.
fn camouflage_group(cx: &FrameContext<'_>, family: Camouflaged, warm: bool, transparents: bool) -> SortedGroup {
    let Camouflaged { center, is_whole, slots, mut parts, mut see_through } = family;
    parts.sort_unstable_by_key(|(slot, _)| *slot);
    let parts = Some(Arc::new(StageParts(parts)));
    let view = only(cx, slots);
    let stage = |id, entry| {
        let mut stage = picture_draw(id, entry, DrawableTags::OBJECT, PassFilter::Opaque, DrawOrder::AsListed);
        if let StageKind::Draw(draw) = &mut stage.kind {
            draw.parts.clone_from(&parts);
        }
        StageDesc { view: Some(Arc::clone(&view)), ..stage }
    };
    let mut stages = vec![StageDesc::copy(StageId::FrameCopy, TargetRef::Ldr, BEHIND)];
    if warm || !is_whole {
        stages.push(stage(StageId::Objects, OPAQUE));
    }
    if warm || is_whole {
        stages.push(stage(StageId::CamoDepth, CAMOUFLAGE_DEPTH));
    }
    // The planner names no copy of the picture for a classic material: Halo 2
    // takes its own before a draw.
    stages.push(StageDesc { reads: vec![(BEHIND, Read::Sample)], ..stage(StageId::Camo, CAMOUFLAGE) });
    if transparents && !see_through.is_empty() {
        see_through.sort_unstable_by_key(|(slot, _)| *slot);
        let mut own = picture_draw(StageId::Transparents, TRANSPARENT, DrawableTags::OBJECT, PassFilter::Transparent, DrawOrder::AsListed);
        if let StageKind::Draw(draw) = &mut own.kind {
            draw.parts = Some(Arc::new(StageParts(see_through)));
        }
        stages.push(StageDesc { view: Some(Arc::clone(&view)), ..own });
    }
    SortedGroup { center, offset: 0.0, stages }
}

/// The point lights of the frame, for the stages that draw objects.
fn add_points(stages: &mut [StageDesc], points: &Arc<DrawOverrides>) {
    for stage in stages {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        if !draw.select.tags.intersects(DrawableTags::OBJECT) || !matches!(draw.entry, OPAQUE | DECAL | TRANSPARENT | CAMOUFLAGE) {
            continue;
        }
        if let Some(overrides) = &mut draw.overrides {
            Arc::make_mut(overrides).values.extend(points.values.iter().cloned());
        } else {
            draw.overrides = Some(Arc::clone(points));
        }
    }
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

    /// An object alone: cleared, then its opaque parts, its decals, the one
    /// sorted list of see-through parts and effects, and the flares after
    /// them reading the depth they are hidden by, all into the picture
    /// ([`Halo1Slot`], `render_window`'s order).
    #[test]
    fn the_ce_object_frame_draws_into_the_ldr_target() {
        use crate::harness::world_shot::WorldShot;
        let Some(mut shot) = WorldShot::object(GameId::HaloCe, (b"bipd", r"characters\cyborg\cyborg")) else { return };
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO1, [640, 480]));
        let frame = shot.frame(&input);
        let stages = &frame.stages.stages;
        let entry = |stage: &StageDesc| if let StageKind::Draw(draw) = &stage.kind { Some(draw.entry) } else { None };
        let at = |id: StageId| stages.iter().position(|stage| stage.id == id).unwrap_or_else(|| panic!("no {id:?} stage"));
        assert_eq!(stages[0].id, StageId::Clear);
        let drawn = [(at(StageId::Objects), OPAQUE), (at(StageId::ObjectDecals), DECAL), (at(StageId::Transparents), TRANSPARENT)];
        assert!(drawn.windows(2).all(|pair| pair[0].0 < pair[1].0), "{drawn:?}");
        for (place, wanted) in drawn {
            assert_eq!(entry(&stages[place]), Some(wanted));
            assert_eq!(stages[place].targets.color, [TargetRef::Ldr]);
        }
        if let Some(flares) = stages.iter().position(|stage| stage.id == StageId::Flares) {
            assert!(flares > drawn[2].0 && stages[flares].depth_read_only, "the flares read the depth they are hidden by");
        }
    }

    /// A camera close over one of the level's mirrors, looking down at its
    /// surface, draws the level from the mirror's camera; the picture without
    /// those stages (the reflection left at its clear color, the control)
    /// differs where the mirror shows.
    fn mirror_reflects_the_level(scenario: &str) {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::camera::flying_camera::{FlyingCamera, PITCH_LIMIT};
        use blam_tags::math::RealPoint3d;
        const SIZE: [u32; 2] = [640, 360];
        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        if !kit.tags().exists((b"scnr", scenario)) {
            eprintln!("{scenario}: not in the kit");
            return;
        }
        let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { return };
        let level = shot.preview.level.clone().expect("a level");
        let assembly = level.assembly.halo1().expect("a Halo CE level");
        let mirrors: Vec<_> = assembly.bsps.iter().flat_map(|bsp| bsp.clusters.iter()).flat_map(|cluster| cluster.mirrors.iter())
            .filter(|mirror| !mirror.vertices.is_empty()).cloned().collect();
        assert!(!mirrors.is_empty(), "{scenario} has a mirror");

        // The polygon is the mirror's outline: a ring's centre lies over its
        // hole, and a frame can draw the reflection while the surfaces that
        // show it stay off the screen (spasm's centre: its ring of floor is
        // to the side). Aim at the centre, at points just inside each
        // corner, then at the centres of the mirror's own triangles in view
        // on its plane, and take the first camera whose frame draws the
        // reflection and has a surface that shows it under the aimed point,
        // the middle of the screen.
        let mut chosen = None;
        'search: for mirror in &mirrors {
            let count = mirror.vertices.len() as f32;
            let center = mirror.vertices.iter().fold([0.0f32; 3], |sum, v| std::array::from_fn(|k| sum[k] + v[k] / count));
            let n = [mirror.plane[0], mirror.plane[1], mirror.plane[2]];
            let away = [n[0] + 0.35 * n[2].abs(), n[1] + 0.2 * n[2].abs(), n[2]];
            let length = away.iter().map(|v| v * v).sum::<f32>().sqrt();
            let away = away.map(|v| v / length);
            let corners = mirror.vertices.iter().map(|v| std::array::from_fn::<f32, 3, _>(|k| v[k] + 0.1 * (center[k] - v[k])));
            let mut targets: Vec<[f32; 3]> = std::iter::once(center).chain(corners).collect();
            let mut at = 0;
            while let Some(&target) = targets.get(at) {
                at += 1;
                for distance in [1.5f32, 3.0] {
                    let mut camera = FlyingCamera {
                        position: RealPoint3d { x: target[0] + away[0] * distance, y: target[1] + away[1] * distance, z: target[2] + away[2] * distance },
                        ..FlyingCamera::default()
                    };
                    camera.face(target, PITCH_LIMIT);
                    let input = shot.input(camera.view(&CameraRules::HALO1, SIZE));
                    let frame = shot.frame(&input);
                    if !frame.stages.stages.iter().any(|stage| stage.id == StageId::MirrorView) {
                        continue;
                    }
                    let world = &shot.preview.world;
                    let world = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
                    let triangles = mirror_triangles(world, &frame);
                    if triangles.iter().any(|triangle| on_triangle(target, *triangle)) {
                        chosen = Some(input);
                        break 'search;
                    }
                    let on_plane = |point: &[f32; 3]| (0..3).map(|k| n[k] * (point[k] - center[k])).sum::<f32>().abs() < 0.02;
                    for triangle in &triangles {
                        let middle: [f32; 3] = std::array::from_fn(|k| (triangle[0][k] + triangle[1][k] + triangle[2][k]) / 3.0);
                        if targets.len() < 64 && on_plane(&middle) && !targets.contains(&middle) {
                            targets.push(middle);
                        }
                    }
                }
            }
        }
        let input = chosen.unwrap_or_else(|| panic!("{scenario}: no camera over a mirror draws its reflection"));
        let with = shot.draw(&input);
        assert!(with.stats.errors.is_empty() && with.stats.pipelines_failed == 0, "{:?}", with.stats.errors);
        let without = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| stage.id != StageId::MirrorView));
        let changed = with.ldr.as_chunks::<4>().0.iter().zip(without.ldr.as_chunks::<4>().0)
            .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(p, q)| p.abs_diff(*q) > 2)).count();
        eprintln!("{scenario}: the mirror changes {changed} pixels");
        assert!(changed > 200, "{scenario}: the reflection changes only {changed} pixels");
    }

    /// The triangles `frame` draws with a material that shows a mirror (a
    /// `MIRROR` or `MIRROR_GLASS` pass, as the mirror's receivers are
    /// picked), in the level's space.
    fn mirror_triangles(world: WorldRef<'_>, frame: &crate::render::views::render_view_frame::ViewFrame) -> Vec<[[f32; 3]; 3]> {
        use crate::render::render_object_model::mesh_positions;
        use crate::render_methods::render_method_submit::VertexKind;
        use crate::render_methods::render_method_submit_halo1::{MIRROR, MIRROR_GLASS};
        let mut triangles = Vec::new();
        for stage in &frame.stages.stages {
            let StageKind::Draw(draw) = &stage.kind else { continue };
            let Some(runs) = &draw.indices else { continue };
            for (slot, part, range) in &runs.runs {
                let mesh = &world.mesh(world.instance(*slot).mesh).desc;
                let Some(material) = mesh.parts.get(usize::from(*part)).map(|part| world.material(part.material)) else { continue };
                if ![MIRROR, MIRROR_GLASS].iter().any(|entry| material.passes.pass(*entry, VertexKind::World).is_some()) {
                    continue;
                }
                let positions = mesh_positions(mesh);
                let indices = runs.indices.get(range.start as usize..range.end as usize).unwrap_or_default();
                triangles.extend(indices.as_chunks::<3>().0.iter().filter_map(|&[a, b, c]| {
                    let corner = |index: u32| positions.get(index as usize).copied();
                    Some([corner(a)?, corner(b)?, corner(c)?])
                }));
            }
        }
        triangles
    }

    /// `point` lies on the triangle: on its plane and inside its edges.
    fn on_triangle(point: [f32; 3], [a, b, c]: [[f32; 3]; 3]) -> bool {
        let sub = |p: [f32; 3], q: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| p[k] - q[k]) };
        let cross = |u: [f32; 3], v: [f32; 3]| [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        let dot = |u: [f32; 3], v: [f32; 3]| u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
        let normal = cross(sub(b, a), sub(c, a));
        let length = dot(normal, normal).sqrt();
        if length <= f32::EPSILON || (dot(sub(point, a), normal) / length).abs() > 0.02 {
            return false;
        }
        [(a, b), (b, c), (c, a)].into_iter().all(|(p, q)| dot(cross(sub(q, p), sub(point, p)), normal) >= 0.0)
    }

    /// Spasm's floor is a `dynamic mirror` environment.
    #[test]
    fn spasm_mirror_reflects_the_level() {
        mirror_reflects_the_level(r"digsite\levels\spasm\spasm");
    }

    /// B30's first BSP's mirrors are glass floors: the glass shows the
    /// mirror's picture.
    #[test]
    fn b30_glass_mirror_reflects_the_level() {
        mirror_reflects_the_level(r"levels\b30\b30");
    }

    /// The first frame, which only loads, prepares a level's mirrors even
    /// when the opening camera sees none: the mirror's clear, its targets and
    /// the reflected stages are in the warm frame of a camera looking up at
    /// the sky of spasm, whose floor is a dynamic mirror.
    #[test]
    fn ce_warm_frame_prepares_the_mirrors_out_of_sight() {
        use crate::harness::world_shot::{WorldShot, graph_caps, new_view};
        const SIZE: [u32; 2] = [640, 480];
        const SPASM: &str = r"digsite\levels\spasm\spasm";
        let Some(kit) = blam_sim::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        if !kit.tags().exists((b"scnr", SPASM)) {
            eprintln!("{SPASM}: not in the kit");
            return;
        }
        let Some(shot) = WorldShot::level(GameId::HaloCe, SPASM, None) else { return };
        let world = &shot.preview.world;
        let mut eye = shot.opening_camera();
        eye.pitch = blam_sim::camera::flying_camera::PITCH_LIMIT;
        let input = shot.input(eye.view(&CameraRules::HALO1, SIZE));
        let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, SIZE)).expect("a warm frame");
        let frame = &warm.frame.stages;
        let clear = frame.stages.iter().position(|stage| stage.id == StageId::MirrorClear).expect("the mirror's clear");
        let main = frame.stages.iter().position(|stage| stage.id == StageId::Clear).expect("the picture's clear");
        assert!(clear < main, "the reflection is drawn before the picture");
        assert!(frame.stages[clear + 1..main].iter().any(|stage| matches!(stage.kind, StageKind::Draw(_))), "the reflected stages");
        for target in [TargetId::MirrorColor, TargetId::MirrorDepth] {
            assert!(frame.targets.iter().any(|known| known.id == target), "{target:?}");
        }
    }

    /// With the Halo CE kit: a10's structure diffuse pass tests EQUAL against
    /// the depth the lightmap pass laid with another vertex stage. Were the two
    /// positions to differ, EQUAL would reject it and the picture would be the
    /// lightmap pass's alone (the control, without the diffuse stage).
    #[test]
    fn a10a_diffuse_lands_on_the_lightmap_depth() {
        use crate::harness::world_shot::WorldShot;
        const SIZE: [u32; 2] = [640, 360];
        let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\a10\a10", None) else { return };
        let input = shot.input(shot.opening_camera().view(&CameraRules::HALO1, SIZE));
        let full = shot.draw(&input);
        assert!(full.stats.errors.is_empty() && full.stats.pipelines_failed == 0, "{:?}", full.stats.errors);
        assert!(full.frame.stages.stages.iter().any(|stage| stage.id == StageId::StructureDiffuse), "a structure diffuse stage");
        let control = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| stage.id != StageId::StructureDiffuse));
        let drawn = control.ldr.as_chunks::<4>().0.iter().filter(|pixel| pixel[..3].iter().any(|&c| c > 2)).count();
        let changed = full.ldr.as_chunks::<4>().0.iter().zip(control.ldr.as_chunks::<4>().0)
            .filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(x, y)| x.abs_diff(*y) > 2)).count();
        eprintln!("a10: {drawn} pixels drawn without the diffuse pass, {changed} changed by it");
        assert!(drawn > 10_000, "the lightmap pass drew {drawn} pixels");
        assert!(changed * 2 > drawn, "the diffuse pass changed only {changed} of {drawn} drawn pixels: EQUAL depth missed");
    }

    /// With the Halo CE kit: b30's ocean at two cameras over the open sea
    /// (the frame without the water shows the fogged floor's one color).
    /// The base map (`water mask`, a blot in a white field) is clamped as the
    /// game binds it (0x623200), so the reflection covers the sea: under 2%
    /// of it is left as the bare floor. The sea has fine detail where the
    /// floor has none, and the ripples move with the clock (control: one
    /// moment drawn twice is the same picture).
    #[test]
    fn b30_water_ripples_without_splotches() {
        use crate::harness::world_shot::WorldShot;
        use blam_sim::camera::flying_camera::FlyingCamera;
        use blam_sim::structures::cluster_partitions::engine_point;
        const SIZE: [u32; 2] = [1280, 720];
        const CAMERAS: [[f32; 3]; 2] = [[-45.61, 33.55, 22.30], [-49.64, 37.50, 23.62]];
        let near = |a: &[u8; 4], b: &[u8; 4], within: u8| a[..3].iter().zip(&b[..3]).all(|(p, q)| p.abs_diff(*q) <= within);
        let luma = |p: &[u8; 4]| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
        // The mean step of luminance between neighboring sea pixels.
        let detail = |picture: &[[u8; 4]], sea: &[bool]| {
            let (w, h) = (SIZE[0] as usize, SIZE[1] as usize);
            let (mut sum, mut n) = (0.0f32, 0usize);
            for y in 0..h - 1 {
                for x in 0..w - 1 {
                    let k = y * w + x;
                    for other in [k + 1, k + w] {
                        if sea[k] && sea[other] {
                            sum += (luma(&picture[k]) - luma(&picture[other])).abs();
                            n += 1;
                        }
                    }
                }
            }
            sum / n.max(1) as f32
        };
        let Some(mut shot) = WorldShot::level(GameId::HaloCe, r"levels\b30\b30", None) else { return };
        let inputs: Vec<_> = CAMERAS.iter().map(|&position| {
            let camera = FlyingCamera { position: engine_point(position), yaw: 3.5, pitch: -0.45, ..FlyingCamera::default() };
            shot.input(camera.view(&CameraRules::HALO1, SIZE))
        }).collect();
        let dry = |frame: &mut crate::render::views::render_view_frame::ViewFrame| {
            frame.stages.stages.retain(|stage| !matches!(stage.id, StageId::Water | StageId::StructureTransparent));
        };
        let mut wet = Vec::new();
        let mut floor = Vec::new();
        for input in &inputs {
            wet.push(shot.draw(input).ldr);
            floor.push(shot.draw_changed(input, dry).ldr);
        }
        shot.advance_to(2.0);
        for (at, input) in inputs.iter().enumerate() {
            let later = shot.draw(input).ldr;
            let again = shot.draw(input).ldr;
            let (wet, dry, later, again) = (wet[at].as_chunks::<4>().0, floor[at].as_chunks::<4>().0, later.as_chunks::<4>().0, again.as_chunks::<4>().0);
            // The fogged floor's one color: the commonest of the dry picture.
            let mut counts = std::collections::HashMap::new();
            for pixel in dry {
                *counts.entry([pixel[0], pixel[1], pixel[2]]).or_insert(0usize) += 1;
            }
            let ([r, g, b], _) = counts.into_iter().max_by_key(|(_, n)| *n).expect("a picture");
            let sea: Vec<bool> = dry.iter().map(|pixel| near(pixel, &[r, g, b, 255], 3)).collect();
            let sea_count = sea.iter().filter(|is| **is).count();
            let bare = (0..wet.len()).filter(|&k| sea[k] && near(&wet[k], &dry[k], 2)).count();
            let (wet_detail, dry_detail) = (detail(wet, &sea), detail(dry, &sea));
            let moved = (0..wet.len()).filter(|&k| sea[k] && !near(&wet[k], &later[k], 0)).count();
            let control = later.iter().zip(again).filter(|(a, b)| a != b).count();
            eprintln!("b30 camera {at}: sea {sea_count} px, bare {bare}, detail {wet_detail:.2} (floor {dry_detail:.2}), moved {moved}, one moment twice {control}");
            assert!(sea_count * 10 > wet.len(), "camera {at}: the open sea fills a tenth of the view ({sea_count} px)");
            assert!(bare * 50 < sea_count, "camera {at}: {bare} of {sea_count} sea pixels show the bare floor (the mask's splotches)");
            assert!(dry_detail < 0.2, "camera {at}: control: the fogged floor is flat ({dry_detail})");
            assert!(wet_detail > 1.0, "camera {at}: the sea ripples (detail {wet_detail})");
            assert!(control <= 4, "camera {at}: one moment drawn twice agrees ({control} px)");
            assert!(moved * 2 > sea_count, "camera {at}: the ripples move with the clock ({moved} of {sea_count})");
        }
    }
}
