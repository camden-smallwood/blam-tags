//! The water surface, interactions and underwater pass of the later games.

use std::collections::HashMap;
use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::HALO4_WATER_TESSELLATION;
use blam_sim::geometry::water::{WaterPatchMesh, WaterRecords, WATER_PATCH_TABLE, displacement_reach, water_patch, water_records_halo3};
use blam_sim::physics::water_physics::{DEFAULT_UNDERWATER_FOG_COLOR, DEFAULT_UNDERWATER_MURKINESS, WaterVolumes};
use blam_sim::render::render_view::{View, invert};
use blam_sim::render_methods::render_method_forms::MethodPlace;
use blam_sim::render_methods::surface_shader::surface_shader;
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::TagReferenceAt;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_geometry::{GeometryBuffer, IndexRange, VertexTable};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::{PassState, SamplerState};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::rasterizer_vertex_definitions::{StreamStep, VertexLayout};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, StepContext, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_lights_reach::carrier_shown;
use crate::render::render_mesh::{MeshDesc, MeshPart, StreamDesc};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_patch::EditReport;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, StageIndirect, StageKind, StageParts, StageView, TargetDesc, TargetRef, TargetSet, TextureSlot};
use crate::render::render_structure::LightKind;
pub use crate::render::render_view_features::UnderwaterView;
use crate::render::render_visibility::{VisibleSet, WorldClipVolume};
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState, Halo4Game, Halo4View, Halo4ViewState, ReachGame, ReachView, ReachViewState};
use crate::render::views::render_view_frame::GameView;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::gen3_entries::{HALO3_WATER, WATER, WATER_DEPTH, WATER_DEPTH_RIPPLES, WATER_RIPPLES};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::hook_shader::HookCompute;
use crate::render_methods::material_build::guarded_result;
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialTexture, StorageData, VertexKind};

use super::render_water_h2a::UnderwaterPass;
use super::render_water_halo4::{self as halo4, Tessellation};
use super::render_water_reach::{self as reach, RippleShaders, Ripples};

pub const WATER_ENTRY: EntryName = EntryName("static_per_vertex");
pub(crate) const WATER_COPY: TargetRef = TargetRef::Frame(TargetId::Behind);
pub(crate) const WATER_DEPTH_COPY: TargetRef = TargetRef::Frame(TargetId::WaterDepth);
pub(crate) const UNDERWATER_COPY: TargetRef = TargetRef::Frame(TargetId::SecondCopy);
pub(super) const RIPPLE_RADIUS: f32 = 10.0;
const GEN3_WATER_PICK_KIND: u8 = 3;
const H4_WATER_PICK_KIND: u8 = 9;

#[derive(Default)]
pub struct WaterView {
    pub underwater: Option<UnderwaterView>,
    pub visible: bool,
    pub ripple_center: [f32; 2],
    pub height_buffers: [u32; 2],
    pub(crate) ripple_rows: Option<StorageData>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum WaterGame { Halo3, Reach, Halo4, H2a }

impl WaterGame {
    fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::Halo3 | GameId::Halo3Odst => Some(Self::Halo3),
            GameId::HaloReach => Some(Self::Reach),
            GameId::Halo4 => Some(Self::Halo4),
            GameId::Halo2Amp => Some(Self::H2a),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved => None,
        }
    }

    fn entry(self) -> EntryName {
        match self {
            Self::Halo3 => WATER_ENTRY,
            Self::Reach => reach::REACH_WATER_ENTRY,
            Self::Halo4 | Self::H2a => WATER,
        }
    }

    /// `None`: no ripple shows on the game's water.
    fn ripples(self) -> Option<RippleShaders> {
        match self {
            Self::Halo3 => Some(RippleShaders::Halo3),
            Self::Reach => Some(RippleShaders::Reach),
            Self::Halo4 => Some(RippleShaders::Halo4),
            Self::H2a => None,
        }
    }
}

struct Surface {
    slot: u32,
    bounds: Aabb,
    tessellated: bool,
    lightmap: bool,
    material: MaterialId,
    light: LightKind,
    halo4: Option<Arc<Tessellation>>,
}

pub struct WaterFeature {
    game: WaterGame,
    volumes: Arc<WaterVolumes>,
    fog: Option<UnderwaterPass>,
    ripples: Option<Ripples>,
    surfaces: Vec<Surface>,
    /// Halo 4's: what splits the triangles of [`Surface::halo4`].
    tessellate: Option<Arc<HookCompute>>,
}

impl WaterFeature {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let (Some(level), Some(game)) = (cx.level, cx.game.and_then(WaterGame::of)) else { return Ok(None) };
        let assembled = level.assembly.reach().filter(|_| game == WaterGame::Reach);
        let fallback = assembled.is_none().then(|| blam_sim::geometry::water::water_parts(level, cx.tags));
        let mut parts = assembled.into_iter().flat_map(|reach| &reach.bsps).flat_map(|bsp| bsp.water.iter())
            .map(std::borrow::Cow::Borrowed).chain(fallback.into_iter().flatten().map(std::borrow::Cow::Owned)).peekable();
        if parts.peek().is_none() && level.water.instances.is_empty() {
            return Ok(None);
        }
        let build = cx.materials()?;
        let tessellate = if parts.peek().is_some() && matches!(game, WaterGame::Halo4 | WaterGame::H2a) {
            let shader = HookCompute::engine(build, &HALO4_WATER_TESSELLATION, &[]);
            shader.map(Arc::new).map_err(|why| cx.note(format!("water: {why}"))).ok()
        } else {
            None
        };
        // Sapien 0x140C40CE0 asks for Halo 4's flag.
        let disabled = game == WaterGame::Halo4 && level.throttles.set.flags.disable_water_interaction;
        let ripples = game.ripples().filter(|_| !disabled && !cx.effects.runnable().ripples.is_empty());
        let patch = Patch::new();
        let mut surfaces = Vec::new();
        let mut materials = HashMap::new();
        for part in parts {
            let part = part.as_ref();
            let Some(bsp) = level.bsp(part.bsp) else { continue };
            let Some(reference) = bsp.structure.materials.get(usize::from(part.material)) else { continue };
            let Some(group) = reference.group else { continue };
            let slot = TagReferenceAt { group, name: &reference.path };
            let shader = surface_shader(cx.tags, Some(slot));
            let origin = cx.tags.key(slot).ok().map(|shader| MaterialOrigin { shader, place: MethodPlace::Tag });
            let (light, lighting, mut inputs) = reach::lighting(build, level, part);
            let cube = if game == WaterGame::Reach { reach::cube(build, level, part, &mut inputs) } else { None };
            let batch = if game == WaterGame::Reach { reach::TRIANGLES_PER_BATCH } else { usize::MAX };
            for triangles in part.triangles.chunks(batch) {
                let mut bounds = if game == WaterGame::Reach {
                    Aabb::from_points(triangles.iter().flatten().map(|corner| corner.position))
                } else {
                    Aabb { min: part.bounds[0], max: part.bounds[1] }
                };
                let (mesh, material, tessellated, halo4) = match game {
                    WaterGame::Halo3 | WaterGame::Reach => {
                        let light = if game == WaterGame::Reach && light != LightKind::PerVertex { LightKind::PerPixel } else { light };
                        let key = (part.bsp, part.material, light, cube);
                        let built = materials.entry(key).or_insert_with(|| {
                            let entries = if game == WaterGame::Reach { reach::entries(light) } else { HALO3_WATER };
                            let shader_key = origin.as_ref().map(|origin| &origin.shader);
                            match guarded_result(build.tags, shader_key, || Gen3Material::new(build, &shader, entries, light, PrtKind::None, inputs.clone())) {
                                Ok(passes) => {
                                    let displaces = can_displace(&*passes, game);
                                    let id = sink.material(MaterialEntry { passes, origin: origin.clone(), wants_scope_camera: false });
                                    Some((id, displaces))
                                }
                                Err(error) => { cx.note(error); None }
                            }
                        });
                        let Some((id, displaces)) = *built else { continue };
                        let tessellated = displaces && (game != WaterGame::Reach || reach::tessellates(&shader, light));
                        let wave_reach = if game == WaterGame::Reach { reach::wave_reach(&shader, triangles) } else { displacement_reach(part) };
                        bounds.min = bounds.min.map(|value| value - wave_reach);
                        bounds.max = bounds.max.map(|value| value + wave_reach);
                        let mesh = if game == WaterGame::Reach {
                            patch.mesh(&reach::REACH_WATER_PATCH_TABLE, reach::records(triangles), id, bounds)
                        } else {
                            patch.mesh(&WATER_PATCH_TABLE, water_records_halo3(part), id, bounds)
                        };
                        (mesh, id, tessellated, None)
                    }
                    WaterGame::Halo4 | WaterGame::H2a => {
                        if tessellate.is_none() { continue; }
                        let Some((mesh, tessellation)) = halo4::surface(cx, build, sink, part, &shader, origin.clone(), light, ripples.is_some(), inputs.clone()) else { continue };
                        bounds = mesh.bounds;
                        let material = mesh.parts[0].material;
                        (mesh, material, false, Some(Arc::new(tessellation)))
                    }
                };
                let mesh = sink.mesh(mesh);
                let kind = if matches!(game, WaterGame::Halo4 | WaterGame::H2a) { H4_WATER_PICK_KIND } else { GEN3_WATER_PICK_KIND };
                let pick = PickId::new(kind, surfaces.len() as u32);
                let slot = sink.instance(Instance {
                    mesh, transform: IDENTITY_TRANSFORM, lighting, cubemap: None, fade: FadeRange::default(),
                    cluster: part.cluster.map(|cluster| (part.bsp, cluster)), tags: DrawableTags::WATER, pick,
                    object: None, parts: PartChoice::All, layer: Layer::Water,
                });
                surfaces.push(Surface { slot, bounds, tessellated, lightmap: light == LightKind::PerPixel, material, light, halo4 });
            }
        }
        let fog = if level.water.instances.is_empty() {
            None
        } else {
            let shader = match game {
                WaterGame::Halo3 => Some(blam_shade::shader_library::engine_shaders::HALO3_WATER_RIPPLE_SHADOW_APPLY),
                WaterGame::Reach => Some(blam_shade::shader_library::engine_shaders::REACH_WATER_RIPPLE_SHADOW_APPLY),
                WaterGame::Halo4 => None,
                WaterGame::H2a => Some(blam_shade::shader_library::engine_shaders::HALO4_WATER_RIPPLE),
            };
            shader.and_then(|shader| UnderwaterPass::load(cx, build, sink, shader, game == WaterGame::H2a))
        };
        let ripples = ripples.filter(|_| !surfaces.is_empty()).and_then(|shaders| Ripples::load(cx, build, sink, shaders));
        Ok(Some(Self { game, volumes: Arc::clone(&level.water), fog, ripples, surfaces, tessellate }))
    }

    fn underwater(&self, view: &View) -> Option<UnderwaterView> {
        let inside = self.volumes.underwater(view.position)?;
        let volume = self.volumes.instances.get(inside.volume)?;
        let depth = volume.planes.iter().filter(|plane| plane[2] > 0.0).map(|plane| {
            (plane[3] - plane[0] * view.position[0] - plane[1] * view.position[1] - plane[2] * view.position[2]) / plane[2]
        }).reduce(f32::min).unwrap_or(0.0).max(0.0);
        Some(UnderwaterView { volume: u32::try_from(inside.volume).ok()?, murkiness: inside.murkiness, color: inside.fog_color, depth })
    }

    fn visible<'a>(&'a self, view: &View, set: &'a VisibleSet, warm: bool) -> impl Iterator<Item = &'a Surface> {
        let clip = WorldClipVolume::new(view);
        self.surfaces.iter().filter(move |part| warm || (set.contains(part.slot) && !clip.as_ref().is_some_and(|clip| clip.excludes(&part.bounds))))
    }

    fn view_values(&self, cx: &ViewContext<'_>) -> WaterView {
        let visible = self.ripples.is_some() && cx.visible.is_some_and(|visible| self.visible(&cx.input.view, &visible.set, false).next().is_some());
        WaterView {
            visible,
            underwater: self.underwater(&cx.input.view),
            ripple_center: ripple_center(&cx.input.view),
            height_buffers: self.ripples.as_ref().map_or([0; 2], |_| [reach::HEIGHT.index(), reach::SLOPE.index()]),
            ripple_rows: self.ripples.as_ref().filter(|_| visible).and_then(|ripples| {
                // The ring is shared by every view; one that hides an object's
                // type leaves out the ripples its effects made.
                let objects = cx.world.objects.objects();
                match cx.sim.effects.ripples.rows_shown(|object| carrier_shown(cx.input, objects, object)) {
                    Some(rows) => (!rows.is_empty()).then(|| StorageData::new(rows)),
                    None => ripples.rows(),
                }
            }),
        }
    }

    fn step_ripples(&mut self, sim: &SimWorld) {
        if let Some(ripples) = &mut self.ripples {
            ripples.step(&sim.effects.ripples);
        }
    }

    fn refresh_surfaces(&mut self, cx: &StepContext<'_>, edit: &EditReport) {
        if edit.materials.is_empty() { return; }
        for surface in self.surfaces.iter_mut().filter(|surface| edit.materials.contains(&surface.material)) {
            let passes = &cx.world.material(surface.material).passes;
            let reaches = self.game != WaterGame::Reach || ((&**passes as &dyn std::any::Any)
                .downcast_ref::<Gen3Material>().is_some_and(|material| reach::tessellates(material.finished(), surface.light)));
            surface.tessellated = reaches && can_displace(&**passes, self.game);
        }
    }

    fn targets_for(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if !self.surfaces.is_empty() || self.fog.is_some() && self.game != WaterGame::H2a {
            out.push(TargetDesc::full(TargetId::Behind, cx.caps.hdr));
        }
        if self.game == WaterGame::Reach && !self.surfaces.is_empty() {
            out.push(TargetDesc::full(TargetId::WaterDepth, wgpu::TextureFormat::Depth32Float));
        }
        if self.game == WaterGame::H2a && self.fog.is_some() {
            out.push(TargetDesc::full(TargetId::SecondCopy, cx.caps.hdr));
        }
        if let Some(ripples) = &self.ripples {
            out.extend(ripples.targets());
        }
    }

    fn surface_stages(&self, cx: &FrameContext<'_>, water: &WaterView, warm: bool) -> Vec<StageDesc> {
        let view = &cx.input.view;
        let h4 = matches!(self.game, WaterGame::Halo4 | WaterGame::H2a);
        let reach = self.game == WaterGame::Reach;
        let parts: Vec<_> = self.visible(view, &cx.visible.set, warm).collect();
        let mut stages = Vec::new();
        let fog = self.fog.as_ref().filter(|_| water.underwater.is_some() || warm);
        let draw_surface = !parts.is_empty() && (self.game != WaterGame::H2a || water.underwater.is_none() || warm);
        if !draw_surface && fog.is_none() { return stages; }
        if draw_surface || self.game != WaterGame::H2a {
            stages.push(StageDesc::copy(StageId::WaterCopy, TargetRef::Hdr, WATER_COPY));
        }
        if let Some(fog) = fog {
            if self.game == WaterGame::H2a {
                stages.push(StageDesc::copy(StageId::UnderwaterCopy, TargetRef::Hdr, UNDERWATER_COPY));
            }
            stages.push(fog.stage(view, water.underwater));
        }
        if !draw_surface { return stages; }
        if reach {
            stages.push(StageDesc::copy(StageId::WaterDepthCopy, TargetRef::Depth, WATER_DEPTH_COPY));
        }
        let visible = Arc::new(StageView {
            view: *view,
            visible: Some(VisibleSet::new(parts.iter().map(|part| (part.slot, 1.0)).collect(), Vec::new())),
            viewport: None,
        });
        let depth = if reach { WATER_DEPTH_COPY } else { TargetRef::Depth };
        let mut values = self.surface_values(view, water);
        let mut patch_parts = Vec::new();
        if !h4 {
            let flat: Arc<[u16]> = Arc::from([1]);
            let tessellated: Arc<[u16]> = Arc::from([0]);
            for part in &parts {
                patch_parts.push((part.slot, if part.tessellated { tessellated.clone() } else { flat.clone() }));
                // These draw switches follow the chosen patch and its baked lighting.
                values.values.push((Some(part.slot), "k_is_water_tessellated", OverrideValue::Bool(part.tessellated)));
                values.values.push((Some(part.slot), "k_is_lightmap_exist", OverrideValue::Bool(part.lightmap)));
            }
        }
        values.textures.extend([
            (None, TextureSlot::Role(ExternTexture::SceneCopy), MaterialTexture::frame(WATER_COPY, SamplerState::LINEAR_CLAMP)),
            (None, TextureSlot::Role(ExternTexture::Depth), MaterialTexture::frame(depth, SamplerState::point_clamp())),
        ]);
        // Halo 3 and Reach bind these from the draw and view. The material
        // plan doesn't see those bindings, so keep the copies and ripple map.
        let input_read = if h4 { Read::Material } else { Read::Sample };
        let mut reads = vec![(WATER_COPY, input_read), (depth, input_read)];
        // Halo 4's materials read the slope only in their entries with ripples.
        let rippled = self.ripples.is_some() && (!h4 || water.ripple_rows.is_some() || warm);
        if rippled {
            reads.push((reach::SLOPE, input_read));
        }
        let mut state = PassState::opaque();
        state.depth_write = reach;
        state.cull = if water.underwater.is_some() { CullKey::FRONT } else { CullKey::BACK };
        if self.game != WaterGame::Halo3 { state.write_mask = [wgpu::ColorWrites::COLOR.bits() as u8; 4]; }
        let mut indirect = None;
        if let Some(shader) = &self.tessellate {
            let split: Vec<_> = parts.iter().filter_map(|part| part.halo4.clone()).collect();
            stages.push(StageDesc::hook(StageId::WaterTessellation, Arc::new(halo4::Tessellate::new(shader, view, split))));
            let counts = parts.iter().filter_map(|part| Some((part.slot, Arc::clone(&part.halo4.as_ref()?.counts)))).collect();
            indirect = Some(Arc::new(StageIndirect(counts)));
        }
        let select = Select { tags: DrawableTags::WATER, pass: PassFilter::All };
        let surface = StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: Some(TargetRef::Depth), inputs: Vec::new() },
            reads,
            view: Some(Arc::clone(&visible)),
            depth_read_only: !reach,
            ..StageDesc::draw(StageId::Water, DrawStage {
                select, entry: if h4 && rippled { WATER_RIPPLES } else { self.game.entry() }, overrides: Some(Arc::new(values)), state_override: Some(state.clone()),
                parts: (!h4).then(|| Arc::new(StageParts(patch_parts))),
                indirect: indirect.clone(), ..DrawStage::default()
            })
        };
        if warm {
            let mut back = surface.clone();
            if let crate::render::render_stages::StageKind::Draw(draw) = &mut back.kind {
                state.cull = if state.cull == CullKey::BACK { CullKey::FRONT } else { CullKey::BACK };
                draw.state_override = Some(state.clone());
            }
            if h4 && rippled { stages.extend([&surface, &back].map(|stage| with_entry(stage, WATER))); }
            stages.extend([surface, back]);
        } else {
            stages.push(surface);
        }
        if h4 {
            let depth = StageDesc {
                targets: TargetSet { depth: Some(TargetRef::Depth), ..TargetSet::default() },
                // The ripples raise the vertices here too.
                reads: rippled.then_some((reach::SLOPE, Read::Material)).into_iter().collect(),
                view: Some(visible),
                ..StageDesc::draw(StageId::WaterDepth, DrawStage {
                    select, entry: if rippled { WATER_DEPTH_RIPPLES } else { WATER_DEPTH }, indirect,
                    overrides: rippled.then(|| Arc::new(self.surface_values(view, water))), state_override: Some(PassState { cull: state.cull, ..PassState::depth_only() }),
                    ..DrawStage::default()
                })
            };
            if warm {
                let mut other = depth.clone();
                if let crate::render::render_stages::StageKind::Draw(draw) = &mut other.kind {
                    let cull = if state.cull == CullKey::BACK { CullKey::FRONT } else { CullKey::BACK };
                    draw.state_override = Some(PassState { cull, ..PassState::depth_only() });
                }
                if rippled { stages.extend([&depth, &other].map(|stage| with_entry(stage, WATER_DEPTH))); }
                stages.extend([depth, other]);
            } else {
                stages.push(depth);
            }
        }
        stages
    }

    fn surface_values(&self, view: &View, water: &WaterView) -> DrawOverrides {
        if matches!(self.game, WaterGame::Halo4 | WaterGame::H2a) {
            return halo4::view_values(view, water.ripple_center);
        }
        let mut values = common_values(view, water.underwater, self.volumes.murkiness_scale.unwrap_or(1.0));
        let [x, y] = water.ripple_center;
        let interacting = water.ripple_rows.is_some();
        values.values.extend([
            // Reach declares separate vertex and pixel switches for the same ripple field.
            (None, "k_is_water_interaction", OverrideValue::Bool(interacting)),
            (None, "k_is_water_interaction_ps", OverrideValue::Bool(interacting)),
            (None, "k_ripple_buffer_radius", OverrideValue::Vec4([RIPPLE_RADIUS, 0.0, 0.0, 0.0])),
            (None, "k_ripple_buffer_center", OverrideValue::Vec4([x, y, 0.0, 0.0])),
            (None, "k_view_dependent_buffer_center_shifting", OverrideValue::Vec4([x, y, 0.0, 0.0])),
        ]);
        if self.game == WaterGame::Reach {
            reach::view_values(view, &mut values);
        }
        values
    }
}

impl LayerOutput for WaterFeature {
    fn rebase(&mut self, at: SceneBase) {
        for surface in &mut self.surfaces {
            surface.slot += at.instance;
            surface.material.0 += at.material;
        }
        if let Some(fog) = &mut self.fog { fog.rebase(at.instance); }
        if let Some(ripples) = &mut self.ripples { ripples.rebase(at.instance); }
    }
}

impl FrameFeature<Halo3Game> for WaterFeature {
    fn step(&mut self, _: &StepContext<'_>, sim: &mut SimWorld) { self.step_ripples(sim); }
    fn view(&self, cx: &ViewContext<'_>, _: &mut Halo3ViewState, out: &mut Halo3View) { out.water = self.view_values(cx); }
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) { self.targets_for(cx, out); }
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) { self.halo3_stages(cx, out, false); }
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) { self.halo3_stages(cx, out, true); }
    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) { self.refresh_surfaces(cx, edit); }
}

impl FrameFeature<ReachGame> for WaterFeature {
    fn step(&mut self, _: &StepContext<'_>, sim: &mut SimWorld) { self.step_ripples(sim); }
    fn view(&self, cx: &ViewContext<'_>, _: &mut ReachViewState, out: &mut ReachView) { out.water = self.view_values(cx); }
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) { self.targets_for(cx, out); }
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) { self.reach_stages(cx, out, false); }
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) { self.reach_stages(cx, out, true); }
    fn edited(&mut self, cx: &StepContext<'_>, edit: &EditReport) { self.refresh_surfaces(cx, edit); }
}

impl FrameFeature<Halo4Game> for WaterFeature {
    fn step(&mut self, _: &StepContext<'_>, sim: &mut SimWorld) { self.step_ripples(sim); }
    fn view(&self, cx: &ViewContext<'_>, _: &mut Halo4ViewState, out: &mut Halo4View) { out.water = self.view_values(cx); }
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) { self.targets_for(cx, out); }
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) { self.halo4_stages(cx, out, false); }
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) { self.halo4_stages(cx, out, true); }
}

impl WaterFeature {
    fn halo3_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>, warm: bool) {
        let Some(view) = cx.game.halo3() else { return };
        if let Some(ripples) = &self.ripples {
            for stage in ripples.stages(&cx.input.view, &view.water, warm) { out.push(Halo3Slot::WaterRipples, stage); }
        }
        for stage in self.surface_stages(cx, &view.water, warm) { out.push(Halo3Slot::Water, stage); }
    }

    fn reach_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>, warm: bool) {
        let Some(view) = cx.game.reach() else { return };
        if let Some(ripples) = &self.ripples {
            for stage in ripples.stages(&cx.input.view, &view.water, warm) { out.push(ReachSlot::WaterRipples, stage); }
        }
        for stage in self.surface_stages(cx, &view.water, warm) { out.push(ReachSlot::Water, stage); }
    }

    fn halo4_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>, warm: bool) {
        let GameView::Halo4(view) = cx.game else { return };
        if let Some(ripples) = &self.ripples {
            for stage in ripples.stages(&cx.input.view, &view.water, warm) { out.push(Halo4Slot::WaterRipples, stage); }
        }
        for stage in self.surface_stages(cx, &view.water, warm) {
            let slot = match stage.id {
                StageId::UnderwaterCopy | StageId::UnderwaterFog => Halo4Slot::UnderwaterCopy,
                StageId::WaterDepth => Halo4Slot::WaterDepth,
                _ => Halo4Slot::Water,
            };
            out.push(slot, stage);
        }
    }
}

/// The same draw with another of its materials' entries.
fn with_entry(stage: &StageDesc, entry: EntryName) -> StageDesc {
    let mut stage = stage.clone();
    if let StageKind::Draw(draw) = &mut stage.kind { draw.entry = entry; }
    stage
}

fn can_displace(passes: &dyn MaterialPasses, game: WaterGame) -> bool {
    passes.pass(game.entry(), VertexKind::World).and_then(|pass| pass.interface.clone()).is_some_and(|interface| {
        interface.members().any(|(_, member)| member.name == "k_is_water_tessellated")
    })
}

struct Patch { vertices: GeometryBuffer, indices: IndexRange, flat: u32 }

impl Patch {
    fn new() -> Self {
        let WaterPatchMesh { vertices, mut indices } = water_patch(15);
        let flat = indices.len() as u32;
        let end = vertices.len() as u32 - 1;
        // Weights z, y, x are respectively the last point, last row start,
        // and first point of the patch. Both routes share the same streams.
        indices.extend([end, end - 15, 0]);
        let vertices = vertices.into_iter().flatten().flat_map(f32::to_le_bytes).collect::<Vec<_>>();
        Self { vertices: vertices.into(), indices: indices.into(), flat }
    }

    fn mesh(&self, patch: &VertexTable, records: WaterRecords, material: MaterialId, bounds: Aabb) -> MeshDesc {
        let stream = StreamDesc::own(VertexLayout::of_table(records.table), Some(records.data.into()), StreamStep::Instance);
        let parts = vec![MeshPart::new(0, self.flat, material), MeshPart::new(self.flat, 3, material)];
        MeshDesc::new(VertexLayout::of_table(patch), self.vertices.clone(), self.indices.clone(), parts, bounds)
            .with_streams(vec![stream])
    }
}

pub(crate) fn quad(sink: &mut SceneSink, material: Arc<dyn MaterialPasses>, mesh: impl FnOnce(MaterialId) -> MeshDesc) -> u32 {
    let id = sink.material(MaterialEntry { passes: material, origin: None, wants_scope_camera: false });
    let mesh = sink.mesh(mesh(id));
    sink.instance(Instance {
        mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(), cluster: None,
        tags: DrawableTags::SCREEN, pick: PickId::NONE, object: None, parts: PartChoice::All, layer: Layer::Water,
    })
}

pub(crate) fn quad_mesh(material: MaterialId) -> MeshDesc {
    // The explicit vertex stages index their own four strip corners.
    MeshDesc::new(crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout(), vec![0u8; 16], vec![0u32, 1, 2, 2, 1, 3],
        vec![MeshPart::new(0, 6, material)], Aabb { min: [-1.0, -1.0, 0.0], max: [1.0, 1.0, 0.0] })
}

pub(crate) fn quad_stage(view: &View, slot: u32, id: StageId, entry: EntryName, color: TargetRef) -> StageDesc {
    let visible = VisibleSet::new(vec![(slot, 1.0)], Vec::new());
    StageDesc {
        targets: TargetSet { color: vec![color], ..TargetSet::default() },
        view: Some(Arc::new(StageView { view: *view, visible: Some(visible), viewport: None })),
        ..StageDesc::draw(id, DrawStage { select: Select { tags: DrawableTags::SCREEN, pass: PassFilter::All }, entry, ..DrawStage::default() })
    }
}

pub(crate) fn ripple_center(view: &View) -> [f32; 2] {
    let [x, y, _] = view.forward;
    let horizontal = x.hypot(y);
    if horizontal < 0.0001 { return [0.0; 2]; }
    let length = (horizontal / diagonal_sin(view)).min(1.0) * 0.95;
    [-x / horizontal * length, -y / horizontal * length]
}

pub(crate) fn diagonal_sin(view: &View) -> f32 {
    let tangent = view.projection[0][0].recip().hypot(view.projection[1][1].recip());
    (tangent / tangent.hypot(1.0)).max(0.0001)
}

pub(crate) fn common_values(view: &View, under: Option<UnderwaterView>, scale: f32) -> DrawOverrides {
    let (murkiness, [r, g, b]) = under.map_or((DEFAULT_UNDERWATER_MURKINESS * scale, DEFAULT_UNDERWATER_FOG_COLOR), |under| (under.murkiness, under.color));
    let [x, y, z] = view.position;
    let mut values = DrawOverrides::default();
    values.values.extend([
        (None, "k_is_camera_underwater", OverrideValue::Bool(under.is_some())),
        (None, "k_water_player_view_constant", OverrideValue::Vec4([0.0, 0.0, 1.0, 1.0])),
        (None, "k_ps_camera_position", OverrideValue::Vec4([x, y, z, 0.0])),
        (None, "k_ps_underwater_murkiness", OverrideValue::Vec4([murkiness, 0.0, 0.0, 0.0])),
        (None, "k_ps_underwater_fog_color", OverrideValue::Vec4([r, g, b, 0.0])),
    ]);
    let mut projected = view.view_projection();
    for column in &mut projected { column[1] = -column[1]; }
    if let Some(inverse) = invert(&projected) {
        values.values.push((None, "k_water_view_xform_inverse", OverrideValue::Matrix(matrix(inverse))));
    }
    values
}

pub(crate) fn matrix(value: [[f32; 4]; 4]) -> [f32; 16] { std::array::from_fn(|index| value[index / 4][index % 4]) }

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::render::render_view::{look_along, reversed_projection};

    #[test]
    fn a_water_batch_needs_its_cluster_and_its_own_bounds_in_view() {
        let surface = |slot, z| Surface {
            slot,
            bounds: Aabb { min: [-1.0, -1.0, z], max: [1.0, 1.0, z + 1.0] },
            tessellated: true,
            lightmap: false,
            material: MaterialId(0),
            light: LightKind::None,
            halo4: None,
        };
        let water = WaterFeature {
            game: WaterGame::Reach, volumes: Arc::default(), fog: None, ripples: None,
            surfaces: vec![surface(0, 3.0), surface(1, -3.0), surface(2, 3.0)],
            tessellate: None,
        };
        let rules = CameraRules::REACH;
        let view = View {
            view: look_along([0.0; 3], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            projection: reversed_projection(rules.field_of_view.to_radians() * rules.render_factor, rules.aspect, rules.near, rules.far),
            ..View::default()
        };
        let visible = VisibleSet::new(vec![(0, 1.0), (1, 1.0)], Vec::new());
        assert_eq!(water.visible(&view, &visible, false).map(|surface| surface.slot).collect::<Vec<_>>(), [0]);
        assert_eq!(water.visible(&view, &visible, true).count(), 3);
    }
}
