//! Patchy sheet fog, with motion in each immutable view packet.

use std::ops::Range;
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::HALO3_PATCHY_FOG;
use blam_shade::uniform_writer::UniformValue;
use blam_sim::game::game_rules::GameRules;
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::setting_weights;
use blam_sim::sky_atm::patchy_fog::{PatchyCamera, PatchyFogGlobals, PatchyFogState, PatchyFogWeighted, patchy_constants};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::{matrix_math::IDENTITY_TRANSFORM, real_math::{Aabb, cross, dot, unit_or_unchanged}};

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CullKey, PassState};
use crate::rasterizer::rasterizer_vertex_definitions::{VertexFormat, VertexLayout, attribute};
use crate::render::render_debug_structure::DebugColor;
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::{MeshDesc, MeshId, MeshPart, PartKind, SortPlane};
use crate::render::render_patchy_fog_halo4::H4PatchyDraw;
use crate::render::render_patchy_fog_reach::{self as reach, PATCHY_PREPASS};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_sort::SortKey;
use crate::render::render_stages::{TargetDesc, TargetRef};
use crate::render::render_transparents::TRANSPARENT_ENTRY;
use crate::render::render_view_features::PatchyFogView;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState, Halo4Game, Halo4View, Halo4ViewState, ReachGame, ReachView, ReachViewState};
use crate::render_methods::material_build::{MaterialBuild, request_ahead};
use crate::render_methods::render_method_submit::{DrawContext, EntryFacts, EntryName, MaterialEntry, MaterialId, MaterialPasses, MaterialSort, MaterialTexture, PassRef, SortLayer, VertexKind};
use crate::render_methods::shader_pass::ShaderPass;

pub enum PatchyFog {
    Halo3(PatchyDraw),
    Reach(PatchyDraw),
    Halo4(H4PatchyDraw),
}

pub struct PatchyDraw {
    level: Arc<LoadedLevel>,
    globals: PatchyFogGlobals,
    game: GameId,
    slot: u32,
}

impl PatchyFog {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level.filter(|_| cx.options.game_shaders) else { return Ok(None) };
        let game = cx.known_game()?;
        let globals = match game {
            GameId::Halo3 | GameId::Halo3Odst => level.assembly.halo3().and_then(|own| own.patchy.as_ref()),
            GameId::HaloReach => level.assembly.reach().and_then(|own| own.patchy.as_ref()),
            GameId::Halo4 | GameId::Halo2Amp => return H4PatchyDraw::load(cx, sink).map(|own| own.map(Self::Halo4)),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => return Ok(None),
        };
        let Some(globals) = globals else { return Ok(None) };
        let Some(bitmap) = globals.fog_bitmap.as_ref() else { return Ok(None) };
        let build = cx.materials()?;
        let repeat = SamplerState { address: [wgpu::AddressMode::Repeat; 3], ..SamplerState::bilinear_clamp() };
        let noise = build.textures.bitmap(cx.tags, Some(bitmap), DefaultImage::Black, TextureKind::D2, repeat);
        let sort = MaterialSort { layer: SortLayer(globals.sort_layer as u8), offset: 0.0 };
        let classic = matches!(game, GameId::Halo3 | GameId::Halo3Odst);
        let (apply, prepass) = if classic {
            (halo3_pass(build, noise).map_err(LoadError::Failed)?, None)
        } else {
            match reach::passes(build, noise) {
                Ok((apply, prepass)) => (apply, Some(prepass)),
                Err(why) => {
                    cx.note(format!("the patchy fog is left out: {why}"));
                    return Ok(None);
                }
            }
        };
        let material = Arc::new(SortedFog { apply, prepass, sort, distance: globals.transparent_sort_distance });
        request_ahead(cx.sink, &*material);
        let material = sink.material(MaterialEntry { passes: material, origin: None, wants_scope_camera: false });
        let mesh = if classic { halo3_quad(material) } else { reach::quad(material) };
        cx.sink.mesh(&mesh);
        let mesh = sink.mesh(mesh);
        // Level visibility keeps uncluttered sky rows across the cluster walk.
        // The fog material answers only the sorted transparent stage, never
        // the sky transparent stage, even though both can see this row.
        let tags = DrawableTags::PATCHY_FOG.union(DrawableTags::SKY);
        let slot = sink.instance(fog_instance(mesh, tags, PickId::new(pick_kind::PATCHY_FOG, 0)));
        let draw = PatchyDraw { level: Arc::new(level.clone()), globals: globals.clone(), game, slot };
        Ok(Some(if classic { Self::Halo3(draw) } else { Self::Reach(draw) }))
    }
}

impl PatchyDraw {
    fn view(&self, cx: &ViewContext<'_>, state: &mut PatchyFogState, out: &mut PatchyFogView) {
        if !cx.input.layers.shown(Layer::Fog) || cx.input.color.is_some_and(|color| color != DebugColor::Game) {
            return;
        }
        let Some(visible) = cx.visible.filter(|visible| visible.set.contains(self.slot)) else { return };
        let view = &cx.input.view;
        let weights = setting_weights(&self.level, view.position, visible.start);
        let patchy = PatchyFogWeighted::at(&self.level, &weights);
        let camera = PatchyCamera::of(view);
        let rules = GameRules::of(Some(self.game)).sky;
        state.advance(&self.globals, &patchy, &camera, cx.dt, true);
        out.constants = patchy_constants(rules, &self.globals, &patchy, state, &camera);
        if self.game != GameId::HaloReach {
            out.quad = out.constants.as_ref().map(|_| (cx.world.instance(self.slot).mesh, halo3_vertices(view).into()));
        }
        out.sort = out.constants.as_ref().map(|_| SortKey { layer: SortLayer(self.globals.sort_layer as u8), region: 0, z_sort: -self.globals.transparent_sort_distance });
    }
}

impl LayerOutput for PatchyFog {
    fn rebase(&mut self, at: SceneBase) {
        match self {
            Self::Halo3(own) | Self::Reach(own) => own.slot += at.instance,
            Self::Halo4(own) => own.rebase(at),
        }
    }
}

impl FrameFeature<Halo3Game> for PatchyFog {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        if let Self::Halo3(own) = self { own.view(cx, &mut state.light.patchy, &mut out.patchy); }
    }

    // The Halo 3 and ODST transparent stage emits the only draw.
    fn stages(&self, _: &FrameContext<'_>, _: &mut StageList<Halo3Game>) {}
}

impl FrameFeature<ReachGame> for PatchyFog {
    fn view(&self, cx: &ViewContext<'_>, state: &mut ReachViewState, out: &mut ReachView) {
        if let Self::Reach(own) = self { own.view(cx, &mut state.light.patchy, &mut out.patchy); }
    }

    fn targets(&self, _: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if matches!(self, Self::Reach(_)) { out.extend(reach::targets()); }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if let Self::Reach(own) = self
            && cx.game.reach().is_some_and(|view| view.patchy.constants.is_some())
        {
            out.push(ReachSlot::PatchyFogPrepass, reach::prepass(&cx.input.view, own.slot));
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        if let Self::Reach(own) = self { out.push(ReachSlot::PatchyFogPrepass, reach::prepass(&cx.input.view, own.slot)); }
    }
}

impl FrameFeature<Halo4Game> for PatchyFog {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo4ViewState, out: &mut Halo4View) {
        if let Self::Halo4(own) = self { own.view(cx, state, out); }
    }
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if let Self::Halo4(own) = self { own.targets(cx, out); }
    }
    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Self::Halo4(own) = self { own.stages(cx, out); }
    }
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Self::Halo4(own) = self { own.warm_stages(cx, out); }
    }
}

struct SortedFog {
    apply: Arc<ShaderPass>,
    prepass: Option<Arc<ShaderPass>>,
    sort: MaterialSort,
    distance: f32,
}

impl SortedFog {
    fn for_entry(&self, entry: EntryName) -> &ShaderPass {
        if entry == PATCHY_PREPASS && let Some(prepass) = &self.prepass { return prepass; }
        &self.apply
    }
}

impl MaterialPasses for SortedFog {
    fn revision(&self) -> u64 { self.apply.revision() }
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> { self.for_entry(entry).pass(entry, vertex) }
    fn facts(&self, entry: EntryName) -> EntryFacts { self.for_entry(entry).facts(entry) }
    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.for_entry(entry).bind(entry, draw, out); }
    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) { self.for_entry(entry).bind_draw(entry, draw, out); }

    fn live_indices(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Range<u32>> {
        if entry != TRANSPARENT_ENTRY {
            return None;
        }
        let queued = draw.frame.game.halo3().map(|view| &view.patchy).or_else(|| draw.frame.game.reach().map(|view| &view.patchy));
        (draw.stage != StageId::Transparents || queued.is_none_or(|patchy| patchy.sort.is_none())).then_some(0..0)
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.apply.images(visit);
        if let Some(prepass) = &self.prepass { prepass.images(visit); }
    }
    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.apply.passes(visit);
        if let Some(prepass) = &self.prepass { prepass.passes(visit); }
    }
    fn sort(&self) -> MaterialSort { self.sort }

    fn view_sort(&self, view: &View) -> Option<([f32; 3], SortPlane)> {
        // Reach 0x18026EFEC and Halo 3 0x18068BFB0: queue the fog as a
        // plane the authored sort distance ahead of the eye.
        let point = std::array::from_fn(|axis| view.position[axis] + view.forward[axis] * self.distance);
        let normal = view.forward.map(|v| -v);
        Some((point, SortPlane { plane: [normal[0], normal[1], normal[2], dot(normal, point)], radius: self.distance }))
    }
}

pub(crate) fn fog_instance(mesh: MeshId, tags: DrawableTags, pick: PickId) -> Instance {
    Instance { mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None, fade: FadeRange::default(), cluster: None,
        tags, pick, object: None, parts: PartChoice::All, layer: Layer::Fog }
}

fn halo3_layout() -> VertexLayout {
    VertexLayout { stride: 24, attributes: vec![attribute("POSITION0", VertexFormat::Float32x4, 0), attribute("TEXCOORD0", VertexFormat::Float32x2, 16)] }
}

/// The corners of the screen in the shader's texture coordinates.
const HALO3_CORNERS: [[f32; 2]; 4] = [[-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]];

/// Its vertices are each view's own ([`halo3_vertices`]); these only give the
/// buffer its size.
fn halo3_quad(material: MaterialId) -> MeshDesc {
    let vertices = vec![0u8; HALO3_CORNERS.len() * halo3_layout().stride as usize];
    let mut part = MeshPart::new(0, 6, material);
    part.kind = PartKind::Transparent;
    MeshDesc::new(halo3_layout(), vertices, vec![0u32, 1, 2, 0, 2, 3], vec![part], Aabb { min: [-1.0, -1.0, 1.0], max: [1.0; 3] })
}

/// The quad over the view, one unit ahead of its eye, in the world: the shader
/// takes the direction to a pixel from it.
fn halo3_vertices(view: &View) -> Vec<u8> {
    let forward = view.forward;
    let right = unit_or_unchanged(cross(forward, [0.0, 0.0, 1.0]));
    let up = cross(right, forward);
    let p = &view.projection;
    HALO3_CORNERS
        .into_iter()
        .flat_map(|[u, v]| {
            let [x, y, z]: [f32; 3] = std::array::from_fn(|axis| {
                view.position[axis] + forward[axis] + right[axis] * u / p[0][0] + up[axis] * v / p[1][1]
            });
            [x, y, z, 1.0, u, v]
        })
        .flat_map(f32::to_le_bytes)
        .collect()
}

fn halo3_pass(cx: &MaterialBuild<'_>, noise: MaterialTexture) -> Result<Arc<ShaderPass>, String> {
    let blend = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha, operation: wgpu::BlendOperation::Add };
    let state = PassState { blend: [BlendKey::new(Some(wgpu::BlendState { color: blend, alpha: blend })); 4], cull: CullKey::NONE,
        depth_write: false, write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4], ..PassState::default() };
    ShaderPass::engine(cx, HALO3_PATCHY_FOG, 0)?
        .entry(TRANSPARENT_ENTRY).layout(halo3_layout().id()).state(state)
        .texture("tex_noise", noise)
        .texture("tex_scene_depth", MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp()))
        .draw_values(&[
            "inverse_z_transform", "texcoord_basis", "attenuation_data", "eye_position", "window_pixel_bounds",
            "sheet_fade_factors0", "sheet_fade_factors1", "sheet_depths0", "sheet_depths1",
            "tex_coord_transform0", "tex_coord_transform1", "tex_coord_transform2", "tex_coord_transform3",
            "tex_coord_transform4", "tex_coord_transform5", "tex_coord_transform6", "tex_coord_transform7",
            "atmosphere_constant_0", "atmosphere_constant_1", "atmosphere_constant_2", "atmosphere_constant_3",
            "atmosphere_constant_5", "atmosphere_constant_extra",
        ], Arc::new(|draw, slots| {
            let Some(view) = draw.frame.game.halo3() else { return };
            let Some(c) = &view.patchy.constants else { return };
            let inverse_z = halo3_inverse_z(draw.view.depth_to_distance());
            let rows = [inverse_z, c.texcoord_basis, c.attenuation_data, c.eye_position, [0.5; 4],
                c.sheet_fade_factors[0], c.sheet_fade_factors[1], c.sheet_depths[0], c.sheet_depths[1]];
            let [s0, s1, s2, s3, _, s5, extra] = view.fog;
            for (index, row) in rows.into_iter().chain(c.tex_coord_transform).chain([s0, s1, s2, s3, s5, extra]).enumerate() {
                slots.set(index, UniformValue::Vec4(row));
            }
        })).build()
}

fn halo3_inverse_z([numerator_bias, numerator_scale, denominator_bias, denominator_scale]: [f32; 4]) -> [f32; 4] {
    // The kit shader evaluates xy * depth + zw, then x / -y.
    [numerator_scale, -denominator_scale, numerator_bias, -denominator_bias]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_classic_quad_covers_the_view_one_unit_ahead() {
        let camera = GameRules::of(Some(GameId::Halo3)).camera;
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view(camera, [1200, 720]);
        let vertices = halo3_vertices(&view);
        assert_eq!(vertices.len(), halo3_quad(MaterialId(0)).vertices.bytes().len());
        for (vertex, corner) in vertices.as_chunks::<24>().0.iter().zip(HALO3_CORNERS) {
            let value = |at: usize| f32::from_le_bytes(std::array::from_fn(|byte| vertex[4 * at + byte]));
            let position = [value(0), value(1), value(2)];
            let clip = view.clip(position);
            assert!((clip[3] - 1.0).abs() < 1e-3, "{clip:?}");
            assert!((clip[0] / clip[3] - corner[0]).abs() < 1e-3 && (clip[1] / clip[3] - corner[1]).abs() < 1e-3, "{clip:?} at {corner:?}");
            assert_eq!([value(3), value(4), value(5)], [1.0, corner[0], corner[1]]);
        }
    }

    #[test]
    fn the_classic_shader_decodes_both_finite_planes() {
        let near = 1.0 / 128.0;
        let far = 10_240.0;
        let camera = GameRules::of(Some(GameId::Halo3)).camera;
        let view = blam_sim::camera::flying_camera::FlyingCamera::default().view(camera, [1200, 720]).with_planes(near, Some(far));
        let [x, y, z, w] = halo3_inverse_z(view.depth_to_distance());
        let distance = |depth: f32| (x * depth + z) / -(y * depth + w);
        assert!((distance(1.0) - near).abs() < f32::EPSILON);
        assert!((distance(0.0) - far).abs() < 0.01);
    }
}
