//! Reach's fog volumes and the full-picture pass when the camera enters one.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{REACH_PLANAR_FOG, REACH_PLANAR_FOG_ALBEDO};
use blam_sim::render::render_view::{View, invert};
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::sky_atm::patchy_fog::PlanarFog;
use blam_tags_definitions::runtime::TagReference;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_frame_ids::StageId;
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, PickId};
use crate::render::render_mesh::{MeshDesc, MeshPart, PartKind};
use crate::render::render_patchy_fog::fog_instance;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, DrawStage, OverrideValue, PassFilter, Read, Select, StageDesc, TargetRef, TargetSet, TextureSlot};
use crate::render::views::game_views::{ReachGame, ReachView, ReachViewState};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialEntry, MaterialTexture};
use crate::render_methods::shader_pass::{ShaderPass, named_texture};
use crate::sky_atm::atmosphere_fog_reach::shader_matrix;
use crate::sky_atm::screen_fog::{draw_view, fog_state};

const PLANAR_FOG: EntryName = EntryName("reach_planar_fog");
const PLANAR_FOG_FULL: EntryName = EntryName("reach_planar_fog_full");
const PLANAR_FOG_PICK_KIND: u8 = 7;
const CAMERA_RADIUS: f32 = 0.1;
const PALETTE: &str = "k_ps_planar_fog_sampler_palette";
const DEPTH: &str = "k_ps_planar_fog_sampler_depth_buffer";

struct FogDraw {
    fog: PlanarFog,
    volume: u32,
    full: u32,
    palette: Option<MaterialTexture>,
}

pub struct ReachPlanarFogs(Vec<FogDraw>);

impl ReachPlanarFogs {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level.filter(|_| cx.options.game_shaders) else { return Ok(None) };
        let Some(reach) = level.assembly.reach() else { return Ok(None) };
        let authored: Vec<_> = reach.planar_fogs.iter().filter(|fog| fog.appearance.is_some() && !fog.vertices.is_empty()).collect();
        if authored.is_empty() {
            return Ok(None);
        }

        let materials = cx.materials()?;
        let volume = pass(materials, PLANAR_FOG).map_err(LoadError::Failed)?;
        let full = pass(materials, PLANAR_FOG_FULL).map_err(LoadError::Failed)?;
        let volume = sink.material(MaterialEntry { passes: volume, origin: None, wants_scope_camera: false });
        let full = sink.material(MaterialEntry { passes: full, origin: None, wants_scope_camera: false });
        let mut draws = Vec::with_capacity(authored.len());
        for (index, fog) in authored.into_iter().enumerate() {
            let palette = fog.appearance.as_ref().filter(|a| a.enable_color_palette).and_then(|a| a.palette.as_ref()).map(|path| {
                let reference = TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: path.clone() };
                materials.textures.bitmap(cx.tags, Some(&reference), DefaultImage::Black, TextureKind::D2, SamplerState::bilinear_clamp())
            });
            let mut place = |geometry: &[[f32; 3]], indices: Vec<u32>, material, n| {
                let vertices = geometry.iter().flatten().flat_map(|f| f.to_le_bytes()).collect::<Vec<_>>();
                let mut part = MeshPart::new(0, indices.len() as u32, material);
                part.kind = PartKind::Transparent;
                let mesh = MeshDesc::new(position_layout(), vertices, indices, vec![part], fog.bounds());
                cx.sink.mesh(&mesh);
                let mesh = sink.mesh(mesh);
                sink.instance(fog_instance(mesh, DrawableTags::PATCHY_FOG, PickId::new(PLANAR_FOG_PICK_KIND, n)))
            };
            let first = 2 * index as u32;
            let volume = place(&fog.vertices, (0..fog.vertices.len() as u32).collect(), volume, first);
            let full = place(&[[0.0; 3]; 4], vec![0, 1, 2, 0, 2, 3], full, first + 1);
            draws.push(FogDraw { fog: fog.clone(), volume, full, palette });
        }
        Ok(Some(Self(draws)))
    }

    fn inside(&self, eye: [f32; 3]) -> Option<usize> {
        // The first prism in design and fog order wins when they overlap.
        self.0.iter().position(|draw| draw.fog.contains(eye, CAMERA_RADIUS))
    }

    fn stage(&self, view: &View, full: bool, fogs: impl Iterator<Item = usize>) -> Option<StageDesc> {
        let mut overrides = DrawOverrides::default();
        let matrix = shader_matrix(&invert(&view.view_projection())?);
        overrides.values.push((None, "k_ps_view_xform_inverse", OverrideValue::Matrix(matrix)));
        let mut instances = Vec::new();
        for draw in fogs.filter_map(|index| self.0.get(index)) {
            let Some(c) = draw.fog.constants(view.position) else { continue };
            let slot = if full { draw.full } else { draw.volume };
            instances.push((slot, 1.0));
            for (name, value) in [
                ("k_ps_planar_fog_settings_0", OverrideValue::Vec4(c.settings[0])),
                ("k_ps_planar_fog_settings_1", OverrideValue::Vec4(c.settings[1])),
                ("k_ps_planar_fog_settings_2", OverrideValue::Vec4(c.settings[2])),
                ("k_ps_planar_fog_palette_settings", OverrideValue::Vec4(c.palette_settings)),
                ("k_bool_enable_color_palette", OverrideValue::Bool(c.enable_color_palette)),
                ("k_bool_enable_alpha_palette", OverrideValue::Bool(c.enable_alpha_palette)),
            ] {
                overrides.values.push((Some(slot), name, value));
            }
            if let Some(palette) = &draw.palette {
                overrides.textures.push((Some(slot), TextureSlot::Name(PALETTE), palette.clone()));
            }
        }
        if instances.is_empty() {
            return None;
        }
        // Depth is only sampled. In the full-picture pass the cleared depth
        // reconstructs the far plane, so the sky receives the fog too.
        Some(StageDesc {
            targets: TargetSet { color: vec![TargetRef::Hdr], depth: None, inputs: Vec::new() },
            reads: vec![(TargetRef::Depth, Read::Material)],
            view: Some(draw_view(view, instances)),
            ..StageDesc::draw(StageId::PlanarFog, DrawStage {
                entry: if full { PLANAR_FOG_FULL } else { PLANAR_FOG },
                select: Select { tags: DrawableTags::PATCHY_FOG, pass: PassFilter::All },
                order: crate::render::render_stages::DrawOrder::AsListed,
                overrides: Some(Arc::new(overrides)),
                ..DrawStage::default()
            })
        })
    }
}

fn pass(cx: &MaterialBuild<'_>, entry: EntryName) -> Result<Arc<ShaderPass>, String> {
    let shader = if entry == PLANAR_FOG_FULL { REACH_PLANAR_FOG_ALBEDO } else { REACH_PLANAR_FOG };
    let recipe = || ShaderPass::engine(cx, shader, 0)
        .map(|pass| pass.entry(entry).layout(position_layout().id()).state(fog_state(false, wgpu::CompareFunction::Always)));
    let reflected = recipe()?.build()?;
    let interface = reflected.interface().ok_or("planar fog: no shader interface")?;
    named_texture(interface, DEPTH).ok_or("planar fog: no scene depth texture")?;
    recipe()?.texture(DEPTH, MaterialTexture::frame(TargetRef::Depth, SamplerState::point_clamp())).build()
}

impl LayerOutput for ReachPlanarFogs {
    fn rebase(&mut self, at: SceneBase) {
        for draw in &mut self.0 {
            draw.volume += at.instance;
            draw.full += at.instance;
        }
    }
}

impl FrameFeature<ReachGame> for ReachPlanarFogs {
    fn view(&self, cx: &ViewContext<'_>, _: &mut ReachViewState, out: &mut ReachView) {
        out.fog.planar = self.inside(cx.input.view.position).and_then(|index| u16::try_from(index).ok());
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let view = &cx.input.view;
        let inside = cx.game.reach().and_then(|own| own.fog.planar).map(usize::from);
        if let Some(stage) = self.stage(view, false, (0..self.0.len()).filter(|index| Some(*index) != inside)) {
            out.push(ReachSlot::PlanarFog, stage);
        }
        if let Some(stage) = self.stage(view, true, inside.into_iter()) {
            out.push(ReachSlot::PlanarFog, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        for full in [false, true] {
            if let Some(stage) = self.stage(&cx.input.view, full, 0..self.0.len()) {
                out.push(ReachSlot::PlanarFog, stage);
            }
        }
    }

    fn images(&self, _: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for palette in self.0.iter().filter_map(|draw| draw.palette.as_ref()) {
            visit(palette.clone(), TextureKind::D2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_authored_fog_wins_at_the_prism_boundary() {
        let fog = PlanarFog { triangles: vec![vec![[1.0, 0.0, 0.0, 1.0]]], ..PlanarFog::default() };
        let row = |volume| FogDraw { fog: fog.clone(), volume, full: volume + 1, palette: None };
        let fogs = ReachPlanarFogs(vec![row(0), row(2)]);
        assert_eq!(fogs.inside([1.05, 0.0, 0.0]), Some(0));
        assert_eq!(fogs.inside([1.2, 0.0, 0.0]), None);
    }
}
