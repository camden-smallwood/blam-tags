//! The atmospheric look-up table and its application to the lit picture.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::EngineShaderId;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::{fog_view, setting_weights};
use blam_tags::game::GameId;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{BlendKey, CompareKey, CullKey, PassState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::MeshDesc;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{
    Content, DrawOverrides, Read, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet,
};
use crate::render::views::game_views::{Halo4Game, ReachGame, ReachView, ReachViewState};
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::{atmosphere_fog_halo4 as halo4, atmosphere_fog_reach as reach};

pub(crate) const FOG_TABLE_TARGET: TargetRef = TargetRef::Frame(TargetId::FogTable);

pub enum ScreenFog {
    Reach(ReachScreenPasses),
    Halo4(halo4::H4ScreenFog),
}

pub struct ReachScreenPasses {
    level: Arc<LoadedLevel>,
    table: (EntryName, u32),
    strip: [(EntryName, u32); 2],
}

impl ScreenFog {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level.filter(|_| cx.options.game_shaders) else { return Ok(None) };
        match cx.known_game()? {
            GameId::HaloReach if level.assembly.reach().is_some_and(|own| !own.atmosphere.settings.is_empty()) => {
                reach::load(cx.materials()?, sink, Arc::new(level.clone())).map(Some).map_err(LoadError::Failed)
            }
            GameId::Halo4 | GameId::Halo2Amp => halo4::H4ScreenFog::load(cx, sink).map(|fog| fog.map(Self::Halo4)),
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Ok(None),
        }
    }

    pub(super) fn reach(level: Arc<LoadedLevel>, table: (EntryName, u32), strip: [(EntryName, u32); 2]) -> Self {
        Self::Reach(ReachScreenPasses { level, table, strip })
    }
}

impl ReachScreenPasses {
    fn target(out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::sized(TargetId::FogTable, wgpu::TextureFormat::Rgba16Float, [256, 256]));
    }

    fn stage(&self, view: &View, entry: EntryName, table: bool, overrides: DrawOverrides, keep: Option<u64>) -> Option<StageDesc> {
        let (_, slot) = if table {
            self.table
        } else {
            *self.strip.iter().find(|(own, _)| *own == entry)?
        };
        let id = if table { StageId::FogTable } else { StageId::ScreenFog };
        Some(StageDesc {
            targets: TargetSet {
                color: vec![if table { FOG_TABLE_TARGET } else { TargetRef::Hdr }],
                depth: (!table).then_some(TargetRef::Depth),
                inputs: Vec::new(),
            },
            reads: if table { Vec::new() } else { vec![(FOG_TABLE_TARGET, Read::Material), (TargetRef::Depth, Read::Material)] },
            depth_read_only: !table,
            content: if table { Content::Overwrite } else { Content::Keep },
            keep,
            ..halo4::screen_stage(id, view, slot, entry, overrides.values)
        })
    }
}

impl LayerOutput for ScreenFog {
    fn rebase(&mut self, at: SceneBase) {
        match self {
            Self::Reach(own) => {
                own.table.1 += at.instance;
                for (_, slot) in &mut own.strip {
                    *slot += at.instance;
                }
            }
            Self::Halo4(own) => own.rebase(at),
        }
    }
}

impl FrameFeature<ReachGame> for ScreenFog {
    fn view(&self, cx: &ViewContext<'_>, _: &mut ReachViewState, out: &mut ReachView) {
        let Self::Reach(own) = self else { return };
        let level = &own.level;
        let cluster = cx.visible.and_then(|visible| visible.start);
        let eye = cx.input.view.position;
        out.fog.fog = fog_view(level, &setting_weights(level, eye, cluster), eye, cluster.map(|cluster| cluster.bsp));
        out.fog.with_lights = out.fog.fog.screen.is_some_and(|constants| constants.fog_type == 2);
    }

    fn targets(&self, _: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        ReachScreenPasses::target(out);
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Self::Reach(own) = self else { return };
        let Some(fog) = cx.game.reach().map(|view| &view.fog) else { return };
        let Some(constants) = fog.fog.screen.filter(|constants| constants.fog_type != 0) else { return };
        let view = &cx.input.view;
        let rows = reach::table_rows(&fog.fog, constants);
        let key = table_key(reach::FOG_TABLE, view.position[2], &[&rows]);
        if let Some(stage) = own.stage(view, reach::FOG_TABLE, true, reach::table_values(&rows), Some(key)) {
            out.push(ReachSlot::FogTable, stage);
        }
        let strip = reach::strip_values(view, &constants, &rows[4..]);
        if let Some(stage) = own.stage(view, reach::strip_entry(fog.with_lights), false, strip, None) {
            out.push(ReachSlot::ScreenFog, stage);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        let Self::Reach(own) = self else { return };
        let view = &cx.input.view;
        if let Some(table) = own.stage(view, own.table.0, true, DrawOverrides::default(), None) {
            out.push(ReachSlot::FogTable, table);
        }
        for (entry, _) in own.strip {
            if let Some(strip) = own.stage(view, entry, false, DrawOverrides::default(), None) {
                out.push(ReachSlot::ScreenFog, strip);
            }
        }
    }
}

impl FrameFeature<Halo4Game> for ScreenFog {
    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        if let Self::Halo4(own) = self { own.targets(cx, out); }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        let Self::Halo4(own) = self else { return };
        let Some(view) = cx.game.halo4() else { return };
        let Some(constants) = view.fog.fog.halo4.as_ref() else { return };
        let mut stages = StageList::new();
        own.stages(cx, &mut stages);
        for mut stage in stages.finish() {
            if stage.id == StageId::FogTable {
                if let StageKind::Draw(draw) = &stage.kind {
                    let layers = constants.layers.as_flattened();
                    let mut rows: [&[[f32; 4]]; 4] = [&constants.lut, layers, &[], &[]];
                    if let Some(functions) = &view.fog.functions {
                        rows[2] = functions.ground.as_chunks::<4>().0;
                        rows[3] = functions.sky.as_chunks::<4>().0;
                    }
                    stage.keep = Some(table_key(draw.entry, cx.input.view.position[2], &rows));
                }
                out.push(Halo4Slot::FogTable, stage);
            } else {
                out.push(Halo4Slot::ScreenFog, stage);
            }
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Self::Halo4(own) = self { own.warm_stages(cx, out); }
    }
}

pub(super) fn table_key(entry: EntryName, eye_height: f32, rows: &[&[[f32; 4]]]) -> u64 {
    let mut key = DefaultHasher::new();
    entry.0.hash(&mut key);
    eye_height.to_bits().hash(&mut key);
    for section in rows {
        section.len().hash(&mut key);
        for value in section.iter().flat_map(|row| row.iter()) {
            value.to_bits().hash(&mut key);
        }
    }
    key.finish()
}

pub(crate) fn fog_state(overwrite: bool, compare: wgpu::CompareFunction) -> PassState {
    let fog = wgpu::BlendState {
        color: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::SrcAlpha, operation: wgpu::BlendOperation::Add },
        alpha: wgpu::BlendComponent { src_factor: wgpu::BlendFactor::Zero, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Add },
    };
    PassState {
        cull: CullKey::NONE,
        depth_write: false,
        depth_compare: CompareKey::new(compare),
        blend: [BlendKey::new((!overwrite).then_some(fog)); 4],
        write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
        ..PassState::default()
    }
}

type FrameTexture = (&'static [&'static str], TargetRef, SamplerState);

pub(super) fn engine_pass(
    cx: &MaterialBuild<'_>, shader: EngineShaderId, case: u16, entry: EntryName, layout: crate::rasterizer::rasterizer_states::VertexLayoutId,
    table: bool, textures: &[FrameTexture],
) -> Result<Arc<ShaderPass>, String> {
    let compare = if table { wgpu::CompareFunction::Always } else { wgpu::CompareFunction::Greater };
    let recipe = || ShaderPass::engine(cx, shader, case).map(|pass| pass.entry(entry).layout(layout).state(fog_state(table, compare)));
    let mut pass = recipe()?;
    if !textures.is_empty() {
        let reflected = recipe()?.build()?;
        let interface = reflected.interface().ok_or("screen fog: no shader interface")?;
        for &(names, target, sampler) in textures {
            let name = names.iter().find(|name| crate::render_methods::shader_pass::named_texture(interface, name).is_some())
                .ok_or_else(|| format!("screen fog: no texture for {target:?}"))?;
            pass = pass.texture(name, MaterialTexture::frame(target, sampler));
        }
    }
    pass.build()
}

pub(super) fn add_quad(
    cx: &MaterialBuild<'_>, sink: &mut SceneSink, pass: Arc<ShaderPass>,
    mesh: impl FnOnce(crate::render_methods::render_method_submit::MaterialId) -> MeshDesc,
) -> u32 {
    crate::render_methods::material_build::request_ahead(cx.sink, &*pass);
    let material = sink.material(crate::render_methods::render_method_submit::MaterialEntry {
        passes: pass, origin: None, wants_scope_camera: false,
    });
    let mesh = mesh(material);
    cx.sink.mesh(&mesh);
    let mesh = sink.mesh(mesh);
    sink.instance(crate::render::render_patchy_fog::fog_instance(mesh, DrawableTags::SCREEN, crate::render::render_instance::PickId::NONE))
}

pub(crate) fn draw_view(
    view: &View, slots: impl IntoIterator<Item = (u32, f32)>,
) -> Arc<crate::render::render_stages::StageView> {
    Arc::new(crate::render::render_stages::StageView {
        view: *view,
        visible: Some(crate::render::render_visibility::VisibleSet::new(slots.into_iter().collect(), Vec::new())),
        viewport: None,
    })
}
