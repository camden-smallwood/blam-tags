//! Halo 4's three light shaft passes (Halo 4 `0x1408BD370`): extract the
//! sky behind the near mask, downsample luminance, then march toward the sun.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::engine_shaders::{HALO4_BLOOM_DOWNSAMPLE, HALO4_LIGHT_SHAFTS};
use blam_sim::bitmaps::bitmap_images::LodBias;
use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_functions::names::FunctionsAt;
use blam_sim::render::parameter_animation::{AnimationOwner, Gen3Animated, Gen3Animation};
use blam_sim::render::render_view::{View, mat_vec};
use blam_sim::render_methods::material_rules::MaterialRules;
use blam_sim::render_methods::material_submit_halo4::H4ScreenMaterial;
use blam_sim::render_methods::render_method_forms::{BitmapUse, DefaultImage, FinishedMaterial};
use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::sky_atm::light_shafts_halo4::{halo4_light_shaft_constants, halo4_light_shaft_source};
use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;

use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::rasterizer::rasterizer_states::CullKey;
use crate::rasterizer::{PassState, SamplerState};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo4Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{ClearValues, OverrideValue, Read, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet, TargetSize, TextureSlot};
use crate::render::render_view_features::LightShaftView;
use crate::render::views::game_views::{Halo4Game, Halo4View, Halo4ViewState};
use crate::render_methods::material_build::baked_sampler;
use crate::render_methods::render_method_submit::{EntryName, MaterialTexture};
use crate::render_methods::shader_pass::ShaderPass;
use crate::sky_atm::atmosphere_fog_halo4::{engine_texture, screen_material, screen_row, screen_stage};

const EXTRACT: EntryName = EntryName("halo4_shaft_extract");
const DOWN: EntryName = EntryName("halo4_shaft_downsample");
const MARCH: EntryName = EntryName("halo4_shaft_march");
const HALF: TargetRef = TargetRef::Frame(TargetId::LightShaftsTemp);
const QUARTER: TargetRef = TargetRef::Frame(TargetId::LightShaftsScratch);
const RESULT: TargetRef = TargetRef::Frame(TargetId::LightShafts);

struct Mask {
    images: Vec<MaterialTexture>,
    frame: Option<Gen3Animation>,
    bias: LodBias,
    binding: &'static str,
}

type SunDirectionAndColor = ([f32; 3], [f32; 3]);

pub struct H4LightShafts {
    row: u32,
    game: GameId,
    suns: Vec<(BspIndex, SunDirectionAndColor)>,
    material: Arc<FinishedMaterial>,
    mask: Mask,
}

impl H4LightShafts {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(level) = cx.level.filter(|_| cx.options.game_shaders) else { return Ok(None) };
        let Some(assembly) = level.assembly.halo4() else { return Ok(None) };
        if level.throttles.set.flags.disable_light_shafts || !assembly.patchy.extras.iter().any(|setting| setting.shaft.decay.abs() >= 0.0001) {
            return Ok(None);
        }
        let build = cx.materials()?;
        let material = H4ScreenMaterial::load(cx.tags, 209).map_err(LoadError::Failed)?.material;
        let binding = engine_texture(build, HALO4_LIGHT_SHAFTS, 1, &["mask_mapTexture", "mask_map_texture", "mask_map"])?;
        let parameter = material.parameter("mask_map");
        let bitmap = parameter.and_then(|p| p.bitmap.as_ref());
        let frame = parameter.and_then(|p| p.animations.iter().find(|animation| animation.writes == Gen3Animated::Frame)).cloned();
        let count = match (bitmap.map(|b| &b.bitmap), &frame) {
            (Some(BitmapUse::Tag(tag)), Some(_)) => cx.tags.runtime::<BitmapHeader>(tag, &()).map_or(1, |header| header.images.len().max(1)),
            _ => 1,
        };
        let images = (0..count).map(|index| {
            bitmap.and_then(|b| {
                let image = if count > 1 { index as u32 } else { b.image };
                build.textures.get(cx.tags, &b.bitmap, image, TextureKind::D2, baked_sampler(b.sampler, None, build.anisotropy_level))
            }).unwrap_or_else(|| build.textures.bitmap(cx.tags, None, DefaultImage::White, TextureKind::D2, SamplerState::wrap()))
        }).collect::<Vec<_>>();
        let mask = Mask { images, frame, bias: bitmap.map_or(LodBias::NONE, |b| b.lod_bias), binding };

        let state = PassState {
            depth_write: false, cull: CullKey::NONE,
            write_mask: [wgpu::ColorWrites::ALL.bits() as u8; 4],
            ..PassState::default()
        };
        let pass = |shader, case, entry| ShaderPass::engine(build, shader, case).map(|pass| pass.entry(entry).state(state.clone())).map_err(LoadError::Failed);
        let bind = |pass: ShaderPass, shader, case, names, target, sampler| {
            engine_texture(build, shader, case, names).map(|name| pass.texture(name, MaterialTexture::frame(target, sampler)))
        };
        let bilinear = SamplerState::bilinear_clamp();
        let source = &["source_sampler", "source_samplerTexture", "source_sampler_texture"][..];
        let depth = &["depth_sampler", "depth_samplerTexture", "depth_sampler_texture"][..];
        let surface = &["ps_surface_samplerTexture", "ps_surface_sampler_texture", "ps_surface_sampler"][..];
        let extract = bind(pass(HALO4_LIGHT_SHAFTS, 0, EXTRACT)?, HALO4_LIGHT_SHAFTS, 0, source, TargetRef::Hdr, bilinear)?;
        let extract = bind(extract, HALO4_LIGHT_SHAFTS, 0, depth, TargetRef::Depth, SamplerState::point_clamp())?;
        let down = bind(pass(HALO4_BLOOM_DOWNSAMPLE, 0, DOWN)?, HALO4_BLOOM_DOWNSAMPLE, 0, surface, HALF, bilinear)?;
        let march = bind(pass(HALO4_LIGHT_SHAFTS, 1, MARCH)?, HALO4_LIGHT_SHAFTS, 1, source, QUARTER, bilinear)?
            .texture(mask.binding, mask.images[0].clone());
        let materials = [screen_material(sink, extract)?, screen_material(sink, down)?, screen_material(sink, march)?];
        let suns = level.assembly.bsps.iter().filter_map(|bsp| bsp.sun.map(|(toward, color)| (bsp.index, (toward.map(|axis| -axis), color)))).collect();
        Ok(Some(Self { row: screen_row(sink, &materials, false, Layer::Flares), game: build.game, suns, material, mask }))
    }

    fn stages_for(&self, cx: &FrameContext<'_>, constants: [[f32; 4]; 6], out: &mut StageList<Halo4Game>) {
        let view = &cx.input.view;
        let [near_mask, sun, color, range, _, _] = constants;
        let size = |divisor| {
            let [w, h] = TargetSize::Divided(divisor).at(view.size).map(|side| side as f32);
            [w.recip(), h.recip(), w, h]
        };
        let stage = |id, entry, target, reads: Vec<_>, values| StageDesc {
            targets: TargetSet { color: vec![target], ..Default::default() },
            reads: reads.into_iter().map(|target| (target, Read::Material)).collect(),
            // A pending pipeline or bitmap must not leave a prior view's mask.
            clear: Some(ClearValues { color: Some([0.0; 4]), ..Default::default() }),
            ..screen_stage(id, view, self.row, entry, values)
        };
        let row = |name, value| (None, name, OverrideValue::Vec4(value));
        let extract = vec![row("ps_scale", near_mask), row("ps_pixel_size", size(1))];
        out.push(Halo4Slot::LightShafts, stage(StageId::LightShaftsExtract, EXTRACT, HALF, vec![TargetRef::Hdr, TargetRef::Depth], extract));
        let down = vec![row("ps_scale", [1.0; 4]), row("ps_pixel_size", size(2))];
        out.push(Halo4Slot::LightShafts, stage(StageId::LightShaftsDown, DOWN, QUARTER, vec![HALF], down));

        let owner = AnimationOwner::Level { number: 0.0, interpolators: FunctionsAt::fixed(&cx.world.assets.interpolators) };
        let rules: &MaterialRules = GameRules::of(Some(self.game)).materials;
        let phases = blam_tags::material::entry_point_phase_mask(1);
        let register = |index| self.material.submit.register_at(index, phases, cx.time.into(), owner, rules);
        let transforms: [[f32; 4]; 12] = std::array::from_fn(|i| register(i as u16));
        let march = vec![
            row("ps_screen_sun_pos", sun),
            row("ps_screen_sun_col", color),
            row("ps_screen_maximum_range", range),
            row("ps_pixel_size", size(4)),
            row("user_parameter_160", register(160)),
            row("user_parameter_161", register(161)),
            (None, "ps_material_shader_transforms", OverrideValue::Rows(Arc::from(transforms))),
            (None, "mask_mapTexture_lod_bias", OverrideValue::Float(self.mask.bias.at(view.size[1]))),
        ];
        let mut march = stage(StageId::LightShaftsMarch, MARCH, RESULT, vec![QUARTER], march);
        if let StageKind::Draw(draw) = &mut march.kind
            && let Some(overrides) = &mut draw.overrides
            && let Some(frame) = &self.mask.frame
        {
            let index = frame.frame(self.mask.images.len(), cx.time.into(), owner, rules);
            Arc::make_mut(overrides).textures.push((None, TextureSlot::Name(self.mask.binding), self.mask.images[index].clone()));
        }
        out.push(Halo4Slot::LightShafts, march);
    }
}

impl LayerOutput for H4LightShafts {
    fn rebase(&mut self, at: SceneBase) {
        self.row += at.instance;
    }
}

impl FrameFeature<Halo4Game> for H4LightShafts {
    fn view(&self, cx: &ViewContext<'_>, _state: &mut Halo4ViewState, out: &mut Halo4View) {
        let camera_bsp = cx.visible.and_then(|visible| visible.start).map(|cluster| cluster.bsp);
        // AccumFog only reads the camera BSP's sun. The fallback to another
        // BSP belongs to the shaft source's no-fog-light branch.
        let camera_sun = self.suns.iter().find(|(bsp, _)| Some(*bsp) == camera_bsp).map(|(_, sun)| *sun);
        let suns: Vec<_> = camera_sun.into_iter().chain(self.suns.iter().filter(|(bsp, _)| Some(*bsp) != camera_bsp).map(|(_, sun)| *sun)).collect();
        let blend = &out.fog.extras;
        let Some(source) = halo4_light_shaft_source(blend, &suns) else { return };
        let view = &cx.input.view;
        let Some(sun) = sun_uv(view, source.direction) else { return };
        let Some(shaft) = halo4_light_shaft_constants(&source, &blend.shaft, view.forward, Some(sun)) else { return };
        let depth = depth_ahead(view, shaft.minimum_caster_distance);
        out.shafts = Some(LightShaftView {
            sun,
            constants: [[depth, 0.0, 0.0, 0.0], shaft.screen_sun_pos, shaft.screen_sun_col, shaft.screen_maximum_range, [0.0; 4], [0.0; 4]],
        });
    }

    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.extend(shaft_targets(self.game));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        if let Some(shaft) = cx.game.halo4().and_then(|view| view.shafts.as_ref()) {
            self.stages_for(cx, shaft.constants, out);
        }
    }

    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo4Game>) {
        self.stages_for(cx, [[0.0; 4]; 6], out);
    }

    fn images(&self, _cx: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for image in &self.mask.images {
            visit(image.clone(), TextureKind::D2);
        }
    }
}

fn shaft_targets(game: GameId) -> [TargetDesc; 3] {
    // H2A's 47–49 are UNORM8 (tag_test 0x1424A74D8); H4's two temps
    // are UNORM16 (0x1424A6008), with the frame graph's device fallback.
    let temp = if game == GameId::Halo2Amp { wgpu::TextureFormat::Rgba8Unorm } else { wgpu::TextureFormat::Rgba16Unorm };
    [
        TargetDesc::divided(TargetId::LightShaftsTemp, temp, 2),
        TargetDesc::divided(TargetId::LightShaftsScratch, temp, 4),
        TargetDesc::divided(TargetId::LightShafts, wgpu::TextureFormat::Rgba8Unorm, 4),
    ]
}

fn sun_uv(view: &View, direction: [f32; 3]) -> Option<[f32; 2]> {
    let eye = mat_vec(&view.view, [direction[0], direction[1], direction[2], 0.0]);
    // The affine Z gate accepts equality even though that screen position
    // was zeroed (Halo 4 0x140C494F2, H2A 0x140C47B2D).
    if !eye[2].is_finite() || eye[2] > -1e-4 {
        return None;
    }
    if eye[2] == -1e-4 {
        return Some([0.0, 1.0]);
    }
    let clip = mat_vec(&view.projection, [eye[0], eye[1], eye[2], 1.0]);
    (clip[3] != 0.0).then(|| [clip[0] / clip[3] * 0.5 + 0.5, clip[1] / clip[3] * 0.5 + 0.5])
}

fn depth_ahead(view: &View, distance: f32) -> f32 {
    let clip = mat_vec(&view.projection, [0.0, 0.0, -distance, 1.0]);
    if clip[3].abs() > 1e-12 { clip[2] / clip[3] } else { 0.0 }
}

#[cfg(test)]
mod gpu_tests;
