//! Distortion accumulation and resolve for Halo 3 and later.
//!
//! The resolve is the kit's `displacement`, explicit shader 37 (Reach Sapien
//! `0x140B713A0`, `0x140BAB090`; Halo 4 `0x140C87BD0`).

use std::sync::Arc;

use blam_tags::game::GameId;
use crate::effects::effect_feed::{EffectStage, stage_with_effects};
use crate::effects::particle_emitter::screen_constants;
use crate::effects::particle_render_method::MethodParticles;
use crate::effects::tracers_halo4::H4Trails;
use crate::gpu_particle::particle_block_halo4::H4Particles;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::{Halo3Slot, Halo4Slot, ReachSlot};
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, DrawStage, OverrideValue, Read, TargetSize};
use crate::render::render_view_features::FeatureGame;
use crate::render::views::game_views::{Halo3Game, Halo4Game, ReachGame};

use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_stages::{ClearValues, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{ScreenQuad, corner_mesh, kit_pass};
use crate::render_methods::render_method_submit::{DrawContext, EntryName, MaterialTexture};
use crate::render_methods::shader_pass::{DrawSlots, ShaderPass};
use crate::sky_atm::atmosphere_fog_halo4::engine_texture;
use blam_shade::shader_library::engine_shaders::{EngineShaderId, HALO3_DISPLACEMENT, HALO4_DISTORTION_APPLY, REACH_DISPLACEMENT};
use blam_shade::uniform_writer::UniformValue;

/// The entry point distortion particles answer.
pub const DISTORTION_ENTRY: EntryName = EntryName("fx_distortion");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DistortionRules {
    pub size: TargetSize,
    pub format: wgpu::TextureFormat,
    pub signed: bool,
}

impl DistortionRules {
    // Row 50 in Halo 4 (0x1427842E0) and H2A (0x142788740): view scale
    // (1, 1), DXGI format 24, the 10-bit UNORM buffer.
    pub const HALO4: Self = Self { size: TargetSize::View, format: wgpu::TextureFormat::Rgb10a2Unorm, signed: false };
}

pub struct Distortion {
    pub rules: DistortionRules,
    particles: Option<MethodParticles>,
    native_particles: Option<H4Particles>,
    native_trails: Option<H4Trails>,
    apply: ScreenQuad,
}

const MAP: TargetRef = TargetRef::Frame(TargetId::Distortion);
const SNAPSHOT: TargetRef = TargetRef::Frame(TargetId::DistortionSource);

impl Distortion {
    /// `None`, with a note, if the kit lacks the shader that applies the map.
    pub fn load(
        cx: &LoadCx<'_>, sink: &mut SceneSink, rules: DistortionRules, particles: Option<MethodParticles>,
    ) -> Result<Option<Self>, LoadError> {
        let game = cx.known_game()?;
        match apply_pass(cx, game) {
            Ok(pass) => {
                let apply = ScreenQuad::in_layer(sink, APPLY, Layer::Particles, pass, corner_mesh);
                Ok(Some(Self { rules, particles, native_particles: None, native_trails: None, apply }))
            }
            Err(why) => {
                cx.note(format!("effects do not distort the picture: {why}"));
                Ok(None)
            }
        }
    }

    pub fn with_native(mut self, particles: Option<H4Particles>, trails: Option<H4Trails>) -> Self {
        self.rules = DistortionRules::HALO4;
        self.native_particles = particles;
        self.native_trails = trails;
        self
    }

    fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        let format = if self.rules.format == wgpu::TextureFormat::Rg16Unorm && !cx.caps.unorm16 {
            wgpu::TextureFormat::Rg16Float
        } else {
            self.rules.format
        };
        out.push(TargetDesc { id: TargetId::Distortion, format, size: self.rules.size });
        out.push(TargetDesc::full(TargetId::DistortionSource, cx.caps.hdr));
    }

    fn stages<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, map: G::Slot, apply: G::Slot) {
        let particles = self.particles.as_ref().and_then(|particles| particles.distortion::<G>(cx));
        let native_particles = self.native_particles.as_ref().and_then(|particles| particles.distortion(cx));
        let native_trails = self.native_trails.as_ref().and_then(|trails| trails.distortion(cx));
        self.push_stages(cx, out, map, apply, [particles, native_particles, native_trails].into_iter().flatten());
    }

    fn warm<G: FeatureGame>(&self, cx: &FrameContext<'_>, out: &mut StageList<G>, map: G::Slot, apply: G::Slot) {
        // Particles and trails share the map.
        let effects = self.particles.as_ref().and_then(|particles| particles.warm_distortion::<G>(cx));
        let particles = self.native_particles.as_ref().and_then(|particles| particles.warm_distortion(cx));
        let trails = self.native_trails.as_ref().and_then(|trails| trails.warm_distortion(cx));
        self.push_stages(cx, out, map, apply, [effects, particles, trails].into_iter().flatten());
    }

    fn push_stages<G: FeatureGame>(
        &self,
        cx: &FrameContext<'_>,
        out: &mut StageList<G>,
        map: G::Slot,
        apply: G::Slot,
        records: impl IntoIterator<Item = Arc<EffectStage>>,
    ) {
        let mut records = records.into_iter().peekable();
        if records.peek().is_none() {
            return;
        }
        let native = matches!(cx.world.assets.game, Some(GameId::Halo4 | GameId::Halo2Amp));
        let overrides = native.then(|| {
            // The kit's distortion particle shader multiplies the map's
            // displacement by pixels/unit (z), then divides its result by
            // width and height (xy).
            let [width, height, projection] = screen_constants(&cx.input.view);
            Arc::new(DrawOverrides {
                values: vec![(None, "psDistortionScreenConstants", OverrideValue::Vec4([width, height, projection, 0.0]))],
                ..DrawOverrides::default()
            })
        });
        let draw = DrawStage { entry: DISTORTION_ENTRY, overrides, ..DrawStage::default() };
        // 0x140C73400 clears row 50 to 0.5. Its 10-bit value is the
        // 511/1023 that explicit pass 37 subtracts (0x14277FA98). Halo 3's and
        // ODST's shader has its own rest compiled in, 0x80 / 0xff.
        let rest = if native { 511.0 / 1023.0 } else if self.rules.signed { 128.0 / 255.0 } else { 0.5 };
        let mut stage = StageDesc {
            targets: TargetSet { color: vec![MAP], depth: None, inputs: Vec::new() },
            clear: Some(ClearValues { color: Some([rest, rest, 0.0, 0.0]), ..ClearValues::default() }),
            // The games' viewport constant stays the whole window's over a
            // smaller map (Reach's `ps_global_viewport_res`).
            reads: vec![(TargetRef::Depth, Read::Material)],
            ..StageDesc::draw(StageId::DistortionAccumulate, draw)
        };
        for records in records {
            if self.particles.as_ref().is_some_and(|particles| particles.reads_fog_table(&records)) {
                let fog = TargetRef::Frame(TargetId::FogTable);
                if !stage.reads.iter().any(|(read, _)| *read == fog) {
                    stage.reads.push((fog, Read::Material));
                }
            }
            stage = stage_with_effects(stage, records);
        }
        out.push(map, stage);
        out.push(apply, StageDesc::copy(StageId::DistortionCopy, TargetRef::Hdr, SNAPSHOT));
        // The centered UNORM encoding rounds 0.5 up one half-step.
        let stored_rest = if self.rules.format == wgpu::TextureFormat::Rg16Unorm && cx.caps.unorm16 {
            32768.0 / 65535.0
        } else {
            rest as f32
        };
        let numbers = DrawOverrides { values: vec![(None, REST, OverrideValue::Float(stored_rest))], ..DrawOverrides::default() };
        let targets = TargetSet { color: vec![TargetRef::Hdr], ..TargetSet::default() };
        // The coverage of an object's page is in the alpha, and moves too.
        // Halo 3 leaves out a pixel without an offset.
        let applied = self.apply.draw(StageId::DistortionApply, &cx.input.view, targets, &[MAP, SNAPSHOT], numbers);
        out.push(apply, StageDesc { content: Content::Keep, ..applied });
    }
}

const APPLY: EntryName = EntryName("distortion apply");

/// The offset at rest as the map stores it. No shader has a member of this
/// name: Reach's and Halo 4's constants are worked out of it.
const REST: &str = "distortion rest";

const REACH_NAMES: [&str; 2] = ["vs_resolution_constants", "distort_constants"];
const HALO4_NAMES: [&str; 4] = ["vs_resolution_constants", "ps_screen_constants", "ps_distort_constants", "ps_window_bounds"];

fn apply_shader(game: GameId) -> Result<EngineShaderId, String> {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => Ok(HALO3_DISPLACEMENT),
        GameId::HaloReach => Ok(REACH_DISPLACEMENT),
        GameId::Halo4 | GameId::Halo2Amp => Ok(HALO4_DISTORTION_APPLY),
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => Err(format!("{game:?} has no distortion")),
    }
}

fn apply_pass(cx: &LoadCx<'_>, game: GameId) -> Result<Arc<ShaderPass>, String> {
    let materials = cx.materials().map_err(|why| why.to_string())?;
    let row = apply_shader(game)?;
    let named = |names: &[&'static str]| engine_texture(materials, row, 0, names).map_err(|why| why.to_string());
    let map = named(&["displacement_sampler", "ps_displacement_sampler", "ps_displacement_sampler_texture", "ps_displacement_samplerTexture"])?;
    let picture = named(&["ldr_buffer", "ps_ldr_buffer", "ps_ldr_buffer_texture", "ps_ldr_bufferTexture"])?;
    let pass = kit_pass(materials, APPLY, row)?
        .texture(map, MaterialTexture::frame(MAP, SamplerState::bilinear_clamp()))
        .texture(picture, MaterialTexture::frame(SNAPSHOT, SamplerState::bilinear_clamp()));
    // The games' offsets run down the picture, the stored rows up.
    let pass = match game {
        GameId::Halo3 => pass.value("ps_displacement_screen_constants", UniformValue::Vec4([0.0, 0.0, 1.0, -1.0])),
        GameId::Halo3Odst => pass.value("screen_constants", UniformValue::Vec4([0.0, 0.0, 1.0, -1.0])),
        GameId::HaloReach => pass.draw_values(&REACH_NAMES, Arc::new(write_reach)),
        GameId::Halo4 | GameId::Halo2Amp => pass.draw_values(&HALO4_NAMES, Arc::new(write_halo4)),
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => pass,
    };
    pass.build()
}

fn stored_rest(draw: &DrawContext<'_>) -> f32 {
    let given = draw.overrides.and_then(|overrides| overrides.values.iter().find(|(_, name, _)| *name == REST));
    if let Some((_, _, OverrideValue::Float(rest))) = given { *rest } else { 0.5 }
}

/// The shader's factor from the map to pixels and what it adds, for `share` of
/// the picture at an offset of 1.
fn to_pixels([width, height]: [f32; 2], share: f32, rest: f32) -> [f32; 4] {
    let [x, y] = [width * share, -height * share];
    [x, y, -x * rest, -y * rest]
}

/// `0x140BAB090`. The vertex stage is half a pixel past the middle of a pixel,
/// from where a read of a whole texel would fall to either side: the half goes
/// off again.
fn write_reach(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let size = draw.view.size.map(|side| side.max(1) as f32);
    let [width, height] = size;
    let [x, y, add_x, add_y] = to_pixels(size, 1.0, stored_rest(draw));
    slots.set(0, UniformValue::Vec4([width, height, width.recip(), height.recip()]));
    slots.set(1, UniformValue::Vec4([x, y, add_x - 0.5, add_y - 0.5]));
}

/// `0x140C87BD0`: a quarter of the window's size.
fn write_halo4(draw: &DrawContext<'_>, slots: &mut DrawSlots<'_>) {
    let size = draw.view.size.map(|side| side.max(1) as f32);
    let [width, height] = size;
    slots.set(0, UniformValue::Vec4([width, height, width.recip(), height.recip()]));
    slots.set(1, UniformValue::Vec4([width.recip(), height.recip(), 1.0, 1.0]));
    slots.set(2, UniformValue::Vec4(to_pixels(size, 0.25, stored_rest(draw))));
    slots.set(3, UniformValue::Vec4([0.5, 0.5, width - 0.5, height - 0.5]));
}

impl LayerOutput for Distortion {
    fn rebase(&mut self, at: SceneBase) {
        self.apply.rebase(at);
        if let Some(particles) = &mut self.particles {
            particles.rebase(at);
        }
        if let Some(particles) = &mut self.native_particles {
            particles.rebase(at);
        }
        if let Some(trails) = &mut self.native_trails {
            trails.rebase(at);
        }
    }
}

macro_rules! distortion_feature {
    ($game:ty, $map:expr, $apply:expr) => {
        impl FrameFeature<$game> for Distortion {
            fn targets(&self, cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
                self.targets(cx, out);
            }

            fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.stages::<$game>(cx, out, $map, $apply);
            }

            fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<$game>) {
                self.warm::<$game>(cx, out, $map, $apply);
            }
        }
    };
}

distortion_feature!(Halo3Game, Halo3Slot::DistortionMap, Halo3Slot::DistortionApply);
distortion_feature!(ReachGame, ReachSlot::DistortionMap, ReachSlot::DistortionApply);
distortion_feature!(Halo4Game, Halo4Slot::DistortionMap, Halo4Slot::DistortionApply);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::screen_postprocess::assert_kit_pass;

    #[test]
    fn the_kits_name_what_the_resolve_sets() {
        let textures = ["displacement_sampler", "ldr_buffer"];
        assert_kit_pass(GameId::Halo3, HALO3_DISPLACEMENT, &["ps_displacement_screen_constants"], &textures);
        assert_kit_pass(GameId::Halo3Odst, HALO3_DISPLACEMENT, &["screen_constants"], &textures);
        assert_kit_pass(GameId::HaloReach, REACH_DISPLACEMENT, &REACH_NAMES, &textures);
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_kit_pass(game, HALO4_DISTORTION_APPLY, &HALO4_NAMES, &["ps_displacement_sampler", "ps_ldr_buffer"]);
        }
    }

    /// What the map holds at rest moves nothing.
    #[test]
    fn a_map_at_rest_moves_nothing() {
        for rest in [0.5, 32768.0 / 65535.0, 511.0 / 1023.0] {
            let [x, y, add_x, add_y] = to_pixels([1920.0, 1080.0], 0.25, rest);
            assert_eq!([rest * x + add_x, rest * y + add_y], [0.0; 2]);
            assert_eq!([x, y], [480.0, -270.0]);
        }
    }
}
