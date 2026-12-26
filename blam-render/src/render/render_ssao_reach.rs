//! [`ReachSsao`]: Halo: Reach's ambient occlusion (`c_render_ssao::render_ssao`,
//! X `0x8278F410`, M `0x1407FD180`; X is the 360 build, M reach_tag_test, S
//! Sapien). It darkens the shadow mask, after the shadows of the objects.
//!
//! A scenario has it by its `global ssao`, unless the throttle's `disable ssao`
//! is set. The game goes one of two ways by the maker of the graphics card (M
//! `0x1407C6220`); this is the way of all but NVIDIA, which is the 360's:
//!
//! 1. The depths, linear, the four of a 2x2 block in one texel of half the
//!    size (explicit 98, `default_ps`).
//! 2. Where edges and corners are: a mask of half the size (`albedo_ps`), its
//!    2x2 maximum in a quarter (`static_sh_ps`), and a stamp in the stencil
//!    wherever that is not 0 (`active_camo_ps`, stencil mode 32).
//! 3. The occlusion of up to 64 depths round each pixel that is stamped, or
//!    that an object or a decorator drew (explicit 154, `static_sh_ps`, stencil
//!    mode 33), laid into the mask by the minimum. Each pixel it draws loses all
//!    stencil bits but bit 3.
//!
//! All five are the kit's own shaders (`postprocess\ssao_downsample_depth`,
//! `postprocess\hdao`), and their taps lie to one side of the pixel, so they
//! must run from the top of the picture down. Our depth has its lowest row
//! first: a copy with the rows turned comes before them, and the sheets of the
//! first three keep that order.
//!
//! The kit's definitions are all `hdao large 64 predicated` with `block
//! downsample`. The other types are not drawn, and that is said at the load.
//!
//! Sizes and formats: S `0x1423D2670`, rows 73, 76 and 77. The non-NVIDIA
//! dispatch at `0x140B396A0` starts from depth row 9, packs into row 73
//! (`0x141B32A00`), and applies straight to the shadow mask with stencil
//! mode 33. A half float holds at most 65504, so that is the farthest depth.

use std::sync::Arc;

use blam_shade::shader_library::engine_shaders::{
    EngineShaderId, REACH_HDAO_STATIC_SH, REACH_SSAO_DOWNSAMPLE_DEPTH, REACH_SSAO_DOWNSAMPLE_DEPTH_ACTIVE_CAMO, REACH_SSAO_DOWNSAMPLE_DEPTH_ALBEDO,
    REACH_SSAO_DOWNSAMPLE_DEPTH_STATIC_SH,
};
use blam_shade::uniform_writer::UniformValue;
use blam_sim::render::render_view::View;
use blam_sim::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::{TagLoadError, TagStruct};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::reach_stencil_mode;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_lightmap_shadows_reach::darker_state;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, DrawOverrides, OverrideValue, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::{SCREEN_QUAD, ScreenPass, ScreenQuad, corner_layout, corner_mesh, screen_state, turned_copy_pass};
use crate::render::views::game_views::ReachGame;
use crate::render_methods::material_build::MaterialBuild;
use crate::render_methods::render_method_submit::MaterialTexture;
use crate::render_methods::shader_pass::ShaderPass;

/// The scene's depth from the top row down.
const TURNED: TargetRef = TargetRef::Frame(TargetId::SsaoDepth);
/// The four depths of each 2x2 block.
const DEPTHS: TargetRef = TargetRef::Frame(TargetId::SsaoLow);
/// Where edges are, and its 2x2 maximum.
const EDGES: TargetRef = TargetRef::Frame(TargetId::SsaoMask);
const EDGES_MAX: TargetRef = TargetRef::Frame(TargetId::SsaoStencilMask);
const SHADOW_MASK: TargetRef = TargetRef::Frame(TargetId::ShadowMask);

/// The stencil references of the stamp and of the occlusion's test.
const STAMP_REFERENCE: u32 = 0x80;
const TEST_REFERENCE: u32 = 0x10;

// ---------------------------------------------------------------------------
// The tag

/// `downsample`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SsaoDownsample {
    #[default]
    Block,
    Clover,
}

/// `ssao type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SsaoType {
    #[default]
    Off,
    Large32,
    Large64Predicated,
    Small24,
    Screenshot,
    DebugMask,
}

impl SsaoType {
    /// By the option's name; an unknown one is `off`.
    fn of(option: &str) -> Self {
        match option {
            "hdao large 32 sample" => Self::Large32,
            "hdao large 64 predicated" => Self::Large64Predicated,
            "hdao small 24 sample" => Self::Small24,
            "hdao screenshot" => Self::Screenshot,
            "debug mask" => Self::DebugMask,
            _ => Self::Off,
        }
    }

    /// The samples that the curve's width is divided by.
    fn samples(self) -> f32 {
        match self {
            Self::Large32 => 32.0,
            Self::Large64Predicated => 64.0,
            Self::Small24 => 24.0,
            Self::Off | Self::Screenshot | Self::DebugMask => 1.0,
        }
    }
}

/// An `ssao_definition` as its load leaves it (S `0x140B39340`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachSsaoDefinition {
    pub downsample: SsaoDownsample,
    pub kind: SsaoType,
    pub hdao_ambient: f32,
    pub hdao_point: f32,
    pub sharp_ambient: f32,
    pub sharp_point: f32,
    pub max_intensity: f32,
    pub min_intensity: f32,
    pub falloff_width: f32,
    pub corner_scale: f32,
    pub corner_bias: f32,
    pub bounds_scale: f32,
    pub bounds_offset: f32,
    pub near_clip: f32,
    pub near_fade: f32,
    pub far_clip: f32,
    pub far_fade: f32,
}

impl RuntimeTag for ReachSsaoDefinition {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(&cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

impl ReachSsaoDefinition {
    fn read(tag: &TagStruct<'_>) -> Self {
        let mut definition = Self {
            downsample: if tag.option("downsample") == "clover downsample" { SsaoDownsample::Clover } else { SsaoDownsample::Block },
            kind: SsaoType::of(&tag.option("ssao type")),
            hdao_ambient: tag.real("hdao ambient shadow"),
            hdao_point: tag.real("hdao point shadow"),
            sharp_ambient: tag.real("sharp ambient shadow"),
            sharp_point: tag.real("sharp point shadow"),
            max_intensity: tag.real("max intensity"),
            min_intensity: tag.real("min intensity"),
            falloff_width: tag.real("falloff width"),
            corner_scale: tag.real("corner scale"),
            corner_bias: tag.real("corner bias"),
            bounds_scale: tag.real("bounds scale"),
            bounds_offset: tag.real("bounds offset"),
            near_clip: tag.real("near clip"),
            near_fade: tag.real("near fade width"),
            far_clip: tag.real("far clip"),
            far_fade: tag.real("far fade width"),
        };
        if tag.int("version") == 0 {
            definition.update_version();
        }
        definition
    }

    /// `update_version` (X `0x8278ED30`): version 0 had no shadow strengths.
    fn update_version(&mut self) {
        self.hdao_ambient = 1.0;
        self.hdao_point = 1.0;
        self.sharp_ambient = 0.2;
        self.sharp_point = 1.0;
    }

    /// What the last pass reads (c116 to c121, `postprocess`, X `0x8278EE20`):
    /// corner, bounds, curve, fade, channel scale, channel offset.
    fn rows(&self) -> [[f32; 4]; 6] {
        let samples = self.kind.samples();
        let range = self.max_intensity - self.min_intensity;
        let min = self.min_intensity;
        let near = 1.0 / self.near_fade.max(1e-4);
        let far = -1.0 / self.far_fade.max(1e-4);
        let falloff2 = (self.falloff_width * self.falloff_width).max(f32::MIN_POSITIVE);
        [
            [-self.corner_scale, self.corner_bias + self.corner_scale * 2.0, -1.5 * self.corner_scale, self.corner_bias + self.corner_scale * 3.0],
            [self.bounds_scale, self.bounds_offset - self.bounds_scale, self.bounds_scale * 0.7, self.bounds_offset - self.bounds_scale * 0.7],
            [range, min, -1.0 / (falloff2 * samples * samples), -1.0 / falloff2],
            [near, -near * self.near_clip, far, -far * self.far_clip],
            [self.hdao_ambient * range, 0.0, 0.0, self.hdao_point * range],
            [1.0 - self.hdao_ambient + min * self.hdao_ambient, 0.0, 0.0, 1.0 - self.hdao_point + min * self.hdao_point],
        ]
    }

    /// How the shadows of objects write into the mask's two channels, a scale
    /// then an offset each (runtime data 7, `render_shadow_apply`'s
    /// `CHANNEL_TRANSFORM`). It counts whether or not the occlusion is drawn.
    pub(super) fn shadow_channels(&self) -> [f32; 4] {
        [self.sharp_ambient, self.sharp_point, 1.0 - self.sharp_ambient, 1.0 - self.sharp_point]
    }

    /// Why it can't be drawn; `None`: it can.
    fn refused(&self) -> Option<String> {
        if self.kind != SsaoType::Large64Predicated {
            return Some(format!("ambient occlusion of type {:?} is not drawn", self.kind));
        }
        match self.downsample {
            SsaoDownsample::Block => None,
            SsaoDownsample::Clover => Some("ambient occlusion with the clover downsample is not drawn".to_owned()),
        }
    }
}

// ---------------------------------------------------------------------------
// The passes

/// `[x, y, near clip, far clip]`, a distance being `1 / (x + y * depth)`.
const LOCAL_DEPTH: &str = "local_depth_constants";
/// [`ReachSsaoDefinition::rows`] by the shader's names.
const HDAO_ROWS: [&str; 6] = ["corner_params", "bounds_params", "curve_params", "fade_params", "channel_scale", "channel_offset"];

/// The farthest depth that a half float holds. Where nothing is, it stands for
/// a view without a far plane.
const FARTHEST: f32 = 65504.0;

/// Full screen, over the stencil alone (mode 32).
fn stamp_state() -> PassState {
    PassState {
        depth_compare: CompareKey::new(wgpu::CompareFunction::Always),
        depth_write: false,
        cull: CullKey::NONE,
        stencil: reach_stencil_mode(32),
        write_mask: [0; 4],
        ..PassState::default()
    }
}

/// Into the mask by the minimum, where mode 33 lets it.
fn occlusion_state() -> PassState {
    PassState { stencil: reach_stencil_mode(33), ..darker_state() }
}

/// The kit's five draws.
struct SsaoPasses<P> {
    depths: P,
    edges: P,
    edges_max: P,
    stamp: P,
    occlusion: P,
}

impl SsaoPasses<Arc<ShaderPass>> {
    /// Filters: S `0x140B396A0` (mode 1 point, 2 bilinear).
    fn build(cx: &MaterialBuild<'_>, definition: &ReachSsaoDefinition) -> Result<Self, String> {
        let (point, bilinear) = (SamplerState::point_clamp(), SamplerState::bilinear_clamp());
        let pass = |shader: EngineShaderId, state: PassState, source: TargetRef, sampler: SamplerState| -> Result<ShaderPass, String> {
            Ok(ShaderPass::engine(cx, shader, 0)?
                .entry(SCREEN_QUAD)
                .layout(corner_layout().id())
                .state(state)
                .texture("depth_sampler", MaterialTexture::frame(source, sampler)))
        };
        // Each draw gives the depth's numbers; a name that the shader has not is
        // told here.
        let unset = UniformValue::Vec4([0.0; 4]);
        let mut occlusion = pass(REACH_HDAO_STATIC_SH, occlusion_state(), TURNED, point)?
            .texture("depth_low_sampler", MaterialTexture::frame(DEPTHS, point))
            .value(LOCAL_DEPTH, unset);
        for (name, row) in HDAO_ROWS.into_iter().zip(definition.rows()) {
            occlusion = occlusion.value(name, UniformValue::Vec4(row));
        }
        Ok(Self {
            depths: pass(REACH_SSAO_DOWNSAMPLE_DEPTH, screen_state(), TURNED, point)?.value(LOCAL_DEPTH, unset).build()?,
            edges: pass(REACH_SSAO_DOWNSAMPLE_DEPTH_ALBEDO, screen_state(), DEPTHS, point)?.value(LOCAL_DEPTH, unset).build()?,
            edges_max: pass(REACH_SSAO_DOWNSAMPLE_DEPTH_STATIC_SH, screen_state(), EDGES, bilinear)?.build()?,
            stamp: pass(REACH_SSAO_DOWNSAMPLE_DEPTH_ACTIVE_CAMO, stamp_state(), EDGES_MAX, point)?.build()?,
            occlusion: occlusion.build()?,
        })
    }
}

/// The ambient occlusion of a level. `ReachShadows` makes the mask it draws
/// into and clears it.
pub struct ReachSsao {
    pub definition: ReachSsaoDefinition,
    turned: ScreenPass,
    quads: SsaoPasses<ScreenQuad>,
}

impl ReachSsao {
    /// `None`: the level has none, or it can't be drawn.
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(definition) = ssao_definition(cx) else { return Ok(None) };
        if cx.level.is_some_and(|level| level.throttles.set.flags.disable_ssao) {
            return Ok(None);
        }
        if let Some(why) = definition.refused() {
            if definition.kind != SsaoType::Off {
                cx.note(why);
            }
            return Ok(None);
        }
        let passes = match SsaoPasses::build(cx.materials()?, &definition) {
            Ok(passes) => passes,
            Err(why) => {
                cx.note(format!("the ambient occlusion is not drawn: {why}"));
                return Ok(None);
            }
        };
        let turned = turned_copy_pass();
        cx.sink.stage(turned.stage());
        let mut quad = |pass: Arc<ShaderPass>| ScreenQuad::on(sink, SCREEN_QUAD, pass, corner_mesh);
        let quads = SsaoPasses {
            depths: quad(passes.depths),
            edges: quad(passes.edges),
            edges_max: quad(passes.edges_max),
            stamp: quad(passes.stamp),
            occlusion: quad(passes.occlusion),
        };
        Ok(Some(Self { definition, turned, quads }))
    }

    /// The six stages; none for a view without an eye, whose depths are no
    /// distances.
    fn list(&self, view: &View) -> Vec<StageDesc> {
        let Some([near, slope]) = view.inverse_distance() else { return Vec::new() };
        let depths = [near.max(1.0 / FARTHEST), slope, self.definition.near_clip, self.definition.far_clip];
        let values = || DrawOverrides { values: vec![(None, LOCAL_DEPTH, OverrideValue::Vec4(depths))], ..DrawOverrides::default() };
        let sheet = |to: TargetRef| TargetSet { color: vec![to], ..TargetSet::default() };
        let over_stencil = || TargetSet { color: vec![SHADOW_MASK], depth: Some(TargetRef::Depth), inputs: Vec::new() };
        let whole = |stage: StageDesc| StageDesc { content: Content::Overwrite, ..stage };
        let quads = &self.quads;
        vec![
            self.turned.draw(StageId::SsaoDepth, &[TargetRef::Depth], TURNED, &[]),
            whole(quads.depths.draw(StageId::SsaoDepth, view, sheet(DEPTHS), &[TURNED], values())),
            whole(quads.edges.draw(StageId::SsaoMask, view, sheet(EDGES), &[DEPTHS], values())),
            whole(quads.edges_max.draw(StageId::SsaoMaskMax, view, sheet(EDGES_MAX), &[EDGES], DrawOverrides::default())),
            StageDesc {
                stencil_reference: STAMP_REFERENCE,
                ..quads.stamp.draw(StageId::SsaoStamp, view, over_stencil(), &[EDGES_MAX], DrawOverrides::default())
            },
            StageDesc {
                stencil_reference: TEST_REFERENCE,
                ..quads.occlusion.draw(StageId::SsaoApply, view, over_stencil(), &[TURNED, DEPTHS], values())
            },
        ]
    }
}

/// The scenario's `global ssao`.
pub(super) fn ssao_definition(cx: &LoadCx<'_>) -> Option<ReachSsaoDefinition> {
    let tag = cx.level?.level.scenario.settings.ssao.as_ref().filter(|tag| !tag.is_none())?;
    cx.tags.noted(cx.tags.runtime::<ReachSsaoDefinition>(tag, &())).map(|definition| *definition)
}

impl FrameFeature<ReachGame> for ReachSsao {
    fn targets(&self, _cx: &FrameContext<'_>, out: &mut Vec<TargetDesc>) {
        out.push(TargetDesc::full(TargetId::SsaoDepth, wgpu::TextureFormat::R32Float));
        out.push(TargetDesc::divided(TargetId::SsaoLow, wgpu::TextureFormat::Rgba16Float, 2));
        out.push(TargetDesc::divided(TargetId::SsaoMask, wgpu::TextureFormat::Rgba8Unorm, 2));
        out.push(TargetDesc::divided(TargetId::SsaoStencilMask, wgpu::TextureFormat::Rgba8Unorm, 4));
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<ReachGame>) {
        for stage in self.list(&cx.input.view) {
            out.push(ReachSlot::Ssao, stage);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `globals\defaults\default_heavy.ssao_definition`.
    fn heavy() -> ReachSsaoDefinition {
        ReachSsaoDefinition {
            downsample: SsaoDownsample::Block,
            kind: SsaoType::Large64Predicated,
            hdao_ambient: 1.0,
            hdao_point: 0.4,
            sharp_ambient: 0.2,
            sharp_point: 1.0,
            max_intensity: 1.0,
            min_intensity: 0.1,
            falloff_width: 0.15,
            corner_scale: 50.0,
            corner_bias: -0.1,
            bounds_scale: 20.0,
            bounds_offset: 1.1,
            near_clip: -1.0,
            near_fade: 2.0,
            far_clip: 125.0,
            far_fade: 50.0,
        }
    }

    fn close(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-4)
    }

    /// `postprocess`' vectors, by hand from X `0x8278EE20`. The control: the
    /// same definition with 32 samples has another curve.
    #[test]
    fn the_rows_follow_the_postprocess() {
        let r = heavy().rows();
        assert!(close(r[0], [-50.0, 99.9, -75.0, 149.9]), "{:?}", r[0]);
        assert!(close(r[1], [20.0, -18.9, 14.0, -12.9]), "{:?}", r[1]);
        assert!(close(r[2], [0.9, 0.1, -1.0 / (0.0225 * 4096.0), -1.0 / 0.0225]), "{:?}", r[2]);
        assert!(close(r[3], [0.5, 0.5, -0.02, 2.5]), "{:?}", r[3]);
        assert!(close(r[4], [0.9, 0.0, 0.0, 0.36]), "{:?}", r[4]);
        assert!(close(r[5], [0.1, 0.0, 0.0, 0.64]), "{:?}", r[5]);
        assert_ne!(ReachSsaoDefinition { kind: SsaoType::Large32, ..heavy() }.rows()[2][2], r[2][2]);
    }

    #[test]
    fn zero_falloff_width_keeps_the_curve_constants_finite() {
        let definition = ReachSsaoDefinition { falloff_width: 0.0, ..heavy() };
        assert!(definition.rows()[2].iter().all(|entry| entry.is_finite()));
    }

    /// A definition of version 0 has no strengths of its own.
    #[test]
    fn version_0_takes_the_games_strengths() {
        let mut old = ReachSsaoDefinition { sharp_ambient: 0.6, sharp_point: 0.9, ..heavy() };
        assert!(close(old.shadow_channels(), [0.6, 0.9, 0.4, 0.1]));
        old.update_version();
        assert!(close(old.shadow_channels(), [0.2, 1.0, 0.8, 0.0]));
        assert_eq!((old.hdao_ambient, old.hdao_point), (1.0, 1.0));
    }

    /// The stamp keeps bit 3 and the occlusion takes the rest away. It draws
    /// stamped pixels and those of objects (bit 5), not the bare structure.
    #[test]
    fn the_occlusion_draws_stamped_pixels_and_objects() {
        let (stamp, test) = (stamp_state().stencil.state(), occlusion_state().stencil.state());
        let stamped = (0x08 & !stamp.write_mask) | (STAMP_REFERENCE & stamp.write_mask);
        assert_eq!(stamped, 0x88);
        assert_eq!(test.front.compare, wgpu::CompareFunction::Less);
        let draws = |stored: u32| TEST_REFERENCE & test.read_mask < stored & test.read_mask;
        assert_eq!([stamped, 0x20, 0x00].map(draws), [true, true, false]);
        assert_eq!((test.front.pass_op, stamped & !test.write_mask), (wgpu::StencilOperation::Zero, 0x08));
        assert_eq!((stamp_state().write_mask, occlusion_state().write_mask[0]), ([0; 4], 9));
    }

    /// The stages read what those before them wrote, and the stencil's two
    /// attach the depth without sampling it.
    #[test]
    fn each_stage_reads_what_was_written() {
        use blam_sim::render::render_view::{look_along, reversed_projection};

        let quad = |slot| ScreenQuad::placed(slot, SCREEN_QUAD);
        let quads = SsaoPasses { depths: quad(0), edges: quad(1), edges_max: quad(2), stamp: quad(3), occlusion: quad(4) };
        let ssao = ReachSsao { definition: heavy(), turned: turned_copy_pass(), quads };
        let forward = [1.0, 0.0, 0.0];
        let view = View {
            view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.0, 1.0, 0.05, None),
            size: [64; 2],
            forward,
            ..View::default()
        };
        let stages = ssao.list(&view);
        assert_eq!(stages.len(), 6);
        let mut written = vec![TargetRef::Depth, SHADOW_MASK];
        for stage in &stages {
            let read: Vec<TargetRef> = stage.targets.inputs.iter().copied().chain(stage.reads.iter().map(|(target, _)| *target)).collect();
            assert!(!read.is_empty() && read.iter().all(|target| written.contains(target)), "{:?} reads {read:?}", stage.id);
            assert!(read.iter().all(|target| !stage.targets.color.contains(target) && stage.targets.depth != Some(*target)), "{:?}", stage.id);
            written.extend(&stage.targets.color);
        }
        assert!(ssao.list(&View::default()).is_empty(), "no eye, no distances");
    }

    /// With a Reach kit: its own shaders draw the occlusion, and have every
    /// constant they are given.
    #[test]
    fn the_kits_shaders_draw_the_occlusion() {
        use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
        use blam_sim::tag_files::test_kits;
        use blam_tags::game::GameId;

        use crate::cache::texture_table::TextureTable;
        use crate::main::load_pool::RequestSink;
        use crate::render::render_world::MaterialStores;
        use crate::render_methods::material_build::PassStore;

        let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let stores = MaterialStores {
            shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
            passes: PassStore::default(),
            textures: TextureTable::new(kit),
            anisotropy_level: 1.0,
            sink: RequestSink::none(),
        };
        let session = stores.session(&tags);
        let cx = stores.build(GameId::HaloReach, &tags, &session);
        if let Err(why) = SsaoPasses::build(&cx, &heavy()) {
            panic!("{why}");
        }
    }
}
