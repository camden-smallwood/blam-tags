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
//! The kit's definitions are all `hdao large 64 predicated` with `block
//! downsample`. The other types are not drawn, and that is said at the load.
//!
//! Sizes and formats: S `0x1423D2670`, rows 73, 76 and 77. The non-NVIDIA
//! dispatch at `0x140B396A0` starts from depth row 9, packs into row 73
//! (`0x141B32A00`), and applies straight to the shadow mask with stencil
//! mode 33. A half float holds at most 65504, so that is the farthest depth.

use blam_sim::render::render_view::View;
use blam_sim::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use blam_tags::{TagLoadError, TagStruct};

use crate::main::preview_load::{LoadCx, LoadError};
use crate::rasterizer::rasterizer_states::{CompareKey, CullKey, PassState};
use crate::rasterizer::rasterizer_stencil_modes::reach_stencil_mode;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::ReachSlot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList};
use crate::render::render_lightmap_shadows_reach::darker_state;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{Content, StageDesc, TargetDesc, TargetRef, TargetSet};
use crate::render::screen_postprocess::ScreenPass;
use crate::render::views::game_views::ReachGame;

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

/// `rows[0]`: `View::depth_to_distance`. Pack the taps in the kit's top-down
/// order; world depth in this renderer has its bottom row first.
const DOWNSAMPLE_WGSL: &str = r"
fn distance_at(p: vec2<i32>) -> f32 {
    let last = vec2<i32>(textureDimensions(input0)) - vec2<i32>(1);
    let source = vec2<i32>(p.x, last.y - p.y);
    let depth = textureLoad(input0, clamp(source, vec2<i32>(0), last), 0).r;
    let k = rows[0];
    let over = k.x + k.y * depth;
    // Nothing is there: the farthest a half float holds.
    return over / max(k.z + k.w * depth, over / 65504.0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let b = vec2<i32>(frag.xy) * 2;
    return vec4<f32>(distance_at(b), distance_at(b + vec2<i32>(1, 0)), distance_at(b + vec2<i32>(0, 1)), distance_at(b + vec2<i32>(1, 1)));
}
";

/// `rows[0]`: near clip, far clip.
const EDGES_WGSL: &str = r"
fn at(p: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(input0)) - vec2<i32>(1);
    return textureLoad(input0, clamp(p, vec2<i32>(0), last), 0);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(frag.xy);
    let d0 = at(p);
    let d1 = at(p + vec2<i32>(0, -1));
    let d2 = at(p + vec2<i32>(1, 0));
    let d3 = at(p + vec2<i32>(0, 1));
    let d4 = at(p + vec2<i32>(-1, 0));
    let zero = vec4<f32>(0.0);
    let one = vec4<f32>(1.0);
    let inside = select(zero, one, d0 < vec4<f32>(rows[0].y)) * select(zero, one, d0 > vec4<f32>(rows[0].x));
    let depth_pass = clamp(dot(inside, one), 0.0, 1.0);
    let ly = d0.zwxy + vec4<f32>(d1.zw, d3.xy) - 2.0 * d0;
    let lx = d0.yxwz + vec4<f32>(d4.yw, d2.xz) - 2.0 * d0.xzyw;
    let lyr = ly.xzyw;
    let g = sqrt(lx * lx + lyr * lyr) / d0;
    let hollow = clamp(select(zero, one, lx < zero) + select(zero, one, lyr < zero), zero, one);
    let amounts = clamp(30.0 * g - 225.0 * g * g, zero, one) * hollow;
    let a = depth_pass * max(max(amounts.x, amounts.y), max(amounts.z, amounts.w)) - 10.0 / 255.0;
    return vec4<f32>(a, a, a, 1.0);
}
";

const EDGES_MAX_WGSL: &str = r"
fn at(p: vec2<i32>) -> f32 {
    let last = vec2<i32>(textureDimensions(input0)) - vec2<i32>(1);
    return textureLoad(input0, clamp(p, vec2<i32>(0), last), 0).r;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let b = vec2<i32>(frag.xy) * 2;
    return vec4<f32>(max(max(at(b), at(b + vec2<i32>(1, 0))), max(at(b + vec2<i32>(1, 1)), at(b + vec2<i32>(0, 1)))));
}
";

/// Writes no color: what is left stamps the stencil. `rows[0].x` is the full
/// height, for mapping the world stencil into the top-down edge mask.
const STAMP_WGSL: &str = r"
fn at(p: vec2<i32>) -> f32 {
    let last = vec2<i32>(textureDimensions(input0)) - vec2<i32>(1);
    return textureLoad(input0, clamp(p, vec2<i32>(0), last), 0).r;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) {
    let screen = vec2<f32>(frag.x, rows[0].x - frag.y);
    let t = screen / 4.0 - vec2<f32>(0.5);
    let f = fract(t);
    let c = vec2<i32>(floor(t));
    let top = mix(at(c), at(c + vec2<i32>(1, 0)), f.x);
    let bottom = mix(at(c + vec2<i32>(0, 1)), at(c + vec2<i32>(1, 1)), f.x);
    if (mix(top, bottom, f.y) - 0.0012 < 0.0) {
        discard;
    }
}
";

/// `rows[0..6]`: [`ReachSsaoDefinition::rows`]; `rows[6].x`: full height.
/// The pixel's own depth is its quarter of the block's texel, so that the depth
/// buffer is free for the stencil. The DX11 tap offsets are asymmetric, so the
/// kernel must run in the same top-down coordinates as the packed depths.
const OCCLUSION_WGSL: &str = r"
fn at(p: vec2<i32>) -> vec4<f32> {
    let last = vec2<i32>(textureDimensions(input0)) - vec2<i32>(1);
    return textureLoad(input0, clamp(p, vec2<i32>(0), last), 0);
}

// `calc_occlusion_samples`: how far both sides lie before the pixel, bounded.
fn occlusion(d0: vec4<f32>, d1: vec4<f32>, center: f32) -> f32 {
    let corner = rows[0];
    let bounds = rows[1];
    let zero = vec4<f32>(0.0);
    let one = vec4<f32>(1.0);
    let b0 = clamp(vec4<f32>(bounds.y) + d0 * (bounds.x / center), zero, one);
    let b1 = clamp(vec4<f32>(bounds.y) + d1 * (bounds.x / center), zero, one);
    let depression = clamp(vec4<f32>(corner.y) + (d0 + d1) * (corner.x / center), zero, one);
    return dot(b0 * b1 * depression, one);
}

fn pair(b: vec2<i32>, center: f32, x0: i32, y0: i32, x1: i32, y1: i32) -> f32 {
    return occlusion(at(b + vec2<i32>(x0, y0)), at(b + vec2<i32>(x1, y1)), center);
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(vec2<f32>(frag.x, rows[6].x - frag.y));
    let b = p / 2;
    let block = at(b);
    var depths = array<f32, 4>(block.x, block.y, block.z, block.w);
    let center = depths[(p.x & 1) + 2 * (p.y & 1)];
    let ends = rows[3];
    let fade = clamp(center * ends.x + ends.y, 0.0, 1.0) * clamp(center * ends.z + ends.w, 0.0, 1.0);
    var sum = pair(b, center, -4, -2, 3, 1)
        + pair(b, center, -2, 3, 1, -4)
        + pair(b, center, -2, -4, 1, 3)
        + pair(b, center, -4, 1, 3, -2);
    if (sum > 1.0) {
        sum += pair(b, center, -1, -2, 0, 1)
            + pair(b, center, -2, 0, 1, -1)
            + pair(b, center, 0, -3, 0, 2)
            + pair(b, center, -3, 0, 2, 0);
    }
    return rows[5] + rows[4] * max(1.0 - fade, exp2(rows[2].z * sum * sum));
}
";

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

/// The ambient occlusion of a level. `ReachShadows` makes the mask it draws
/// into and clears it.
pub struct ReachSsao {
    pub definition: ReachSsaoDefinition,
    depths: ScreenPass,
    edges: ScreenPass,
    edges_max: ScreenPass,
    stamp: ScreenPass,
    occlusion: ScreenPass,
}

impl ReachSsao {
    /// `None`: the level has none, or it can't be drawn.
    pub fn load(cx: &LoadCx<'_>, _sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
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
        let ssao = Self::new(definition);
        for pass in ssao.passes() {
            cx.sink.stage(pass.stage());
        }
        Ok(Some(ssao))
    }

    fn new(definition: ReachSsaoDefinition) -> Self {
        Self {
            definition,
            depths: ScreenPass::new("reach ssao downsample", 1, 1, DOWNSAMPLE_WGSL),
            edges: ScreenPass::new("reach ssao mask generate", 1, 1, EDGES_WGSL),
            edges_max: ScreenPass::new("reach ssao mask max", 1, 0, EDGES_MAX_WGSL),
            stamp: ScreenPass::new("reach ssao stamp", 1, 1, STAMP_WGSL),
            occlusion: ScreenPass::new("reach ssao hdao", 1, 7, OCCLUSION_WGSL),
        }
    }

    fn passes(&self) -> [&ScreenPass; 5] {
        [&self.depths, &self.edges, &self.edges_max, &self.stamp, &self.occlusion]
    }

    fn list(&self, view: &View) -> [StageDesc; 5] {
        let clips = [self.definition.near_clip, self.definition.far_clip, 0.0, 0.0];
        let screen = [view.size[1] as f32, 0.0, 0.0, 0.0];
        let [corner, bounds, curve, fade, scale, offset] = self.definition.rows();
        let occlusion = [corner, bounds, curve, fade, scale, offset, screen];
        [
            self.depths.draw(StageId::SsaoDepth, &[TargetRef::Depth], DEPTHS, &[view.depth_to_distance()]),
            self.edges.draw(StageId::SsaoMask, &[DEPTHS], EDGES, &[clips]),
            self.edges_max.draw(StageId::SsaoMaskMax, &[EDGES], EDGES_MAX, &[]),
            StageDesc {
                targets: TargetSet { color: Vec::new(), depth: Some(TargetRef::Depth), inputs: vec![EDGES_MAX] },
                content: Content::Keep,
                state: Some(stamp_state()),
                stencil_reference: STAMP_REFERENCE,
                ..self.stamp.draw(StageId::SsaoStamp, &[EDGES_MAX], EDGES_MAX, &[screen])
            },
            StageDesc {
                targets: TargetSet { color: vec![SHADOW_MASK], depth: Some(TargetRef::Depth), inputs: vec![DEPTHS] },
                stencil_reference: TEST_REFERENCE,
                ..self.occlusion.draw_over(StageId::SsaoApply, &[DEPTHS], SHADOW_MASK, &occlusion, occlusion_state())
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

    #[test]
    fn the_shaders_are_valid() {
        let ssao = ReachSsao::new(heavy());
        for pass in ssao.passes() {
            let source: &str = pass.stage().source().text();
            let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
            let checked = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty()).validate(&module);
            assert!(checked.is_ok(), "{checked:?}\n{source}");
        }
    }
}
