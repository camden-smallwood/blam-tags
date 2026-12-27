//! Tool's `camera_fx_settings` postprocess (Ares
//! `render/camera_fx_settings.cpp`): what tool writes into a `cfxs` tag when
//! it builds a map.
//!
//! Loose kit tags are saved in four older layouts and hold authoring values;
//! the game reads the compiled ones. Two rules matter for a renderer:
//! `auto-exposure screen brightness` is stored as `log2` in a cache build,
//! and a parameter struct the saved tag did not carry (its `fixed!` bit is
//! clear) is filled with fixed values and marked `use default | fixed`.
//!
//! Ported from Halo 3 MCC `tool.exe` `c_camera_fx_settings_postprocess`
//! `0x140C711E0` `(tag, cfxs*, bool editing)`. ODST's tool
//! (`halo3odst_mcc_tool.exe` `0x140CE9DC0`) is the same function through
//! self-illum scale and stops there: its definition has no SSAO, colour
//! grading or lightshafts, so those fills apply only where the decoded tag
//! has the struct.

use blam_tags_definitions::render::camera_fx_settings::SelectiveColor;
use blam_tags_definitions::runtime::{FlagStorage, TagFlags, TagOptionList, TagReference, TagStructDecode, fold};

/// A `camera_fx_settings` tag, decoded (the generated root type takes its
/// name from a struct the merge folded into it).
pub type CameraFxSettings = SelectiveColor;

/// The game tick rate tool divides by when no game is running (tool
/// `0x140994930`: a 60 Hz refresh over a divider of 1). With a game, tool
/// reads the game time's tick rate instead.
pub const TOOL_TICK_RATE: u32 = 60;

/// What a postprocess filled.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct CameraFxPostprocess {
    /// The parameter structs whose `fixed!` bit was clear and so were filled,
    /// by field name (`exposure` gets only its brightness).
    pub filled: Vec<&'static str>,
}

/// The variant of `E` whose option name folds to `name`'s fold.
fn option_named<E: TagOptionList>(name: &str) -> Option<E> {
    let key = fold(name);
    E::NAMES.iter().position(|n| fold(n) == key).map(|i| E::VARIANTS[i])
}

fn has<E: TagOptionList, S: FlagStorage>(flags: &TagFlags<E, S>, name: &str) -> bool {
    option_named::<E>(name).is_some_and(|v| flags.contains(v))
}

/// Flags holding exactly the named options.
fn only<E: TagOptionList, S: FlagStorage + Default>(names: &[&str]) -> TagFlags<E, S> {
    let mut f = TagFlags::default();
    for n in names {
        if let Some(v) = option_named::<E>(n) {
            f.insert(v);
        }
    }
    f
}

const FIXED: &str = "fixed!";
pub(crate) const USE_DEFAULT: &str = "use default (ignore these values)";
pub(crate) const ENABLE: &str = "enable";

/// The postprocess as a cache build runs it: not editing, at
/// [`TOOL_TICK_RATE`]. See [`camera_fx_settings_postprocess_with`].
pub fn camera_fx_settings_postprocess(cfxs: &mut CameraFxSettings) -> CameraFxPostprocess {
    camera_fx_settings_postprocess_with(cfxs, false, TOOL_TICK_RATE)
}

/// `c_camera_fx_settings_postprocess(tag, cfxs, editing)` (tool
/// `0x140C711E0`), in tool's order:
///
/// - exposure: `fixed!` clear → `auto-exposure screen brightness` 0.035 and
///   `fixed!` set (no other bit changes); `auto-exposure delay` at least
///   `1/tick_rate`; brightness at least 1e-5, and when not editing,
///   `ln(brightness)/ln 2`;
/// - bloom large, medium, small colour: `fixed!` clear → (1, 1, 1), flags
///   `use default | fixed`;
/// - self-illum preferred: → 0, maximum change 0.05, blend speed 0.25;
/// - self-illum scale: → 0.3, 0.05, 0.25;
/// - SSAO: → flags `use default | enable | fixed`, intensity 1, radius 0.75,
///   z threshold 0.5;
/// - colour grading: → flags `use default | fixed`, blend time 0.5;
/// - lightshafts: → flags `use default | fixed`, pitch 45, heading 0, tint
///   (1, 1, 1), depth clamp 5000, intensity clamp 0, falloff radius 0.5,
///   intensity 2, blur radius 1.
pub fn camera_fx_settings_postprocess_with(cfxs: &mut CameraFxSettings, editing: bool, tick_rate: u32) -> CameraFxPostprocess {
    let mut done = CameraFxPostprocess::default();

    let e = &mut cfxs.exposure;
    if !has(&e.flags, FIXED) {
        e.auto_exposure_screen_brightness = 0.035;
        if let Some(v) = option_named(FIXED) {
            e.flags.insert(v);
        }
        done.filled.push("exposure");
    }
    let min_delay = 1.0 / tick_rate as f32;
    if min_delay >= e.auto_exposure_delay {
        e.auto_exposure_delay = min_delay;
    }
    e.auto_exposure_screen_brightness = e.auto_exposure_screen_brightness.max(0.000_01);
    if !editing {
        e.auto_exposure_screen_brightness = e.auto_exposure_screen_brightness.ln() / 2.0f32.ln();
    }

    let white = blam_tags::math::RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 };
    if !has(&cfxs.bloom_large_color.flags, FIXED) {
        cfxs.bloom_large_color.large_color = white;
        cfxs.bloom_large_color.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("bloom_large_color");
    }
    if !has(&cfxs.bloom_medium_color.flags, FIXED) {
        cfxs.bloom_medium_color.medium_color = white;
        cfxs.bloom_medium_color.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("bloom_medium_color");
    }
    if !has(&cfxs.bloom_small_color.flags, FIXED) {
        cfxs.bloom_small_color.small_color = white;
        cfxs.bloom_small_color.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("bloom_small_color");
    }
    let p = &mut cfxs.self_illum_preferred;
    if !has(&p.flags, FIXED) {
        p.preferred_exposure = 0.0;
        p.maximum_change = 0.05;
        p.m_blend_speed = 0.25;
        p.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("self_illum_preferred");
    }
    let s = &mut cfxs.self_illum_scale;
    if !has(&s.flags, FIXED) {
        s.exposure_change = 0.3;
        s.maximum_change = 0.05;
        s.m_blend_speed = 0.25;
        s.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("self_illum_scale");
    }
    if let Some(ssao) = &mut cfxs.ssao
        && !has(&ssao.m_flags, FIXED)
    {
        ssao.m_flags = only(&[USE_DEFAULT, ENABLE, FIXED]);
        ssao.m_intensity = 1.0;
        ssao.m_radius = 0.75;
        ssao.m_sample_z_threshold = 0.5;
        done.filled.push("ssao");
    }
    if let Some(grading) = &mut cfxs.color_grading
        && !has(&grading.m_flags, FIXED)
    {
        grading.m_flags = only(&[USE_DEFAULT, FIXED]);
        grading.m_blend_time = Some(0.5);
        done.filled.push("color_grading");
    }
    if let Some(l) = &mut cfxs.lightshafts
        && !has(&l.m_flags, FIXED)
    {
        l.m_flags = only(&[USE_DEFAULT, FIXED]);
        l.m_pitch = 45.0;
        l.m_heading = 0.0;
        l.m_tint = white;
        l.m_depth_clamp = 5000.0;
        l.m_intensity_clamp = 0.0;
        l.m_falloff_radius = 0.5;
        l.m_intensity = 2.0;
        l.m_blur_radius = 1.0;
        done.filled.push("lightshafts");
    }
    done
}

/// The stops a Halo 4 `fixed2!` tag stores its `auto-exposure screen
/// brightness` above the runtime's: the tag holds `log2(b) + 7.9657841`
/// (`2^-7.9657841` ≈ 0.004), the runtime `log2(b)`.
pub const HALO4_BRIGHTNESS_OFFSET: f32 = 7.965_784;

/// `c_camera_fx_settings::postprocess(tag, cfxs, LoadContext)` as Halo 4
/// and Halo 2 Anniversary multiplayer run it (H4 MCC Sapien `0x140C01C20`,
/// H2AMP MCC Sapien `0x140C006C0`, the same instructions; the X360
/// `midnight_tag_debug` build names it), for a tag loaded for the game
/// (load flag 0 clear), in its order:
///
/// - exposure: `fixed!` clear → brightness `2^-7.9657841`, `fixed!` set;
///   `auto-exposure delay` at most 1/30 → 1/30; `fixed2!` clear →
///   `maximum change is relative` set, blend speed 0.05, brightness
///   `log2(max(b, 1e-5)) + 7.9657841`, `fixed2!` set; then brightness −
///   7.9657841. A `fixed2!` tag's stored brightness is already shifted, so
///   every brightness ends as stops, not Halo 3's `log2` of the stored value;
/// - bloom large, medium, small colour: `fixed!` clear → (1, 1, 1), flags
///   `use default | fixed`;
/// - self-illum preferred: → 0, maximum change 0.05, blend speed 0.25;
/// - self-illum scale: → 0.3, 0.05, 0.25.
///
/// Not filled here: the colour grading reference's resolve and the filmic
/// tone curve's fill, which readers take from the raw tag.
pub fn halo4_camera_fx_settings_postprocess(cfxs: &mut CameraFxSettings) -> CameraFxPostprocess {
    let mut done = CameraFxPostprocess::default();

    let e = &mut cfxs.exposure;
    if !has(&e.flags, FIXED) {
        e.auto_exposure_screen_brightness = (2.0f32.ln() * -HALO4_BRIGHTNESS_OFFSET).exp();
        if let Some(v) = option_named(FIXED) {
            e.flags.insert(v);
        }
        done.filled.push("exposure");
    }
    if e.auto_exposure_delay <= 0.033_333_335 {
        e.auto_exposure_delay = 0.033_333_335;
    }
    if !has(&e.flags, "fixed2!") {
        if let Some(v) = option_named("maximum change is relative") {
            e.flags.insert(v);
        }
        e.blend_speed_0_1 = 0.05;
        let b = if e.auto_exposure_screen_brightness >= 0.000_01 { e.auto_exposure_screen_brightness } else { 0.000_01 };
        e.auto_exposure_screen_brightness = b.ln() / 2.0f32.ln() - -HALO4_BRIGHTNESS_OFFSET;
        if let Some(v) = option_named("fixed2!") {
            e.flags.insert(v);
        }
    }
    e.auto_exposure_screen_brightness -= HALO4_BRIGHTNESS_OFFSET;

    let white = blam_tags::math::RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 };
    if !has(&cfxs.bloom_large_color.flags, FIXED) {
        cfxs.bloom_large_color.large_color = white;
        cfxs.bloom_large_color.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("bloom_large_color");
    }
    if !has(&cfxs.bloom_medium_color.flags, FIXED) {
        cfxs.bloom_medium_color.medium_color = white;
        cfxs.bloom_medium_color.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("bloom_medium_color");
    }
    if !has(&cfxs.bloom_small_color.flags, FIXED) {
        cfxs.bloom_small_color.small_color = white;
        cfxs.bloom_small_color.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("bloom_small_color");
    }
    let p = &mut cfxs.self_illum_preferred;
    if !has(&p.flags, FIXED) {
        p.preferred_exposure = 0.0;
        p.maximum_change = 0.05;
        p.m_blend_speed = 0.25;
        p.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("self_illum_preferred");
    }
    let s = &mut cfxs.self_illum_scale;
    if !has(&s.flags, FIXED) {
        s.exposure_change = 0.3;
        s.maximum_change = 0.05;
        s.m_blend_speed = 0.25;
        s.flags = only(&[USE_DEFAULT, FIXED]);
        done.filled.push("self_illum_scale");
    }
    done
}

/// Whether a parameter's flags hold the named option (`"fixed!"`, `"use
/// default (ignore these values)"`, …), matched by option name.
pub fn parameter_flag<E: TagOptionList, S: FlagStorage>(flags: &TagFlags<E, S>, name: &str) -> bool {
    has(flags, name)
}

// ---------------------------------------------------------------------------
// What a still view reads of a level's camera FX (Ares `camera_fx_settings.cpp`
// `c_camera_fx_values`, `c_exposure`): each level's parameters, chosen
// through `use default`, the values the frame reads, the exposure's
// adaptation, and the constants the lightshaft and SSAO passes read of the
// view. The passes themselves are the renderer's.

use std::sync::Arc;

use blam_tags::TagLoadError;
use blam_tags::game::GameId;
use crate::render::camera_fx_settings_halo4::{H4CameraFx, H4GradingTransition, H4PostLayer};
use crate::render::color_grading::{ColorGrading, grading_from_tag};
use crate::render::rasterizer_performance_throttles::StepGate;
use crate::render::render_view::View;
use crate::render::render_view::mat_vec;
use crate::scenario::scenario_zone_state::LoadedLevel;
use crate::structures::structure_cluster_palettes::CameraFxRow;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagAddress, Tags};

/// `tone_curve_white_point / 1.4938016` with the white point at 1: the
/// constant every exposure carries (C.2.6).
pub const WHITE_POINT_SCALE: f32 = 1.0 / 1.493_801_6;

/// `g_HDR_target_stops` (MCC `0x1808AC5C0`, 7.0): the dark target holds
/// light `2^7 = 128` times down.
pub const HDR_TARGET_STOPS: f32 = 7.0;

/// `DARK_COLOR_MULTIPLIER` (`g_exposure.y`): `2^HDR_TARGET_STOPS`, what a lit
/// pass's dark output divides its light by.
pub const DARK_COLOR_MULTIPLIER: f32 = (1u32 << (HDR_TARGET_STOPS as u32)) as f32;

const AUTO: &str = "auto-adjust target";

/// One parameter struct as a level states it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Param<T> {
    pub use_default: bool,
    pub value: T,
}

impl<T> Param<T> {
    pub fn new(use_default: bool, value: T) -> Self {
        Self { use_default, value }
    }
}

/// The `exposure` struct.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Exposure {
    /// `auto-adjust target`.
    pub auto: bool,
    /// The fixed target, in stops.
    pub stops: f32,
    pub min: f32,
    pub max: f32,
    /// `auto-exposure screen brightness`, as stops (the postprocess stores
    /// `log2` of the authored value, C.2.5).
    pub brightness: f32,
    /// `blend speed (0-1)`: the share of the way to the target an
    /// adapting exposure moves a frame ([`ExposureMeter::update`]).
    pub blend_speed: f32,
    /// `auto-exposure delay`, seconds: how far back the target history the
    /// adaptation looks ([`ExposureMeter::update`]).
    pub delay: f32,
}

/// `s_ssao_parameter` (Ares `camera_fx_settings.h:58`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ssao {
    /// Flag bit 1, `enable`.
    pub enabled: bool,
    pub intensity: f32,
    pub radius: f32,
    pub sample_z_threshold: f32,
}

impl Ssao {
    /// `s_ssao_parameter::set(1, 0.75, 0.5, …)`: the values both the engine
    /// defaults and tool's fill give, with `enabled` as the caller says.
    pub const fn filled(enabled: bool) -> Self {
        Self { enabled, intensity: 1.0, radius: 0.75, sample_z_threshold: 0.5 }
    }
}

/// `s_lightshafts` (Ares `camera_fx_settings.h:156`); angles in degrees, as
/// the tag stores them and `render_lightshafts` converts them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lightshafts {
    /// Flag bit 1, `enable`.
    pub enabled: bool,
    pub pitch: f32,
    pub heading: f32,
    pub tint: [f32; 3],
    pub depth_clamp: f32,
    pub intensity_clamp: f32,
    pub falloff_radius: f32,
    pub intensity: f32,
    pub blur_radius: f32,
}

impl Lightshafts {
    /// `s_lightshafts::set_defaults` (Ares `camera_fx_settings.cpp:272`),
    /// which tool's fill repeats; `enabled` as the caller says.
    pub const fn defaults(enabled: bool) -> Self {
        Self {
            enabled,
            pitch: 45.0,
            heading: 0.0,
            tint: [1.0; 3],
            depth_clamp: 5000.0,
            intensity_clamp: 0.0,
            falloff_radius: 0.5,
            intensity: 2.0,
            blur_radius: 1.0,
        }
    }
}

/// The console global `ssao_enable` (`s_nUseSSAO`, MCC `dword_1846BBA18`):
/// `-1` reads the tag's `enable` bit, `0` forces SSAO off, `1` on. MCC
/// starts it at 0.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SsaoConsole {
    /// `-1`: the tag decides.
    Tag,
    /// `0`, the game's starting value.
    #[default]
    Off,
    /// `1`.
    On,
}

/// One level's `camera_fx_settings`, the parameters a still view reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraFxLayer {
    pub exposure: Param<Exposure>,
    /// `auto_exposure_sensitivity`: the exposure surface's mix of the log of
    /// the mean intensity (1) and the mean of the log (0).
    pub exposure_sensitivity: Param<f32>,
    pub anti_bloom: Param<f32>,
    pub bloom_point: Param<f32>,
    pub bloom_inherent: Param<f32>,
    pub bloom_intensity: Param<f32>,
    pub bloom_self_illum: Param<f32>,
    /// Large, medium, small.
    pub bloom_colors: [Param<[f32; 3]>; 3],
    pub self_illum_preferred: Param<f32>,
    pub self_illum_scale: Param<f32>,
    /// A tag without the struct (ODST's, Reach's) says `use default` with
    /// the pass off.
    pub ssao: Param<Ssao>,
    pub grading: Param<ColorGrading>,
    pub lightshafts: Param<Lightshafts>,
    movement: Param<ExposureMove>,
    self_illum_motion: [[f32; 2]; 2],
    bloom_motion: [[f32; 2]; 3],
    grading_time: f32,
}

impl CameraFxLayer {
    /// The parameters of a tag already through E-F's
    /// `camera_fx_settings_postprocess` (so the absent structs hold their
    /// fills and the brightness is in stops).
    pub fn from_tag(cfxs: &CameraFxSettings) -> Self {
        let e = &cfxs.exposure;
        let color = |c: &blam_tags::math::RealRgbColor| [c.red, c.green, c.blue];
        Self {
            exposure: Param::new(
                parameter_flag(&e.flags, USE_DEFAULT),
                Exposure {
                    auto: parameter_flag(&e.flags, AUTO),
                    stops: e.exposure,
                    min: e.minimum,
                    max: e.maximum,
                    brightness: e.auto_exposure_screen_brightness,
                    blend_speed: e.blend_speed_0_1,
                    delay: e.auto_exposure_delay,
                },
            ),
            exposure_sensitivity: Param::new(
                parameter_flag(&cfxs.auto_exposure_sensitivity.flags, USE_DEFAULT),
                cfxs.auto_exposure_sensitivity.sensitivity_0_1,
            ),
            anti_bloom: cfxs
                .auto_exposure_anti_bloom
                .as_ref()
                .map_or(Param::new(true, 0.0), |a| Param::new(parameter_flag(&a.flags, USE_DEFAULT), a.anti_bloom_0_1)),
            bloom_point: Param::new(parameter_flag(&cfxs.bloom_point.flags, USE_DEFAULT), cfxs.bloom_point.bloom_point),
            bloom_inherent: Param::new(
                parameter_flag(&cfxs.bloom_inherent.flags, USE_DEFAULT),
                cfxs.bloom_inherent.inherent_bloom,
            ),
            bloom_intensity: Param::new(
                parameter_flag(&cfxs.bloom_intensity.flags, USE_DEFAULT),
                cfxs.bloom_intensity.bloom_intensity,
            ),
            bloom_self_illum: Param::new(true, 0.0),
            bloom_colors: [
                Param::new(parameter_flag(&cfxs.bloom_large_color.flags, USE_DEFAULT), color(&cfxs.bloom_large_color.large_color)),
                Param::new(parameter_flag(&cfxs.bloom_medium_color.flags, USE_DEFAULT), color(&cfxs.bloom_medium_color.medium_color)),
                Param::new(parameter_flag(&cfxs.bloom_small_color.flags, USE_DEFAULT), color(&cfxs.bloom_small_color.small_color)),
            ],
            self_illum_preferred: Param::new(
                parameter_flag(&cfxs.self_illum_preferred.flags, USE_DEFAULT),
                cfxs.self_illum_preferred.preferred_exposure,
            ),
            self_illum_scale: Param::new(
                parameter_flag(&cfxs.self_illum_scale.flags, USE_DEFAULT),
                cfxs.self_illum_scale.exposure_change,
            ),
            ssao: cfxs.ssao.as_ref().map_or(Param::new(true, Ssao::filled(false)), |a| {
                Param::new(
                    parameter_flag(&a.m_flags, USE_DEFAULT),
                    Ssao { enabled: parameter_flag(&a.m_flags, ENABLE), intensity: a.m_intensity, radius: a.m_radius, sample_z_threshold: a.m_sample_z_threshold },
                )
            }),
            grading: grading_from_tag(cfxs),
            lightshafts: cfxs.lightshafts.as_ref().map_or(Param::new(true, Lightshafts::defaults(false)), |l| {
                Param::new(
                    parameter_flag(&l.m_flags, USE_DEFAULT),
                    Lightshafts {
                        enabled: parameter_flag(&l.m_flags, ENABLE),
                        pitch: l.m_pitch,
                        heading: l.m_heading,
                        tint: color(&l.m_tint),
                        depth_clamp: l.m_depth_clamp,
                        intensity_clamp: l.m_intensity_clamp,
                        falloff_radius: l.m_falloff_radius,
                        intensity: l.m_intensity,
                        blur_radius: l.m_blur_radius,
                    },
                )
            }),
            movement: Param::new(parameter_flag(&e.flags, USE_DEFAULT), ExposureMove::Clamped {
                most: e.maximum_change,
                relative: parameter_flag(&e.flags, "maximum change is relative"),
            }),
            self_illum_motion: [
                [cfxs.self_illum_preferred.maximum_change, cfxs.self_illum_preferred.m_blend_speed],
                [cfxs.self_illum_scale.maximum_change, cfxs.self_illum_scale.m_blend_speed],
            ],
            bloom_motion: [[0.05, 0.05]; 3],
            grading_time: cfxs.color_grading.as_ref().and_then(|grading| grading.m_blend_time).unwrap_or(0.5),
        }
    }

    /// `c_camera_fx_values::set_defaults` (MCC `sub_180287088`): what the
    /// engine holds when even `globals\default` is missing (C.5.1's right
    /// column).
    pub fn engine_defaults() -> Self {
        fn p<T>(value: T) -> Param<T> {
            Param::new(true, value)
        }
        Self {
            // `m_exposure.set(0, 0.05, 0.05, …)`, delay 0.5 (Ares
            // `camera_fx_settings.cpp:295-298`).
            exposure: p(Exposure { auto: true, stops: 0.0, min: -6.0, max: 6.0, brightness: 0.0, blend_speed: 0.05, delay: 0.5 }),
            exposure_sensitivity: p(0.0),
            anti_bloom: p(1.0),
            bloom_point: p(1.5),
            bloom_inherent: p(0.06),
            bloom_intensity: p(1.0),
            bloom_self_illum: p(0.0),
            bloom_colors: [p([1.0; 3]); 3],
            self_illum_preferred: p(0.0),
            self_illum_scale: p(1.0),
            // `m_ssao.set(1, 0.75, 0.5, 3)`: use default | enable;
            // `m_color_grading.set_defaults(1, 0.5)`, `m_lightshafts.set_defaults(1)`:
            // use default alone (Ares `camera_fx_settings.cpp:313-315`).
            ssao: p(Ssao::filled(true)),
            grading: p(ColorGrading::OFF),
            lightshafts: p(Lightshafts::defaults(false)),
            movement: p(ExposureMove::Clamped { most: 0.05, relative: false }),
            self_illum_motion: [[0.05, 0.25]; 2],
            bloom_motion: [[0.05, 0.05]; 3],
            grading_time: 0.5,
        }
    }
}

/// `choose_valid_parameter` over the levels in order (cluster, scenario,
/// default): the first whose struct does not say `use default`, else the
/// last level present (taken whatever its flag).
fn choose_struct<T>(levels: impl IntoIterator<Item = Param<T>>) -> Option<T> {
    let mut chosen = None;
    for param in levels {
        chosen = Some(param.value);
        if !param.use_default {
            break;
        }
    }
    chosen
}

/// A cluster palette entry's overrides (`camera_fx_palette_flags`, C.2.2).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PaletteOverride {
    pub force_exposure: bool,
    pub force_auto_exposure: bool,
    pub override_exposure_bounds: bool,
    /// Replaces the bloom's inherent part and its intensity.
    pub override_bloom: bool,
    pub forced_exposure: f32,
    pub exposure_min: f32,
    pub exposure_max: f32,
    pub inherent_bloom: f32,
    pub bloom_intensity: f32,
}

impl PaletteOverride {
    /// From the palette entry's flag bits (0 force exposure, 1 force
    /// auto-exposure, 2 override exposure bounds, 3 override inherent bloom)
    /// and fields. No game tests bit 4, `override bloom intensity`: bit 3
    /// replaces both values (Halo 3 Sapien 0x1407FF4A0, ODST 0x140889333 and
    /// 0x140889383, Reach 0x140B31C50, Halo 4 0x140C033E0).
    pub fn from_bits(bits: u32, forced_exposure: f32, bounds: (f32, f32), inherent_bloom: f32, bloom_intensity: f32) -> Self {
        Self {
            force_exposure: bits & 1 != 0,
            force_auto_exposure: bits & 2 != 0,
            override_exposure_bounds: bits & 4 != 0,
            override_bloom: bits & 8 != 0,
            forced_exposure,
            exposure_min: bounds.0,
            exposure_max: bounds.1,
            inherent_bloom,
            bloom_intensity,
        }
    }
}

/// The values a still frame uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraFxValues {
    pub exposure: Exposure,
    /// The chosen `auto_exposure_sensitivity` (the exposure surface's
    /// `ps_postprocess_scale.x`).
    pub exposure_sensitivity: f32,
    /// An auto level's metered exposure, stops ([`ExposureMeter`]): what
    /// [`Self::stops`] holds in place of the starting target once the view
    /// has metered its frames. `None`: not metered (the starting target).
    pub metered: Option<f32>,
    pub anti_bloom: f32,
    pub bloom_point: f32,
    pub bloom_inherent: f32,
    pub bloom_intensity: f32,
    pub bloom_self_illum: f32,
    /// Large, medium, small.
    pub bloom_colors: [[f32; 3]; 3],
    pub self_illum_preferred: f32,
    pub self_illum_scale: f32,
    pub ssao: Ssao,
    pub grading: ColorGrading,
    pub lightshafts: Lightshafts,
    /// The console's `ssao_enable` (MCC starts it at 0).
    pub ssao_console: SsaoConsole,
    /// What the SSAO and lightshaft passes read of the view
    /// ([`Self::with_view`]); without it neither pass is made.
    pub view: Option<PostView>,
    pub h4: H4CameraFx,
    pub exposure_move: Option<ExposureMove>,
    pub grading_from: ColorGrading,
    pub grading_weight: f32,
    pub scalar_motion: [[f32; 2]; 5],
    pub grading_time: f32,
}

impl Default for CameraFxValues {
    /// `globals\default.camera_fx_settings` as C.5.1 reads it: fixed 0
    /// stops in [−6, 6], bloom point 1.2, inherent 0.2, intensity 0.2,
    /// white tints, self-illum 0 / 0.3.
    fn default() -> Self {
        Self {
            exposure: Exposure { auto: false, stops: 0.0, min: -6.0, max: 6.0, brightness: 0.035f32.log2(), blend_speed: 0.05, delay: 0.5 },
            exposure_sensitivity: 0.0,
            metered: None,
            anti_bloom: 0.0,
            bloom_point: 1.2,
            bloom_inherent: 0.2,
            bloom_intensity: 0.2,
            bloom_self_illum: 0.0,
            bloom_colors: [[1.0; 3]; 3],
            self_illum_preferred: 0.0,
            self_illum_scale: 0.3,
            // The kit's default tag is saved without the three structs, so
            // tool fills them: SSAO `use default | enable | fixed`, the
            // other two `use default | fixed` (off).
            ssao: Ssao::filled(true),
            grading: ColorGrading::OFF,
            lightshafts: Lightshafts::defaults(false),
            ssao_console: SsaoConsole::Off,
            view: None,
            h4: H4CameraFx::default(),
            exposure_move: None,
            grading_from: ColorGrading::OFF,
            grading_weight: 1.0,
            scalar_motion: [[0.05, 0.05]; 5],
            grading_time: 0.5,
        }
    }
}

/// `c_camera_fx_values::update` for a still view: each parameter chosen
/// over `cluster`, `scenario` and `default` (each `None` when the level has
/// no tag), then the cluster palette entry's overrides.
pub(super) fn choose_values(
    levels: &[Option<&CameraFxLayer>],
    palette: Option<&PaletteOverride>,
    rules: &ExposureRules,
) -> CameraFxValues {
    let engine = CameraFxLayer::engine_defaults();
    let pick = |get: fn(&CameraFxLayer) -> Param<f32>| pick_layer(levels, &engine, get);
    let (mut exposure, movement) = pick_layer(levels, &engine, |l| {
        Param::new(l.exposure.use_default, (l.exposure.value, l.movement.value))
    });
    let mut bloom_inherent = pick(|l| l.bloom_inherent);
    let mut bloom_intensity = pick(|l| l.bloom_intensity);
    if let Some(palette) = palette {
        if palette.force_exposure {
            exposure.stops = palette.forced_exposure;
            exposure.auto = false;
        }
        if palette.force_auto_exposure {
            exposure.auto = true;
            exposure.brightness = palette.forced_exposure;
        }
        if palette.override_exposure_bounds {
            exposure.min = palette.exposure_min;
            exposure.max = palette.exposure_max;
        }
        if palette.override_bloom {
            bloom_inherent = palette.inherent_bloom;
            bloom_intensity = palette.bloom_intensity;
        }
    }
    let color = |i: usize| pick_layer(levels, &engine, |l| l.bloom_colors[i]);
    let (grading, grading_time) = pick_layer(levels, &engine, |l| {
        Param::new(l.grading.use_default, (l.grading.value, l.grading_time))
    });
    let bloom_motion = |get: fn(&CameraFxLayer) -> Param<f32>, index: usize| {
        pick_layer(levels, &engine, |l| Param::new(get(l).use_default, l.bloom_motion[index]))
    };
    let mut values = CameraFxValues {
        exposure,
        exposure_sensitivity: pick(|l| l.exposure_sensitivity),
        anti_bloom: pick(|l| l.anti_bloom),
        bloom_point: pick(|l| l.bloom_point),
        bloom_inherent,
        bloom_intensity,
        bloom_self_illum: pick(|l| l.bloom_self_illum),
        bloom_colors: [color(0), color(1), color(2)],
        self_illum_preferred: pick(|l| l.self_illum_preferred),
        self_illum_scale: pick(|l| l.self_illum_scale),
        ssao: pick_layer(levels, &engine, |l| l.ssao),
        grading,
        lightshafts: pick_layer(levels, &engine, |l| l.lightshafts),
        exposure_move: rules.camera_fx.per_struct.then_some(movement),
        grading_from: grading,
        grading_time,
        scalar_motion: [
            bloom_motion(|l| l.bloom_point, 0),
            bloom_motion(|l| l.bloom_inherent, 1),
            bloom_motion(|l| l.bloom_intensity, 2),
            pick_layer(levels, &engine, |l| Param::new(l.self_illum_preferred.use_default, l.self_illum_motion[0])),
            pick_layer(levels, &engine, |l| Param::new(l.self_illum_scale.use_default, l.self_illum_motion[1])),
        ],
        ..CameraFxValues::default()
    };
    if !rules.camera_fx.halo3_post {
        values = values.without_halo3_post();
    }
    values
}

fn pick_layer<T>(levels: &[Option<&CameraFxLayer>], engine: &CameraFxLayer, get: impl Fn(&CameraFxLayer) -> Param<T>) -> T {
    choose_struct(levels.iter().flatten().map(|layer| get(layer))).unwrap_or_else(|| get(engine).value)
}

#[derive(Debug, Clone, PartialEq)]
struct CameraFxTag {
    layer: CameraFxLayer,
    h4: H4PostLayer,
}

impl RuntimeTag for CameraFxTag {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let game = cx.game().unwrap_or(GameId::Halo3);
        let (mut settings, _) = CameraFxSettings::decode_root(root, game);
        let mut h4 = H4PostLayer::default();
        match game {
            GameId::Halo4 | GameId::Halo2Amp => {
                halo4_camera_fx_settings_postprocess(&mut settings);
                h4 = H4PostLayer::read(root);
            }
            GameId::HaloReach => {
                super::camera_fx_settings_reach::postprocess(&mut settings);
            }
            GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo5 | GameId::HaloCeSpeartest | GameId::CampaignEvolved => {
                camera_fx_settings_postprocess(&mut settings);
            }
        }
        let mut layer = CameraFxLayer::from_tag(&settings);
        for (motion, field) in layer.bloom_motion.iter_mut().zip(["bloom_point", "bloom_inherent", "bloom_intensity"]) {
            if let Some(root) = root.descend(field) {
                motion[0] = root.read_real("maximum change").unwrap_or(motion[0]);
                motion[1] = root.read_real("blend speed (0-1)").unwrap_or(motion[1]);
            }
        }
        if let Some(bloom) = root.descend("bloom_self_illum") {
            layer.bloom_self_illum = Param::new(
                bloom.has_flag("flags", USE_DEFAULT),
                bloom.real("self-illum bloom bloom"),
            );
        }
        Ok(Self { layer, h4 })
    }

    fn heap_bytes(&self) -> usize {
        self.h4.heap_bytes()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

#[derive(Debug, Clone, Default)]
pub struct CameraFxTable {
    scenario: Option<Arc<CameraFxTag>>,
    default: Option<Arc<CameraFxTag>>,
    vision: Option<Arc<CameraFxTag>>,
    palette: Vec<(Option<Arc<CameraFxTag>>, PaletteOverride)>,
}

impl CameraFxTable {
    pub fn load(tags: &Tags, level: &LoadedLevel, notes: &mut Vec<String>) -> Self {
        let mut read = |reference: TagAddress<'_>| match tags.runtime::<CameraFxTag>(reference, &()) {
            Ok(tag) => Some(tag),
            Err(TagLoadError::NoReference | TagLoadError::Cancelled) => None,
            Err(error) => {
                notes.push(error.to_string());
                None
            }
        };
        let scenario = level.scenario.settings.camera_effects.as_ref().and_then(|reference| read(reference.into()));
        let default = tags.tag((b"matg", "globals\\globals")).ok()
            .and_then(|globals| globals.root().reference("default camera fx settings").and_then(|reference| read(reference.into())));
        let vision = level.assembly.odst().and_then(|odst| odst.vision_mode.as_ref())
            .and_then(|vision| vision.camera_fx_overlay.as_ref())
            .and_then(|reference| read(reference.into()));
        let palette = level.scenario.cluster_palettes.camera_fx.iter().map(|row| {
            (row.tag.as_ref().and_then(|reference| read(reference.into())), PaletteOverride::from(row))
        }).collect();
        Self { scenario, default, vision, palette }
    }

    pub fn values(&self, palette: Option<u16>, rules: &ExposureRules) -> CameraFxValues {
        self.values_with_vision(palette, rules, false)
    }

    /// ODST admits the vision mode's overlay above the cluster when vision
    /// passes 0.9 (0x14093A8F0).
    pub fn values_with_vision(&self, palette: Option<u16>, rules: &ExposureRules, vision: bool) -> CameraFxValues {
        let palette = palette.and_then(|index| self.palette.get(usize::from(index)));
        let overlay = self.vision.as_deref().filter(|_| vision);
        let cluster = palette.and_then(|(tag, _)| tag.as_deref());
        let tags = [overlay, cluster, self.scenario.as_deref(), self.default.as_deref()];
        let levels = tags.map(|tag| tag.map(|tag| &tag.layer));
        let mut values = choose_values(&levels, palette.map(|(_, overrides)| overrides), rules);
        if rules.camera_fx.per_struct {
            values.h4.filmic = choose_struct(tags.iter().flatten().filter_map(|tag| tag.h4.filmic)).flatten();
        }
        values
    }

    pub fn h4_grading(&self, palette: Option<u16>) -> Option<&TagReference> {
        let cluster = palette.and_then(|index| self.palette.get(usize::from(index))).and_then(|(tag, _)| tag.as_deref());
        let tags = [cluster, self.scenario.as_deref(), self.default.as_deref()];
        choose_struct(tags.into_iter().flatten().filter_map(|tag| {
            tag.h4.grading.as_ref().map(|param| Param::new(param.use_default, param.value.as_ref()))
        })).flatten()
    }

    pub fn h4_grading_references(&self) -> impl Iterator<Item = &TagReference> {
        std::iter::once(self.h4_grading(None)).chain(
            self.palette.iter().enumerate().filter_map(|(index, _)| u16::try_from(index).ok())
                .map(|index| self.h4_grading(Some(index))),
        ).flatten()
    }
}

impl From<&CameraFxRow> for PaletteOverride {
    fn from(row: &CameraFxRow) -> Self {
        Self {
            force_exposure: row.force_exposure,
            force_auto_exposure: row.force_auto_exposure,
            override_exposure_bounds: row.override_exposure_bounds,
            override_bloom: row.override_inherent_bloom,
            forced_exposure: row.forced_exposure,
            exposure_min: row.exposure_bounds.0,
            exposure_max: row.exposure_bounds.1,
            inherent_bloom: row.inherent_bloom,
            bloom_intensity: row.bloom_intensity,
        }
    }
}

#[derive(Default)]
pub struct CameraFxEase {
    gate: StepGate,
    current: Option<CameraFxValues>,
    pub h4_grading: H4GradingTransition,
}

impl CameraFxEase {
    pub fn step(&mut self, to: &CameraFxValues, rules: &ExposureRules, dt: f32, game_dt: f32) -> CameraFxValues {
        let Some(from) = self.current else {
            self.current = Some(*to);
            return *to;
        };
        let mut result = *to;
        if self.gate.due(dt) {
            let step = |from: f32, to: f32, motion: usize| {
                let [maximum, speed] = result.scalar_motion[motion];
                let delta = to - from;
                let distance = maximum.max(0.0);
                from + (delta * (speed / 2.0).clamp(0.0, 1.0)).clamp(-distance, distance)
            };
            let bloom_point = step(from.bloom_point, result.bloom_point, 0);
            let bloom_inherent = step(from.bloom_inherent, result.bloom_inherent, 1);
            let bloom_intensity = step(from.bloom_intensity, result.bloom_intensity, 2);
            let preferred = step(from.self_illum_preferred, result.self_illum_preferred, 3);
            let scale = step(from.self_illum_scale, result.self_illum_scale, 4);
            result.bloom_point = bloom_point;
            result.bloom_inherent = bloom_inherent;
            result.bloom_intensity = bloom_intensity;
            result.self_illum_preferred = preferred;
            result.self_illum_scale = scale;
            // Halo 3 Sapien 0x1407FF4A0 uses a fixed 5% per draw.
            for (rgb, previous) in result.bloom_colors.iter_mut().zip(from.bloom_colors) {
                for (channel, previous) in rgb.iter_mut().zip(previous) {
                    *channel = previous + (*channel - previous) * rules.camera_fx.color_ease;
                }
            }
        } else {
            result.bloom_point = from.bloom_point;
            result.bloom_inherent = from.bloom_inherent;
            result.bloom_intensity = from.bloom_intensity;
            result.self_illum_preferred = from.self_illum_preferred;
            result.self_illum_scale = from.self_illum_scale;
            result.bloom_colors = from.bloom_colors;
        }
        // Grading is driven by game ticks (Halo 3 0x140401C10).
        let grading_changed = to.grading != from.grading;
        result.grading_from = if grading_changed { from.grading } else { from.grading_from };
        let weight = if grading_changed { 0.0 } else { from.grading_weight };
        result.grading_weight = if game_dt > 0.0 {
            (weight + game_dt / result.grading_time.max(f32::EPSILON)).min(1.0)
        } else {
            weight
        };
        self.current = Some(result);
        result
    }
}

impl CameraFxValues {
    /// The exposure, in stops, a still view holds: the fixed target, or an
    /// auto level's starting target, clamped into `[min, max]`
    /// (`s_real_exposure_parameter::calculate_new_value`, MCC `sub_180287288`).
    pub fn stops(&self) -> f32 {
        let (lo, hi) = (self.exposure.min.min(self.exposure.max), self.exposure.max.max(self.exposure.min));
        match self.metered {
            Some(metered) if self.exposure.auto => metered.clamp(lo, hi),
            _ => self.exposure.stops.clamp(lo, hi),
        }
    }

    /// `m_render_exposure` with no screen effects.
    pub fn render_exposure(&self) -> f32 {
        self.stops().exp2() * WHITE_POINT_SCALE
    }

    /// `m_illum_render_scale`: `2^((S − p)·s + p − S)`.
    pub fn illum_scale(&self) -> f32 {
        ExposureStops {
            stops: self.stops(),
            illum: SelfIllum { preferred: self.self_illum_preferred, scale: self.self_illum_scale },
        }.alt_exposure()[0]
    }

    /// `g_exposure` (and `v_exposure`).
    pub fn g_exposure(&self) -> [f32; 4] {
        [self.render_exposure(), DARK_COLOR_MULTIPLIER, 1.0, 1.0]
    }

    /// `g_alt_exposure` (and `v_alt_exposure`).
    pub fn g_alt_exposure(&self) -> [f32; 4] {
        let illum = self.illum_scale();
        [illum, illum * self.render_exposure(), 0.0, 0.0]
    }

    /// The bloom threshold `T` (C.4 steps 3–4).
    pub fn bloom_threshold(&self) -> f32 {
        self.bloom_threshold_at(self.stops(), 0.0)
    }

    /// Halo 3 Sapien 0x140844BB9: use the drawn view's exposure and boost.
    pub fn bloom_threshold_at(&self, stops: f32, boost: f32) -> f32 {
        // `bloom_point_exposure`: the stops with the screen effects' boost.
        let a = ((stops + boost) * self.anti_bloom).exp2().max(1.0);
        a * WHITE_POINT_SCALE * self.bloom_point
    }

    /// These values with what the post passes read of `view`.
    pub fn with_view(mut self, view: &View) -> Self {
        self.view = Some(PostView::new(&self, view));
        self
    }

    /// These values without Halo 3's SSAO, colour grading and lightshafts
    /// (ODST's engine has none of the three: its tag lacks the structs and
    /// its `c_camera_fx_values::update` stops at self-illum).
    pub fn without_halo3_post(mut self) -> Self {
        self.ssao.enabled = false;
        self.grading = ColorGrading::OFF;
        self.lightshafts.enabled = false;
        self
    }

    /// `render_ssao`'s test: the console's `ssao_enable`, else (at −1) the
    /// tag's `enable` bit; and a view to read.
    pub fn runs_ssao(&self) -> bool {
        let on = match self.ssao_console {
            SsaoConsole::Tag => self.ssao.enabled,
            SsaoConsole::Off => false,
            SsaoConsole::On => true,
        };
        on && self.view.is_some()
    }

    /// `postprocess_player_view`'s test: the tag's `enable` bit and
    /// `lightshafts_enable` (on in MCC); and a view to read.
    pub fn runs_lightshafts(&self) -> bool {
        self.lightshafts.enabled && self.view.is_some()
    }
}

/// The CPU twin of the threshold (`downsample_4x4_block_bloom`): `C`'s
/// luminance `I`, and `C × max(I·inherent, I − T)/I`.
#[cfg(any(test, feature = "test-support"))]
pub fn bloom_threshold(color: [f32; 3], threshold: f32, inherent: f32) -> [f32; 3] {
    let i = blam_tags::math::color_math::luma_601(color);
    if i <= 0.0 {
        return [0.0; 3];
    }
    let luma = (i * inherent).max(i - threshold);
    color.map(|c| c * luma / i)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraFxRules {
    pub per_struct: bool,
    /// The tag has SSAO, colour grading and light shafts.
    pub halo3_post: bool,
    pub color_ease: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct ExposureRules {
    pub history: usize,
    pub movement: ExposureMove,
    pub snap: SnapRule,
    pub camera_fx: CameraFxRules,
}

impl ExposureRules {
    pub const NONE: Self = Self { history: 0, ..Self::HALO3 };
    pub const HALO1: Self = Self::NONE;
    pub const HALO2: Self = Self::NONE;
    pub const HALO3: Self = Self {
        history: 60,
        movement: ExposureMove::Blend { divisor: 2.0 },
        snap: SnapRule::Average,
        camera_fx: CameraFxRules { per_struct: false, halo3_post: true, color_ease: 0.05 },
    };
    pub const ODST: Self = Self {
        camera_fx: CameraFxRules { halo3_post: false, ..Self::HALO3.camera_fx },
        ..Self::HALO3
    };
    pub const REACH: Self = Self { history: 120, ..Self::HALO3 };
    pub const HALO4: Self = Self {
        history: 120,
        movement: ExposureMove::Clamped { most: 0.05, relative: false },
        snap: SnapRule::Bracket,
        camera_fx: CameraFxRules { per_struct: true, ..Self::HALO3.camera_fx },
    };
    pub const H2A: Self = Self::HALO4;
    pub const PLAIN: Self = Self::NONE;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ExposureMove {
    Blend { divisor: f32 },
    Clamped { most: f32, relative: bool },
}

#[derive(Debug, Clone, Copy)]
pub enum SnapRule {
    Average,
    Bracket,
}

#[derive(Debug, Clone, Copy)]
pub struct Measured {
    pub intensity: f32,
    pub at: f32,
}

#[derive(Debug, Clone)]
pub struct ExposureMeter {
    rules: ExposureRules,
    movement: ExposureMove,
    history: Vec<f32>,
    index: usize,
    stops: Option<f32>,
    measurement: Option<Measured>,
    bracket: crate::render::camera_fx_settings_halo4::Bracket,
    snaps: u8,
    settled: bool,
}

impl ExposureMeter {
    pub fn new(rules: ExposureRules) -> Self {
        Self {
            rules,
            movement: rules.movement,
            history: vec![0.0; rules.history],
            index: 0,
            stops: None,
            measurement: None,
            bracket: Default::default(),
            snaps: 0,
            settled: false,
        }
    }

    pub fn set_movement(&mut self, movement: Option<ExposureMove>) {
        self.movement = movement.unwrap_or(self.rules.movement);
    }

    pub fn update(&mut self, settings: &Exposure, measured: &[Measured]) -> f32 {
        if self.history.is_empty() || self.stops.is_none() {
            self.hold(self.current(settings));
        }
        let mut stops = self.stops.unwrap_or_default();
        if self.history.is_empty() {
            return stops;
        }
        let target = if settings.auto {
            // Earlier frames carry their own exposure, which can differ from the
            // value this step changes. A burst still gets only one movement.
            if let Some(reading) = latest_measurement(measured) {
                self.measurement = Some(reading);
            }
            let Some(reading) = self.measurement else { return stops };
            exposure_target(settings, reading)
        } else {
            self.measurement = None;
            in_bounds(settings, settings.stops)
        };
        // A fixed target waits and moves as a metered one does, and other
        // bounds move the target, not the exposure itself (Halo 3 Sapien
        // 0x1407FE260, ODST 0x140887F80, Reach 0x140B30760, Halo 4 0x140C01F10).
        let capacity = self.history.len();
        self.history[self.index] = target;
        self.index = (self.index + 1) % capacity;
        let delay = (settings.delay * crate::game::game_rules::MCC_TICK_RATE) as usize;
        let recent = (0..delay.clamp(1, capacity)).map(|k| self.history[(self.index + capacity - 1 - k) % capacity]);
        let (least, most) = recent.fold((target, target), |(lo, hi), t| (lo.min(t), hi.max(t)));
        if stops < least || stops > most {
            stops += exposure_movement(self.movement, settings.blend_speed, target - stops);
        }
        self.stops = Some(stops);
        stops
    }

    pub fn snap(&mut self, settings: &Exposure, measured: &[Measured]) -> (f32, bool) {
        let stops = self.current(settings);
        if self.stops.is_none() {
            self.hold(stops);
        }
        if !settings.auto || self.history.is_empty() {
            self.hold(stops);
            return (stops, true);
        }
        if self.settled {
            return (stops, true);
        }
        // No fixed wait for stale copies: use only a picture drawn at the
        // current search point.
        let reading = measured.iter().rev().copied().find(|reading| {
            reading.intensity.is_finite() && (reading.at - stops).abs() < 1e-4
        });
        let Some(reading) = reading else {
            return (stops, false);
        };
        let target = exposure_target(settings, reading);
        self.snaps += 1;
        let (next, settled) = match self.rules.snap {
            SnapRule::Average => (target, (target - stops).abs() < 0.01 || self.snaps >= 8),
            SnapRule::Bracket => match self.bracket.next(stops, target) {
                Ok(next) => (next, self.snaps >= 16),
                Err(next) => (next, true),
            },
        };
        self.hold(next);
        self.measurement = Some(reading);
        self.settled = settled;
        (next, settled)
    }

    fn current(&self, settings: &Exposure) -> f32 {
        let stops = if settings.auto { self.stops.unwrap_or(settings.stops) } else { settings.stops };
        in_bounds(settings, stops)
    }

    fn hold(&mut self, stops: f32) {
        self.stops = Some(stops);
        self.history.fill(stops);
    }
}

fn latest_measurement(measured: &[Measured]) -> Option<Measured> {
    measured.iter().rev().copied().find(|reading| reading.intensity.is_finite() && reading.at.is_finite())
}

fn exposure_target(settings: &Exposure, reading: Measured) -> f32 {
    in_bounds(settings, reading.at + settings.brightness - reading.intensity)
}

fn in_bounds(settings: &Exposure, stops: f32) -> f32 {
    stops.max(settings.min).min(settings.max)
}

fn exposure_movement(rule: ExposureMove, speed: f32, difference: f32) -> f32 {
    match rule {
        // Halo 3 Sapien 0x1407FE5C1: MCC's 60 Hz tick rate gives a divisor of 2.
        ExposureMove::Blend { divisor } => difference * (speed / divisor).clamp(0.0, 1.0).min(difference.abs() * 0.05),
        // Halo 4 Sapien 0x140C01F10 limits the change in stops.
        ExposureMove::Clamped { most, relative } => {
            let scale = if relative { (speed / 2.0).clamp(0.0, 1.0) } else { 1.0 };
            let limit = most.max(0.0);
            (difference * scale).clamp(-limit, limit)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExposureStops {
    pub stops: f32,
    pub illum: SelfIllum,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfIllum {
    pub preferred: f32,
    pub scale: f32,
}

impl Default for SelfIllum {
    fn default() -> Self {
        Self { preferred: 0.0, scale: 0.3 }
    }
}

impl ExposureStops {
    /// What self-illumination is held at under these stops: `2^(own stops −
    /// stops)`. Halo 3 and ODST scale every dynamic light by it as well.
    pub fn illum_scale(&self) -> f32 {
        ((self.stops - self.illum.preferred) * self.illum.scale + self.illum.preferred - self.stops).exp2()
    }

    pub fn exposure(&self) -> [f32; 4] {
        let exposure = self.stops.exp2();
        [exposure / 8.0, 8.0, exposure, 1.0]
    }

    pub fn alt_exposure(&self) -> [f32; 4] {
        let [dark, _, exposure, _] = self.exposure();
        let illum = self.illum_scale();
        [illum, illum * dark, exposure, 0.0]
    }
}

// ---------------------------------------------------------------------------
// What the SSAO and lightshaft passes read of the view

/// `tan(fov_y/2)`, `tan(fov_x/2)` (the vertical scaled by the surface's
/// aspect, as both passes compute it) and the near plane of `view`.
fn view_frustum(view: &View) -> (f32, f32, f32) {
    let f = view.projection[1][1];
    let tan_v = if f.abs() > 1e-12 { 1.0 / f } else { 1.0 };
    let aspect = view.size[0].max(1) as f32 / view.size[1].max(1) as f32;
    // The free camera's reversed infinite projection holds its near plane
    // at [3][2]; another projection's near is not read [inferred: 0.05].
    let [a, b, c, d] = view.depth_to_distance();
    let near = (a + b) / (c + d);
    let near = if near.is_finite() && near > 0.0 { near } else { 0.05 };
    (tan_v, tan_v * aspect, near)
}

/// `render_lightshafts`' constants (MCC `sub_18029BA94`; Ares
/// `screen_postprocess.cpp:1589`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightshaftConstants {
    /// `g_sun_pos`: the sun's texture position, then `tan(half fov)/falloff`.
    pub sun_pos: [f32; 4],
    /// `g_inner_size`: `tan(half fov)/0.001`, then the depth clamp's
    /// `2/clamp`, `−2`.
    pub inner_size: [f32; 4],
    /// The `lightshafts` copy's scale: (1, 1, 1, intensity clamp).
    pub intensity_clamp: f32,
    /// The first radial blur's scale: `clamp(w/near, 0, 1)·intensity·tint`.
    pub tint: [f32; 3],
    /// `g_center_scale` of the first blur: the centre, then the blur radius.
    pub blur_center_scale: [f32; 4],
    /// The second blur's scale: `(1 + radius)^(1/16) − 1`.
    pub second_scale: f32,
}

impl LightshaftConstants {
    pub fn new(l: &Lightshafts, view: &View) -> Self {
        let (tan_v, tan_h, near) = view_frustum(view);
        let k = 1.0f32.to_radians();
        let (pitch, heading) = (l.pitch * k, l.heading * k);
        let dir = [pitch.sin() * heading.cos(), pitch.sin() * heading.sin(), pitch.cos()];
        let clip = mat_vec(&view.view_projection(), [dir[0], dir[1], dir[2], 0.0]);
        let w = clip[3];
        let (x, y) = (clip[0] / w, clip[1] / w);
        let tint_k = (w / near).clamp(0.0, 1.0) * l.intensity;
        let center = if w > near {
            [(x + 1.0) * 0.5, (1.0 - y) * 0.5]
        } else if w < -near {
            [(1.0 - x) * 0.5, (y + 1.0) * 0.5]
        } else {
            [0.5, 0.5]
        };
        let two_over = 2.0 / l.depth_clamp;
        Self {
            sun_pos: [x * 0.5 + 0.5, 0.5 - y * 0.5, tan_h / l.falloff_radius, tan_v / l.falloff_radius],
            inner_size: [tan_h * 999.999_94, tan_v * 999.999_94, two_over, -(l.depth_clamp * two_over)],
            intensity_clamp: l.intensity_clamp,
            tint: l.tint.map(|c| c * tint_k),
            blur_center_scale: [center[0], center[1], l.blur_radius, l.blur_radius],
            second_scale: (1.0 + l.blur_radius).powf(1.0 / 16.0) - 1.0,
        }
    }
}

/// The CPU twin of `lightshafts.hlsl` at texture position `uv` with colour
/// `color` and depth-buffer value `depth`.
#[cfg(any(test, feature = "test-support"))]
pub fn lightshaft_mask(c: &LightshaftConstants, color: [f32; 3], depth: f32, uv: [f32; 2]) -> [f32; 3] {
    let offs = [uv[0] - c.sun_pos[0], uv[1] - c.sun_pos[1]];
    let inner = [offs[0] * c.inner_size[0], offs[1] * c.inner_size[1]];
    let offs = [offs[0] * c.sun_pos[2], offs[1] * c.sun_pos[3]];
    let falloff = (1.0 - (offs[0] * offs[0] + offs[1] * offs[1])).clamp(0.0, 1.0).powi(2);
    let inner_falloff = (inner[0] * inner[0] + inner[1] * inner[1]).clamp(0.0, 1.0).powi(2).clamp(0.0, 1.0);
    let lum = blam_tags::math::color_math::luma_601(color);
    let scale = ((lum - c.intensity_clamp) * 10.0).clamp(0.0, 1.0) * (depth * c.inner_size[2] + c.inner_size[3]).clamp(0.0, 1.0) * falloff * inner_falloff;
    color.map(|v| v * scale)
}

/// `render_ssao`'s constants (MCC `sub_18029B650`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsaoConstants {
    /// `TEXCOORD_SCALE`: the surface's size / 4 (the noise repeats every 4
    /// pixels).
    pub texcoord_scale: [f32; 2],
    /// `SSAO_PARAMS`: radius, 16, `1/sample z threshold`, intensity.
    pub params: [f32; 4],
    /// `FRUSTUM_SCALE`: `2·tan(fov_x/2)`, `2·tan(fov_y/2)`, their inverses.
    pub frustum: [f32; 4],
    /// `PS_REG_SSAO_MV_1`, the last of the three rows MCC writes to it: the
    /// world-to-view matrix's third components negated (the camera's up,
    /// negated). `MV_2`, `MV_3` are never written (zero).
    pub mv1: [f32; 3],
}

impl SsaoConstants {
    pub fn new(s: &Ssao, view: &View) -> Self {
        let (tan_v, tan_h, _) = view_frustum(view);
        let m = &view.view;
        let up = [m[0][1], m[1][1], m[2][1]];
        let length = (up[0] * up[0] + up[1] * up[1] + up[2] * up[2]).sqrt().max(1e-12);
        Self {
            texcoord_scale: [view.size[0] as f32 * 0.25, view.size[1] as f32 * 0.25],
            params: [s.radius, 16.0, 1.0 / s.sample_z_threshold, s.intensity],
            frustum: [tan_h * 2.0, tan_v * 2.0, 1.0 / (tan_h * 2.0), 1.0 / (tan_v * 2.0)],
            mv1: up.map(|v| -v / length),
        }
    }
}

/// What the post passes read of the view: both passes' constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostView {
    pub lightshafts: LightshaftConstants,
    pub ssao: SsaoConstants,
}

impl PostView {
    pub fn new(values: &CameraFxValues, view: &View) -> Self {
        Self { lightshafts: LightshaftConstants::new(&values.lightshafts, view), ssao: SsaoConstants::new(&values.ssao, view) }
    }
}

#[cfg(test)]
mod camera_fx_values_tests {
    use super::*;

    fn layer(stops: f32, auto: bool, min: f32, max: f32) -> CameraFxLayer {
        let mut l = CameraFxLayer::engine_defaults();
        l.exposure = Param::new(false, Exposure { auto, stops, min, max, brightness: 0.045f32.log2(), blend_speed: 0.02, delay: 1.0 / 30.0 });
        l
    }

    /// A free camera at the origin looking along +x, 640×360.
    fn view_along_x() -> View {
        let camera = crate::camera::flying_camera::FlyingCamera {
            position: blam_tags::math::RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
            yaw: 0.0,
            pitch: 0.0,
            field_of_view: 70.0,
            speed: 1.0,
        };
        camera.view(&crate::camera::camera_rules::CameraRules::HALO3, [640, 360])
    }

    /// The default tag's numbers (C.5.1): fixed 0 stops gives
    /// `g_exposure.x` = 0.66943 and `T` = 0.803.
    #[test]
    fn the_default_tag_gives_the_documented_exposure_and_threshold() {
        let v = CameraFxValues::default();
        assert!((v.render_exposure() - 0.669_43).abs() < 1e-4, "{}", v.render_exposure());
        assert!((v.bloom_threshold() - 0.803).abs() < 1e-3, "{}", v.bloom_threshold());
        assert_eq!(v.g_exposure()[1], 128.0);
        // Self-illum 0 / 0.3 at 0 stops: no change.
        assert!((v.illum_scale() - 1.0).abs() < 1e-6);
    }

    /// Guardian (C.5.2): auto, 0 stops in [1.25, 2.5]: the still view holds
    /// 1.25 stops, exposure 1.59; self-illum at scale 0.3 follows less.
    #[test]
    fn an_auto_level_is_held_inside_its_bounds() {
        let guardian = layer(0.0, true, 1.25, 2.5);
        let v = choose_values(&[None, Some(&guardian), Some(&layer(0.0, false, -6.0, 6.0))], None, &ExposureRules::HALO3);
        assert!(v.exposure.auto);
        assert_eq!(v.stops(), 1.25);
        assert!((v.render_exposure() - 1.592).abs() < 2e-3, "{}", v.render_exposure());
        // illum = 2^(-0.7 S) when preferred is 0 and scale 0.3.
        let mut v3 = v;
        v3.self_illum_scale = 0.3;
        assert!((v3.illum_scale() - 2f32.powf(-0.7 * 1.25)).abs() < 1e-6);
        // The must-disagree case: unclamped, the exposure would be 0.669.
        assert!((v.render_exposure() - 0.669).abs() > 0.5);
    }

    /// `choose_valid_parameter`: a level saying `use default` passes to the
    /// next; the last level reached is used whatever its flag.
    #[test]
    fn each_parameter_falls_through_levels_that_say_use_default() {
        let mut cluster = layer(5.0, false, -6.0, 6.0);
        cluster.bloom_point = Param::new(true, 9.0);
        let mut scenario = layer(1.0, false, -6.0, 6.0);
        scenario.bloom_point = Param::new(false, 2.0);
        let mut default = layer(0.0, false, -6.0, 6.0);
        default.bloom_point = Param::new(true, 1.2);
        let v = choose_values(&[Some(&cluster), Some(&scenario), Some(&default)], None, &ExposureRules::HALO3);
        assert_eq!(v.exposure.stops, 5.0, "the cluster's exposure does not say use default");
        assert_eq!(v.bloom_point, 2.0, "the cluster's bloom point does");
        // Everything saying use default: the default level's value stands.
        scenario.bloom_point.use_default = true;
        let v = choose_values(&[Some(&cluster), Some(&scenario), Some(&default)], None, &ExposureRules::HALO3);
        assert_eq!(v.bloom_point, 1.2);
    }

    /// Palette bit 0 forces a fixed exposure; bit 1, applied after, turns
    /// auto back on with the forced value as brightness; bit 3 replaces
    /// inherent bloom and bloom intensity (jungle's `underwater`, C.5.2).
    #[test]
    fn palette_overrides_apply_in_the_engine_order() {
        let base = layer(0.0, true, 0.5, 3.3);
        let underwater = PaletteOverride::from_bits(0x09, -10.0, (0.0, 0.0), 1.5, 0.0);
        let v = choose_values(&[None, Some(&base), None], Some(&underwater), &ExposureRules::HALO3);
        assert!(!v.exposure.auto);
        assert_eq!(v.exposure.stops, -10.0);
        assert_eq!((v.bloom_inherent, v.bloom_intensity), (1.5, 0.0));
        // Bounds not overridden: the still view clamps the forced −10 to 0.5.
        assert_eq!(v.stops(), 0.5);
        let both = PaletteOverride::from_bits(0x03, -2.0, (0.0, 0.0), 0.0, 0.0);
        let v = choose_values(&[None, Some(&base), None], Some(&both), &ExposureRules::HALO3);
        assert!(v.exposure.auto, "bit 1 wins over bit 0");
        assert_eq!(v.exposure.brightness, -2.0);
    }

    #[test]
    fn the_threshold_keeps_hue() {
        let c = bloom_threshold([2.0, 1.0, 0.5], 0.8, 0.2);
        let i = 0.299 * 2.0 + 0.587 + 0.114 * 0.5;
        let expect = (i - 0.8) / i;
        assert!((c[0] / 2.0 - expect).abs() < 1e-6 && (c[2] / 0.5 - expect).abs() < 1e-6);
        // Dim colour: the inherent share.
        let dim = bloom_threshold([0.1, 0.1, 0.1], 0.8, 0.2);
        assert!((dim[0] - 0.02).abs() < 1e-6);

    }

    /// `render_lightshafts`' constants: a sun straight ahead (pitch 90°,
    /// heading 0 = +x) sits mid-screen with the full tint; the control, the
    /// sun behind (heading 180°), has no tint.
    #[test]
    fn lightshaft_constants_follow_render_lightshafts() {
        let view = view_along_x();
        let ahead = Lightshafts { enabled: true, pitch: 90.0, heading: 0.0, tint: [1.0, 0.5, 0.25], intensity: 2.0, ..Lightshafts::defaults(true) };
        let c = LightshaftConstants::new(&ahead, &view);
        assert!((c.sun_pos[0] - 0.5).abs() < 1e-4 && (c.sun_pos[1] - 0.5).abs() < 1e-4, "{:?}", c.sun_pos);
        assert!((c.tint[0] - 2.0).abs() < 1e-4 && (c.tint[2] - 0.5).abs() < 1e-4, "{:?}", c.tint);
        assert!((c.inner_size[3] + 2.0).abs() < 1e-5);
        assert!((c.second_scale - ((2.0f32).powf(1.0 / 16.0) - 1.0)).abs() < 1e-6);
        let behind = LightshaftConstants::new(&Lightshafts { heading: 180.0, ..ahead }, &view);
        assert_eq!(behind.tint, [0.0; 3]);
        // A sun up and to the left lands left of centre and above it.
        let left = LightshaftConstants::new(&Lightshafts { pitch: 80.0, heading: 20.0, ..ahead }, &view);
        assert!(left.sun_pos[0] < 0.5 && left.sun_pos[1] < 0.5, "{:?}", left.sun_pos);
    }

    /// The game's mask against the device depth (module doc): with every kit
    /// clamp (at least 1) no pixel passes, whatever its colour; the control,
    /// a clamp under 1 and a near pixel at the sun, passes colour through.
    #[test]
    fn the_lightshaft_mask_reads_the_device_depth() {
        let view = view_along_x();
        let sun = Lightshafts { enabled: true, pitch: 90.0, heading: 0.0, falloff_radius: 1.0, intensity_clamp: 0.0, ..Lightshafts::defaults(true) };
        // Just off centre (the inner falloff is zero at the sun itself).
        let uv = [0.52, 0.5];
        for clamp in [1.0, 20.0, 900.0, 5000.0] {
            let c = LightshaftConstants::new(&Lightshafts { depth_clamp: clamp, ..sun }, &view);
            for depth in [0.0, 0.5, 1.0] {
                assert_eq!(lightshaft_mask(&c, [1.0; 3], depth, uv), [0.0; 3], "clamp {clamp}, depth {depth}");
            }
        }
        let c = LightshaftConstants::new(&Lightshafts { depth_clamp: 0.5, ..sun }, &view);
        assert!(lightshaft_mask(&c, [1.0; 3], 1.0, uv)[0] > 0.1, "{:?}", lightshaft_mask(&c, [1.0; 3], 1.0, uv));
        assert_eq!(lightshaft_mask(&c, [1.0; 3], 0.2, uv), [0.0; 3], "under the clamp");
    }

    #[test]
    fn exposure_steps_once_per_call_using_the_newest_readbacks_own_stops() {
        let settings = Exposure { auto: true, stops: 0.0, min: -6.0, max: 6.0, brightness: 0.0, blend_speed: 0.02, delay: 1.0 / 60.0 };
        let readings = [Measured { intensity: 3.0, at: 0.0 }, Measured { intensity: 1.0, at: 3.0 }];
        for rules in [ExposureRules::HALO3, ExposureRules::ODST, ExposureRules::REACH] {
            let mut meter = ExposureMeter::new(rules);
            assert!((meter.update(&settings, &readings) - 0.02).abs() < 1e-6);
        }
    }

    #[test]
    fn a_fixed_target_eases_once_its_delay_is_over() {
        let settings = Exposure { stops: 1.0, min: -6.0, max: 6.0, blend_speed: 0.02, delay: 0.05, ..Exposure::default() };
        let mut meter = ExposureMeter::new(ExposureRules::HALO3);
        assert_eq!(meter.snap(&settings, &[]), (1.0, true));
        let darker = Exposure { stops: -1.0, ..settings };
        assert_eq!([(); 3].map(|()| meter.update(&darker, &[])), [1.0, 1.0, 0.98]);
    }

    #[test]
    fn another_clusters_bounds_move_the_exposure_step_by_step() {
        let settings = Exposure { auto: true, stops: 0.0, min: -6.0, max: 6.0, brightness: 0.0, blend_speed: 0.02, delay: 1.0 / 60.0 };
        let mut meter = ExposureMeter::new(ExposureRules::HALO3);
        meter.snap(&settings, &[Measured { intensity: 0.0, at: 0.0 }]);
        let brighter = Exposure { min: 2.0, ..settings };
        assert!((meter.update(&brighter, &[]) - 0.02).abs() < 1e-6);
    }

    #[test]
    fn halo4_brackets_the_fixed_point_without_waiting_for_stale_copies() {
        let settings = Exposure { auto: true, stops: 0.0, min: -4.0, max: 4.0, brightness: -8.0, ..Exposure::default() };
        let mut meter = ExposureMeter::new(ExposureRules::HALO4);
        assert_eq!(meter.snap(&settings, &[]), (0.0, false));
        let reading = |at| Measured { intensity: -9.0 + 2.0 * at, at };
        assert_eq!(meter.snap(&settings, &[reading(0.0)]), (1.0, false));
        assert_eq!(meter.snap(&settings, &[reading(0.0)]), (1.0, false));
        assert_eq!(meter.snap(&settings, &[reading(1.0), reading(0.0)]), (0.5, false));
        assert_eq!(meter.snap(&settings, &[reading(0.5)]), (0.5, true));
    }

    #[test]
    fn halo4_relative_movement_is_halved_then_limited_in_stops() {
        let settings = Exposure { auto: true, min: -4.0, max: 4.0, blend_speed: 0.6, ..Exposure::default() };
        let reading = Measured { intensity: -1.0, at: 0.0 };
        let mut relative = ExposureMeter::new(ExposureRules::HALO4);
        relative.set_movement(Some(ExposureMove::Clamped { most: 0.5, relative: true }));
        assert_eq!(relative.update(&settings, &[reading]), 0.3);
        let mut absolute = ExposureMeter::new(ExposureRules::H2A);
        absolute.set_movement(Some(ExposureMove::Clamped { most: 0.5, relative: false }));
        assert_eq!(absolute.update(&settings, &[reading]), 0.5);
    }

    #[test]
    fn reach_illumination_uses_both_authored_parameters() {
        let exposure = ExposureStops { stops: 2.0, illum: SelfIllum { preferred: -1.0, scale: 0.5 } };
        assert_eq!(exposure.exposure(), [0.5, 8.0, 4.0, 1.0]);
        assert_eq!(exposure.alt_exposure(), [(-1.5f32).exp2(), (-1.5f32).exp2() / 2.0, 4.0, 0.0]);
    }

    #[test]
    fn the_camera_eases_bloom_during_a_pause_and_grading_by_game_time() {
        let mut ease = CameraFxEase::default();
        let from = CameraFxValues::default();
        let to = CameraFxValues {
            bloom_colors: [[0.0; 3]; 3],
            grading: ColorGrading { enabled: true, ..ColorGrading::OFF },
            ..from
        };
        let rules = &ExposureRules::HALO3;
        assert_eq!(ease.step(&from, rules, 0.0, 0.0), from);
        let paused = ease.step(&to, rules, 0.0, 0.0);
        assert_eq!(paused.bloom_colors, [[0.95; 3]; 3]);
        assert_eq!(paused.grading_weight, 0.0);
        let resumed = ease.step(&to, rules, 1.0 / 120.0, 1.0 / 60.0);
        assert_eq!(resumed.bloom_colors, paused.bloom_colors);
        assert!(resumed.grading_weight > 0.0);
    }
}
