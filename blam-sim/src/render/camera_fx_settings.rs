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
use blam_tags_definitions::runtime::{FlagStorage, TagFlags, TagOptionList, fold};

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

use crate::render::color_grading::{ColorGrading, grading_from_tag};
use crate::render::render_view::View;
use crate::render::render_view::{DepthConvention, mat_vec};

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
    /// Large, medium, small.
    pub bloom_colors: [Param<[f32; 3]>; 3],
    pub self_illum_preferred: Param<f32>,
    pub self_illum_scale: Param<f32>,
    /// A tag without the struct (ODST's, Reach's) says `use default` with
    /// the pass off.
    pub ssao: Param<Ssao>,
    pub grading: Param<ColorGrading>,
    pub lightshafts: Param<Lightshafts>,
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
            bloom_colors: [p([1.0; 3]); 3],
            self_illum_preferred: p(0.0),
            self_illum_scale: p(1.0),
            // `m_ssao.set(1, 0.75, 0.5, 3)`: use default | enable;
            // `m_color_grading.set_defaults(1, 0.5)`, `m_lightshafts.set_defaults(1)`:
            // use default alone (Ares `camera_fx_settings.cpp:313-315`).
            ssao: p(Ssao::filled(true)),
            grading: p(ColorGrading::OFF),
            lightshafts: p(Lightshafts::defaults(false)),
        }
    }
}

/// `choose_valid_parameter` over the levels in order (cluster, scenario,
/// default): the first whose struct does not say `use default`, else the
/// last level present (taken whatever its flag).
pub(crate) fn choose<T: Copy>(levels: &[Option<&CameraFxLayer>], get: impl Fn(&CameraFxLayer) -> Param<T>) -> Option<Param<T>> {
    let mut chosen = None;
    for layer in levels.iter().flatten() {
        let p = get(layer);
        chosen = Some(p);
        if !p.use_default {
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
    pub override_inherent_bloom: bool,
    pub forced_exposure: f32,
    pub exposure_min: f32,
    pub exposure_max: f32,
    pub inherent_bloom: f32,
    pub bloom_intensity: f32,
}

impl PaletteOverride {
    /// From the palette entry's flag bits (0 force exposure, 1 force
    /// auto-exposure, 2 override exposure bounds, 3 override inherent bloom;
    /// bit 4 is never tested) and fields.
    pub fn from_bits(bits: u32, forced_exposure: f32, bounds: (f32, f32), inherent_bloom: f32, bloom_intensity: f32) -> Self {
        Self {
            force_exposure: bits & 1 != 0,
            force_auto_exposure: bits & 2 != 0,
            override_exposure_bounds: bits & 4 != 0,
            override_inherent_bloom: bits & 8 != 0,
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
    /// What the view's area screen effects give the frame
    /// ([`ScreenFx`]); none by default.
    pub screen: ScreenFx,
}

/// What `screen_effect_sample`'s settings give a level's frame (H3-SCREENFX,
/// fx-audit G.1; Ares `render_player_view.cpp:1427-1428`,
/// `screen_postprocess.cpp:1786-1801`, `camera_fx_settings.inl:162-174`;
/// kit `final_composite_base.hlsl` `default_ps`):
///
/// - `exposure_boost` (stops): `setup_camera_fx_parameters(boost)` stores it
///   as `m_exposure_boost`, which `get_render_exposure` adds to the stops
///   (`2^(S + boost)` × the white point scale) and `postprocess_player_view`
///   adds to the bloom point's exposure. `get_illum_render_scale` does not
///   read it.
/// - `hue_saturation`: `set_hue_saturaton_and_color_filters`'
///   `ps_postprocess_hue_saturation_matrix` (rows as
///   `Gen3ScreenSettings::color_matrix` gives them, a colour on the left).
/// - `contrast`: `ps_postprocess_contrast`, `clamp(1 + gamma enhance −
///   gamma reduce, 0.01, 10)`.
///
/// The composite applies the last two between the bloom's add and the tone
/// curve. Read from Ares and the kit's HLSL; halo3.dll not read for this.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScreenFx {
    pub exposure_boost: f32,
    pub hue_saturation: [[f32; 4]; 4],
    pub contrast: f32,
}

impl Default for ScreenFx {
    /// No screen effect (`set_defaults`): no boost, the identity, contrast 1.
    fn default() -> Self {
        Self {
            exposure_boost: 0.0,
            hue_saturation: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            contrast: 1.0,
        }
    }
}

impl ScreenFx {
    /// What `settings` give the frame (Halo 3's and ODST's definitions have
    /// no `exposure deboost`, so their stops are the boost).
    pub fn from_settings(settings: &crate::effects::screen_effect::Gen3ScreenSettings) -> Self {
        Self { exposure_boost: settings.stops(), hue_saturation: settings.color_matrix(), contrast: settings.gamma() }
    }

    /// Whether the composite changes the picture by it (the default writes
    /// the composite as it was, bit for bit).
    pub fn colours(&self) -> bool {
        let none = Self::default();
        self.hue_saturation != none.hue_saturation || self.contrast != none.contrast
    }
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
            screen: ScreenFx::default(),
        }
    }
}

/// `c_camera_fx_values::update` for a still view: each parameter chosen
/// over `cluster`, `scenario` and `default` (each `None` when the level has
/// no tag), then the cluster palette entry's overrides.
pub fn camera_fx_values(
    cluster: Option<&CameraFxLayer>,
    scenario: Option<&CameraFxLayer>,
    default: Option<&CameraFxLayer>,
    palette: Option<&PaletteOverride>,
) -> CameraFxValues {
    let engine = CameraFxLayer::engine_defaults();
    let levels = [cluster, scenario, default.or(Some(&engine))];
    let pick = |get: fn(&CameraFxLayer) -> Param<f32>| choose(&levels, get).map_or(0.0, |p| p.value);
    let mut exposure = choose(&levels, |l| l.exposure).map_or(engine.exposure.value, |p| p.value);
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
        if palette.override_inherent_bloom {
            bloom_inherent = palette.inherent_bloom;
            bloom_intensity = palette.bloom_intensity;
        }
    }
    let color = |i: usize| choose(&levels, |l| l.bloom_colors[i]).map_or([1.0; 3], |p| p.value);
    CameraFxValues {
        exposure,
        exposure_sensitivity: pick(|l| l.exposure_sensitivity),
        metered: None,
        anti_bloom: pick(|l| l.anti_bloom),
        bloom_point: pick(|l| l.bloom_point),
        bloom_inherent,
        bloom_intensity,
        bloom_colors: [color(0), color(1), color(2)],
        self_illum_preferred: pick(|l| l.self_illum_preferred),
        self_illum_scale: pick(|l| l.self_illum_scale),
        // Each struct whole, by the same chooser (Ares `:749`, `:754`, `:781`).
        ssao: choose(&levels, |l| l.ssao).map_or(engine.ssao.value, |p| p.value),
        grading: choose(&levels, |l| l.grading).map_or(ColorGrading::OFF, |p| p.value),
        lightshafts: choose(&levels, |l| l.lightshafts).map_or(engine.lightshafts.value, |p| p.value),
        ssao_console: SsaoConsole::Off,
        view: None,
        screen: ScreenFx::default(),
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

    /// `m_render_exposure`: `2^(S + boost) / 1.4938016`, the boost the
    /// view's screen effects' ([`ScreenFx`]).
    pub fn render_exposure(&self) -> f32 {
        2f32.powf(self.stops() + self.screen.exposure_boost) * WHITE_POINT_SCALE
    }

    /// `m_illum_render_scale`: `2^((S − p)·s + p − S)`.
    pub fn illum_scale(&self) -> f32 {
        let s = self.stops();
        let p = self.self_illum_preferred;
        2f32.powf((s - p) * self.self_illum_scale + p - s)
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
        // `bloom_point_exposure`: the stops with the screen effects' boost.
        let a = 2f32.powf((self.stops() + self.screen.exposure_boost) * self.anti_bloom).max(1.0);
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
    let i = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
    if i <= 0.0 {
        return [0.0; 3];
    }
    let luma = (i * inherent).max(i - threshold);
    color.map(|c| c * luma / i)
}

/// The CPU twin of the composite (`final_composite_base`): `c = min(LDR +
/// bloom, 1)`, `1.5c − 0.5c³`, × 15/16. Linear in and out.
#[cfg(any(test, feature = "test-support"))]
pub fn composite(ldr: [f32; 3], bloom: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|i| {
        let c = (ldr[i].clamp(0.0, 1.0) + bloom[i]).min(1.0);
        (1.5 * c - 0.5 * c * c * c) * (15.0 / 16.0)
    })
}

/// The composite's screen colouring on the CPU, the shader's twin
/// (`default_ps`): the added colour `blend` (LDR plus bloom) through the
/// hue and saturation matrix and the contrast, before the tone curve.
#[cfg(any(test, feature = "test-support"))]
pub fn screen_colour(screen: &ScreenFx, blend: [f32; 3]) -> [f32; 3] {
    let m = screen.hue_saturation;
    let row = [blend[0], blend[1], blend[2], 1.0];
    let mut out: [f32; 3] = std::array::from_fn(|j| (0..4).map(|i| row[i] * m[i][j]).sum());
    let luminance = (out[0] + out[1] + out[2]) * 0.333;
    if luminance > 0.0 {
        let scale = luminance.powf(screen.contrast) / luminance;
        out = out.map(|c| c * scale);
    }
    out
}

/// The 11-tap binomial both blurs apply per axis (`gaussian_blur_fixed`,
/// MCC `sub_180299CB4`): (1, 10, 45, 120, 210, 252, 210, 120, 45, 10, 1)/1024.
/// The bloom now reads it as five bilinear taps ([`BloomChain`]); the tests
/// keep the full kernel.
#[cfg(any(test, feature = "test-support"))]
pub const BLUR_WEIGHTS: [f32; 11] = [1.0, 10.0, 45.0, 120.0, 210.0, 252.0, 210.0, 120.0, 45.0, 10.0, 1.0];

/// `MAX_EXPOSURE_BUFFER`: the targets the adaptation remembers.
const EXPOSURE_HISTORY: usize = 60;

/// MCC Reach's `MAX_EXPOSURE_BUFFER`: 120 (Reach Sapien
/// `calculate_new_value` `sub_140B30760` wraps at 120; the X360 build's is
/// 60).
pub const REACH_EXPOSURE_HISTORY: usize = 120;

/// `c_exposure::m_render_target_queue`'s length: the exposure surface the
/// meter reads is the one drawn three frames before (a measurement a frame
/// late or more, never a stall).
pub const EXPOSURE_QUEUE: usize = 3;

/// The game tick rate the adaptation's history counts in
/// (`game_seconds_to_ticks_real`, Ares `camera_fx_settings.cpp:502`): MCC's
/// 60 for Halo 3, ODST and Reach (`game_rules::MCC_TICK_RATE`).
const EXPOSURE_TICK_RATE: f32 = crate::game::game_rules::MCC_TICK_RATE;

/// An auto level's exposure (`c_exposure`, its update
/// `s_real_exposure_parameter::calculate_new_value`, Ares
/// `camera_fx_settings.cpp:428-480`, MCC `0x180686F50`). Each frame:
/// 1. the target is `prev + brightness − measured`, `measured` the
///    exposure surface three frames back (none yet: no offset), then
///    clamped into `[min, max]` (`MAX(t, min) < max ? MAX(t, min) : max`);
/// 2. the target joins the history;
/// 3. the exposure moves toward it, `blend = min(blend speed, |e − t| ×
///    0.05)`, only when it is below the target and below the history's
///    least over the `auto-exposure delay`, or above it and above its
///    greatest; otherwise it holds.
///
/// The exposure feeds `g_exposure` (`2^S / 1.4938`), the self-illum scale
/// and the bloom threshold's anti-bloom term through
/// [`CameraFxValues::stops`] ([`CameraFxValues::metered`]).
///
/// A still view has no frames to adapt over: `Self::settle` draws until
/// the target stops moving, the exposure an unchanging view converges to.
#[derive(Debug, Clone)]
pub struct ExposureMeter {
    /// `m_prev_exposure`.
    pub prev: f32,
    /// `m_exposure`, stops.
    pub exposure: f32,
    history: [f32; REACH_EXPOSURE_HISTORY],
    /// The entries the history wraps at: [`EXPOSURE_HISTORY`], or
    /// [`REACH_EXPOSURE_HISTORY`] ([`Self::reach`]).
    capacity: usize,
    index: usize,
    /// Measurements drawn and not yet read, oldest first.
    queue: std::collections::VecDeque<f32>,
    /// Before a view is first shown ([`Self::snap`]): measurements still to
    /// come of frames drawn before the last snap.
    snap_wait: usize,
    /// Snaps taken; the view's first frame is shown once one moved less than
    /// a hundredth of a stop, or after [`MAX_SNAPS`].
    snaps: u8,
    /// Whether the snapping has converged ([`Self::snap`]).
    pub settled: bool,
    /// What the blend speed divides by: 1 for Halo 3's and ODST's, Reach's
    /// `game_tick_rate_scalar` ([`Self::reach`]).
    blend_divisor: f32,
}

/// The snaps [`ExposureMeter::snap`] takes at most before the view shows.
const MAX_SNAPS: u8 = 8;

/// Frames a snap waits out: read-backs of frames drawn before it may still
/// be in flight (`exposure::ExposureReadback` keeps up to four).
const SNAP_WAIT: usize = 4;

impl Default for ExposureMeter {
    /// `initialize_for_new_map`'s 0 stops, an empty history and queue.
    fn default() -> Self {
        Self { prev: 0.0, exposure: 0.0, history: [0.0; REACH_EXPOSURE_HISTORY], capacity: EXPOSURE_HISTORY, index: 0, queue: std::collections::VecDeque::new(), snap_wait: 0, snaps: 0, settled: false, blend_divisor: 1.0 }
    }
}

/// The clamp `calculate_new_value` takes (`min` first, then `max`).
fn exposure_clamp(target: f32, min: f32, max: f32) -> f32 {
    let t = target.max(min);
    if t < max { t } else { max }
}

/// The auto target from the exposure `prev` a frame was drawn at and its
/// exposure surface `measured`: `prev + brightness − measured`, clamped.
pub fn exposure_target(exposure: &Exposure, prev: f32, measured: Option<f32>) -> f32 {
    exposure_clamp(prev + exposure.brightness - measured.unwrap_or(0.0), exposure.min, exposure.max)
}

impl ExposureMeter {
    /// MCC Reach's meter (`sub_140B30760`): the same rule over a 120-entry
    /// history. Its search counts game ticks, as Halo 3's does, and its
    /// blend speed divides by `game_tick_rate_scalar` (`ticks / 30`), 2 at
    /// MCC's 60 (`game_rules::MCC_TICK_RATE`; Reach `sub_18005CC0C`).
    pub fn reach() -> Self {
        let blend_divisor = crate::game::game_rules::game_tick_rate_scalar(EXPOSURE_TICK_RATE);
        Self { capacity: REACH_EXPOSURE_HISTORY, blend_divisor, ..Self::default() }
    }

    /// The exposure surface just drawn (`update_sampled_exposure`): queued
    /// until [`EXPOSURE_QUEUE`] are in flight.
    pub fn sampled(&mut self, measured: f32) {
        self.queue.push_back(measured);
        if self.queue.len() > EXPOSURE_QUEUE {
            self.queue.pop_front();
        }
    }

    /// One frame's update for `exposure` (an auto level's; the caller keeps
    /// a fixed level at its target): the measurement read is the oldest of
    /// a full queue (`get_next_exposure_surface`), none before.
    pub fn update(&mut self, exposure: &Exposure) {
        let measured = if self.queue.len() == EXPOSURE_QUEUE { self.queue.front().copied() } else { None };
        let target = exposure_target(exposure, self.prev, measured);
        self.prev = self.exposure;
        self.history[self.index] = target;
        let capacity = self.capacity;
        self.index = (self.index + 1) % capacity;
        let search = ((exposure.delay * EXPOSURE_TICK_RATE) as usize).clamp(1, capacity);
        let recent = (0..search).map(|k| self.history[(self.index + capacity - 1 - k) % capacity]);
        let (least, most) = recent.fold((f32::MAX, f32::MIN), |(lo, hi), t| (lo.min(t), hi.max(t)));
        let e = self.exposure;
        if (e < target && e < least) || (e > target && e > most) {
            let blend = (exposure.blend_speed / self.blend_divisor).min((e - target).abs() * 0.05);
            self.exposure = (1.0 - blend) * e + blend * target;
        }
    }

    /// The surfaces read back since the last call (`measured`, oldest
    /// first), each in its turn: it joins the queue, then the meter takes
    /// one update, as the game updates once a frame with that frame's
    /// surface (`get_next_exposure_surface`). None read back: no update
    /// (POP-IN). One update a drawn frame instead reused the queue's oldest
    /// surface while read-backs lagged, and skipped surfaces when several
    /// landed at once, so the meter's steps followed the GPU's timing.
    pub fn step(&mut self, exposure: &Exposure, measured: &[f32]) {
        for &m in measured {
            self.sampled(m);
            self.update(exposure);
        }
    }

    /// A view not yet shown (FIRST-FRAME: a still camera's first shown
    /// frame holds the converged exposure, not a ramp up from 0): what
    /// `Self::settle` does for a still, over live read-backs. Each
    /// measurement of a frame drawn at the meter's exposure `e` sets `e` to
    /// its target (`e + brightness − measured`, clamped), the fixed point
    /// `calculate_new_value` converges to, then waits out the frames still
    /// in flight; it has settled once a snap moves under a hundredth of a
    /// stop, or after [`MAX_SNAPS`]. The history is filled with it, so the
    /// game's adaptation continues from there once the view shows.
    pub fn snap(&mut self, exposure: &Exposure, measured: &[f32]) {
        for &m in measured {
            if self.settled {
                break;
            }
            if self.snap_wait > 0 {
                self.snap_wait -= 1;
                continue;
            }
            let target = exposure_target(exposure, self.exposure, Some(m));
            let moved = (target - self.exposure).abs();
            self.exposure = target;
            self.prev = target;
            self.history = [target; REACH_EXPOSURE_HISTORY];
            self.queue.clear();
            self.snaps += 1;
            self.snap_wait = SNAP_WAIT;
            self.settled = moved < 0.01 || self.snaps >= MAX_SNAPS;
        }
    }

    /// The exposure a still view settles at: from the meter's exposure,
    /// `measure(e)` the exposure surface of the view drawn at `e`; the
    /// target recomputed from each measurement until it moves less than a
    /// hundredth of a stop (at most eight draws). The meter is left there,
    /// its history and queue filled with it, so a live view continues from
    /// the settled exposure.
    #[cfg(any(test, feature = "test-support"))]
    pub fn settle(&mut self, exposure: &Exposure, mut measure: impl FnMut(f32) -> Option<f32>) -> f32 {
        let mut e = self.exposure;
        for _ in 0..8 {
            let Some(measured) = measure(e) else { break };
            let target = exposure_target(exposure, e, Some(measured));
            let moved = (target - e).abs();
            e = target;
            if moved < 0.01 {
                break;
            }
        }
        self.prev = e;
        self.exposure = e;
        self.history = [e; REACH_EXPOSURE_HISTORY];
        self.queue.clear();
        e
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
    let near = match view.depth {
        DepthConvention::Direct if view.projection[3][2] > 0.0 => view.projection[3][2],
        _ => 0.05,
    };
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
    let lum = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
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
            fov_y: 1.2,
            speed: 1.0,
        };
        camera.view([640, 360])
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
        let v = camera_fx_values(None, Some(&guardian), Some(&layer(0.0, false, -6.0, 6.0)), None);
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
        let v = camera_fx_values(Some(&cluster), Some(&scenario), Some(&default), None);
        assert_eq!(v.exposure.stops, 5.0, "the cluster's exposure does not say use default");
        assert_eq!(v.bloom_point, 2.0, "the cluster's bloom point does");
        // Everything saying use default: the default level's value stands.
        scenario.bloom_point.use_default = true;
        let v = camera_fx_values(Some(&cluster), Some(&scenario), Some(&default), None);
        assert_eq!(v.bloom_point, 1.2);
    }

    /// Palette bit 0 forces a fixed exposure; bit 1, applied after, turns
    /// auto back on with the forced value as brightness; bit 3 replaces
    /// inherent bloom and bloom intensity (jungle's `underwater`, C.5.2).
    #[test]
    fn palette_overrides_apply_in_the_engine_order() {
        let base = layer(0.0, true, 0.5, 3.3);
        let underwater = PaletteOverride::from_bits(0x09, -10.0, (0.0, 0.0), 1.5, 0.0);
        let v = camera_fx_values(None, Some(&base), None, Some(&underwater));
        assert!(!v.exposure.auto);
        assert_eq!(v.exposure.stops, -10.0);
        assert_eq!((v.bloom_inherent, v.bloom_intensity), (1.5, 0.0));
        // Bounds not overridden: the still view clamps the forced −10 to 0.5.
        assert_eq!(v.stops(), 0.5);
        let both = PaletteOverride::from_bits(0x03, -2.0, (0.0, 0.0), 0.0, 0.0);
        let v = camera_fx_values(None, Some(&base), None, Some(&both));
        assert!(v.exposure.auto, "bit 1 wins over bit 0");
        assert_eq!(v.exposure.brightness, -2.0);
    }

    #[test]
    fn the_threshold_keeps_hue_and_the_composite_follows_the_curve() {
        let c = bloom_threshold([2.0, 1.0, 0.5], 0.8, 0.2);
        let i = 0.299 * 2.0 + 0.587 + 0.114 * 0.5;
        let expect = (i - 0.8) / i;
        assert!((c[0] / 2.0 - expect).abs() < 1e-6 && (c[2] / 0.5 - expect).abs() < 1e-6);
        // Dim colour: the inherent share.
        let dim = bloom_threshold([0.1, 0.1, 0.1], 0.8, 0.2);
        assert!((dim[0] - 0.02).abs() < 1e-6);
        // White saturates at 15/16 (the identity LUT), half is 1.5·0.5 − 0.5·0.125.
        assert!((composite([1.0; 3], [0.0; 3])[0] - 15.0 / 16.0).abs() < 1e-6);
        assert!((composite([0.5; 3], [0.0; 3])[0] - (0.75 - 0.0625) * 15.0 / 16.0).abs() < 1e-6);
        assert!((BLUR_WEIGHTS.iter().sum::<f32>() - 1024.0).abs() < 1e-3);
    }

    /// H3-SCREENFX: a screen effect's boost raises the render exposure and
    /// the bloom point's exposure by its stops, never the illum scale
    /// (`get_illum_render_scale`); the control: no screen effect leaves the
    /// values as they were.
    #[test]
    fn a_screen_boost_raises_the_render_exposure_not_the_illum_scale() {
        let base = CameraFxValues { anti_bloom: 0.5, exposure: Exposure { stops: 2.0, ..CameraFxValues::default().exposure }, ..CameraFxValues::default() };
        let boosted = CameraFxValues { screen: ScreenFx { exposure_boost: 3.0, ..ScreenFx::default() }, ..base };
        assert!((boosted.render_exposure() / base.render_exposure() - 8.0).abs() < 1e-4);
        assert_eq!(boosted.illum_scale(), base.illum_scale());
        assert_eq!(boosted.stops(), base.stops(), "the held stops are the level's");
        let expected = 2f32.powf((2.0 + 3.0) * 0.5) * WHITE_POINT_SCALE * base.bloom_point;
        assert!((boosted.bloom_threshold() - expected).abs() < 1e-4);
        assert!((boosted.g_alt_exposure()[1] / base.g_alt_exposure()[1] - 8.0).abs() < 1e-4);
        assert_eq!(CameraFxValues { screen: ScreenFx::default(), ..base }, base);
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

    /// The auto target (`calculate_new_value`): `prev + brightness −
    /// measured`, clamped min first then max. Construct's numbers: 0.045
    /// brightness (−4.474 stops), bounds −0.5…1.
    #[test]
    fn the_auto_target_is_the_games_formula() {
        let construct = Exposure { auto: true, stops: 0.0, min: -0.5, max: 1.0, brightness: 0.045f32.log2(), blend_speed: 0.02, delay: 1.0 / 30.0 };
        // A surface of −4.0 at 0 stops: −0.474.
        assert!((exposure_target(&construct, 0.0, Some(-4.0)) - (0.045f32.log2() + 4.0)).abs() < 1e-6);
        // Brighter surfaces clamp at the minimum, dimmer at the maximum.
        assert_eq!(exposure_target(&construct, 0.0, Some(0.0)), -0.5);
        assert_eq!(exposure_target(&construct, 0.0, Some(-9.0)), 1.0);
        // No surface yet: no offset, `prev + brightness`.
        assert_eq!(exposure_target(&construct, 0.0, None), -0.5);
        // min above max: the max wins (`MAX(t, min) < max ? … : max`).
        let inverted = Exposure { min: 2.0, max: 1.0, ..construct };
        assert_eq!(exposure_target(&inverted, 0.0, Some(-6.0)), 1.0);
    }

    /// Settling a still: with a surface that follows the exposure (the
    /// scene's intensity scales by `2^e`, so its log2 by `e`), a bright
    /// scene settles darker than a dim one, each at `brightness − (surface
    /// at 0 stops)` clamped, and the view's stops follow the metered value.
    /// The control: a fixed level ignores a metered value.
    #[test]
    fn a_bright_scene_settles_darker_than_a_dim_one() {
        let auto = Exposure { auto: true, stops: 0.0, min: -3.0, max: 3.0, brightness: 0.045f32.log2(), blend_speed: 0.02, delay: 1.0 / 30.0 };
        let settle = |at_zero: f32| ExposureMeter::default().settle(&auto, |e| Some(at_zero + e));
        let (bright, dim) = (settle(-3.0), settle(-6.0));
        assert!((bright - (0.045f32.log2() + 3.0)).abs() < 1e-4, "{bright}");
        assert!((dim - (0.045f32.log2() + 6.0)).abs() < 1e-4, "{dim}");
        assert!(bright < dim);
        let values = CameraFxValues { exposure: auto, metered: Some(bright), ..CameraFxValues::default() };
        assert_eq!(values.stops(), bright);
        assert_eq!(CameraFxValues { metered: None, ..values }.stops(), 0.0, "unmetered: the starting target");
        let fixed = CameraFxValues { exposure: Exposure { auto: false, ..auto }, metered: Some(bright), ..CameraFxValues::default() };
        assert_eq!(fixed.stops(), 0.0, "the control: a fixed level holds its target");
    }

    /// A live view's adaptation: the target from the surface three frames
    /// back; each frame the exposure moves `min(blend speed, |e − t| ×
    /// 0.05)` of the way, never past it, and reaches it in the limit.
    #[test]
    fn the_live_meter_reads_three_frames_back_and_blends() {
        // A delay of one tick at MCC's 60 searches the newest target alone
        // (1/30 would search two, the empty history's 0 among them).
        let auto = Exposure { auto: true, stops: 0.0, min: -3.0, max: 3.0, brightness: -4.0, blend_speed: 0.02, delay: 1.0 / 60.0 };
        let mut meter = ExposureMeter::default();
        // No surface for the first frames: `prev + brightness` clamped (−3).
        meter.update(&auto);
        let first = meter.exposure;
        assert!(first < 0.0 && first > -0.1, "one blended step toward −3 ({first})");
        let blend = (0.0f32 - -3.0).abs() * 0.05;
        assert!((first - (-3.0 * blend.min(0.02))).abs() < 1e-6);
        // Surfaces arrive; the one read is three frames back.
        let mut meter = ExposureMeter::default();
        for m in [-6.0, -5.0, -4.0] {
            meter.sampled(m);
        }
        meter.update(&auto);
        // Target from −6: 0 + (−4) − (−6) = 2.
        assert!(meter.exposure > 0.0, "toward +2 ({})", meter.exposure);
        let mut meter = ExposureMeter::default();
        for _ in 0..4000 {
            meter.sampled(meter.exposure - 5.0);
            meter.update(&auto);
        }
        assert!((meter.exposure - 1.0).abs() < 0.05, "converges to brightness − (surface − e) = 1 ({})", meter.exposure);
    }
}
