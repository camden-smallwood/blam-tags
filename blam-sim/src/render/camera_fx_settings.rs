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
const USE_DEFAULT: &str = "use default (ignore these values)";
const ENABLE: &str = "enable";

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
pub const HALO4_BRIGHTNESS_OFFSET: f32 = 7.965_784_1;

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
