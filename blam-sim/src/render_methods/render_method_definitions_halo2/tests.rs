//! Pure tests of Halo 2's pass descriptions: the parameter lookup, the
//! blends, the frame textures a pass may need, the externs' defaults and the
//! pass options by name.

use super::passes::*;
use super::{ChannelMask, ComponentMask, Dx9ParameterValue, Dx9Pass, Dx9PassTexture, ParameterKind, RegisterBank};
use crate::render::render_blend_dx9::Dx9BlendFactor;
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_state_dx9::Dx9Depth;

#[test]
fn object_env_brightness_is_the_luminance_of_the_lighting() {
    let [brightness, ..] = extern_value("LIGHTMAP object env brightness", 1.0);
    assert!((brightness - 0.554).abs() < 0.001, "{brightness}");
}

fn level(entries: &[(&str, &str, &str, f32)]) -> Parameters {
    entries
        .iter()
        .map(|(name, kind, bitmap, value)| {
            (
                (*name).to_owned(),
                ParameterLevel {
                    animations: Vec::new(),
                    kind: ParameterKind::named(kind),
                    bitmap: (*bitmap).to_owned(),
                    value: *value,
                    color: [*value; 3],
                },
            )
        })
        .collect()
}

#[test]
fn the_shader_wins_then_the_template_then_the_pass() {
    let shader = level(&[("a", "value", "", 1.0)]);
    let template = level(&[("a", "value", "", 2.0), ("b", "value", "", 2.0)]);
    let pass = level(&[
        ("a", "value", "", 3.0),
        ("b", "value", "", 3.0),
        ("c", "value", "", 3.0),
    ]);
    let levels = [&shader, &template, &pass];
    for (name, expected) in [("a", 1.0), ("b", 2.0), ("c", 3.0)] {
        assert_eq!(
            resolve_parameter(levels, name, Some(ParameterKind::Value)),
            Dx9ParameterValue::Value(expected)
        );
    }
    assert_eq!(
        resolve_parameter(levels, "d", Some(ParameterKind::Value)),
        Dx9ParameterValue::Missing
    );
}

#[test]
fn a_bitmap_with_no_tag_falls_through_and_kinds_do_not_cross() {
    let shader = level(&[("map", "bitmap", "", 0.0)]);
    let template = level(&[("map", "value", "", 5.0)]);
    let pass = level(&[("map", "bitmap", "default", 0.0)]);
    let levels = [&shader, &template, &pass];
    assert_eq!(
        resolve_parameter(levels, "map", Some(ParameterKind::Bitmap)),
        Dx9ParameterValue::Bitmap("default".to_owned())
    );
}

#[test]
fn named_blends_match_the_games_tables() {
    use Dx9BlendFactor::*;
    assert_eq!(named_blend("add"), Some((One, One)));
    assert_eq!(named_blend("multiply"), Some((DstColor, Zero)));
    assert_eq!(named_blend("add src times dstalpha"), Some((DstAlpha, One)));
    assert_eq!(named_blend("add src times srcalpha"), Some((SrcAlpha, One)));
    assert_eq!(
        named_blend("add dst times srcalpha inverse"),
        Some((One, OneMinusSrcAlpha))
    );
    assert_eq!(
        named_blend("alpha blend"),
        Some((SrcAlpha, OneMinusSrcAlpha))
    );
    assert_eq!(named_blend("disabled"), None);
    assert_eq!(blend_equation("logic-op"), None);
}

#[test]
fn frame_textures_other_than_normalization_are_refused() {
    let pass = |name: &str| Dx9Pass {
        implementation: 3,
        textures: vec![Dx9PassTexture {
            parameter: String::new(),
            mode: String::new(),
            value: Dx9ParameterValue::Extern(name.to_owned()),
            address: None,
        }],
        ..Default::default()
    };
    assert!(h2_pass_needs_frame_texture(&pass(TEXACCUM_TARGET), false));
    assert!(!h2_pass_needs_frame_texture(&pass(TEXACCUM_TARGET), true));
    assert!(h2_pass_needs_frame_texture(
        &pass("GLOBAL something unsupplied"),
        true
    ));
    // A camera feed draws as a dark screen rather than costing the material.
    assert!(!h2_pass_needs_frame_texture(
        &pass("GLOBAL texture camera"),
        false
    ));
    assert!(!h2_pass_needs_frame_texture(
        &pass("FIRST-PERSON scope"),
        false
    ));
    assert!(!h2_pass_needs_frame_texture(
        &pass(VECTOR_NORMALIZATION),
        false
    ));
    // What the draw binds the frame copy for, a pass may read.
    assert!(!h2_pass_needs_frame_texture(
        &pass("GLOBAL water refraction"),
        false
    ));
    assert!(!h2_pass_needs_frame_texture(&pass("GLOBAL active camo"), false));
}

#[test]
fn the_lights_choose_between_the_game_s_two_lightmap_paths() {
    assert_eq!(Dx9Layer::Lightmap.implementation(), 3);
    assert_eq!(Dx9Layer::ObjectLightmap.implementation(), 2);
    assert_eq!(
        Dx9Layer::ObjectLightmap.tag_name(),
        Dx9Layer::Lightmap.tag_name()
    );
}

#[test]
fn the_source_file_follows_the_pass_path() {
    let pass = Dx9Pass {
        path: "shaders\\shader_passes\\transparent\\lit".to_owned(),
        implementation: 0,
        vertex_shader: String::new(),
        blend: None,
        depth: Dx9Depth {
            compare: None,
            write: false,
        },
        depth_bias: Default::default(),
        cull: Default::default(),
        channels: ChannelMask::All,
        custom_channels: None,
        alpha_test: None,
        textures: Vec::new(),
        parameters: Vec::new(),
        vertex_constants: Vec::new(),
        animations: Default::default(),
    };
    assert_eq!(
        pass.pixel_shader_file(),
        "shaders_shader_passes_transparent_lit_0.psh"
    );
}

/// WP15-07: a pass's option names are decoded once, by name: every
/// `component mask` option lands on the mask its tiling and registers read,
/// and the banks, channels and parameter types likewise.
#[test]
fn pass_options_decode_by_name() {
    let masks = [
        ("x (value)", ComponentMask::X),
        ("w (value)", ComponentMask::W),
        ("xyz/rgb (color)", ComponentMask::Rgb),
        ("x (uniform scale)", ComponentMask::Other),
        ("xy (2D scale)", ComponentMask::ScaleXy),
        ("zw (2D scale)", ComponentMask::ScaleZw),
        ("xy (2D translation)", ComponentMask::Other),
        ("xyzw (2D simple xform)", ComponentMask::SimpleXform),
        ("xyw row1 (2D affine xform)", ComponentMask::Row1),
        ("xyw row2 (2D affine xform)", ComponentMask::Row2),
        ("xyz (3D scale)", ComponentMask::Other),
        ("xyzw row1 (3D affine xform)", ComponentMask::Row1),
        ("xyzw row2 (3D affine xform)", ComponentMask::Row2),
        ("xyzw row3 (3D affine xform)", ComponentMask::Row3),
    ];
    // Each is read as the editors show it (`read_enum_option`), so each
    // stored name goes through that first.
    let shown = |stored: &str| blam_tags::tag_files::tag_field_names::option_display_name(stored).into_owned();
    for (name, mask) in masks {
        assert_eq!(ComponentMask::named(&shown(name)), mask, "{name}");
    }
    assert_eq!(ComponentMask::Z.value_channel(), Some(2));
    assert_eq!(ComponentMask::Rgb.value_channel(), None);
    // The banks' stored names end in a range, which the shown name drops.
    assert_eq!(RegisterBank::named(&shown("Vn [0,15]")), RegisterBank::Vn);
    assert_eq!(RegisterBank::named(&shown("Cn [0,12]")), RegisterBank::Cn);
    assert_eq!(ChannelMask::named(&shown("alpha only")), ChannelMask::AlphaOnly);
    assert_eq!(ChannelMask::named(&shown("custom")), ChannelMask::Custom);
    assert_eq!(ChannelMask::named(&shown("all")), ChannelMask::All);
    assert_eq!(ParameterKind::named(&shown("color")), Some(ParameterKind::Color));
    assert_eq!(ParameterKind::named(&shown("switch")), Some(ParameterKind::Switch));
    assert_eq!(ParameterKind::named(""), None);
}
