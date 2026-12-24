//! Pure tests of Halo 2's shader forms: the parameter lookup, which
//! animations a template takes, the blends, the faces, the frame textures a
//! pass may need and the pass options by name.

use super::passes::*;
use super::{ChannelMask, ComponentMask, Dx9ParameterValue, Dx9Pass, Dx9PassTexture, H2TemplateParameter, ParameterKind, RegisterBank};
use crate::render::render_blend_dx9::Dx9BlendFactor;
use crate::render::render_layers_dx9::Dx9Layer;
use crate::render_methods::render_state_dx9::Dx9Cull;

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
    for (name, expected) in [("a", 1.0), ("b", 2.0), ("c", 3.0)] {
        assert_eq!(
            resolve_parameter(&shader, &template, &pass, name, Some(ParameterKind::Value)),
            Dx9ParameterValue::Value(expected)
        );
    }
    assert_eq!(
        resolve_parameter(&shader, &template, &pass, "d", Some(ParameterKind::Value)),
        Dx9ParameterValue::Missing
    );
}

/// 0x83CF80: a shader that has the map and leaves it empty draws the default
/// picture; only a template's empty default is left to the pass. A level of
/// another kind does not answer.
#[test]
fn an_empty_map_is_the_shaders_word_and_kinds_do_not_cross() {
    let none = Parameters::new();
    let empty = level(&[("map", "bitmap", "", 0.0)]);
    let named = level(&[("map", "bitmap", "default", 0.0)]);
    let other = level(&[("map", "value", "", 5.0)]);
    let resolve = |shader: &Parameters, template: &Parameters| resolve_parameter(shader, template, &named, "map", Some(ParameterKind::Bitmap));
    assert_eq!(resolve(&empty, &named), Dx9ParameterValue::Missing);
    let from_pass = Dx9ParameterValue::Bitmap("default".to_owned());
    assert_eq!(resolve(&none, &empty), from_pass);
    assert_eq!(resolve(&other, &other), from_pass);
}

/// The two functions a property must pass: 0x831990 for `animated`, the kind
/// and the depth of the map, 0x837BF0 for a bitmap's own flags.
#[test]
fn a_template_parameter_takes_the_animations_it_is_flagged_for() {
    let parameter = |kind, flags, bitmap_type: &str, animation_flags| H2TemplateParameter {
        name: "parameter".into(),
        explanation: "".into(),
        kind: Some(kind),
        flags,
        default_bitmap: None,
        default_value: 0.0,
        default_color: [0.0; 3],
        bitmap_type: bitmap_type.into(),
        animation_flags,
        bitmap_scale: 0.0,
    };
    const ANIMATED: u16 = 1;
    let value = parameter(ParameterKind::Value, ANIMATED, "2D", 0);
    assert!(value.takes_animation("value") && !value.takes_animation("color"));
    let color = parameter(ParameterKind::Color, ANIMATED, "2D", 0);
    assert!(color.takes_animation("color") && !color.takes_animation("value"));
    // Warlock's base lights: a color on a parameter nobody flagged.
    assert!(!parameter(ParameterKind::Color, 0, "2D", 0).takes_animation("color"));

    const ALL: u16 = 0b1_1111;
    let flat = parameter(ParameterKind::Bitmap, ANIMATED, "2D", ALL);
    let volume = parameter(ParameterKind::Bitmap, ANIMATED, "3D", ALL);
    for property in ["bitmap scale uniform", "bitmap scale x", "bitmap translation y", "bitmap rotation angle", "bitmap index"] {
        assert!(flat.takes_animation(property) && volume.takes_animation(property), "{property}");
        assert!(!parameter(ParameterKind::Bitmap, 0, "2D", ALL).takes_animation(property), "{property}");
        assert!(!parameter(ParameterKind::Bitmap, ANIMATED, "2D", 0).takes_animation(property), "{property}");
    }
    for property in ["bitmap scale z", "bitmap translation z"] {
        assert!(!flat.takes_animation(property) && volume.takes_animation(property), "{property}");
        // A particle's postprocess (0x6C6000) skips 0x831990: only 0x837BF0
        // stands between its 2D map and a volume's property.
        assert!(flat.takes_animation_after(property, false), "{property}");
    }
    assert!(!volume.takes_animation("bitmap rotation axis x") && !volume.takes_animation("value"));
    // Without the load step the compiler still wants `animated`, and a
    // bitmap's own flags; a value or a color takes any property (0x837C84).
    assert!(!flat.takes_animation_after("bitmap rotation axis x", false));
    assert!(!parameter(ParameterKind::Color, 0, "2D", 0).takes_animation_after("color", false));
    assert!(color.takes_animation_after("value", false) && value.takes_animation_after("bitmap translation x", false));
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
            anisotropy: 1,
            sampler: None,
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
fn the_lightmap_layers_are_the_lightmap_passs_implementations() {
    assert_eq!(Dx9Layer::LightmapPerPixel.implementation(), 0);
    assert_eq!(Dx9Layer::LightmapPerVertex.implementation(), 1);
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
        ..Dx9Pass::default()
    };
    assert_eq!(
        pass.pixel_shader_file(),
        "shaders_shader_passes_transparent_lit_0.psh"
    );
}

/// `none` draws both sides and `CCW` the side `CW` culls; an empty block is
/// the compiler's `CW`.
#[test]
fn the_cull_state_picks_the_faces() {
    assert_eq!(cull_from_mode(Some("none")), Dx9Cull::None);
    assert_eq!(cull_from_mode(Some("CCW")), Dx9Cull::Front);
    assert_eq!(cull_from_mode(Some("CW")), Dx9Cull::Frame);
    assert_eq!(cull_from_mode(None), Dx9Cull::Frame);
}

/// A pass's option names are decoded once, by name: every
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

fn halo2_pass(path: &str) -> Option<std::sync::Arc<H2ShaderPass>> {
    let kit = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo2)?;
    Some(kit.tags().runtime::<H2ShaderPass>((b"spas", path), &()).unwrap_or_else(|error| panic!("{path}: {error}")))
}

/// The kit's `z_prepass` writes depth alone: its channels are `custom` and
/// its `channel state` sets none, and its pixel shader is solid white, which
/// would show through whatever is translucent over it.
#[test]
fn a_depth_prepass_writes_no_color() {
    let Some(pass) = halo2_pass(r"shaders\shader_passes\z_prepass\z_prepass") else { return };
    let implementation = pass.implementations.first().expect("an implementation");
    assert_eq!(implementation.channels, ChannelMask::Custom);
    assert_eq!(implementation.custom_channels, Some([false; 4]));
}

/// The kit's passes by their `cull state` (`cull_from_mode`): a lightmap
/// pass with an empty block culls as the frame, the decorator's lightmap and
/// `water_static` draw both sides, and `shadow_generate`'s implementations
/// 1, 2 and 3 are CW, CCW, CW.
#[test]
fn kit_passes_carry_their_cull_state() {
    for (path, implementation, expected) in [
        (r"shaders\shader_passes\lightmap\lightmap_tex_detail", 0, Dx9Cull::Frame),
        (r"shaders\shader_passes\lightmap\decorator", 0, Dx9Cull::None),
        (r"shaders\shader_passes\water\water_static", 0, Dx9Cull::None),
        (r"shaders\shader_passes\shadow\shadow_generate", 1, Dx9Cull::Frame),
        (r"shaders\shader_passes\shadow\shadow_generate", 2, Dx9Cull::Front),
        (r"shaders\shader_passes\shadow\shadow_generate", 3, Dx9Cull::Frame),
    ] {
        let Some(pass) = halo2_pass(path) else { return };
        let read = pass.implementations.get(implementation).unwrap_or_else(|| panic!("{path} has no implementation {implementation}")).cull;
        assert_eq!(read, expected, "{path} implementation {implementation}");
    }
}
