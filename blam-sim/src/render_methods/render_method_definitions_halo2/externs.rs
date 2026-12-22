//! The values the engine gives a Halo 2 pass when it draws: the options of a
//! pass parameter's `source extern` that are numbers or colors. One table for
//! level, object, light pass and HUD (Sapien 0xA815B0, which asks 0xAB0950
//! for a number and 0xAAFE60 for a color; the rows follow the sampler table at
//! 0xD8E5E0). Which register a value goes to is the renderer's.

use super::H2ShaderLighting;
use super::passes::ACTIVE_CAMO_AMOUNT;
use crate::render::render_objects_static_lighting_halo2::Halo2RenderLighting;
use crate::render::render_view::{View, view_frame_of};
use crate::scenario::scenario_fog_halo2::Halo2RenderFog;
use blam_tags::math::color_math::luma_601;

/// What an extern asks for. The options that name a texture are not here:
/// they stay a stage's source. Nor are the options nothing answers, which read
/// (0, 0, 0, 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2Extern {
    /// The world-space camera basis (`GLOBAL eye ... vector`).
    EyeForward,
    EyeRight,
    EyeUp,
    /// `LIGHTMAP object direct vector` and the three after it: the light
    /// record as it is.
    DirectVector,
    DirectColor,
    IndirectVector,
    IndirectColor,
    /// `LIGHTMAP object ambient color`: with the shader's `lightmap ambient
    /// bias`.
    AmbientColor,
    /// `LIGHTMAP object specular color`: the direct color with the shader's
    /// `lightmap specular brightness`.
    SpecularColor,
    /// `LIGHTMAP object specular color times one half`.
    HalfSpecularColor,
    /// `LIGHTMAP object ambient factor`: always 0.
    AmbientFactor,
    /// `SHADER lightmap specular brightness`.
    SpecularBrightness,
    /// `GLOBAL lightmap shadow darkening`: always 1.
    ShadowDarkening,
    /// `LIGHTMAP object env brightness`.
    EnvironmentBrightness,
    /// `OBJECT change color primary` (0) to `quaternary` (3).
    ChangeColor(u8),
    /// `LIGHT diffuse color`, `LIGHT specular color`.
    LightColor { specular: bool },
    /// `LIGHT shadow fade`, supplied by the shadow draw.
    LightShadowFade,
    /// `OBJECT active camo amount`.
    CamouflageAmount,
    /// `OBJECT active camo RGB`: the amount in each color channel.
    CamouflageColor,
    /// The options that begin with `FOG`, but for the two of the patchy fog's
    /// plane.
    Fog(H2FogExtern),
    /// `HUD global fade`.
    HudFade,
    /// `HUD custom color 1` (0) to `4` (3).
    HudColor(u8),
}

/// The 21 fog options (places 56 to 76). Those that begin with `OLD_FOG` are
/// others, which nothing answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2FogExtern {
    /// `... color`; `... color adj` is the color times the layer's density.
    Color { layer: H2FogLayer, times_density: bool },
    /// `... max density`, for the sky `sky density`.
    Density(H2FogLayer),
    Blend { which: H2FogBlend, form: H2BlendForm },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2FogLayer {
    Atmospheric,
    Secondary,
    /// The sky's fog, whose density is its alpha.
    Sky,
    Planar,
}

/// How two layers of fog meet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2FogBlend {
    AtmosphericPlanar,
    AtmosphericSecondary,
    /// `planar eye density`: the planar fog on both sides.
    PlanarEyeDensity,
}

/// The three forms an option gives a blend `b` in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H2BlendForm {
    /// `b`.
    Plain,
    /// `adj`: `b` times the first layer's density.
    Adjusted,
    /// `adj inv`: `1 - b` times the second layer's.
    AdjustedInverse,
}

impl H2Extern {
    /// The value the option `option` asks for, by the name the editors show.
    /// `None` for one that names a texture and for one nothing answers. Asked
    /// once, when a material is built.
    pub fn named(option: &str) -> Option<Self> {
        Some(match option {
            "GLOBAL eye forward vector (Z)" => Self::EyeForward,
            "GLOBAL eye right vector (X)" => Self::EyeRight,
            "GLOBAL eye up vector (Y)" => Self::EyeUp,
            "OBJECT change color primary" => Self::ChangeColor(0),
            "OBJECT change color secondary" => Self::ChangeColor(1),
            "OBJECT change color tertiary" => Self::ChangeColor(2),
            "OBJECT change color quaternary" => Self::ChangeColor(3),
            ACTIVE_CAMO_AMOUNT => Self::CamouflageAmount,
            "OBJECT active camo RGB" => Self::CamouflageColor,
            "LIGHT diffuse color" => Self::LightColor { specular: false },
            "LIGHT specular color" => Self::LightColor { specular: true },
            "LIGHT shadow fade" => Self::LightShadowFade,
            "LIGHTMAP object ambient factor" => Self::AmbientFactor,
            "LIGHTMAP object direct vector" => Self::DirectVector,
            "LIGHTMAP object direct color" => Self::DirectColor,
            "LIGHTMAP object indirect vector" => Self::IndirectVector,
            "LIGHTMAP object indirect color" => Self::IndirectColor,
            "LIGHTMAP object ambient color" => Self::AmbientColor,
            "LIGHTMAP object specular color" => Self::SpecularColor,
            "LIGHTMAP object specular color times one half" => Self::HalfSpecularColor,
            "LIGHTMAP object env brightness" => Self::EnvironmentBrightness,
            "SHADER lightmap specular brightness" => Self::SpecularBrightness,
            "GLOBAL lightmap shadow darkening" => Self::ShadowDarkening,
            "HUD custom color 1" => Self::HudColor(0),
            "HUD custom color 2" => Self::HudColor(1),
            "HUD custom color 3" => Self::HudColor(2),
            "HUD custom color 4" => Self::HudColor(3),
            "HUD global fade" => Self::HudFade,
            _ => Self::Fog(H2FogExtern::named(option)?),
        })
    }

    /// The kit's pixel shaders expand the eye axes with `2 * rgb - 1`.
    /// Sapien 0xA7FA80 packs these signed pixel constants before upload.
    /// Vertex constants take the unencoded vectors.
    pub fn encode_pixel(self, value: [f32; 4]) -> [f32; 4] {
        if matches!(self, Self::EyeForward | Self::EyeRight | Self::EyeUp) {
            value.map(|channel| (channel * 0.5 + 0.5).clamp(0.0, 1.0))
        } else {
            value
        }
    }
}

impl H2FogExtern {
    fn named(option: &str) -> Option<Self> {
        use H2BlendForm::{Adjusted, AdjustedInverse, Plain};
        use H2FogBlend::{AtmosphericPlanar, AtmosphericSecondary, PlanarEyeDensity};
        use H2FogLayer::{Atmospheric, Planar, Secondary, Sky};
        let color = |layer, times_density| Self::Color { layer, times_density };
        let blend = |which, form| Self::Blend { which, form };
        Some(match option {
            "FOG atmospheric max density" => Self::Density(Atmospheric),
            "FOG atmospheric color" => color(Atmospheric, false),
            "FOG atmospheric color adj" => color(Atmospheric, true),
            "FOG atmospheric-planar blend" => blend(AtmosphericPlanar, Plain),
            "FOG atmospheric-planar blend adj" => blend(AtmosphericPlanar, Adjusted),
            "FOG atmospheric-planar blend adj inv" => blend(AtmosphericPlanar, AdjustedInverse),
            "FOG secondary max density" => Self::Density(Secondary),
            "FOG secondary color" => color(Secondary, false),
            "FOG secondary color adj" => color(Secondary, true),
            "FOG atmospheric-secondary blend" => blend(AtmosphericSecondary, Plain),
            "FOG atmospheric-secondary blend adj" => blend(AtmosphericSecondary, Adjusted),
            "FOG atmospheric-secondary blend adj inv" => blend(AtmosphericSecondary, AdjustedInverse),
            "FOG sky density" => Self::Density(Sky),
            "FOG sky color" => color(Sky, false),
            "FOG sky color adj" => color(Sky, true),
            "FOG planar max density" => Self::Density(Planar),
            "FOG planar color" => color(Planar, false),
            "FOG planar color adj" => color(Planar, true),
            "FOG planar eye density" => blend(PlanarEyeDensity, Plain),
            "FOG planar eye density adj" => blend(PlanarEyeDensity, Adjusted),
            "FOG planar eye density adj inv" => blend(PlanarEyeDensity, AdjustedInverse),
            _ => return None,
        })
    }

    /// Black and no density without a fog.
    fn value(self, fog: Option<&Halo2RenderFog>) -> [f32; 4] {
        let layer = |layer: H2FogLayer| match (fog, layer) {
            (None, _) => ([0.0; 3], 0.0),
            (Some(fog), H2FogLayer::Atmospheric) => (fog.atmospheric.color, fog.atmospheric.max_density),
            (Some(fog), H2FogLayer::Secondary) => (fog.secondary.color, fog.secondary.max_density),
            (Some(fog), H2FogLayer::Sky) => (fog.sky_fog_color, fog.sky_fog_alpha),
            (Some(fog), H2FogLayer::Planar) => (fog.planar.color, fog.planar.max_density),
        };
        match self {
            Self::Color { layer: of, times_density } => {
                let (color, density) = layer(of);
                opaque(if times_density { color.map(|channel| channel * density) } else { color })
            }
            Self::Density(of) => [layer(of).1; 4],
            Self::Blend { which, form } => {
                let Some(fog) = fog else { return [0.0; 4] };
                let (blend, first, second) = match which {
                    H2FogBlend::AtmosphericPlanar => {
                        (fog.planar.atmospheric_planar_blend, H2FogLayer::Atmospheric, H2FogLayer::Planar)
                    }
                    H2FogBlend::AtmosphericSecondary => {
                        (fog.atmospheric_secondary_blend, H2FogLayer::Atmospheric, H2FogLayer::Secondary)
                    }
                    H2FogBlend::PlanarEyeDensity => (fog.planar.eye_density, H2FogLayer::Planar, H2FogLayer::Planar),
                };
                [match form {
                    H2BlendForm::Plain => blend,
                    H2BlendForm::Adjusted => blend * layer(first).1,
                    H2BlendForm::AdjustedInverse => (1.0 - blend) * layer(second).1,
                }; 4]
            }
        }
    }
}

/// What [`extern_value`] answers from: the draw's object, its shader, and the
/// view.
pub struct H2ExternInputs<'a> {
    /// The active draw's camera. HUD widgets built without a 3D view have none.
    pub view: Option<&'a View>,
    /// The object's light record. `None` is the empty record a level surface
    /// draws with: black colors and vectors, an environment brightness of 1.
    pub light: Option<&'a Halo2RenderLighting>,
    pub shader: H2ShaderLighting,
    /// White for an object without colors of its own.
    pub change_colors: [[f32; 3]; 4],
    pub camouflage: f32,
    pub fog: Option<&'a Halo2RenderFog>,
    /// Diffuse and specular color of the light a light pass draws.
    pub pass_light: Option<[[f32; 3]; 2]>,
    pub shadow_fade: f32,
    /// What a HUD widget hands its shader. `None` outside the HUD: no fading,
    /// and black.
    pub hud: Option<&'a H2HudValues>,
}

/// A HUD widget's values for its shader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2HudValues {
    pub fade: f32,
    pub colors: [[f32; 3]; 4],
}

fn opaque([red, green, blue]: [f32; 3]) -> [f32; 4] {
    [red, green, blue, 1.0]
}

/// To 0..1 a channel, as the game stores it.
fn cut(color: [f32; 3]) -> [f32; 3] {
    color.map(|channel| channel.clamp(0.0, 1.0))
}

/// The value of `which` for one draw: a color with an alpha of 1, a number in
/// all four components.
pub fn extern_value(which: H2Extern, inputs: &H2ExternInputs<'_>) -> [f32; 4] {
    let light = |read: fn(&Halo2RenderLighting) -> [f32; 3]| inputs.light.map_or([0.0; 3], read);
    let scaled = |color: [f32; 3], by: f32| opaque(cut(color.map(|channel| channel * by)));
    let direct = || light(|light| light.primary_color);
    let brightness = inputs.shader.specular_brightness;
    match which {
        // Sapien 0xAAFE60, color extern 0, uploads render_camera.forward
        // verbatim, including negative components.
        H2Extern::EyeForward => opaque(inputs.view.map_or([0.0; 3], |view| view.forward)),
        H2Extern::EyeRight => opaque(inputs.view.map_or([0.0; 3], |view| view_frame_of(view).right)),
        H2Extern::EyeUp => opaque(inputs.view.map_or([0.0; 3], |view| view_frame_of(view).up)),
        H2Extern::DirectVector => opaque(light(|light| light.primary_direction)),
        H2Extern::DirectColor => opaque(direct()),
        H2Extern::IndirectVector => opaque(light(|light| light.secondary_direction)),
        H2Extern::IndirectColor => opaque(light(|light| light.secondary_color)),
        H2Extern::AmbientColor => scaled(light(|light| light.ambient), 1.0 + inputs.shader.ambient_bias),
        H2Extern::SpecularColor => scaled(direct(), brightness),
        H2Extern::HalfSpecularColor => scaled(direct(), 0.5 * brightness),
        H2Extern::AmbientFactor => [0.0; 4],
        H2Extern::SpecularBrightness => [brightness; 4],
        H2Extern::ShadowDarkening => [1.0; 4],
        H2Extern::EnvironmentBrightness => {
            let luminance =
                |light: &Halo2RenderLighting| luma_601(std::array::from_fn(|at| light.ambient[at] + light.primary_color[at])).clamp(0.0, 1.0);
            [inputs.light.map_or(1.0, luminance); 4]
        }
        H2Extern::ChangeColor(at) => opaque(inputs.change_colors.get(usize::from(at)).copied().unwrap_or([1.0; 3])),
        H2Extern::LightColor { specular } => opaque(inputs.pass_light.map_or([0.0; 3], |[diffuse, highlight]| if specular { highlight } else { diffuse })),
        H2Extern::LightShadowFade => [inputs.shadow_fade; 4],
        H2Extern::CamouflageAmount => [inputs.camouflage; 4],
        H2Extern::CamouflageColor => opaque([inputs.camouflage; 3]),
        H2Extern::Fog(fog) => fog.value(inputs.fog),
        H2Extern::HudFade => [inputs.hud.map_or(1.0, |hud| hud.fade); 4],
        H2Extern::HudColor(at) => opaque(inputs.hud.and_then(|hud| hud.colors.get(usize::from(at)).copied()).unwrap_or_default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLAIN: H2ShaderLighting = H2ShaderLighting { specular_brightness: 1.0, ambient_bias: 0.0 };

    fn inputs(light: Option<&Halo2RenderLighting>, shader: H2ShaderLighting) -> H2ExternInputs<'_> {
        H2ExternInputs {
            view: None, light, shader, change_colors: [[1.0; 3]; 4], camouflage: 1.0,
            fog: None, pass_light: None, shadow_fade: 0.0, hud: None,
        }
    }

    fn near(value: [f32; 4], expected: [f32; 4]) {
        assert!(value.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-5), "{value:?}, expected {expected:?}");
    }

    /// A level surface has the empty record, an object its own; what the
    /// shader says of its light goes on top of that.
    #[test]
    fn the_light_record_and_the_shader_make_the_lightmap_values() {
        near(extern_value(H2Extern::DirectColor, &inputs(None, PLAIN)), [0.0, 0.0, 0.0, 1.0]);
        near(extern_value(H2Extern::EnvironmentBrightness, &inputs(None, PLAIN)), [1.0; 4]);
        near(extern_value(H2Extern::SpecularBrightness, &inputs(None, H2ShaderLighting { specular_brightness: 0.25, ..PLAIN })), [0.25; 4]);
        let record = Halo2RenderLighting::render_default();
        near(extern_value(H2Extern::DirectColor, &inputs(Some(&record), PLAIN)), [0.12, 0.12, 0.12, 1.0]);
        near(extern_value(H2Extern::EnvironmentBrightness, &inputs(Some(&record), PLAIN)), [0.21; 4]);
        let bright = H2ShaderLighting { specular_brightness: 2.0, ambient_bias: 0.6 };
        near(extern_value(H2Extern::SpecularColor, &inputs(Some(&record), bright)), [0.24, 0.24, 0.24, 1.0]);
        near(extern_value(H2Extern::HalfSpecularColor, &inputs(Some(&record), bright)), [0.12, 0.12, 0.12, 1.0]);
        near(extern_value(H2Extern::AmbientColor, &inputs(Some(&record), bright)), [0.144, 0.144, 0.144, 1.0]);
        // Cut after the scale, never before it.
        let glaring = H2ShaderLighting { specular_brightness: 100.0, ambient_bias: 100.0 };
        near(extern_value(H2Extern::SpecularColor, &inputs(Some(&record), glaring)), [1.0; 4]);
        near(extern_value(H2Extern::AmbientColor, &inputs(Some(&record), glaring)), [1.0; 4]);
    }

    /// A blend's `adj` goes by its first layer's density, its `adj inv` by
    /// the second's.
    #[test]
    fn the_fog_blends_take_the_layers_densities() {
        let mut fog = Halo2RenderFog::default();
        fog.atmospheric.color = [0.5, 0.25, 1.0];
        fog.atmospheric.max_density = 0.5;
        fog.planar.max_density = 0.8;
        fog.planar.atmospheric_planar_blend = 0.25;
        let value = |option: &str, fog: Option<&Halo2RenderFog>| {
            let which = H2Extern::named(option).unwrap_or_else(|| panic!("{option}"));
            extern_value(which, &H2ExternInputs { fog, ..inputs(None, PLAIN) })
        };
        near(value("FOG atmospheric color", Some(&fog)), [0.5, 0.25, 1.0, 1.0]);
        near(value("FOG atmospheric color adj", Some(&fog)), [0.25, 0.125, 0.5, 1.0]);
        near(value("FOG atmospheric max density", Some(&fog)), [0.5; 4]);
        near(value("FOG atmospheric-planar blend", Some(&fog)), [0.25; 4]);
        near(value("FOG atmospheric-planar blend adj", Some(&fog)), [0.125; 4]);
        near(value("FOG atmospheric-planar blend adj inv", Some(&fog)), [0.6; 4]);
        near(value("FOG atmospheric-planar blend adj inv", None), [0.0; 4]);
        near(value("FOG planar color", None), [0.0, 0.0, 0.0, 1.0]);
    }

    /// The names are those of the definitions, including the eye axes,
    /// the fog layers and blends, and the lightmap externs.
    #[test]
    fn the_names_are_the_definitions_options() {
        let mut tag = blam_tags::TagFile::new(blam_tags::test_kits::definition("halo2_mcc/shader_pass.json")).unwrap();
        tag.root_mut().field_path_mut("parameters").unwrap().as_block_mut().unwrap().add_element();
        let root = tag.root();
        let Some(blam_tags::TagOptions::Enum { names, .. }) =
            root.field_path("parameters[0]/source extern").and_then(|field| field.options())
        else {
            panic!("no options")
        };
        let options: Vec<_> = names.into_iter().map(blam_tags::option_display_name).collect();
        assert_eq!(options.iter().filter(|option| H2Extern::named(option).is_some()).count(), 49);
        for option in options[1..=3].iter().chain(&options[56..=76]).chain(options.iter().filter(|option| option.starts_with("LIGHTMAP "))) {
            assert!(H2Extern::named(option).is_some(), "{option}");
        }
    }
}
