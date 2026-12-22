//! Halo CE's HUD shaders: the kit's own `shaders\\fx` pixel shaders over its
//! `shaders\\vsh\\screen.vsh`, as its screen geometry draws.

use blam_shade::shader_library::{Halo1Vertex, PassRequest, TranslatedPass};
use blam_sim::interface::chud::hud_interfaces_halo1::CeLook;
use blam_sim::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_draw::Blend;
use super::chud_shader_definitions::{HudPass, Registers};

/// `screen.vsh`'s constants, `SCREENPROJ_OFFSET` (13) and up
/// (`rasterizer_dx9_vsh_constants.h`): the projection's four rows, then the
/// texture scale. Its vertices are sent already in clip space and its texture
/// coordinates as they are.
const SCREENPROJ: Registers = &[
    (13, [1.0, 0.0, 0.0, 0.0]),
    (14, [0.0, 1.0, 0.0, 0.0]),
    (15, [0.0, 0.0, 1.0, 0.0]),
    (16, [0.0, 0.0, 0.0, 1.0]),
    (17, [1.0; 4]),
];

/// One over the steps of a meter's gradient: `1 / max(gradient * 8, 1)`, the
/// gradient always 1 (Sapien `0x571F70`).
const GRADIENT_STEP: f32 = 1.0 / 8.0;

/// The least a meter's `min alpha` counts as: the shader divides by it.
const LEAST_ALPHA: f32 = 0.001;

/// The `shaders\\fx` file `look` draws with, without its extension.
pub fn ce_shader_file(look: &CeLook) -> &'static str {
    match look {
        CeLook::Tint(_) => "screen_normal",
        CeLook::Meter { .. } => "screen_meter",
    }
}

/// What the shader library makes the pass of `file` ([`ce_shader_file`]) from.
pub(super) fn ce_request(file: &str) -> PassRequest {
    PassRequest::Halo1 {
        vertex: Halo1Vertex::Kit("screen.vsh".to_owned()),
        file: format!("{file}.psh"),
        entry: "main".to_owned(),
        alpha_reference: None,
    }
}

/// `pass`, of `file`, as the HUD draws it. `screen_meter` reads its bitmap
/// twice, the second time (`s1`) without a filter, for the pixels' order
/// (Sapien `0x571F70` sets stage 1's filters to point).
pub(super) fn ce_hud_pass(file: &str, pass: &TranslatedPass) -> Result<HudPass, String> {
    HudPass::of_placed(pass, SCREENPROJ, (file == "screen_meter").then_some(1))
}

/// How `look` mixes over what is under it. `screen_meter` writes its color
/// already faded, and in its alpha how much of what is behind shows
/// through.
pub fn ce_blend(look: &CeLook) -> Blend {
    match look {
        CeLook::Tint(_) => Blend::Gen3(AlphaBlendMode::AlphaBlend),
        CeLook::Meter { .. } => Blend::Dx9(Dx9Blend {
            equation: Dx9BlendEquation::Add,
            source: Dx9BlendFactor::One,
            destination: Dx9BlendFactor::SrcAlpha,
            constant: [0; 4],
        }),
    }
}

/// The pixel shader's constants for `look`, by register, with the game value
/// `value` and the widget's fade `alpha`.
///
/// `screen_meter`'s are the meter's own fields (Sapien `0x5C9780` reads them,
/// `0x571F70` puts them in the registers). It lights the pixels whose blue
/// (the order they light in: the ammo meters' bullets count up 4, 8, 12... in
/// their A8Y8 bitmaps) is under the meter's place, from the least color to the
/// most along the bar, and draws the rest in the empty color, both through the
/// bitmap's alpha, its shape. The flash (`c2`'s color) lasts while a shield
/// layer charges, which the preview has none of.
pub fn ce_constants(look: &CeLook, value: f32, alpha: f32) -> Vec<(u32, [f32; 4])> {
    match look {
        CeLook::Tint([red, green, blue, opacity]) => vec![(0, [*red, *green, *blue, opacity * alpha])],
        CeLook::Meter { min, max, empty, input, place, opacity, translucency, least_alpha, health } => {
            // A weapon with no rounds sends every color and the place as 0,
            // the empty color with its alpha: nothing shows.
            let spent = input.ends_with("ammo") && value <= 0.0;
            let most = match health {
                Some(health) if value <= health.least_below => *min,
                Some(health) if value < health.medium_below => health.medium,
                Some(_) | None => *max,
            };
            let place = if spent { 0.0 } else { place.of(value) };
            let [least, most] = if spent { [[0.0; 3]; 2] } else { [*min, most] };
            let [red, green, blue, cover] = if spent { [0.0; 4] } else { *empty };
            let tint = 1.0 - opacity;
            vec![
                (0, [least[0], least[1], least[2], place]),
                (1, [most[0], most[1], most[2], GRADIENT_STEP]),
                (2, [0.0, 0.0, 0.0, place]),
                (3, [red, green, blue, 1.0 - cover]),
                (4, [tint, tint, tint, *translucency]),
                (5, [0.0, 0.0, 0.0, least_alpha.max(LEAST_ALPHA)]),
            ]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::interface::chud::hud_interfaces_halo1::{HealthColors, MeterPlace};

    fn meter(input: &str, health: Option<HealthColors>) -> CeLook {
        CeLook::Meter {
            min: [1.0, 0.0, 0.0],
            max: [0.0, 0.0, 1.0],
            empty: [0.2, 0.4, 0.6, 0.25],
            input: input.to_owned(),
            place: MeterPlace { scale: 1.0, multiplier: 4.0, bias: 0.0, least: 0 },
            opacity: 0.5,
            translucency: 0.75,
            least_alpha: 0.0,
            health,
        }
    }

    /// The registers of `screen_meter` come from the meter at 0x571F70.
    #[test]
    fn a_meters_registers_are_its_own_fields() {
        let look = meter("weapon loaded ammo", None);
        // 15 rounds of 4 each: the place is the byte 60.
        let place = 60.0 / 255.0;
        let expected = vec![
                (0, [1.0, 0.0, 0.0, place]),
                (1, [0.0, 0.0, 1.0, 0.125]),
                (2, [0.0, 0.0, 0.0, place]),
                (3, [0.2, 0.4, 0.6, 0.75]),
                (4, [0.5, 0.5, 0.5, 0.75]),
                (5, [0.0, 0.0, 0.0, 0.001]),
        ];
        assert_eq!(ce_constants(&look, 15.0, 1.0), expected);
    }

    #[test]
    fn a_weapon_with_no_rounds_shows_no_meter() {
        let constants = ce_constants(&meter("weapon loaded ammo", None), 0.0, 1.0);
        assert_eq!(constants[0].1, [0.0; 4]);
        assert_eq!(constants[1].1[..3], [0.0; 3]);
        assert_eq!(constants[2].1, [0.0; 4]);
        assert_eq!(constants[3].1, [0.0, 0.0, 0.0, 1.0]);
        // Any other meter at 0 still shows its empty color.
        let constants = ce_constants(&meter("weapon heat", None), 0.0, 1.0);
        assert_eq!(constants[3].1, [0.2, 0.4, 0.6, 0.75]);
    }

    #[test]
    fn healths_second_color_goes_by_its_value() {
        let health = HealthColors { medium: [1.0, 1.0, 0.0], medium_below: 0.5, least_below: 0.25 };
        let look = meter("unit health", Some(health));
        let second = |value: f32| ce_constants(&look, value, 1.0)[1].1;
        assert_eq!(second(1.0), [0.0, 0.0, 1.0, 0.125]);
        assert_eq!(second(0.4), [1.0, 1.0, 0.0, 0.125]);
        assert_eq!(second(0.25), [1.0, 0.0, 0.0, 0.125]);
    }
}
