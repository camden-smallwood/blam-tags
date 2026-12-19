//! Halo CE's HUD shaders: the kit's own `shaders\\fx` pixel shaders over its
//! `shaders\\vsh\\screen.vsh`, as its screen geometry draws.

use std::path::Path;

use blam_sim::interface::chud::hud_interfaces_halo1::CeLook;
use blam_sim::render::render_blend_dx9::{Dx9Blend, Dx9BlendEquation, Dx9BlendFactor};
use blam_tags::render_method::AlphaBlendMode;

use super::chud_draw::Blend;
use super::chud_shader_definitions::HudPass;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::render::render_structure_halo1::CeStructureShaders;

/// `SCREENPROJ_OFFSET` (`rasterizer_dx9_vsh_constants.h`): the projection's
/// four rows, then the texture scale.
const SCREENPROJ: u32 = 13;

/// Half of one step of an 8-bit channel: a pixel whose place in the order
/// is the meter's value itself is lit.
const HALF_STEP: f32 = 0.002;

/// The `shaders\\fx` file `look` draws with, without its extension.
pub fn ce_shader_file(look: &CeLook) -> &'static str {
    match look {
        CeLook::Tint(_) => "screen_normal",
        CeLook::Meter { .. } => "screen_meter",
    }
}

/// The pass of the kit's `shaders\\fx` shader `file` ([`ce_shader_file`]),
/// `root` the kit's root folder.
pub fn ce_pass(root: &Path, file: &str) -> Result<HudPass, String> {
    let linked = CeStructureShaders::new(root).pass("screen.vsh", &format!("{file}.psh"))?;
    let text = |source: &StageSource| match source {
        StageSource::Glsl { source, .. } => Ok(source.to_string()),
        _ => Err(format!("{file}: not GLSL")),
    };
    let mut interface = linked.interface.as_ref().clone();
    // CE's link names its attributes as the stage does (`a_POSITION0`).
    for attribute in &mut interface.attributes {
        if let Some(semantic) = attribute.semantic.strip_prefix("a_") {
            attribute.semantic = semantic.to_owned();
        }
    }
    HudPass::placed(&text(&linked.vertex.source)?, text(&linked.pixel.source)?, interface)
}

/// How `look` mixes over what is under it. `screen_meter` writes its colour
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

/// The pass's constants for `look`, by register, with the game value
/// `value` and the widget's fade `alpha`.
///
/// `screen_meter` lights the pixels whose blue (the order they light in: the
/// ammo meters' bullets count up 4, 8, 12... in their A8Y8 bitmaps) is
/// under `flash_color.a`, and draws the rest in `background_color`, both
/// through the bitmap's alpha, its shape. What the game puts in its
/// registers is in no tag or file, so these are worked out from what the
/// shader does with them: one colour along the whole meter (both ends of
/// its gradient), no flash, as an MCC capture shows.
pub fn ce_constants(look: &CeLook, value: f32, alpha: f32) -> Vec<(u32, [f32; 4])> {
    let mut constants = match look {
        CeLook::Tint([red, green, blue, opacity]) => vec![(0, [*red, *green, *blue, opacity * alpha])],
        CeLook::Meter { min, max, empty: [red, green, blue, opacity], .. } => {
            let value = value.clamp(0.0, 1.0);
            let [r, g, b] = std::array::from_fn(|channel| min[channel] + (max[channel] - min[channel]) * value);
            // Nothing lights on an empty meter.
            let reach = if value > 0.0 { value + HALF_STEP } else { 0.0 };
            vec![
                (0, [r, g, b, 1.0]),
                (1, [r, g, b, 1.0]),
                (2, [0.0, 0.0, 0.0, reach]),
                (3, [red * opacity, green * opacity, blue * opacity, 1.0 - opacity * alpha]),
                (4, [alpha, alpha, alpha, 1.0 - alpha]),
                (5, [0.0, 0.0, 0.0, 1.0]),
            ]
        }
    };
    // Its vertices are sent already in clip space, and its texture
    // coordinates as they are.
    let projection = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0; 4]];
    constants.extend((SCREENPROJ..).zip(projection));
    constants
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `screen_meter` makes of its constants (its arithmetic, written
    /// out) is the lit colour up to the value and the empty one past it,
    /// each laid over by its alpha, the bitmap's and the fade.
    #[test]
    fn a_meter_lights_up_to_its_value() {
        let look = CeLook::Meter { min: [1.0, 0.0, 0.0], max: [0.0, 0.0, 1.0], empty: [0.2, 0.4, 0.6, 0.5], input: String::new() };
        let drawn = |value: f32, order: f32, shape: f32, fade: f32| {
            let constants = ce_constants(&look, value, fade);
            let c = |register: u32| constants.iter().find(|(at, _)| *at == register).unwrap().1;
            let empty = order + 0.5 - c(2)[3] >= 0.5;
            let picked = if empty { c(3) } else { let [r, g, b, _] = c(0); [r, g, b, c(4)[3]] };
            let behind = picked[3] + (1.0 - picked[3]) * (c(5)[3] - shape).clamp(0.0, 1.0) / c(5)[3];
            ([0, 1, 2].map(|channel| picked[channel] * shape * c(4)[channel]), behind)
        };
        let close = |(color, behind): ([f32; 3], f32), want: [f32; 3], under: f32| {
            color.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5) && (behind - under).abs() < 1e-5
        };
        assert!(close(drawn(0.5, 0.5, 1.0, 1.0), [0.5, 0.0, 0.5], 0.0), "the value itself is lit");
        assert!(close(drawn(0.5, 0.52, 1.0, 1.0), [0.1, 0.2, 0.3], 0.5), "past it is empty");
        assert!(close(drawn(0.0, 0.0, 1.0, 1.0), [0.1, 0.2, 0.3], 0.5), "an empty meter lights nothing");
        assert!(close(drawn(0.5, 0.1, 0.5, 0.5), [0.125, 0.0, 0.125], 0.75), "faded");
    }
}
