//! Halo 2's `contrail`: points let go at a marker, each stepping through the
//! tag's `point states`, drawn as a ribbon. Unlike Halo 3's they keep coming
//! from something standing still. How it steps and draws is in
//! `contrails_common`, with Halo CE's; here is what only this game's tag has,
//! and how its points are thrown.

use blam_tags::TagLoadError;
use blam_tags::math::real_math::unit_unless_under_micro;
use blam_tags::render_method::AlphaBlendMode;

use crate::effects::contrails_common::{
    ClassicTrailDefinition, ContrailBlend, ContrailRules, scaled_by, scaled_range,
};
use crate::effects::sort_bias::SortBias;
use crate::math::random_math::Random;
use crate::tag_files::runtime_tag::BuildContext;

/// A `contrail` tag of Halo 2, if it has the two states a ribbon needs.
pub(super) fn read_contrail_halo2(cx: &BuildContext<'_>) -> Result<ClassicTrailDefinition, TagLoadError> {
    let tag = cx.own()?;
    let root = tag.root();
    let blend = ContrailBlend::Halo2 {
        blend: blend_named(&root.option("framebuffer blend function")),
        own_color: root.has_flag("flags", "dont't inherit object change color"),
    };
    let contrail = ClassicTrailDefinition::read(cx, root, &ContrailRules::HALO2, blend, SortBias::default());
    if contrail.states.len() < 2 {
        return Err(TagLoadError::NotUsable {
            file: format!("{}.contrail", cx.key().name),
            why: "it has fewer than two point states".into(),
        });
    }
    Ok(contrail)
}

/// What `framebuffer blend function` names. `subtract`, `component min` and
/// the two constant color blends have no blend here, and draw as alpha blend.
fn blend_named(name: &str) -> AlphaBlendMode {
    match name {
        "add" => AlphaBlendMode::Additive,
        "multiply" => AlphaBlendMode::Multiply,
        "double multiply" => AlphaBlendMode::DoubleMultiply,
        "alpha-multiply add" => AlphaBlendMode::PreMultipliedAlpha,
        "component max" => AlphaBlendMode::Maximum,
        "none" => AlphaBlendMode::Opaque,
        _ => AlphaBlendMode::AlphaBlend,
    }
}

/// How one point is thrown (`0x739110`): into the tag's cone round `forward`,
/// its speed drawn after its direction.
pub(super) fn point_velocity(contrail: &ClassicTrailDefinition, forward: [f32; 3], density: f32, random: &mut Random) -> [f32; 3] {
    let scales = &contrail.scales;
    // A unit again: the axes of a scaled node would throw every point that
    // much faster.
    let direction = random.in_cone(unit_unless_under_micro(forward), scaled_by(contrail.cone, scales.cone, density));
    let speed = scaled_range(contrail.velocity, scales.velocity, density, random.unit());
    direction.map(|axis| axis * speed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `framebuffer blend function` by its option name. What the four without
    /// a blend here draw as is not the game's, so it is not held.
    #[test]
    fn a_blend_comes_from_its_option_name() {
        assert_eq!(blend_named("add"), AlphaBlendMode::Additive);
        assert_eq!(blend_named("alpha blend"), AlphaBlendMode::AlphaBlend);
        assert_eq!(blend_named("alpha-multiply add"), AlphaBlendMode::PreMultipliedAlpha);
        assert_eq!(blend_named("multiply"), AlphaBlendMode::Multiply);
        assert_eq!(blend_named("double multiply"), AlphaBlendMode::DoubleMultiply);
        assert_eq!(blend_named("component max"), AlphaBlendMode::Maximum);
        assert_eq!(blend_named("none"), AlphaBlendMode::Opaque);
    }
}
