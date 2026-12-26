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
        nonlinear_tint: root.has_flag("shader flags", "nonlinear tint"),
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

/// What `framebuffer blend function` names (halo2_tag_test `0x90ED60`). The
/// game stops with an error at the two constant color blends (`0x9262B0`);
/// they draw as alpha blend here.
fn blend_named(name: &str) -> AlphaBlendMode {
    match name {
        "add" => AlphaBlendMode::Additive,
        "subtract" => AlphaBlendMode::RevSubtract,
        "component min" => AlphaBlendMode::Minimum,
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
    use blam_tags::game::GameId;

    use crate::effects::trail_world::TrailDefinition;
    use crate::tag_files::test_kits::kit;

    /// `framebuffer blend function` by its option name. The two the game does
    /// not draw are not held.
    #[test]
    fn a_blend_comes_from_its_option_name() {
        assert_eq!(blend_named("add"), AlphaBlendMode::Additive);
        assert_eq!(blend_named("alpha blend"), AlphaBlendMode::AlphaBlend);
        assert_eq!(blend_named("alpha-multiply add"), AlphaBlendMode::PreMultipliedAlpha);
        assert_eq!(blend_named("multiply"), AlphaBlendMode::Multiply);
        assert_eq!(blend_named("double multiply"), AlphaBlendMode::DoubleMultiply);
        assert_eq!(blend_named("component max"), AlphaBlendMode::Maximum);
        assert_eq!(blend_named("component min"), AlphaBlendMode::Minimum);
        assert_eq!(blend_named("subtract"), AlphaBlendMode::RevSubtract);
        assert_eq!(blend_named("none"), AlphaBlendMode::Opaque);
    }

    /// With `BLAM_TEST_H2EK`: the battle rifle's contrail adds and has
    /// `nonlinear tint`; the hunter's beam has `sort bias` alone.
    #[test]
    fn kit_contrails_read_nonlinear_tint() {
        let Some(kit) = kit(GameId::Halo2) else { return };
        let tags = kit.tags();
        for (path, flagged) in [
            (r"effects\objects\weapons\rifle\battle_rifle\battle_rifle_bullet", true),
            (r"effects\objects\characters\hunter\hunter_beam", false),
        ] {
            let trail = tags.runtime::<TrailDefinition>((b"cont", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
            let TrailDefinition::Classic(trail) = &*trail else { panic!("{path}: a classic contrail") };
            let ContrailBlend::Halo2 { blend, nonlinear_tint, .. } = trail.blend else { panic!("{path}: Halo 2's blend") };
            assert_eq!((blend, nonlinear_tint), (AlphaBlendMode::Additive, flagged), "{path}");
        }
    }
}
