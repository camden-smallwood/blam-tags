//! Halo CE's `contrail`: what `attachments_new` hangs on the markers of an
//! object through `contrail_new`. How it steps and draws is in
//! `contrails_common`, with Halo 2's, its descendant; here is what only this
//! game's tag has, and how its points are thrown.

use blam_tags::TagLoadError;
use blam_tags::math::real_math::{checked_unit, cross, unit_or_up};

use crate::effects::contrails_common::{
    ClassicTrailDefinition, ContrailBlend, ContrailRules, scaled_by, scaled_range,
};
use crate::effects::sort_bias::SortBias;
use crate::math::random_math_halo1::CeRandom;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::tag_files::runtime_tag::BuildContext;

/// A `contrail` tag of Halo CE.
pub(super) fn read_contrail_halo1(cx: &BuildContext<'_>) -> Result<ClassicTrailDefinition, TagLoadError> {
    let tag = cx.own()?;
    let root = tag.root();
    let blend = ContrailBlend::Halo1 {
        blend: FramebufferBlend::read(root),
        nonlinear_tint: root.has_flag("shader flags", "nonlinear tint"),
    };
    let sort = if root.has_flag("shader flags", "sort bias") { SortBias::CE_NEARER } else { SortBias::default() };
    let contrail = ClassicTrailDefinition::read(cx, root, &ContrailRules::HALO1, blend, sort);
    if contrail.states.is_empty() {
        return Err(TagLoadError::NotUsable {
            file: format!("{}.contrail", cx.key().name),
            why: "it has no point states".into(),
        });
    }
    Ok(contrail)
}

/// The speed of every point one call of `contrail_add_points` (`0x5C5250`)
/// lets go: one draw for all lines.
pub(super) fn point_speed(contrail: &ClassicTrailDefinition, density: f32, random: &mut CeRandom) -> f32 {
    scaled_range(contrail.velocity, contrail.scales.velocity, density, random.next())
}

/// The direction one point is thrown in (`0x534A10`): `forward` tilted by a
/// random part of the cone round the cross product of itself and a random
/// direction. No up vector is asked, so a marker that points straight up
/// throws like any other; when the two are parallel `forward` stays.
pub(super) fn point_direction(contrail: &ClassicTrailDefinition, forward: [f32; 3], density: f32, random: &mut CeRandom) -> [f32; 3] {
    let forward = unit_or_up(forward);
    let axis = cross(forward, random.direction3d());
    let angle = random.next() * scaled_by(contrail.cone, contrail.scales.cone, density);
    let Some(axis) = checked_unit(axis) else { return forward };
    let (sin, cos) = angle.sin_cos();
    // The axis is square to `forward`, so the turn has these two parts alone.
    let side = cross(axis, forward);
    std::array::from_fn(|at| forward[at] * cos + side[at] * sin)
}
