//! Halo CE's `light` tag, and how one shines on an object or from an effect's
//! part (`lights_preprocess_scene`, MCC `0x7FB590`).

use crate::effects::effect_world::CarriedNow;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::game::game_rules::HALO1_TICK_RATE;
use crate::math::function_definitions_halo1::transition_evaluate;
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::objects::lights::{own_reference, place_of, reference_of};
use crate::objects::lights_halo1::dynamic_light::{CeLitLight, cone_cosines};
use crate::objects::object_attachments_halo1::{HALO1_SPECULAR_RADIUS_SCALE, halo1_gel_basis, halo1_light_bounding_sphere};
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::BuildContext;
use crate::tag_files::tag_options_halo1::{CeOption as _, PeriodicFunction, TransitionFunction};
use blam_tags::TagStruct;
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use blam_tags::math::real_math::{BoundingSphere, UNSET, lerp};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// A `light` as its load step leaves it (`light_postprocess`). One that an
/// effect's part makes (`light_new_unattached`) lives for `duration_ticks` and
/// goes out by `falloff`.
#[derive(Debug, Clone, Default)]
pub struct CeLightDefinition {
    pub tag: TagReference,
    /// `lights_preprocess_scene` hands it to what it lights. One without only
    /// shows its lens flare.
    pub dynamic: bool,
    pub no_specular: bool,
    pub dont_light_own_object: bool,
    pub radius: f32,
    /// What its value multiplies the radius by, at 0 and at 1.
    pub radius_modifier: [f32; 2],
    /// Radians: full inside the first, gone outside the second; both a half
    /// turn for a light that shines all ways.
    pub falloff_angle: f32,
    pub cutoff_angle: f32,
    /// Their cosines, both -1 for a light that shines all ways.
    pub cos_falloff: f32,
    pub cos_cutoff: f32,
    /// Red, green, blue, and how much of the color is the light's own where a
    /// change color tints it.
    pub color_lower: [f32; 4],
    pub color_upper: [f32; 4],
    pub interpolation: RgbInterpolation,
    /// `primary cube map`.
    pub gel: Option<TagReference>,
    /// `secondary cube map`, which only the specular pass reads.
    pub secondary_gel: Option<TagReference>,
    /// How the gel turns: a function, and its period in seconds.
    pub yaw: (PeriodicFunction, f32),
    pub pitch: (PeriodicFunction, f32),
    pub roll: (PeriodicFunction, f32),
    pub flare: Option<Arc<LensFlareDefinition>>,
    /// `lens flare only radius`: where its flare may be seen from past the
    /// light's own reach.
    pub flare_only_radius: f32,
    /// Values used when the light fixture is baked into the lightmap.
    pub baked_intensity: f32,
    pub baked_color: [f32; 3],
    pub duration_ticks: f32,
    pub falloff: TransitionFunction,
}

/// The `light` group's load step (Sapien `0x5A3E00`, MCC `0x7F83C0`), which the
/// kit's tags have not been through. In the game's order: a radius of 0 is 1; a
/// cutoff of nothing shines all ways, no angle is past a half turn, a falloff
/// past the cutoff starts from straight ahead; a radius modifier of nothing is 1;
/// two colors with nothing in them are white, their alphas kept; then the
/// **lower** color alone is held to 0 to 1, its alpha too; a period of 0 is 1;
/// the duration becomes ticks.
pub(super) fn light_postprocess(tag: TagReference, root: TagStruct<'_>, flare: Option<Arc<LensFlareDefinition>>) -> CeLightDefinition {
    use std::f32::consts::PI;
    let flagged = |option: &str| root.has_flag("flags", option);
    let radius = root.real("radius");
    let (mut falloff_angle, mut cutoff_angle) = (root.real("falloff angle"), root.real("cutoff angle"));
    if cutoff_angle < UNSET {
        (falloff_angle, cutoff_angle) = (PI, PI);
    }
    (falloff_angle, cutoff_angle) = (falloff_angle.min(PI), cutoff_angle.min(PI));
    if falloff_angle > cutoff_angle {
        falloff_angle = 0.0;
    }
    let modifier = root.bounds("radius modifier");
    let (mut lower, mut upper) = (root.argb("color lower bound"), root.argb("color upper bound"));
    if lower[..3].iter().chain(&upper[..3]).all(|channel| *channel < UNSET) {
        lower[..3].fill(1.0);
        upper[..3].fill(1.0);
    }
    let turn = |axis: &str| {
        let period = root.real(&format!("{axis} period"));
        let function = PeriodicFunction::read(root, &format!("{axis} function")).unwrap_or_default();
        (function, if period == 0.0 { 1.0 } else { period })
    };
    let [cos_falloff, cos_cutoff] = cone_cosines([falloff_angle, cutoff_angle]);
    CeLightDefinition {
        tag,
        dynamic: flagged("dynamic"),
        no_specular: flagged("no specular"),
        dont_light_own_object: flagged("don't light own object"),
        radius: if radius == 0.0 { 1.0 } else { radius },
        radius_modifier: if modifier.iter().all(|bound| *bound < UNSET) { [1.0, 1.0] } else { modifier },
        falloff_angle,
        cutoff_angle,
        cos_falloff,
        cos_cutoff,
        color_lower: lower.map(|channel| channel.clamp(0.0, 1.0)),
        color_upper: upper,
        interpolation: RgbInterpolation {
            hsv: root.has_flag("interpolation flags", "blend in hsv"),
            long_way: root.has_flag("interpolation flags", "...more colors"),
        },
        gel: root.reference("primary cube map").map(reference_of),
        secondary_gel: root.reference("secondary cube map").map(reference_of),
        yaw: turn("yaw"),
        pitch: turn("pitch"),
        roll: turn("roll"),
        flare,
        flare_only_radius: root.real("lens flare only radius"),
        baked_intensity: root.real("intensity"),
        baked_color: root.rgb("color"),
        duration_ticks: root.real("duration") * HALO1_TICK_RATE,
        falloff: TransitionFunction::read(root, "falloff function").unwrap_or_default(),
    }
}

impl CeLightDefinition {
    pub(crate) fn read(cx: &BuildContext<'_>) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let flare = root.reference("lens flare").and_then(|flare| cx.noted(cx.runtime::<LensFlareDefinition>(flare, &())));
        Ok(light_postprocess(own_reference(cx), root, flare))
    }

    /// What its colors and its radius go by `now`: the output its `primary
    /// scale` names, on or off (`object_get_function_value`, MCC `0x803500`,
    /// gives the stored output). Of one that an effect made, the effect's scale
    /// less what its falloff took in the ticks it is old. None once such a light
    /// is past its duration; one without a duration is gone at once.
    fn value(&self, now: &CarriedNow<'_>) -> Option<f32> {
        let scale = now.scales[0].value;
        if !now.made_by_effect {
            return Some(scale);
        }
        // An age made from a count of ticks can come back a hair short of it.
        let age = (now.age * HALO1_TICK_RATE + 1e-3).floor();
        let lives = self.duration_ticks > 0.0 && age <= self.duration_ticks;
        lives.then(|| (1.0 - transition_evaluate(self.falloff, age / self.duration_ticks)) * scale)
    }

    /// Its color at `value`. The game works in the light's own color
    /// (`light+20`), which a blend that lands on a hue of exactly 1 leaves as it
    /// was: `before` is that of the frame before, black for a new light
    /// (`datum_new` clears it).
    ///
    /// `rgb_colors_interpolate_and_scale` (MCC `0x4E7030`): the alphas of the
    /// two colors say how much of it the change color tints. A light that an
    /// effect made takes the blend alone.
    fn color(&self, now: &CarriedNow<'_>, value: f32, before: [f32; 3]) -> [f32; 3] {
        let ([lower @ .., lower_own], [upper @ .., upper_own]) = (self.color_lower, self.color_upper);
        let mut color = before;
        rgb_colors_interpolate_halo1(self.interpolation, lower, upper, value, &mut color);
        if now.made_by_effect {
            return color;
        }
        let change = now.change_color.unwrap_or([1.0; 3]);
        if lower_own <= UNSET && upper_own <= UNSET {
            return std::array::from_fn(|channel| color[channel] * change[channel]);
        }
        let own = lerp(lower_own, upper_own, value);
        std::array::from_fn(|channel| color[channel] * own + change[channel] * (1.0 - own))
    }

    /// What its lens flare takes from it `now`: its color and its value, which
    /// the flare's own brightness and radius go by. None while it is black or
    /// gone; a flare needs no `dynamic` light. `before` is the light's color
    /// in the previous frame.
    pub fn flare_glow(&self, now: &CarriedNow<'_>, before: [f32; 3]) -> Option<([f32; 3], f32)> {
        let value = self.value(now)?;
        let color = self.color(now, value, before);
        (color != [0.0; 3]).then_some((color, value))
    }

    /// It as it shines `now`, made this moment.
    #[cfg(test)]
    pub(crate) fn lit(&self, now: &CarriedNow<'_>) -> Option<CeLitLight> {
        self.lit_after(now, None)
    }

    /// It as it shines `now`, `before` being itself in the frame before. None
    /// while it is black, has no radius or is gone, and for one that is not
    /// `dynamic` unless an effect made it: `light_new_unattached` sets the flag
    /// whatever the tag says.
    pub(crate) fn lit_after(&self, now: &CarriedNow<'_>, before: Option<&CeLitLight>) -> Option<CeLitLight> {
        if !self.dynamic && !now.made_by_effect {
            return None;
        }
        let value = self.value(now)?;
        let color = self.color(now, value, before.map_or([0.0; 3], |before| before.color));
        let [low, high] = self.radius_modifier;
        let radius = self.radius * lerp(low, high, value);
        if color == [0.0; 3] || radius <= 0.0 {
            return None;
        }
        let [position, forward, up] = place_of(now);
        Some(CeLitLight {
            position,
            forward,
            up,
            radius,
            color,
            gel: self.gel.clone(),
            gel_frame: now.time as f32,
            angles: [self.falloff_angle, self.cutoff_angle],
        })
    }

    /// The gel's frame for `lit`, a light of this tag: `[forward, side, up]`
    /// turned by the tag's three functions (MCC `0x847FA0`). The specular pass
    /// takes the light's own axes instead.
    pub fn gel_basis(&self, lit: &CeLitLight) -> [[f32; 3]; 3] {
        let turned = |(function, period): (PeriodicFunction, f32)| periodic_evaluate(function, f64::from(lit.gel_frame) / f64::from(period));
        halo1_gel_basis(lit.forward, lit.up, turned(self.yaw), turned(self.pitch), turned(self.roll))
    }

    /// The largest sphere it is looked for with from its place `now`
    /// (`sub_7F9880`): all its radius can come to, twice that where it has a
    /// specular light, or the sphere its flare alone is seen from.
    pub(crate) fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        let [position, forward, _] = place_of(now);
        let [low, high] = self.radius_modifier;
        let specular = if self.no_specular { 1.0 } else { HALO1_SPECULAR_RADIUS_SCALE };
        let reach = self.radius * low.max(high).max(0.0) * specular;
        if self.flare_only_radius > reach {
            return BoundingSphere { center: position, radius: self.flare_only_radius };
        }
        let (center, radius) = halo1_light_bounding_sphere(position, forward, reach, self);
        BoundingSphere { center, radius }
    }

    /// Whether it changes with time alone: a gel that turns.
    pub(crate) fn animates(&self) -> bool {
        self.gel.is_some()
            && [self.yaw, self.pitch, self.roll].iter().any(|(function, _)| !function.is_constant())
    }
}
