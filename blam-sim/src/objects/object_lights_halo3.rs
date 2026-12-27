//! The `light` tag of Halo 3 and ODST, and how one shines on an object or from
//! an effect's part (`objects\lights.cpp`: `light_update_state`, Halo 3 Sapien
//! `0x140968990`, ODST Sapien `0x140A056C0`). A light as it stands in the world
//! is [`Halo3Light`]; a level's own lights shine by the same definition through
//! [`H3LightDefinition::color_at`].

use crate::effects::effect_world::CarriedNow;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::effects::tag_image::TagImage;
use crate::math::function_definitions::NamedFunction;
use crate::objects::light_definitions::SHADOWS_AND_GELS;
use crate::objects::light_priority::LightPriority;
use crate::objects::light_rules::LightRules;
use crate::objects::lights::{
    Halo3Light, LightGeometry, function_names, gel_aspect, named_or, own_reference, place_of, reference_of, tint_of, unnamed_input,
};
use crate::objects::object_functions::names::FunctionName;
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::BuildContext;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, plus_scaled};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// `light_update_state`'s range until a function names one.
const DEFAULT_RANGE: f32 = 0.5;
/// A frustum opens no wider, in degrees (`light_postprocess`).
const WIDEST: f32 = 160.0;

/// A `light` as its load step leaves it (`light_postprocess`: Halo 3 Sapien
/// `0x1409DDFA0`, ODST Sapien `0x140A848C0`): a height scale of 0 is 1, the
/// field of view 0 to 160 degrees, in radians.
#[derive(Debug, Clone)]
pub struct H3LightDefinition {
    pub tag: TagReference,
    /// Its own shadow map and gel. The flag has three names, one a layout
    /// ([`SHADOWS_AND_GELS`]).
    pub allow_shadows_and_gels: bool,
    pub shadow_casting: bool,
    pub first_person_only: bool,
    pub never_priority_cull: bool,
    /// ODST: only objects take its light and only they stand in its shadow map
    /// (Sapien `0x1408C6B00`). Halo 3 has no such flag, and only an
    /// [expensive](Self::expensive) light asks it.
    pub only_objects: bool,
    /// The gel's picture is counted into the height scale.
    pub shape: LightGeometry,
    /// None: white.
    pub color: Option<NamedFunction>,
    /// None: 0, so the light never shines.
    pub intensity: Option<NamedFunction>,
    pub gel: Option<TagImage>,
    pub diffusion: f32,
    pub smoothness: f32,
    /// 1 for a sphere, whatever the tag says.
    pub spherical: f32,
    /// Seconds an effect's light lives; 0 or less: for good.
    pub destroy_after: f32,
    pub priority: LightPriority,
    pub flare: Option<Arc<LensFlareDefinition>>,
    names: Vec<FunctionName>,
}

impl H3LightDefinition {
    pub(crate) fn read(cx: &BuildContext<'_>) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let flagged = |wanted: &str| root.has_flag("flags", wanted);
        // Three names of one bit, of which a layout has one: asked without a
        // note about the two it lacks.
        let allow_shadows_and_gels = root
            .field("flags")
            .is_some_and(|flags| SHADOWS_AND_GELS.iter().any(|label| flags.flag(label).is_some_and(|flag| flag.is_set())));
        let game = cx.game().unwrap_or(GameId::Halo3);
        let only_objects = match game {
            GameId::Halo3Odst => flagged("only affects objects (shadow/gel light only)"),
            GameId::HaloCe
            | GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => false,
        };
        let frustum = root.option("type") == "frustum";
        let gel = root
            .reference("gel bitmap")
            .filter(|_| allow_shadows_and_gels)
            .map(|gel| TagImage { bitmap: reference_of(gel), image: 0 });
        let height_scale = match root.real("frustum height scale") {
            0.0 => 1.0,
            scale => scale,
        };
        let distance = root.real("maximum distance");
        let shape = LightGeometry {
            frustum,
            radius: distance,
            near_width: root.real("frustum near width"),
            height_scale: gel.as_ref().map_or(1.0, |gel| gel_aspect(cx, gel)) * height_scale,
            field_of_view: root.real("frustum field of view").clamp(0.0, WIDEST).to_radians(),
            falloff: distance,
            cutoff: distance,
        };
        let (color, intensity) = (NamedFunction::read(root, "color"), NamedFunction::read(root, "intensity"));
        let names = function_names(color.iter().chain(&intensity));
        let (near, far, transition) = (root.option("near priority"), root.option("far priority"), root.option("transition distance"));
        Ok(Self {
            tag: own_reference(cx),
            allow_shadows_and_gels,
            shadow_casting: flagged("shadow casting"),
            first_person_only: flagged("render first person only"),
            never_priority_cull: flagged("never priority cull"),
            only_objects,
            shape,
            color,
            intensity,
            gel,
            diffusion: root.real("distance diffusion"),
            smoothness: root.real("angular smoothness"),
            spherical: if frustum { root.real("percent spherical") } else { 1.0 },
            destroy_after: root.real("destroy light after"),
            priority: LightPriority::of(game, &near, &far, &transition),
            flare: root.reference("Lens Flare").and_then(|flare| cx.noted(cx.runtime::<LensFlareDefinition>(flare, &()))),
            names,
        })
    }

    /// Its color with both functions read at `input`: a level's light, which
    /// hangs on no object, so the names its functions carry are not asked.
    pub fn color_at(&self, input: f32) -> [f32; 3] {
        self.color_by(|_| (input, DEFAULT_RANGE))
    }

    /// The color function times the intensity function, each at the input and
    /// range `at` gives it.
    fn color_by(&self, at: impl Fn(&NamedFunction) -> (f32, f32)) -> [f32; 3] {
        let color = self.color.as_ref().map_or([1.0; 3], |color| {
            let (input, range) = at(color);
            let color = color.function.evaluate_color(input, range);
            [color.red, color.green, color.blue]
        });
        let intensity = self.intensity.as_ref().map_or(0.0, |intensity| {
            let (input, range) = at(intensity);
            intensity.function.evaluate(input, range)
        });
        color.map(|channel| channel * intensity)
    }

    /// It as it shines `now`, or none while it gives no light at all. How
    /// bright a light must be to count is asked of the finished one
    /// ([`LightRules::dark`]).
    pub(crate) fn lit(&self, now: &CarriedNow<'_>) -> Option<Halo3Light> {
        // Both functions run on one clock.
        let clock = unnamed_input(LightRules::HALO3.unnamed_intensity, now, self.destroy_after);
        let color = self.color_by(|function| {
            (named_or(now.functions, function.input, clock), named_or(now.functions, function.range, DEFAULT_RANGE))
        });
        // An attached light takes its attachment's scale and change color; one
        // that an effect made has neither.
        let scale = if now.made_by_effect { 1.0 } else { now.scales[0].or_zero() };
        let tint = tint_of(now);
        let color: [f32; 3] = std::array::from_fn(|channel| color[channel] * tint[channel] * scale);
        color.iter().any(|channel| *channel > 0.0).then(|| Halo3Light { color, ..self.placed(now) })
    }

    /// Its place and shape `now`, dark.
    fn placed(&self, now: &CarriedNow<'_>) -> Halo3Light {
        let [position, forward, up] = place_of(now);
        Halo3Light {
            position,
            forward,
            up,
            target: plus_scaled(position, forward, self.shape.cutoff),
            geometry: self.shape,
            color: [0.0; 3],
            gel: self.gel.clone(),
        }
    }

    /// The largest sphere it can light from its place `now`.
    pub(crate) fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        let light = self.placed(now);
        light.bounds_at(light.position, 0.0)
    }

    pub(crate) fn function_names(&self) -> &[FunctionName] {
        &self.names
    }

    /// Whether it changes with time alone: a function on the clock that is not
    /// constant. That its object's functions move is theirs to tell.
    pub(crate) fn animates(&self) -> bool {
        // The color by the whole test with its colour stops (Sapien
        // 0x140474A90), the intensity by its curve.
        self.color.iter().any(|function| function.input.is_none() && !function.function.is_constant())
            || self.intensity.iter().any(|function| function.input.is_none() && function.function.as_constant().is_none())
    }

    /// Whether it lights what it reaches in a pass of its own, with its gel and
    /// shadow map, and is not one of the simple lights a surface reads (Halo 3
    /// Sapien `0x14083E9F0`, G `0x1802A3BFC`).
    pub fn expensive(&self) -> bool {
        self.allow_shadows_and_gels && self.shape.frustum && self.shape.field_of_view < std::f32::consts::PI - 1e-4
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::objects::lights::tests::{curve, now};
    use crate::objects::object_functions::names::FunctionsAt;

    pub(crate) fn light(input: &str, constant: Option<f32>, destroy_after: f32) -> H3LightDefinition {
        let intensity = NamedFunction { input: FunctionName::of(input), range: FunctionName::NONE, function: curve(constant) };
        H3LightDefinition {
            tag: TagReference { group: None, path: String::new() },
            allow_shadows_and_gels: false,
            shadow_casting: false,
            first_person_only: false,
            never_priority_cull: false,
            only_objects: false,
            shape: LightGeometry { radius: 2.0, height_scale: 1.0, falloff: 2.0, cutoff: 2.0, ..Default::default() },
            color: None,
            names: function_names([&intensity]),
            intensity: Some(intensity),
            gel: None,
            diffusion: 0.0,
            smoothness: 0.0,
            spherical: 1.0,
            destroy_after,
            priority: LightPriority { near: 5.0, far: 0.0, power: 1.0 },
            flare: None,
        }
    }

    fn near(light: &H3LightDefinition, now: &CarriedNow<'_>, expected: [f32; 3]) {
        let found = light.lit(now).expect("a light").color;
        assert!(found.iter().zip(expected).all(|(found, expected)| (found - expected).abs() < 1e-4), "{found:?} against {expected:?}");
    }

    /// A light without a color function is white, one without an intensity
    /// function gives none (`0x140968990`).
    #[test]
    fn no_color_is_white_and_no_intensity_is_dark() {
        let here = now(FunctionsAt::EMPTY, true);
        let white = light("", Some(2.0), 0.0);
        near(&white, &here, [2.0; 3]);
        assert_eq!(white.color_at(0.3), [2.0; 3]);
        assert!(H3LightDefinition { intensity: None, ..white }.lit(&here).is_none());
    }

    /// An attached light runs on the game's clock, whatever `destroy light
    /// after` says, and takes its attachment's scale and color. One an effect
    /// made runs on its age, over that time where there is one, and takes
    /// neither.
    #[test]
    fn only_an_effects_light_runs_on_its_age() {
        let (attached, effect) = (now(FunctionsAt::EMPTY, false), now(FunctionsAt::EMPTY, true));
        for destroy_after in [0.0, 0.5] {
            near(&light("", None, destroy_after), &attached, [0.4, 0.2, 0.0]);
        }
        near(&light("", None, 0.0), &effect, [0.25; 3]);
        near(&light("", None, 0.5), &effect, [0.5; 3]);
    }

    /// A named input is the object's function, and 0 where the object has none
    /// of that name.
    #[test]
    fn a_named_input_is_asked_of_the_object() {
        let values = [(FunctionName::of("heat"), 0.75)];
        let here = now(FunctionsAt::fixed(&values), true);
        let heated = light("heat", None, 0.0);
        assert_eq!(heated.function_names(), [FunctionName::of("heat")]);
        near(&heated, &here, [0.75; 3]);
        let lit = heated.lit(&here).expect("a light");
        assert_eq!((lit.position, lit.target), ([5.0, 6.0, 7.0], [7.0, 6.0, 7.0]));
        assert!(light("cold", None, 0.0).lit(&here).is_none());
    }
}
