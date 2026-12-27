//! Reach's `light` tag, the `cheap_light` tag of Reach, Halo 4 and Halo 2
//! Anniversary, and how Reach's lights shine on an object or from an effect's
//! part.
//!
//! A light's `light method` decides how it draws: over the lit picture
//! (`c_lights_view::render`), inline, as one of the `simple_lights` the static
//! pass reads, or by drawing what it lights again. A cheap light draws over the
//! picture too, whole in a sphere.
//!
//! `attachments_update` (X360 0x82B64898) makes an object's light while its
//! attachment is `force always on` or its scale answers, `light_update_state`
//! (0x82B75170) multiplies the intensity by the scale each update, and
//! `light_update_active_status` (0x82B756B0) leaves a light of color 0
//! inactive. So a light shines exactly while its scale is on, forced or not:
//! the Warthog's headlights (`driver_seat_power`) are dark with nobody in the
//! seat.

use crate::effects::effect_world::CarriedNow;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::effects::tag_image::TagImage;
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::math::function_definitions::{NamedFunction, tag_function_at};
use crate::objects::light_definitions::{LitLight, SHADOWS_AND_GELS};
use crate::objects::light_priority::LightPriority;
use crate::objects::light_rules::{LightRules, UnnamedInput};
use crate::objects::lights::{function_names, named_or, own_reference, place_of, reference_of, tint_of, unnamed_input};
use crate::objects::object_functions::names::FunctionName;
use crate::objects::object_lights_halo4::H4LitLight;
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};
use blam_tags::TagFunction;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{BoundingSphere, cross, plus_scaled, unit_unless_under_micro};
use blam_tags_definitions::runtime::TagReference;
use std::sync::Arc;

/// `light_update_state`'s range when no function names one.
pub const DEFAULT_RANGE: f32 = 0.5;
pub const SMALLEST: f32 = 1e-4;

/// `default.performance_throttles`' `max gpu dynamic lights`, the inline
/// lights `build_simple_light_draw_list` takes; `simple_lights` holds 8.
pub const MOST_INLINE_LIGHTS: usize = 6;
pub const SIMPLE_LIGHT_ROWS: usize = 8;

/// The field of view's bounds, just inside 0 and π (reach_tag_test
/// 0x140D5F910).
const FIELD_OF_VIEW: [f32; 2] = [0.005_555_556, 3.136_037];

/// How a `light` draws: its `light method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachLightMethod {
    Screenspace,
    Inline,
    /// With a shadow map, drawing what it lights again.
    Rerender,
}

/// A `light` after `light_definition_version_update` and `light_postprocess`
/// (tool 0x141787D10, Sapien 0x141152240), which the kit's tags have not been
/// through: angles in radians, no field of view over 160 degrees, a height
/// scale of 0 as 1, an old version's numbers in today's fields.
#[derive(Debug, Clone)]
pub struct ReachLightDefinition {
    pub tag: TagReference,
    pub method: ReachLightMethod,
    pub first_person_only: bool,
    /// Whether it shines on a weapon that nobody holds, too.
    pub always_on_for_weapon: bool,
    pub specular: bool,
    pub shadow_casting: bool,
    pub frustum: bool,
    pub end: f32,
    pub start: f32,
    pub near_width: f32,
    pub height_scale: f32,
    /// Radians.
    pub field_of_view: f32,
    pub hotspot: f32,
    pub falloff_speed: f32,
    pub near_fading: f32,
    /// Where its shadow is gone; 0: never.
    pub shadow_cutoff: f32,
    pub color: NamedFunction,
    pub intensity: NamedFunction,
    /// 1 over `distance diffusion` up to version 2, else 1.
    pub intensity_scale: f32,
    pub gel: Option<TagImage>,
    /// Seconds an effect's light lives; 0 or less: for good.
    pub destroy_after: f32,
    pub flare: Option<Arc<LensFlareDefinition>>,
    pub priority: LightPriority,
    pub never_priority_cull: bool,
    names: Vec<FunctionName>,
}

impl ReachLightDefinition {
    pub(crate) fn read(cx: &BuildContext<'_>) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let flagged = |wanted: &str| root.has_flag("flags", wanted);
        let function = |name: &str| {
            NamedFunction::read(root, name).ok_or_else(|| TagLoadError::NotUsable {
                file: format!("{}.light", cx.key().name),
                why: format!("it has no `{name}` function").into(),
            })
        };
        // A tag without the field is older than the first number.
        let version = root.int("version");
        let mut method = match &*root.option("light method") {
            "Inline" => ReachLightMethod::Inline,
            "Re-render" => ReachLightMethod::Rerender,
            _ => ReachLightMethod::Screenspace,
        };
        let end = root.real("attenuation end distance");
        let mut start = root.real("attenuation start distance");
        let mut hotspot = root.real("angular hotspot");
        let mut falloff_speed = root.real("angular falloff speed");
        let field_of_view = root.real("frustum field of view");
        let height_scale = root.real("frustum height scale");
        if version <= 0 {
            // The first flag picked the method.
            let shadowed = root
                .field("flags")
                .is_some_and(|flags| SHADOWS_AND_GELS.iter().any(|label| flags.flag(label).is_some_and(|flag| flag.is_set())));
            method = if shadowed { ReachLightMethod::Rerender } else { ReachLightMethod::Inline };
        }
        let mut intensity_scale = 1.0;
        if version <= 2 {
            start = end / 3.0;
            hotspot = field_of_view.min(30.0);
            // 0x1411522B8.
            let diffusion = root.real("distance diffusion");
            intensity_scale = if diffusion < SMALLEST { 10.0 } else { 1.0 / diffusion };
        }
        if version <= 3 && falloff_speed <= 0.0 {
            falloff_speed = 5.0;
        }
        let (color, intensity) = (function("color")?, function("intensity")?);
        let names = function_names([&color, &intensity]);
        Ok(Self {
            tag: own_reference(cx),
            method,
            first_person_only: flagged("render first person only"),
            always_on_for_weapon: flagged("always on for weapon"),
            specular: flagged("screenspace specular lighting"),
            shadow_casting: flagged("shadow casting"),
            frustum: root.option("type") == "frustum",
            end,
            start,
            near_width: root.real("frustum near width"),
            height_scale: if height_scale == 0.0 { 1.0 } else { height_scale },
            field_of_view: field_of_view.clamp(0.0, 160.0).to_radians(),
            hotspot: hotspot.to_radians(),
            falloff_speed,
            near_fading: root.real("near fading distance"),
            shadow_cutoff: root.real("shadow cutoff distance"),
            color,
            intensity,
            intensity_scale,
            gel: root.reference("gel bitmap").map(|gel| TagImage { bitmap: reference_of(gel), image: 0 }),
            destroy_after: root.real("destroy light after"),
            flare: root.reference("Lens Flare").and_then(|flare| cx.noted(cx.runtime::<LensFlareDefinition>(flare, &()))),
            // The tag has no `transition distance`.
            priority: LightPriority::of(cx.game().unwrap_or(GameId::HaloReach), &root.option("near priority"), &root.option("far priority"), ""),
            never_priority_cull: flagged("never priority cull"),
            names,
        })
    }

    /// The color `light_update_state` (X360 0x82B75170) leaves in the light.
    /// The color function of an attached light that names no input reads 1 and
    /// not the time (`object_get_function_value` on no name); an effect's light
    /// runs both functions on its age.
    fn color(&self, now: &CarriedNow<'_>) -> [f32; 3] {
        let input = |function: &NamedFunction, unnamed: UnnamedInput| {
            named_or(now.functions, function.input, unnamed_input(unnamed, now, self.destroy_after))
        };
        let range = |function: &NamedFunction| named_or(now.functions, function.range, DEFAULT_RANGE);
        let color = self.color.function.evaluate_color(input(&self.color, LightRules::REACH.unnamed_color), range(&self.color));
        let intensity = self.intensity.function.evaluate(input(&self.intensity, LightRules::REACH.unnamed_intensity), range(&self.intensity));
        // Every light on an object takes the scale of its attachment, with a
        // change color or without; an effect's takes neither.
        let scale = if now.made_by_effect { 1.0 } else { now.scales[0].or_zero() };
        let tint = tint_of(now);
        let intensity = intensity * self.intensity_scale * scale;
        [color.red * tint[0], color.green * tint[1], color.blue * tint[2]].map(|channel| channel * intensity)
    }

    /// It as it shines `now`; none while its scale is off or without a reach.
    /// How bright it must be to count is asked of the finished light
    /// ([`LightRules::dark`]).
    pub(crate) fn lit(&self, now: &CarriedNow<'_>) -> Option<ReachLitLight> {
        if self.end <= SMALLEST || (!now.made_by_effect && now.scales[0].or_zero() <= 0.0) {
            return None;
        }
        let [position, forward, marker_up] = place_of(now);
        let (left, up) = light_axes(forward, marker_up);
        let [cutoff, ratio] = cone(self.frustum, self.field_of_view, self.hotspot);
        // The game takes the tangent of the raw angle (MCC 0x14082DE80); held
        // off 0 and a half turn it differs only where the game's would run to
        // infinity.
        let cot = 1.0 / (self.field_of_view.clamp(FIELD_OF_VIEW[0], FIELD_OF_VIEW[1]) * 0.5).tan();
        let (behind, rotation) = if self.frustum {
            let row = |side: [f32; 3], by: f32| std::array::from_fn(|axis| 0.5 * (forward[axis] - side[axis] * by));
            (self.near_width.max(SMALLEST) * cot * 0.5, [row(up, cot / self.height_scale), row(left, cot), forward])
        } else {
            (0.0, [up, left, forward])
        };
        Some(ReachLitLight {
            method: self.method,
            specular: self.specular,
            frustum: self.frustum,
            cheap: false,
            origin: plus_scaled(position, forward, -behind),
            position,
            forward,
            up: marker_up,
            color: self.color(now),
            falloff_power: self.falloff_speed,
            attenuation: [self.end + behind, 1.0 / (self.end - self.start).max(SMALLEST), cutoff, ratio],
            rotation,
            range: [self.end, self.start],
            near_fading: self.near_fading,
            gel: self.gel.clone(),
        })
    }

    /// The sphere round all it can light from its place `now` (reach_tag_test
    /// 0x140D619A0 with 0x140D5F910 and 0x140D5D320): its reach, or for a
    /// frustum the round cone of its field of view, whose tip is behind the
    /// light.
    pub(crate) fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        let [position, forward, _] = place_of(now);
        if !self.frustum {
            return BoundingSphere { center: position, radius: self.end };
        }
        let half = (self.field_of_view.clamp(FIELD_OF_VIEW[0], FIELD_OF_VIEW[1]) * 0.5).tan();
        let behind = if half > SMALLEST { 0.5 * self.near_width.max(SMALLEST) / half } else { 0.0 };
        cone_bounds(position, forward, self.field_of_view, self.end + behind, behind)
    }

    pub(crate) fn function_names(&self) -> &[FunctionName] {
        &self.names
    }

    /// Whether it changes with time alone where it is attached: an intensity on
    /// the clock that is not constant. A color without a named input stands.
    pub(crate) fn animates(&self) -> bool {
        runs_on_time(&self.intensity)
    }

    /// Whether one that an effect made changes with its age.
    pub(crate) fn ages(&self) -> bool {
        (self.color.input.is_none() && !self.color.function.is_constant()) || runs_on_time(&self.intensity)
    }
}

/// Whether `function` gives another value from moment to moment.
fn runs_on_time(function: &NamedFunction) -> bool {
    function.input.is_none() && function.function.as_constant().is_none()
}

/// The sphere round a cone `length` long from its tip, of full angle `angle`,
/// its tip `behind` `position` along `forward` (0x140D619A0). Under 120 degrees
/// it goes through the tip and the far rim, where that is smaller than a sphere
/// of the length about the tip.
fn cone_bounds(position: [f32; 3], forward: [f32; 3], angle: f32, length: f32, behind: f32) -> BoundingSphere {
    let mut sphere = (length, 0.0);
    if angle < 2.094_395_2 {
        let rim = 0.5 * length / (angle * 0.5).cos();
        if length > rim {
            sphere = (rim, rim);
        }
    }
    let (radius, along) = sphere;
    BoundingSphere { center: plus_scaled(position, forward, along - behind), radius }
}

/// A `cheap_light`, after its load step (Reach Sapien 0x141152BF0, Halo 4
/// Sapien 0x1412EF430, Halo 2 Anniversary's 0x1412EDFB0: the falloff from 0 to
/// 1). The scale it hangs on turns it on and off and, in Halo 4 and Halo 2
/// Anniversary, may be what its curves read; it never dims it.
#[derive(Debug, Clone)]
pub struct CheapLightDefinition {
    pub tag: TagReference,
    pub color: Arc<TagFunction>,
    pub intensity: Arc<TagFunction>,
    /// Halo 4 and Halo 2 Anniversary: `falloff end`.
    pub radius: Arc<TagFunction>,
    pub falloff: CheapFalloff,
    /// `near fade distance`, `far fade begin`, `far fade cutoff`, by which one
    /// that an effect made fades with the camera's distance. Reach has the first
    /// alone (`closeup fading distance`).
    pub fades: [f32; 3],
    /// Its curves run on time, not on the scale. Always so in Reach.
    pub on_time: bool,
}

/// How a cheap light falls off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CheapFalloff {
    /// Reach: `falloff` 0 to 1; ratio `1 / (radius x falloff)`, power 5.
    Share(f32),
    /// Halo 4 and Halo 2 Anniversary: the share of the radius where the falloff
    /// begins.
    BeginRatio(f32),
}

impl RuntimeTag for CheapLightDefinition {
    type Params = ();
    /// Beside the lights, under the effects.
    const LAYER: u8 = 38;

    fn build(cx: &BuildContext<'_>, _: &Self::Params) -> Result<Self, TagLoadError> {
        let unusable = |why: String| TagLoadError::NotUsable { file: format!("{}.cheap_light", cx.key().name), why: why.into() };
        let tag = cx.own()?;
        let root = tag.root();
        let function = |name: &str| {
            let function = root.descend(name).and_then(|holder| tag_function_at(&holder, "Mapping"));
            function.map(Arc::new).ok_or_else(|| unusable(format!("it has no `{name}` function")))
        };
        let (radius, falloff, fades) = match cx.game() {
            Some(GameId::HaloReach | GameId::CampaignEvolved) => (
                function("radius")?,
                CheapFalloff::Share(root.real("falloff").clamp(0.0, 1.0)),
                [root.real("closeup fading distance").max(0.0), 0.0, 0.0],
            ),
            Some(GameId::Halo4 | GameId::Halo2Amp) => (
                function("Falloff End")?,
                CheapFalloff::BeginRatio(root.real("Falloff Begin Ratio").clamp(0.0, 1.0)),
                ["near fade distance", "far fade begin", "far fade cutoff"].map(|name| root.real(name)),
            ),
            Some(GameId::HaloCe | GameId::Halo2 | GameId::Halo3 | GameId::Halo3Odst | GameId::Halo5 | GameId::HaloCeSpeartest) | None => {
                return Err(unusable("the kit's game has no cheap lights".to_owned()));
            }
        };
        Ok(Self {
            tag: own_reference(cx),
            color: function("color")?,
            intensity: function("intensity")?,
            radius,
            falloff,
            fades,
            on_time: root.field("function input").is_none_or(|input| input.enum_is("time/age")),
        })
    }

    fn heap_bytes(&self) -> usize {
        3 * size_of::<TagFunction>()
    }
}

impl CheapLightDefinition {
    /// It as it shines `now`. One an object attaches (`render_object_attachments`,
    /// Halo 4 X360 0x82AD1AE8, MCC 0x14090E933): dark while its two scales
    /// multiply to 0; its curves on render time or on that product; tinted by
    /// the change color. One of an effect's part (Reach 0x140372B60;
    /// `EffectsSubmitCheapAttachment`, Halo 4 X360 0x82F0A568), whose `now.age`
    /// is the share of its event that is over: its curves on that or on the
    /// effect's scale, no tint and no gate.
    pub(crate) fn lit(&self, now: &CarriedNow<'_>) -> Option<LitLight> {
        let input = if now.made_by_effect {
            if self.on_time { now.age } else { now.scales[0].or_zero() }
        } else {
            let scale = now.scales[0].or_zero() * now.scales[1].or_zero();
            if scale <= 0.0 {
                return None;
            }
            if self.on_time { game_time_input(TimeWrap::Seconds7200, now.time) } else { scale }
        };
        let radius = self.radius.evaluate(input, 1.0);
        if radius <= SMALLEST {
            return None;
        }
        let (color, intensity) = (self.color.evaluate_color(input, 1.0), self.intensity.evaluate(input, 1.0));
        let tint = tint_of(now);
        let color = [color.red * tint[0], color.green * tint[1], color.blue * tint[2]].map(|channel| channel * intensity);
        let [position, ..] = place_of(now);
        match self.falloff {
            // `add_cheap_screenspace_light_to_draw_list` asks for a channel
            // above 0, not above the 0.01 of a `light`.
            CheapFalloff::Share(share) => color.iter().any(|channel| *channel > 0.0).then(|| {
                let wide = radius * share;
                let ratio = if wide >= SMALLEST { 1.0 / wide } else { 0.0 };
                LitLight::Reach(ReachLitLight {
                    method: ReachLightMethod::Screenspace,
                    specular: false,
                    frustum: false,
                    cheap: true,
                    origin: position,
                    position,
                    forward: [1.0, 0.0, 0.0],
                    up: [0.0, 0.0, 1.0],
                    color,
                    falloff_power: 5.0,
                    attenuation: [radius, ratio, -2.0, 1.0],
                    rotation: [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
                    range: [radius, 0.0],
                    // An object's cheap light does not fade by the camera.
                    near_fading: if now.made_by_effect { self.fades[0] } else { 0.0 },
                    gel: None,
                })
            }),
            CheapFalloff::BeginRatio(begin) => H4LitLight::cheap(position, color, begin * radius, radius).map(LitLight::Halo4),
        }
    }

    /// The sphere it lights `now`.
    pub(crate) fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        let radius = match self.lit(now) {
            Some(LitLight::Reach(lit)) => lit.range[0],
            Some(LitLight::Halo4(lit)) => lit.end,
            Some(LitLight::Halo1(_) | LitLight::Halo2(_) | LitLight::Halo3(_)) | None => 0.0,
        };
        let [center, ..] = place_of(now);
        BoundingSphere { center, radius }
    }

    /// How much of one that an effect made a camera `distance` away sees in Halo
    /// 4 and Halo 2 Anniversary (`EffectsSubmitCheapAttachment`, X360
    /// 0x82F0A568): under a near fade distance none, at twice that all; from the
    /// far fade's begin to its cutoff less and less. Reach's near fade stands in
    /// the lit light.
    pub fn camera_fade(&self, distance: f32) -> f32 {
        let [near, begin, cutoff] = match self.falloff {
            CheapFalloff::Share(_) => return 1.0,
            CheapFalloff::BeginRatio(_) => self.fades,
        };
        let mut scale = 1.0;
        if near > SMALLEST {
            scale *= (distance / near - 1.0).clamp(0.0, 1.0);
        }
        if begin >= 0.0 && cutoff > begin {
            scale *= (1.0 - (distance - begin) / (cutoff - begin)).clamp(0.0, 1.0);
        }
        if scale <= SMALLEST { 0.0 } else { scale }
    }

    /// Whether it changes with time alone where it is attached.
    pub(crate) fn animates(&self) -> bool {
        // The color by the whole test with its colour stops (Halo 3 Sapien
        // 0x140474A90), the scalars by their curves.
        self.on_time && (!self.color.is_constant() || [&self.intensity, &self.radius].iter().any(|curve| curve.as_constant().is_none()))
    }
}

/// A light as one frame draws it, whatever its method.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachLitLight {
    pub method: ReachLightMethod,
    pub specular: bool,
    pub frustum: bool,
    /// Exposure the screen-space pass folds into the color, at the frame's
    /// stops: tag lights take `g_exposure.r`, cheap lights the exposure whole.
    pub cheap: bool,
    /// The volume's origin: the light, or a frustum's tip behind it.
    pub origin: [f32; 3],
    /// The light itself, which inline lights take.
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// Its marker's up; [`light_axes`] makes it square to the forward.
    pub up: [f32; 3],
    /// Intensity in.
    pub color: [f32; 3],
    /// `light_colour_falloff_power.w`: the cone's falloff power.
    pub falloff_power: f32,
    /// `light_attenuation`: where it ends, from its origin; `1 / (end -
    /// start)`; the cone's cosine cutoff; and the cone's falloff ratio.
    pub attenuation: [f32; 4],
    /// `light_rotation`'s three rows.
    pub rotation: [[f32; 3]; 3],
    /// For an inline light: `end`, `start`.
    pub range: [f32; 2],
    /// `near fading distance`, or of an effect's cheap light `closeup fading
    /// distance`.
    pub near_fading: f32,
    pub gel: Option<TagImage>,
}

/// `light_attenuation`'s cone terms: the cosine cutoff, and the falloff ratio.
/// A sphere's cutoff of -2 leaves every direction full.
pub fn cone(frustum: bool, field_of_view: f32, hotspot: f32) -> [f32; 2] {
    if !frustum {
        return [-2.0, 1.0];
    }
    let cutoff = (field_of_view * 0.5).cos();
    let spread = (hotspot * 0.5).cos() - cutoff;
    [cutoff, if spread >= SMALLEST { 1.0 / spread } else { 1.0 }]
}

impl ReachLitLight {
    /// `add_simple_light_callback`'s five rows of `simple_lights`: no tip
    /// behind the light, and the color unexposed, as the static pass exposes
    /// itself.
    pub fn simple_light_rows(&self) -> [[f32; 4]; 5] {
        let [end, start] = self.range;
        let end = if end <= 0.0 { 5.0 } else { end };
        let [_, _, cutoff, ratio] = self.attenuation;
        let [x, y, z] = self.position;
        let [i, j, k] = self.forward;
        let [r, g, b] = self.color;
        [
            [x, y, z, 0.0],
            [-i, -j, -k, 0.0],
            [r, g, b, 0.0],
            [cutoff, ratio, self.falloff_power, 0.0],
            [end * end, end, 1.0 / (end - start).max(SMALLEST), 0.0],
        ]
    }
}

/// `build_simple_light_draw_list`: the inline lights the static pass reads,
/// as many as the throttles allow.
pub fn inline_rows(lit: &[ReachLitLight]) -> Vec<[[f32; 4]; 5]> {
    lit.iter()
        .filter(|light| light.method == ReachLightMethod::Inline)
        .take(MOST_INLINE_LIGHTS.min(SIMPLE_LIGHT_ROWS))
        .map(ReachLitLight::simple_light_rows)
        .collect()
}

/// The light's left and up square to its forward, as
/// `render_screenspace_light` (Reach X360 0x826A1270) builds its matrix
/// through `real_vector3d_build_axes_from_vectors` (0x82D57860): left is
/// `up × forward`, and up is made square again as `forward × left`.
/// `render_screenspace_light_internal` (0x826A06E8) fills `light_rotation`
/// from them. An up along the forward falls back on world up, or on world
/// forward for a light facing straight up or down.
pub fn light_axes(forward: [f32; 3], up: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let tiny = |a: [f32; 3]| a.iter().map(|axis| axis * axis).sum::<f32>() < 1e-12;
    let mut left = cross(up, forward);
    if tiny(left) {
        let world = if forward[0] == 0.0 && forward[1] == 0.0 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        };
        left = cross(world, forward);
    }
    let left = unit_unless_under_micro(left);
    let up = unit_unless_under_micro(cross(forward, left));
    (left, up)
}

/// Whether a lit light draws as a screen-space light: a tag light whose
/// method is `Screenspace` (a cheap light draws as its own sphere).
pub fn draws_in_screen_space(lit: &ReachLitLight) -> bool {
    lit.method == ReachLightMethod::Screenspace && !lit.cheap
}

/// How much brighter a cheap light's color is exposed than a tag light's:
/// `render_cheap_screenspace_lights` takes the exposure whole, a tag light
/// `g_exposure.r`, the exposure three stops down, as the HDR target holds it.
pub fn cheap_exposure_ratio() -> f32 {
    8.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::lights::tests::{curve, now};
    use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
    use crate::tag_files::test_kits;
    use blam_tags::{TagFieldData, TagFile};

    fn white() -> Arc<TagFunction> {
        // A constant color, every channel full.
        let mut bytes = [0u8; 32];
        bytes[0] = 1;
        bytes[4..8].fill(0xFF);
        Arc::new(TagFunction::parse(&bytes).expect("a color"))
    }

    fn unnamed(function: Arc<TagFunction>) -> NamedFunction {
        NamedFunction { input: FunctionName::NONE, range: FunctionName::NONE, function }
    }

    fn light(intensity: Arc<TagFunction>, destroy_after: f32) -> ReachLightDefinition {
        ReachLightDefinition {
            tag: TagReference { group: None, path: String::new() },
            method: ReachLightMethod::Screenspace,
            first_person_only: false,
            always_on_for_weapon: false,
            specular: false,
            shadow_casting: false,
            frustum: false,
            end: 5.0,
            start: 1.0,
            near_width: 0.0,
            height_scale: 1.0,
            field_of_view: 0.0,
            hotspot: 0.0,
            falloff_speed: 5.0,
            near_fading: 0.0,
            shadow_cutoff: 0.0,
            color: unnamed(white()),
            intensity: unnamed(intensity),
            intensity_scale: 1.0,
            gel: None,
            destroy_after,
            flare: None,
            priority: LightPriority { near: 4.0, far: -0.5, power: 1.0 },
            never_priority_cull: false,
            names: Vec::new(),
        }
    }

    /// The scale of the attachment dims a `light` and turns it off; a cheap
    /// light it only turns off. An effect's light knows neither scale nor color.
    #[test]
    fn a_scale_dims_a_light_and_only_switches_a_cheap_one() {
        let attached = now(FunctionsAt::EMPTY, false);
        let off = CarriedNow { scales: [FunctionValue::OFF, FunctionValue::ON], ..attached };
        let made = now(FunctionsAt::EMPTY, true);
        let steady = light(curve(Some(2.0)), 0.0);
        assert_eq!(steady.lit(&attached).map(|lit| lit.color), Some([1.0, 0.5, 0.0]));
        assert_eq!(steady.lit(&made).map(|lit| lit.color), Some([2.0; 3]));
        assert!(steady.lit(&off).is_none());
        let cheap = CheapLightDefinition {
            tag: TagReference { group: None, path: String::new() },
            color: white(),
            intensity: curve(Some(2.0)),
            radius: curve(Some(4.0)),
            falloff: CheapFalloff::Share(0.5),
            fades: [3.0, 0.0, 0.0],
            on_time: true,
        };
        let lit = |now: &CarriedNow<'_>| match cheap.lit(now) {
            Some(LitLight::Reach(lit)) => Some((lit.color, lit.attenuation, lit.near_fading)),
            _ => None,
        };
        assert_eq!(lit(&attached), Some(([2.0, 1.0, 0.0], [4.0, 0.5, -2.0, 1.0], 0.0)));
        assert_eq!(lit(&made), Some(([2.0; 3], [4.0, 0.5, -2.0, 1.0], 3.0)));
        assert_eq!(lit(&off), None);
        assert_eq!(cheap.reach(&attached).radius, 4.0);
        let fading = CheapLightDefinition { falloff: CheapFalloff::BeginRatio(0.5), fades: [2.0, 10.0, 20.0], ..cheap };
        assert_eq!([2.0, 3.0, 8.0, 15.0, 20.0].map(|distance| fading.camera_fade(distance)), [0.0, 0.5, 1.0, 0.5, 0.0]);
    }

    /// An old tag is brought up as it loads (Sapien 0x141152240): the method by
    /// its first flag, a start at a third of the end, the hotspot at most 30
    /// degrees, ten times the intensity where it has no diffusion, a falloff of
    /// 5. A tag of today keeps its numbers.
    #[test]
    fn an_old_light_is_brought_up_to_date() {
        let read = |version: i8| {
            let mut tag = TagFile::new(blam_tags::test_kits::definition("haloreach_mcc/light.json")).expect("a definition");
            let mut set = |name: &str, value: TagFieldData| {
                let mut root = tag.root_mut();
                root.field_path_mut(name).expect("a field of the light").set(value).expect("a value");
            };
            set("version", TagFieldData::CharInteger(version));
            set("attenuation end distance", TagFieldData::Real(6.0));
            set("frustum field of view", TagFieldData::Real(170.0));
            for name in ["color/Mapping/data", "intensity/Mapping/data"] {
                set(name, TagFieldData::Data(vec![0; 32]));
            }
            let kit = test_kits::documents(GameId::HaloReach, vec![(b"ligh", r"lights\old", tag)]);
            let tags = kit.tags();
            let made = tags.runtime::<crate::objects::light_definitions::LightDefinition>((b"ligh", r"lights\old"), &()).expect("a light");
            let crate::objects::light_definitions::LightDefinition::Reach(light) = &*made else { panic!("not a light of Reach") };
            (light.method, light.start, light.hotspot.to_degrees().round(), light.falloff_speed, light.intensity_scale, light.field_of_view.to_degrees().round())
        };
        assert_eq!(read(0), (ReachLightMethod::Inline, 2.0, 30.0, 5.0, 10.0, 160.0));
        assert_eq!(read(4), (ReachLightMethod::Screenspace, 0.0, 0.0, 0.0, 1.0, 160.0));
    }

    #[test]
    fn a_sphere_has_no_cone_and_a_frustum_closes_at_half_its_angle() {
        assert_eq!(cone(false, 1.0, 0.5), [-2.0, 1.0]);
        let [cutoff, ratio] = cone(true, 1.0, 0.5);
        assert!((cutoff - 0.5f32.cos()).abs() < 1e-6);
        assert!((ratio - 1.0 / (0.25f32.cos() - 0.5f32.cos())).abs() < 1e-3);
        assert_eq!(cone(true, 1.0, 1.0)[1], 1.0, "no spread falls back to 1");
    }

    /// The rotation's second row is the light's left, `up x forward`, and its
    /// up is made square to the forward.
    #[test]
    fn a_lights_axes_are_its_left_and_a_square_up() {
        let (left, up) = light_axes([1.0, 0.0, 0.0], [0.3, 0.0, 1.0]);
        assert!((left[1] - 1.0).abs() < 1e-6 && left[0].abs() < 1e-6, "{left:?}");
        assert!((up[2] - 1.0).abs() < 1e-6 && up[0].abs() < 1e-6, "{up:?}");
        // Up along the forward falls back on world up.
        let (left, _) = light_axes([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!((left[1] - 1.0).abs() < 1e-6, "{left:?}");
        // A light facing straight up falls back on world forward.
        let (left, _) = light_axes([0.0, 0.0, 1.0], [0.0, 0.0, 1.0]);
        assert!((left[1] + 1.0).abs() < 1e-6, "{left:?}");
    }

    /// A frustum light with no field of view still hands the pass finite
    /// rotation rows, and a light on a node posed at twice its size faces
    /// along unit axes.
    #[test]
    fn a_frustum_with_no_angle_and_a_scaled_node_give_finite_unit_axes() {
        let narrow = ReachLightDefinition { frustum: true, field_of_view: 0.0, ..light(curve(Some(1.0)), 0.0) };
        let mut doubled = now(FunctionsAt::EMPTY, false);
        doubled.frame = [2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 5.0, 6.0, 7.0];
        let lit = narrow.lit(&doubled).expect("a white light gives light");
        assert!(lit.rotation.iter().flatten().all(|value| value.is_finite()), "{:?}", lit.rotation);
        assert_eq!(lit.forward, [1.0, 0.0, 0.0]);
        assert!(lit.attenuation.iter().all(|value| value.is_finite()), "{:?}", lit.attenuation);
    }
}
