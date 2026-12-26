//! Halo 4's and Halo 2 Anniversary's `light` tag (`Midnight_Light_Parameters`),
//! and a light on an object or from an effect's part as a frame has it. Each is
//! drawn after the static lighting as a screen-space light
//! (`RenderSSLightInternal`, X360 0x83AE2910) through `rasterizer_globals`'
//! explicit shader 187 `gobo_specular` (artistic) or 204
//! `pointphysicallycorrect`, added into the light. The `cheap_light` tag is with
//! Reach's ([`CheapLightDefinition`](crate::objects::object_lights_reach::CheapLightDefinition)).

use crate::effects::effect_world::CarriedNow;
use crate::effects::lens_flares::LensFlareDefinition;
use crate::math::function_definitions::NamedFunction;
use crate::objects::lights::{own_reference, place_of, reference_of, tint_of};
use crate::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4GoboPlacement, Halo4GoboTile};
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::BuildContext;
use blam_tags::TagStruct;
use blam_tags::math::real_math::{BoundingSphere, cross, plus_scaled};
use blam_tags_definitions::runtime::TagReference;
use std::f32::consts::PI;
use std::sync::Arc;

pub const SMALLEST: f32 = 1e-4;
/// An attached light's datum `+20`, which `light_new_attached` (X360
/// 0x84AC4B50) leaves at -1 and nothing on its path writes: its age and its
/// functions' input count from there, not from when it came on.
pub const ATTACHED_CREATION_TICK: f32 = -1.0;
/// `RenderSSLightInternal`'s angle falloff power, `c[4].w`, for every light.
pub const SPOT_POWER: f32 = 2.0;
/// `EvaluateIntensity`'s range (0x14131F000); every other function has 1.
const INTENSITY_RANGE: f32 = 0.5;

/// `RenderSSLightInternal`'s technique bits: the place among
/// `MAKE_SS_LIGHT_TECHNIQUE`'s sixteen.
pub const TECHNIQUE_SPOT: usize = 4;
pub const TECHNIQUE_SPECULAR: usize = 8;

/// `rasterizer_globals`' explicit shaders the lights draw with.
pub const GOBO_SPECULAR: usize = 187;
pub const POINT_PHYSICALLY_CORRECT: usize = 204;

/// A light's function: `light_function`, its `Mapping` beside the names of
/// what drives it.
#[derive(Debug, Clone)]
pub struct H4LightFunction(pub NamedFunction);

impl std::ops::Deref for H4LightFunction {
    type Target = NamedFunction;

    fn deref(&self) -> &NamedFunction {
        &self.0
    }
}

impl H4LightFunction {
    pub fn read(root: TagStruct<'_>, name: &str) -> Option<Self> {
        NamedFunction::read(root, name).map(Self)
    }

    /// `light_function::EvaluateFunction` (X360 0x84BCA490): a named input
    /// or range is looked up on object -1, which never answers here (no
    /// level, no interpolators), so a named input reads 0 and a named range
    /// keeps `range`; an unnamed input is `game seconds - at`.
    pub fn evaluate(&self, time: f32, at: f32, range: f32) -> f32 {
        let input = if self.input.is_none() {
            time - at
        } else {
            0.0
        };
        self.function.evaluate(input, range)
    }

    pub fn animates(&self) -> bool {
        self.input.is_none() && self.function.as_constant().is_none()
    }

    /// `light_function::IsDefault` (X360 0x84BCA4F8): an identity mapping
    /// that names neither input nor range.
    pub fn is_default(&self) -> bool {
        self.function.function_type() == blam_tags::FunctionType::Identity
            && self.input.is_none()
            && self.range.is_none()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H4LightKind {
    Point,
    Spot,
    /// Not attached to objects in the kit, and not drawn.
    Directional,
}

/// A `light` tag, by field name: the kit's layouts differ from the
/// definitions'.
#[derive(Debug, Clone)]
pub struct H4LightDefinition {
    pub tag: TagReference,
    pub kind: H4LightKind,
    /// `Lighting Mode` 0: shader 204.
    pub physical: bool,
    pub color: [f32; 3],
    pub target_color: [f32; 3],
    pub interpolation: Option<H4LightFunction>,
    pub intensity: H4LightFunction,
    pub end: H4LightFunction,
    pub start: f32,
    /// Degrees, whole angle.
    pub inner: f32,
    pub outer: H4LightFunction,
    /// `Camera Distance Fade Start` and `End`.
    pub fade: [f32; 2],
    pub screenspace: bool,
    pub specular: f32,
    pub diffuse: f32,
    pub first_person_only: bool,
    /// Whether it shines on a weapon that nobody holds, too.
    pub always_on_for_weapon: bool,
    pub never_priority_cull: bool,
    /// `Cinema Only`: a datum of it is not drawn while no cinematic plays.
    pub cinema_only: bool,
    pub shadow_casting: bool,
    /// Seconds an effect's light lives; 0 or less: for good.
    pub destroy_after: f32,
    pub gobo: Option<TagReference>,
    /// Radians, at game time 0.
    pub gobo_rotation: f32,
    /// How the gobo lies in the light besides, at game time 0.
    pub gobo_placement: Halo4GoboPlacement,
    /// `Lens Flare` (definition `+416`, `light_submit_lens_flares`).
    pub flare: Option<Arc<LensFlareDefinition>>,
    /// The gobo's `Rotation`, which runs on.
    spin: Option<H4LightFunction>,
    /// The game's ticks a second, which an attached light's age counts its
    /// creation tick in.
    tick_rate: f32,
}

impl H4LightDefinition {
    pub(crate) fn read(cx: &BuildContext<'_>) -> Result<Self, TagLoadError> {
        let unusable = |why: String| TagLoadError::NotUsable { file: format!("{}.light", cx.key().name), why: why.into() };
        let tag = cx.own()?;
        let root = tag.root().descend("Midnight_Light_Parameters").ok_or_else(|| unusable("it has no `Midnight_Light_Parameters`".to_owned()))?;
        let is = |name: &str, option: &str| root.field(name).is_some_and(|field| field.enum_is(option));
        let flagged = |wanted: &str| root.has_flag("flags", wanted);
        let function = |name: &str| H4LightFunction::read(root, name).ok_or_else(|| unusable(format!("it has no `{name}` function")));
        let spin = H4LightFunction::read(root, "Rotation");
        let at_rest = |function: Option<&H4LightFunction>| function.map_or(0.0, |function| function.evaluate(0.0, 0.0, 1.0));
        let gobo_placement = Halo4GoboPlacement {
            rotation: at_rest(spin.as_ref()).to_radians(),
            aspect: root.real("Aspect Ratio"),
            tile: if is("Tile Behavior", "Repeat") {
                Halo4GoboTile::Repeat
            } else if is("Tile Behavior", "Mirror") {
                Halo4GoboTile::Mirror
            } else {
                Halo4GoboTile::Clamp
            },
            repeat: ["Repeat X", "Repeat Y"].map(|name| root.real(name)),
            offset: ["Offset X", "Offset Y"].map(|name| at_rest(H4LightFunction::read(root, name).as_ref())),
        };
        Ok(Self {
            tag: own_reference(cx),
            kind: if is("Light Type", "Spot") {
                H4LightKind::Spot
            } else if is("Light Type", "Directional") {
                H4LightKind::Directional
            } else {
                // Area and sun draw as points (`MidnightLightFromDefinition`).
                H4LightKind::Point
            },
            physical: is("Lighting Mode", "Physically Correct"),
            color: root.rgb("Light Color"),
            target_color: root.rgb("Target Color"),
            interpolation: H4LightFunction::read(root, "Interpolation Function"),
            intensity: function("Intensity")?,
            end: function("Distance Attenuation End")?,
            start: root.real("Distance Attenuation Start"),
            inner: root.real("Inner Cone Angle"),
            outer: function("Outer Cone End")?,
            fade: [root.real("Camera Distance Fade Start"), root.real("Camera Distance Fade End")],
            screenspace: is("Screenspace Light", "On"),
            specular: f32::from(u8::from(is("Specular Contribution", "On"))),
            diffuse: f32::from(u8::from(is("Diffuse Contribution", "On"))),
            first_person_only: flagged("render first person only"),
            always_on_for_weapon: flagged("always on for weapon"),
            never_priority_cull: flagged("never priority cull"),
            cinema_only: cinema_only(root),
            shadow_casting: flagged("shadow casting"),
            destroy_after: root.real("destroy light after"),
            gobo: root.reference("Gobo Tag Path").map(reference_of),
            gobo_rotation: gobo_placement.rotation,
            gobo_placement,
            flare: root.reference("Lens Flare").and_then(|flare| cx.noted(cx.runtime::<LensFlareDefinition>(flare, &()))),
            spin,
            tick_rate: cx.rules().time.tick_rate,
        })
    }

    /// It as it shines `now`, or none while it gives no light: the light datum's
    /// color, then `MidnightLightFromDefinition` (X360 0x83AE3488, MCC
    /// 0x1408DD5A0), whose functions run on `game seconds - (float)creation
    /// tick` at range 1, mixing units as the code does. The camera's distance
    /// is the view's to add ([`Self::camera_fade`]).
    pub(crate) fn lit(&self, now: &CarriedNow<'_>) -> Option<H4LitLight> {
        // `AddDatumLightToDrawList` (X360 0x82A27E10) asks
        // `light_color_too_dark` of the datum's color before the target color
        // is mixed in, so an interpolation cannot light a dark light.
        let mut color = self.datum_color(now).filter(|color| !too_dark(*color))?;
        let (time, created) = (now.time as f32, created(now));
        let end = self.end.evaluate(time, created, 1.0);
        let outer = self.outer.evaluate(time, created, 1.0).to_radians();
        if end <= SMALLEST || outer <= SMALLEST {
            return None;
        }
        // `EvaluateColorInterpolant` (X360 0x84BCA628): none while default.
        let interpolant = self
            .interpolation
            .as_ref()
            .filter(|function| !function.is_default())
            .map_or(0.0, |function| function.evaluate(time, created, 1.0));
        if interpolant > 0.0 {
            let target = self.intensity.evaluate(time, created, INTENSITY_RANGE);
            color = std::array::from_fn(|axis| (1.0 - interpolant) * color[axis] + interpolant * target * self.target_color[axis]);
        }
        let spot = self.kind == H4LightKind::Spot;
        // A spot that is neither screen space nor physically correct draws
        // forward, re-rendering what it lights (`RenderSpotlightInternal`),
        // which is not built; no kit object at rest has one.
        if spot && !self.screenspace && !self.physical {
            return None;
        }
        let [position, forward, up] = place_of(now);
        // The gobo turns with the light's own time (Halo 4 Sapien 0x14131F060,
        // 0x140C5E240).
        let turn = || self.spin.as_ref().map_or(self.gobo_rotation, |spin| spin.evaluate(time, created, 1.0).to_radians());
        Some(H4LitLight {
            physical: self.physical,
            spot,
            specular: self.specular,
            diffuse: self.diffuse,
            position,
            forward,
            up,
            color,
            start: self.start.min(end),
            end,
            outer,
            inner: self.inner.to_radians().min(outer),
            gobo: self.gobo.as_ref().filter(|_| spot).map(|gobo| (gobo.clone(), turn())),
        })
    }

    /// The light datum's color `now`; none for a directional light, which no
    /// kit object attaches, and for an attached one whose scale is off.
    fn datum_color(&self, now: &CarriedNow<'_>) -> Option<[f32; 3]> {
        if self.kind == H4LightKind::Directional {
            return None;
        }
        let time = now.time as f32;
        if now.made_by_effect {
            // `EffectsSubmitCheapAttachment` (X360 0x82F0A568, MCC
            // 0x14036B960): `EvaluateIntensity(definition, 0, 1)`, no change
            // color and no scale; `AddMarkerLightToDrawList` (MCC 0x1408DB390)
            // makes the light at time 0.
            let intensity = self.intensity.evaluate(time, 0.0, 1.0);
            return Some(self.color.map(|channel| channel * intensity));
        }
        // While its scale is off a light gives none, `force always on` or not.
        // `attachments_update` (X360 0x84A4E458) creates the light while the
        // flag is set or the scale answers. A forced one lives on, but
        // `light_update_state` (0x84AC6788) multiplies its intensity by the
        // scale every update, so its color is 0, and
        // `light_update_active_status` (0x84AC6B28) leaves it inactive. The
        // secondary scale never reaches a light.
        let scale = now.scales[0].or_zero();
        if scale <= 0.0 {
            return None;
        }
        // `light_update_state` hands `EvaluateIntensity` the light's age in
        // seconds, from game ticks less its creation tick. A function that names
        // a driver goes through `EvaluateFunction`, and `GetFunctionInput` (X360
        // 0x84BCA380) reads an unnamed input as the game time less that age: the
        // creation time, which stays put.
        let age = (time * self.tick_rate - ATTACHED_CREATION_TICK) / self.tick_rate;
        let named = !self.intensity.input.is_none() || !self.intensity.range.is_none();
        let intensity = if named {
            self.intensity.evaluate(time, age, INTENSITY_RANGE)
        } else {
            self.intensity.function.evaluate(age, INTENSITY_RANGE)
        };
        let tint = tint_of(now);
        Some(std::array::from_fn(|axis| self.color[axis] * tint[axis] * intensity * scale))
    }

    /// What its lens flare takes from it `now`: the color of its datum and the
    /// value of its primary scale, which that color has in it already (Halo 4
    /// Sapien 0x1412FBBC0 reads what 0x1412FC7B0 wrote; Halo 2 Anniversary
    /// 0x1412FA740, 0x1412FB330). Neither the target color nor the cone nor the
    /// way the light draws has a say. None for an effect's light, which is
    /// drawn without a datum (0x1406486C0), and for one that is not active and
    /// visible (0x1412FBEB0).
    pub(crate) fn flare_glow(&self, now: &CarriedNow<'_>) -> Option<([f32; 3], f32)> {
        if now.made_by_effect || self.reach(now).radius <= SMALLEST {
            return None;
        }
        let color = self.datum_color(now).filter(|color| !too_dark(*color))?;
        Some((color, now.scales[0].or_zero()))
    }

    /// How much of the light a camera `distance` away sees (`ApplyThrottles`,
    /// Halo 4 Sapien 0x140C5BB20): all up to the fade's start, none from its end
    /// on; an end of 0 never fades.
    pub fn camera_fade(&self, distance: f32) -> f32 {
        let [start, end] = self.fade;
        if end != 0.0 && distance >= end {
            0.0
        } else if distance > start && end > start {
            1.0 - (distance - start) / (end - start)
        } else {
            1.0
        }
    }

    /// The light's bounds `now` (halo4_tag_test 0x140E60E30 with 0x140E5F250
    /// and 0x140E5D580): a point's position and its `Distance Attenuation End`;
    /// a spot's cone of its `Inner Cone Angle` (the angle that code reads,
    /// definition `+120`), as long as the end plus the `Distance Attenuation
    /// Start` (its apex that far behind, which the center does not step back
    /// by; [`cone_sphere`]).
    pub(crate) fn reach(&self, now: &CarriedNow<'_>) -> BoundingSphere {
        let [position, forward, _] = place_of(now);
        let end = self.end_at(now);
        if self.kind != H4LightKind::Spot {
            return BoundingSphere { center: position, radius: end };
        }
        let angle = 2.0 * (self.inner.to_radians() * 0.5).tan().atan();
        cone_sphere(position, forward, angle, end + self.start)
    }

    /// The last place it is looked for (Halo 4 Sapien 0x1412FB0C0): its
    /// attenuation end past the center of its `bounds`.
    pub(crate) fn beyond(&self, now: &CarriedNow<'_>, bounds: &BoundingSphere) -> [f32; 3] {
        let [_, forward, _] = place_of(now);
        plus_scaled(bounds.center, forward, self.end_at(now))
    }

    fn end_at(&self, now: &CarriedNow<'_>) -> f32 {
        self.end.evaluate(now.time as f32, created(now), 1.0)
    }

    /// Whether it changes with time alone where it is attached.
    pub(crate) fn animates(&self) -> bool {
        // A point's cone only gates it, and an open one stays open; a gobo is a
        // spot's.
        let spot = self.kind == H4LightKind::Spot;
        [&self.intensity, &self.end].into_iter().any(|function| function.animates())
            || spot && self.outer.animates()
            || spot && self.gobo.is_some() && self.spin.as_ref().is_some_and(H4LightFunction::animates)
            || self.interpolation.as_ref().is_some_and(|function| !function.is_default() && function.animates())
    }
}

/// When a light counts as made: an attached one at [`ATTACHED_CREATION_TICK`],
/// an effect's at 0.
fn created(now: &CarriedNow<'_>) -> f32 {
    if now.made_by_effect { 0.0 } else { ATTACHED_CREATION_TICK }
}

/// A light as one frame draws it: a `MidnightLight` on the draw list.
#[derive(Debug, Clone, PartialEq)]
pub struct H4LitLight {
    pub physical: bool,
    pub spot: bool,
    pub specular: f32,
    pub diffuse: f32,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub color: [f32; 3],
    pub start: f32,
    pub end: f32,
    /// Radians, whole angles.
    pub outer: f32,
    pub inner: f32,
    /// What a spot throws, turned by so many radians.
    pub gobo: Option<(TagReference, f32)>,
}

/// `light_color_too_dark` (X360 0x829ECEE8).
pub fn too_dark(color: [f32; 3]) -> bool {
    color.iter().map(|channel| channel.abs()).sum::<f32>() <= SMALLEST
}

/// The bounding sphere of a cone of full angle `angle`, `length` long from
/// `position` along the unit `forward` (Halo 4 Sapien `0x1412FC250`): under
/// 90° the sphere through the far rim and the apex, under 180° the one round
/// the far rim, else a sphere of the length about the apex.
fn cone_sphere(position: [f32; 3], forward: [f32; 3], angle: f32, length: f32) -> BoundingSphere {
    let (sine, cosine) = (angle * 0.5).sin_cos();
    let (radius, along) = if angle >= PI {
        (length, 0.0)
    } else if angle >= PI * 0.5 {
        (sine * length, cosine * length)
    } else {
        let rim = length / (2.0 * cosine);
        (rim, rim)
    };
    BoundingSphere { center: plus_scaled(position, forward, along), radius }
}

/// How a light is added into the light: `SetBlendReturnColor` (MCC): added
/// while any channel is above zero, else taken away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H4LightBlend {
    Add,
    Subtract,
}

impl H4LitLight {
    /// A `cheap_light` (`AddCheapLightToDrawList`, X360 0x829ECB78): an
    /// artistic, diffuse-only point; none when too dark or without a reach.
    pub(crate) fn cheap(position: [f32; 3], color: [f32; 3], start: f32, end: f32) -> Option<Self> {
        if too_dark(color) || end <= SMALLEST {
            return None;
        }
        Some(Self {
            physical: false,
            spot: false,
            specular: 0.0,
            diffuse: 1.0,
            position,
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color,
            start,
            end,
            outer: 2.0 * PI,
            inner: 2.0 * PI,
            gobo: None,
        })
    }

    /// The technique among the shader's sixteen, less the bits of the gobo and
    /// the shadow, whose pictures are the pass's: the spot falloff while the
    /// cone closes, specular when asked for.
    pub fn technique(&self) -> usize {
        let mut technique = 0;
        if self.spot && (self.outer * 0.5).cos() >= SMALLEST {
            technique |= TECHNIQUE_SPOT;
        }
        if self.specular > SMALLEST {
            technique |= TECHNIQUE_SPECULAR;
        }
        technique
    }

    pub fn blend(&self) -> H4LightBlend {
        if self.color.iter().any(|channel| *channel > 0.0) {
            H4LightBlend::Add
        } else {
            H4LightBlend::Subtract
        }
    }

    /// `ps_screen_space_light_constants`' fourteen registers
    /// (`RenderSSLightInternal`). `pixel_to_world` is the
    /// matrix that takes `(pixel x, pixel y, depth, 1)` to the world less
    /// the light; `exposure` is `ps_view_exposure.x`.
    pub fn constants(
        &self,
        pixel_to_world: &[[f32; 4]; 4],
        eye: [f32; 3],
        exposure: f32,
    ) -> [[f32; 4]; 14] {
        let (ratio, end) = if self.physical {
            // `ComputePhysicalRadius` (X360 0x829C21E0).
            let brightest = self
                .color
                .iter()
                .fold(0.0f32, |most, channel| most.max(channel.abs()));
            (1.0, (brightest / PI).sqrt())
        } else {
            // A tag whose start is at or past its end has no ramp; held
            // short of a divide by zero, as Reach's tag lights are.
            (1.0 / (self.end - self.start).max(SMALLEST), self.end)
        };
        let (outer, inner) = if self.spot {
            (self.outer, self.inner)
        } else {
            (2.0 * PI, 2.0 * PI)
        };
        let mut cutoff = (outer * 0.5).cos();
        let falloff_ratio = if cutoff < SMALLEST {
            cutoff = 0.0;
            f32::MAX
        } else {
            let spread = (inner * 0.5).cos() - cutoff;
            if spread > SMALLEST {
                1.0 / spread
            } else {
                f32::MAX
            }
        };
        let exposure = if self.physical {
            exposure / PI
        } else {
            exposure
        };
        let [r, g, b] = self.color.map(|channel| channel.abs() * exposure);
        // `BuildGoboRotationMatrix` (X360 0x83AE1508): a point's frame is the
        // world's axes; a spot's is its marker's.
        let (forward, up) = if self.spot {
            (self.forward, self.up)
        } else {
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0])
        };
        let left = cross(up, forward);
        let (a, bb) = if self.spot {
            let cot = 1.0 / (outer * 0.5).tan();
            (cot, cot)
        } else {
            (1.0, 1.0)
        };
        let row = |side: [f32; 3], by: f32, w: f32| {
            [
                0.5 * (forward[0] - side[0] * by),
                0.5 * (forward[1] - side[1] * by),
                0.5 * (forward[2] - side[2] * by),
                w,
            ]
        };
        let column = |at: usize| {
            [
                pixel_to_world[0][at],
                pixel_to_world[1][at],
                pixel_to_world[2][at],
                pixel_to_world[3][at],
            ]
        };
        [
            // `mul(clip, float4x4(c0..c3))`: each register a column.
            column(0),
            column(1),
            column(2),
            column(3),
            [r, g, b, SPOT_POWER],
            [end * ratio, -ratio, -cutoff * falloff_ratio, falloff_ratio],
            [
                self.position[0] - eye[0],
                self.position[1] - eye[1],
                self.position[2] - eye[2],
                0.0,
            ],
            row(up, a, 0.0),
            row(left, bb, 0.0),
            [forward[0], forward[1], forward[2], 0.0],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [1.0, 0.0, self.specular, self.diffuse / PI],
        ]
    }
}

/// The technique a Dynamic light draws with when it has no shadow map:
/// [`shadowed_technique`] without one.
#[cfg(test)]
pub fn drawn_technique(light: &Halo4DynamicLight, gobo: bool) -> usize {
    shadowed_technique(light, gobo, false)
}

/// The technique a Dynamic light draws with here: its
/// `screen_space_technique()` less the gobo bit (1) unless `gobo` (its
/// bitmap was found: see `blam_render::render::render_lights_halo4::screen::H4Gobo::of`) and less the shadow bit (2) unless
/// `shadow` (its map is drawn: `blam_render::render::render_lights_halo4::shadows::H4LightShadow::of`).
pub fn shadowed_technique(light: &Halo4DynamicLight, gobo: bool, shadow: bool) -> usize {
    let mask = 0b1100 | u8::from(gobo) | (u8::from(shadow) << 1);
    usize::from(light.screen_space_technique() & mask)
}

/// `rotate_vector_about_axis` (X `0x82ADACC0`): `v` turned about the unit
/// `axis` by the angle of `sine`, `cosine`: `c·v + (1 − c)(v·k)k − s(v × k)`.
pub fn rotate_about_axis(v: [f32; 3], axis: [f32; 3], sine: f32, cosine: f32) -> [f32; 3] {
    let along = (1.0 - cosine) * blam_tags::math::real_math::dot(v, axis);
    let across = cross(v, axis);
    std::array::from_fn(|k| cosine * v[k] + along * axis[k] - sine * across[k])
}

/// The gobo rows (`ps_screen_space_light_constants[7..10]`) of a
/// screen-space spot (`RenderSpotlight` X `0x83ADEC20` builds the spot's
/// matrix, `RenderSSLightInternal` X `0x83AE2910` passes it to
/// `BuildGoboRotationMatrix` X `0x83AE1508`):
///
/// - up `U` = the light's up turned about its forward `F` by the gobo
///   rotation (datum +164), left `L = U × F`;
/// - `cot = 1 / tan(outer cone / 2)` (datum +108, the whole angle);
/// - `x = cot · 1 · aspect · repeat x` (the 1 is the spot geometry's +8,
///   `MidnightLightBuildRenderGeometry`), `y = cot · repeat y`;
/// - rows `(½(F − U·x), offset x)`, `(½(F − L·y), offset y)`, `(F, 0)`.
pub fn gobo_rows(light: &Halo4DynamicLight) -> [[f32; 4]; 3] {
    let gobo = &light.definition.gobo_placement;
    let forward = light.forward;
    let up = rotate_about_axis(light.up, forward, gobo.rotation.sin(), gobo.rotation.cos());
    let left = cross(up, forward);
    let cot = 1.0 / (light.definition.outer_cone.to_radians() * 0.5).tan();
    let x = cot * gobo.aspect * gobo.repeat[0];
    let y = cot * gobo.repeat[1];
    let row = |side: [f32; 3], by: f32, w: f32| [0.5 * (forward[0] - side[0] * by), 0.5 * (forward[1] - side[1] * by), 0.5 * (forward[2] - side[2] * by), w];
    [row(up, x, gobo.offset[0]), row(left, y, gobo.offset[1]), [forward[0], forward[1], forward[2], 0.0]]
}

fn cinema_only(root: TagStruct<'_>) -> bool {
    root.field("Cinema Only").is_some_and(|field| field.enum_is("On"))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::objects::lights::tests::{curve, now};
    use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
    use crate::structures::structure_lighting_info_halo4::{Halo4LightDefinition, Halo4LightType};

    fn dynamic(screen_space: bool, colour: [f32; 3], light_type: Halo4LightType) -> Halo4DynamicLight {
        Halo4DynamicLight {
            bsp: 0,
            instance: 0,
            position: [1.0, 2.0, 3.0],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            light_type,
            definition: Halo4LightDefinition { artistic: true, attenuation_start: 1.0, attenuation_end: 5.0, outer_cone: 90.0, inner_cone: 60.0, ..Default::default() },
            colour,
            screen_space,
        }
    }

    #[test]
    fn cinema_only_is_read_by_its_name() {
        use blam_tags::{TagFieldData, TagFile};
        for folder in ["halo4_mcc", "halo2amp_mcc"] {
            let mut tag = TagFile::new(blam_tags::test_kits::definitions_root().join(folder).join("light.json")).unwrap();
            let mut read = |value| {
                let field = "Midnight_Light_Parameters/Cinema Only";
                tag.root_mut().field_path_mut(field).unwrap().set(TagFieldData::CharEnum { value, name: None }).unwrap();
                cinema_only(tag.root().descend("Midnight_Light_Parameters").unwrap())
            };
            assert_eq!([0, 1].map(&mut read), [false, true], "{folder}");
        }
    }

    /// The technique: spot 4 and specular 8 of the definition; the gobo and
    /// shadow bits only with their pictures.
    #[test]
    fn the_technique_follows_the_definition() {
        let mut spot = dynamic(true, [1.0; 3], Halo4LightType::Spot);
        spot.definition.specular = true;
        spot.definition.diffuse = true;
        spot.definition.shadows = true;
        assert_eq!(spot.screen_space_technique(), 2 | 4 | 8);
        assert_eq!(drawn_technique(&spot, false), 4 | 8);
        spot.definition.specular = false;
        assert_eq!(drawn_technique(&spot, false), 4);
        assert_eq!(drawn_technique(&dynamic(true, [1.0; 3], Halo4LightType::Point), false), 0);
        // The gobo bit: kept for a spot whose gobo was found, dropped when it
        // was not (the control), never for a point.
        spot.definition.gobo = Some(TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "g".into() });
        assert_eq!(drawn_technique(&spot, true), 1 | 4);
        assert_eq!(drawn_technique(&spot, false), 4);
        let mut point = dynamic(true, [1.0; 3], Halo4LightType::Point);
        point.definition.gobo = spot.definition.gobo;
        assert_eq!(drawn_technique(&point, true), 0);
    }

    /// The gobo rows put the spot's axis at the gobo's centre `(½, ½)` and
    /// the cone's edge along up at its border, as `gobo_specular.fx` reads
    /// them (`r = rows · (d, 1)`, sampled at `(r.y, r.x) / r.z`). The
    /// rotation turns the picture: a quarter turn moves the up edge onto
    /// the other coordinate (the control: unturned it stays).
    #[test]
    fn gobo_rows_map_the_cone_onto_the_gobo() {
        let mut spot = dynamic(true, [1.0; 3], Halo4LightType::Spot);
        spot.definition.outer_cone = 90.0;
        let read = |rows: &[[f32; 4]; 3], d: [f32; 3]| {
            let r: [f32; 3] = std::array::from_fn(|k| rows[k][0] * d[0] + rows[k][1] * d[1] + rows[k][2] * d[2] + rows[k][3]);
            [r[1] / r[2], r[0] / r[2]]
        };
        let rows = gobo_rows(&spot);
        let centre = read(&rows, spot.forward);
        assert!((centre[0] - 0.5).abs() < 1e-6 && (centre[1] - 0.5).abs() < 1e-6, "{centre:?}");
        // 45° off the axis towards up (the half cone of a 90° spot): x = 0.
        let edge = |up: [f32; 3]| std::array::from_fn::<f32, 3, _>(|k| spot.forward[k] + up[k]);
        let at_up = read(&rows, edge(spot.up));
        assert!(at_up[1].abs() < 1e-6 && (at_up[0] - 0.5).abs() < 1e-6, "{at_up:?}");
        spot.definition.gobo_placement.rotation = std::f32::consts::FRAC_PI_2;
        let turned = read(&gobo_rows(&spot), edge(spot.up));
        assert!((turned[1] - 0.5).abs() < 1e-5 && (turned[0] - 0.5).abs() > 0.49, "{turned:?}");
        // Offsets move the whole picture; repeat scales it.
        spot.definition.gobo_placement = Halo4GoboPlacement { repeat: [2.0, 1.0], ..Default::default() };
        let repeated = read(&gobo_rows(&spot), edge(spot.up));
        assert!((repeated[1] + 0.5).abs() < 1e-5, "{repeated:?}");
    }

    /// `rotate_vector_about_axis`: a quarter turn of x about z is y.
    #[test]
    fn rotation_about_an_axis_is_right_handed() {
        let v = rotate_about_axis([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, 0.0);
        assert!(v[0].abs() < 1e-6 && (v[1] - 1.0).abs() < 1e-6 && v[2].abs() < 1e-6, "{v:?}");
    }

    fn function(constant: Option<f32>) -> H4LightFunction {
        H4LightFunction(NamedFunction { input: FunctionName::NONE, range: FunctionName::NONE, function: curve(constant) })
    }

    pub(in crate::objects) fn light(intensity: Option<f32>) -> H4LightDefinition {
        H4LightDefinition {
            tag: TagReference { group: None, path: String::new() },
            kind: H4LightKind::Spot,
            physical: false,
            color: [1.0, 1.0, 0.5],
            target_color: [0.0; 3],
            interpolation: None,
            intensity: function(intensity),
            end: function(Some(4.0)),
            start: 1.0,
            inner: 40.0,
            outer: function(Some(60.0)),
            fade: [10.0, 20.0],
            screenspace: true,
            specular: 1.0,
            diffuse: 1.0,
            first_person_only: false,
            always_on_for_weapon: false,
            never_priority_cull: false,
            cinema_only: false,
            shadow_casting: false,
            destroy_after: 0.0,
            gobo: Some(TagReference { group: None, path: "grille".into() }),
            gobo_rotation: 0.0,
            gobo_placement: Halo4GoboPlacement::default(),
            flare: None,
            spin: Some(function(None)),
            tick_rate: 60.0,
        }
    }

    /// An attached light takes its marker's scale and color and is a tick older
    /// than the game; one that an effect made takes neither and runs on the
    /// game's time. The gobo turns on, in degrees.
    #[test]
    fn an_attached_light_is_a_tick_older_than_the_game() {
        let near = |found: f32, expected: f32| assert!((found - expected).abs() < 1e-4, "{found} against {expected}");
        let (attached, effect) = (now(FunctionsAt::EMPTY, false), now(FunctionsAt::EMPTY, true));
        let running = light(None);
        let lit = running.lit(&attached).expect("a light");
        let age = 0.8 + 1.0 / 60.0;
        for (found, expected) in lit.color.into_iter().zip([0.5 * age, 0.25 * age, 0.0]) {
            near(found, expected);
        }
        near(lit.gobo.expect("a gobo").1, 1.8f32.to_radians());
        let lit = running.lit(&effect).expect("a light");
        near(lit.color[2], 0.4);
        near(lit.gobo.expect("a gobo").1, 0.8f32.to_radians());
        let off = CarriedNow { scales: [FunctionValue::OFF, FunctionValue::ON], ..attached };
        assert!(running.lit(&off).is_none());
        assert!(running.animates() && !H4LightDefinition { gobo: None, ..light(Some(1.0)) }.animates());
    }

    /// The camera's distance takes a light away between the fade's two ends; an
    /// end of 0 never does.
    #[test]
    fn a_light_fades_by_the_cameras_distance() {
        let fading = light(Some(1.0));
        assert_eq!([5.0, 10.0, 15.0, 20.0, 30.0].map(|distance| fading.camera_fade(distance)), [1.0, 1.0, 0.5, 0.0, 0.0]);
        assert_eq!(H4LightDefinition { fade: [0.0; 2], ..fading }.camera_fade(1e6), 1.0);
    }

    fn lit_light(physical: bool, spot: bool) -> H4LitLight {
        H4LitLight {
            physical,
            spot,
            specular: 0.0,
            diffuse: 1.0,
            position: [1.0, 2.0, 3.0],
            forward: [0.0, 0.0, -1.0],
            up: [1.0, 0.0, 0.0],
            color: [2.0, 1.0, 0.5],
            start: 1.0,
            end: 5.0,
            outer: 60f32.to_radians(),
            inner: 30f32.to_radians(),
            gobo: None,
        }
    }

    const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

    /// An artistic light whose start is at its end still hands the shader
    /// finite constants, rather than infinities that turn to NaN there.
    #[test]
    fn an_artistic_light_with_no_ramp_has_finite_constants() {
        let light = H4LitLight { start: 5.0, end: 5.0, ..lit_light(false, true) };
        let c = light.constants(&IDENTITY, [0.0; 3], 0.5);
        assert!(c.iter().flatten().all(|value| value.is_finite()), "{c:?}");
    }

    /// The artistic falloff `saturate(c5.x + d*c5.y)` is 1 at the start and 0
    /// at the end; a spot's `saturate(dot*c5.w + c5.z)` is 1 inside the inner
    /// cone and 0 at the outer.
    #[test]
    fn an_artistic_light_falls_off_from_its_start_to_its_end_and_across_its_cone() {
        let c = lit_light(false, true).constants(&IDENTITY, [0.0; 3], 0.5);
        let falloff = |d: f32| (c[5][0] + d * c[5][1]).clamp(0.0, 1.0);
        assert!((falloff(1.0) - 1.0).abs() < 1e-5 && falloff(5.0).abs() < 1e-5 && (falloff(3.0) - 0.5).abs() < 1e-5);
        let cone = |angle: f32| (angle.to_radians().cos() * c[5][3] + c[5][2]).clamp(0.0, 1.0);
        assert!((cone(15.0) - 1.0).abs() < 1e-4 && cone(30.0).abs() < 1e-4, "{} {}", cone(15.0), cone(30.0));
        assert_eq!(&c[4], &[1.0, 0.5, 0.25, SPOT_POWER], "the color takes the exposure");
        assert_eq!(&c[6][..3], &[1.0, 2.0, 3.0], "camera to light");
        assert_eq!(&c[9][..3], &[0.0, 0.0, -1.0], "a spot shines along its marker");
        assert_eq!(c[13], [1.0, 0.0, 0.0, 1.0 / PI]);
    }

    /// Shader 204 ends where `sqrt(max|rgb| / pi)` says, and its color takes a
    /// further `1/pi`; a point has no cone, whatever its tag's angles.
    #[test]
    fn a_physically_correct_point_ends_at_its_physical_radius() {
        let light = lit_light(true, false);
        let c = light.constants(&IDENTITY, [0.0; 3], 0.5);
        assert!((c[5][0] - (2.0 / PI).sqrt()).abs() < 1e-6);
        assert!((c[4][0] - 1.0 / PI).abs() < 1e-6);
        assert_eq!((c[5][2], c[5][3]), (0.0, f32::MAX), "no cutoff");
        assert_eq!(&c[9][..3], &[1.0, 0.0, 0.0], "the world's forward");
    }

    /// The pixel-to-world matrix goes in as columns, as `mul(clip, M)` reads
    /// its rows of `c0..c3`.
    #[test]
    fn the_pixel_to_world_registers_are_its_columns() {
        let mut matrix = IDENTITY;
        matrix[0][3] = 7.0;
        let c = lit_light(false, false).constants(&matrix, [0.0; 3], 1.0);
        assert_eq!(c[3], [7.0, 0.0, 0.0, 1.0]);
        assert_eq!(c[0], [1.0, 0.0, 0.0, 0.0]);
    }

    /// A white artistic point of intensity 1 that ends at 5, its cone wide open.
    fn white_point() -> H4LightDefinition {
        H4LightDefinition {
            kind: H4LightKind::Point,
            color: [1.0; 3],
            target_color: [1.0; 3],
            intensity: function(Some(1.0)),
            end: function(Some(5.0)),
            inner: 90.0,
            outer: function(Some(180.0)),
            fade: [0.0; 2],
            specular: 0.0,
            gobo: None,
            spin: None,
            ..light(Some(1.0))
        }
    }

    /// Where an attached light is looked for: a point's bounds are its reach
    /// about its place, a spot's those of its inner cone as long as its end
    /// and start (Halo 4 Sapien 0x1412FC250); last, its end past the center of
    /// those bounds (0x1412FB0C0). The order of the search is checked in
    /// `light_locations`.
    #[test]
    fn an_attached_light_is_looked_for_on_its_object_and_at_its_end() {
        let at_origin = CarriedNow { frame: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], ..now(FunctionsAt::EMPTY, false) };
        let point = white_point();
        let bounds = point.reach(&at_origin);
        assert_eq!(bounds, BoundingSphere { center: [0.0; 3], radius: 5.0 });
        assert_eq!(point.beyond(&at_origin, &bounds), [5.0, 0.0, 0.0]);
        let spot = H4LightDefinition { kind: H4LightKind::Spot, inner: 60.0, shadow_casting: true, ..white_point() };
        let bounds = spot.reach(&at_origin);
        let rim = 3.0 / 30f32.to_radians().cos();
        assert!((bounds.radius - rim).abs() < 1e-4 && (bounds.center[0] - rim).abs() < 1e-4, "{bounds:?}");
        assert!((spot.beyond(&at_origin, &bounds)[0] - rim - 5.0).abs() < 1e-4);
    }

    /// `AddDatumLightToDrawList` asks whether the datum's color is too dark
    /// before the color interpolation mixes in the target color: a light
    /// tinted black by its change color gives none even though a full
    /// interpolation would hand it the target. The control: a white change
    /// color, which the interpolation turns wholly to the target.
    #[test]
    fn an_interpolation_cannot_light_a_dark_light() {
        let light = H4LightDefinition { target_color: [0.0, 0.0, 1.0], interpolation: Some(function(Some(1.0))), ..white_point() };
        let black = CarriedNow { change_color: Some([0.0; 3]), ..now(FunctionsAt::EMPTY, false) };
        assert!(light.lit(&black).is_none(), "black before the target");
        let white = CarriedNow { change_color: Some([1.0; 3]), ..now(FunctionsAt::EMPTY, false) };
        let lit = light.lit(&white).expect("the control: a white light");
        assert_eq!(lit.color, [0.0, 0.0, 1.0], "wholly the target");
    }

    /// A flare takes the datum's color, not the one the target is mixed into,
    /// and the primary scale once more beside it. A spot that is neither screen
    /// space nor physically correct has one though we draw no light for it; an
    /// effect's light, a dark one and one of no reach have none.
    #[test]
    fn a_flare_takes_the_datums_color_and_its_scale() {
        let light = H4LightDefinition { target_color: [0.0, 0.0, 1.0], interpolation: Some(function(Some(1.0))), ..white_point() };
        let white = CarriedNow { change_color: None, ..now(FunctionsAt::EMPTY, false) };
        assert_eq!(light.lit(&white).expect("a light").color, [0.0, 0.0, 1.0], "the control: the light is wholly the target");
        assert_eq!(light.flare_glow(&white), Some(([0.5; 3], 0.5)));
        assert_eq!(light.flare_glow(&CarriedNow { made_by_effect: true, ..white }), None, "an effect's");
        let off = CarriedNow { scales: [FunctionValue::OFF, FunctionValue::ON], ..white };
        assert_eq!(light.flare_glow(&off), None, "its scale is off");
        assert_eq!(H4LightDefinition { end: function(Some(0.0)), ..white_point() }.flare_glow(&white), None, "no reach");
        let forward = H4LightDefinition { kind: H4LightKind::Spot, screenspace: false, inner: 60.0, ..white_point() };
        assert!(forward.lit(&white).is_none() && forward.flare_glow(&white).is_some());
    }

    fn kit_light(tags: &crate::tag_files::Tags, path: &str) -> H4LightDefinition {
        let light = tags.runtime::<crate::objects::light_definitions::LightDefinition>((b"ligh", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let crate::objects::light_definitions::LightDefinition::Halo4(light) = &*light else { panic!("{path}: not a light of Halo 4") };
        light.clone()
    }

    /// With `BLAM_TEST_H4EK`: the forge's white light is a physically correct
    /// point that gives light at rest; the Marines' monocle light, color 0 in
    /// the kit, never does. Neither is `always on for weapon`.
    #[test]
    fn the_forge_light_draws_and_the_monocle_light_does_not() {
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let tags = kit.tags();
        let attached = CarriedNow { scales: [FunctionValue::ON; 2], change_color: None, ..now(FunctionsAt::EMPTY, false) };
        let forge = kit_light(&tags, r"objects\levels\forge\ff_light_white\ff_light_white");
        assert!(forge.physical && forge.kind == H4LightKind::Point);
        assert!(!forge.always_on_for_weapon);
        assert!(forge.lit(&attached).is_some(), "the forge light");
        let monocle = kit_light(&tags, r"objects\characters\marine\fx\monocle_light");
        assert!(monocle.lit(&attached).is_none());
    }

    /// With `BLAM_TEST_H4EK`: the Jackal's sniper-eye cheap light runs on its
    /// attachment's scales (`function input` scale A), dark while they
    /// multiply to 0, and starts falling off at its `Falloff Begin Ratio`
    /// (0.66 in the tag) of the way out.
    #[test]
    fn the_jackal_eye_light_runs_on_its_scale() {
        use crate::objects::light_definitions::LitLight;
        use crate::objects::object_lights_reach::CheapLightDefinition;
        let Some(kit) = crate::tag_files::test_kits::kit(blam_tags::game::GameId::Halo4) else { return };
        let tags = kit.tags();
        let path = r"objects\characters\storm_jackal\fx\sniper_eye";
        let light = tags.runtime::<CheapLightDefinition>((b"gldf", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        assert!(!light.on_time);
        let off = CarriedNow { scales: [FunctionValue::OFF, FunctionValue::ON], ..now(FunctionsAt::EMPTY, false) };
        assert!(light.lit(&off).is_none(), "a scale that reads 0");
        let on = CarriedNow { scales: [FunctionValue::ON; 2], change_color: None, ..now(FunctionsAt::EMPTY, false) };
        let Some(LitLight::Halo4(lit)) = light.lit(&on) else { panic!("lit while its scale is on") };
        assert!(!lit.physical && lit.diffuse == 1.0 && lit.specular == 0.0);
        assert!((lit.start - lit.end * 0.66).abs() < 1e-5, "{} {}", lit.start, lit.end);
    }
}
