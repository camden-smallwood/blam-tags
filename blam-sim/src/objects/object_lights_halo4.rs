//! Halo 4's lights on objects: the `light`s (`Midnight_Light_Parameters`) and
//! `cheap_light`s an object attaches, each drawn after the static lighting as
//! a screen-space light (`RenderSSLightInternal`, X360 0x83AE2910) through
//! `rasterizer_globals`' explicit shader 187 `gobo_specular` (artistic) or
//! 204 `pointphysicallycorrect`, added into the light.

use crate::game::game_rules::{game_tick_rate, halo4_engine_game};
use crate::game::game_time::AUTHORED_TICK_RATE;
use std::f32::consts::PI;
use std::sync::Arc;

use blam_tags::{TagFile, TagFunction, TagStruct};

use crate::tag_files::tag_fields::has_flag;
use crate::math::function_definitions::NamedFunction;
use crate::math::function_definitions::tag_function_at;
use crate::render::render_view::posed_on;
use crate::objects::object_functions::FunctionValues;
use crate::objects::object_functions::object_value;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_attachments::attached;
use crate::objects::object_attachments::AttachedLightReaders;
use crate::objects::object_attachments::ObjectAttachment;
use crate::objects::object_attachments::Placement;
use crate::objects::object_attachments::read_attached_lights;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::unit_unless_under_micro;

pub const SMALLEST: f32 = 1e-4;
/// An attached light's datum `+20`, which `light_new_attached` (X360
/// 0x84AC4B50) leaves at -1 and nothing on its path writes: its age and its
/// functions' input count from there, not from when it came on.
pub const ATTACHED_CREATION_TICK: f32 = -1.0;
/// `RenderSSLightInternal`'s angle falloff power, `c[4].w`, for every light.
pub const SPOT_POWER: f32 = 2.0;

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
        let input = if self.input.is_empty() {
            time - at
        } else {
            0.0
        };
        self.function.evaluate(input, range)
    }

    pub fn animates(&self) -> bool {
        self.input.is_empty() && self.function.as_constant().is_none()
    }

    /// `light_function::IsDefault` (X360 0x84BCA4F8): an identity mapping
    /// that names neither input nor range.
    pub fn is_default(&self) -> bool {
        self.function.function_type() == blam_tags::FunctionType::Identity
            && self.input.is_empty()
            && self.range.is_empty()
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
/// definitions' (`lights.md` §0).
#[derive(Debug, Clone)]
pub struct H4LightTag {
    pub kind: H4LightKind,
    /// `Lighting Mode` 0: shader 204.
    pub physical: bool,
    pub color: [f32; 3],
    pub target_color: [f32; 3],
    pub intensity: H4LightFunction,
    pub end: H4LightFunction,
    pub start: f32,
    /// Degrees, whole angle.
    pub inner: f32,
    pub outer: H4LightFunction,
    pub interpolation: Option<H4LightFunction>,
    pub fade: [f32; 2],
    pub screenspace: bool,
    pub specular: f32,
    pub diffuse: f32,
    pub first_person_only: bool,
    pub always_on_for_weapon: bool,
    /// `Lens Flare` (definition `+416`, `light_submit_lens_flares`).
    pub lens_flare: Option<String>,
    pub never_priority_cull: bool,
}

pub fn read_rgb(holder: TagStruct<'_>, name: &str) -> [f32; 3] {
    match holder.field(name).and_then(|field| field.value()) {
        Some(blam_tags::TagFieldData::RealRgbColor(color)) => [color.red, color.green, color.blue],
        _ => [0.0; 3],
    }
}

pub fn read_light_tag(reader: &TagLoader, path: &str) -> Option<H4LightTag> {
    let tag = reader.load(path, "light", *b"ligh").ok()?;
    let root = tag.root().descend("Midnight_Light_Parameters")?;
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let is = |name: &str, option: &str| root.field(name).is_some_and(|field| field.enum_is(option));
    let flagged = |wanted: &str| has_flag(root, "flags", wanted);
    Some(H4LightTag {
        kind: match root.read_enum_option("Light Type").as_deref() {
            Some("Spot") => H4LightKind::Spot,
            Some("Directional") => H4LightKind::Directional,
            // Area and sun draw as points (`MidnightLightFromDefinition`).
            _ => H4LightKind::Point,
        },
        physical: is("Lighting Mode", "Physically Correct"),
        color: read_rgb(root, "Light Color"),
        target_color: read_rgb(root, "Target Color"),
        intensity: H4LightFunction::read(root, "Intensity")?,
        end: H4LightFunction::read(root, "Distance Attenuation End")?,
        start: real("Distance Attenuation Start"),
        inner: real("Inner Cone Angle"),
        outer: H4LightFunction::read(root, "Outer Cone End")?,
        interpolation: H4LightFunction::read(root, "Interpolation Function"),
        fade: [
            real("Camera Distance Fade Start"),
            real("Camera Distance Fade End"),
        ],
        screenspace: is("Screenspace Light", "On"),
        specular: f32::from(u8::from(is("Specular Contribution", "On"))),
        diffuse: f32::from(u8::from(is("Diffuse Contribution", "On"))),
        first_person_only: flagged("render first person only"),
        always_on_for_weapon: flagged("always on for weapon"),
        lens_flare: root.read_tag_ref_path("Lens Flare").filter(|path| !path.is_empty()),
        never_priority_cull: flagged("never priority cull"),
    })
}

/// A `light` at a marker of the object it is attached to
/// (`light_new_attached`, X360 0x84AC4B50).
#[derive(Debug, Clone)]
pub struct H4Light {
    pub object: u8,
    pub node: usize,
    /// The attachment's marker name, whose first marker its flare sits at
    /// ([`h4_object_light_flares`]).
    pub marker: String,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub only_under: Option<(String, String)>,
    /// The attachment's `primary scale`; the secondary never reaches a light.
    /// `force always on` only keeps the datum alive while it is off (see
    /// `lit`), so it is not kept.
    pub scale_by: String,
    pub change_color: Option<usize>,
    /// A weapon on its own: `light_update_active_status` wants `always on
    /// for weapon`.
    pub lone_weapon: bool,
    pub tag: Arc<H4LightTag>,
    /// The game's ticks a second, which the light's age counts its creation
    /// tick in: [`game_tick_rate`](crate::game::game_rules::game_tick_rate)
    /// (Halo 4 and Halo 2 Anniversary multiplayer MCC, 60), else the
    /// authored 30
    /// ([`AUTHORED_TICK_RATE`](crate::game::game_time::AUTHORED_TICK_RATE)).
    pub tick_rate: f32,
}

/// A `cheap_light` at a marker (`render_object_attachments`' `gldf`).
#[derive(Debug, Clone)]
pub struct H4CheapLight {
    pub object: u8,
    pub node: usize,
    pub position: [f32; 3],
    pub only_under: Option<(String, String)>,
    pub scale_by: String,
    pub secondary_by: String,
    pub change_color: Option<usize>,
    /// `function input` 0: game time; 1 and 2 both the attachment's scale.
    pub on_time: bool,
    pub color: Arc<TagFunction>,
    pub intensity: Arc<TagFunction>,
    pub falloff_end: Arc<TagFunction>,
    pub begin_ratio: f32,
    /// `near fade distance`, `far fade begin`, `far fade cutoff` (the
    /// definition's floats 29–31), which an effect's cheap light fades by
    /// from the camera (`EffectsSubmitCheapAttachment`); objects' do not.
    pub fades: [f32; 3],
}

impl H4CheapLight {
    /// An effect's `gldf` part at `position` (`EffectsSubmitCheapAttachment`,
    /// X360 0x82F0A568): every function at `input` (its `function input`:
    /// 0 the event's age over its duration; 1 and 2 the effect's scale A and
    /// B), colour × intensity, the falloff end and its begin ratio, then
    /// `AddCheapLightToDrawList` as an object's (no change colour, no gate
    /// by an attachment's scale). The camera fades are the draw's
    /// ([`cheap_light_fade`]).
    pub fn lit_at(&self, input: f32, position: [f32; 3]) -> Option<H4LitLight> {
        let color = self.color.evaluate_color(input, 1.0);
        let intensity = self.intensity.evaluate(input, 1.0);
        let end = self.falloff_end.evaluate(input, 1.0);
        let color = [color.red, color.green, color.blue].map(|channel| channel * intensity);
        if too_dark(color) || end <= SMALLEST {
            return None;
        }
        Some(H4LitLight {
            physical: false,
            spot: false,
            specular: 0.0,
            diffuse: 1.0,
            position,
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color,
            start: end * self.begin_ratio,
            end,
            outer: 2.0 * PI,
            inner: 2.0 * PI,
        })
    }

    /// Whether its `function input` is the event's age (else an effect
    /// scale).
    pub fn reads_age(&self) -> bool {
        self.on_time
    }
}

/// An effect's `ligh` part (`EffectsSubmitCheapAttachment`'s marker light).
#[derive(Debug, Clone)]
pub struct H4MarkerLight(pub Arc<H4LightTag>);

/// The `light` tag at `path` as an effect's marker light.
pub fn read_marker_light(reader: &TagLoader, path: &str) -> Option<H4MarkerLight> {
    read_light_tag(reader, path).map(|tag| H4MarkerLight(Arc::new(tag)))
}

impl H4MarkerLight {
    /// An effect's `ligh` part this frame at game seconds `time`, at
    /// `position` facing `forward` with `up` (`effect_get_part_to_world`):
    /// `EffectsSubmitCheapAttachment` (X360 0x82F0A568, MCC 0x14036B960)
    /// takes the colour × `EvaluateIntensity(def, 0, 1)` (MCC
    /// 0x140F831F0: an unnamed input reads game seconds less 0, range 1),
    /// and `AddMarkerLightToDrawList` (MCC 0x1408DB390) drops it as too
    /// dark, else `MidnightLightFromDefinition` creates it at time 0 (its
    /// functions on game seconds less 0, range 1) and sets its place and
    /// axes. No change colour, no attachment scale. Seen from its own
    /// place: no camera fade (as the attached lights). Directional lights
    /// are not drawn (as [`H4Light::lit`]).
    pub fn lit_at(&self, time: f32, position: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> Option<H4LitLight> {
        let tag = &*self.0;
        if tag.kind == H4LightKind::Directional {
            return None;
        }
        let intensity = tag.intensity.evaluate(time, 0.0, 1.0);
        let color = tag.color.map(|channel| channel * intensity);
        if too_dark(color) {
            return None;
        }
        from_definition(tag, color, time, 0.0, position, forward, up, position)
    }
}

/// `EffectsSubmitCheapAttachment`'s camera fade of an effect's cheap light
/// `distance` from the camera, `fades` its [`H4CheapLight::fades`]: with a
/// near fade distance past 1e-4, `clamp(d / near − 1, 0, 1)`; with a far
/// fade begin ≥ 0 under its cutoff, times `clamp(1 − (d − begin) / (cutoff −
/// begin), 0, 1)`. At 1e-4 or less the light is not drawn (here: 0).
pub fn cheap_light_fade(fades: [f32; 3], distance: f32) -> f32 {
    let [near, begin, cutoff] = fades;
    let mut scale = 1.0;
    if near > SMALLEST {
        scale *= (distance / near - 1.0).clamp(0.0, 1.0);
    }
    if begin >= 0.0 && cutoff > begin {
        scale *= (1.0 - (distance - begin) / (cutoff - begin)).clamp(0.0, 1.0);
    }
    if scale <= SMALLEST { 0.0 } else { scale }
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
}

/// `light_color_too_dark` (X360 0x829ECEE8).
pub fn too_dark(color: [f32; 3]) -> bool {
    color.iter().map(|channel| channel.abs()).sum::<f32>() <= SMALLEST
}

pub fn tinted(color: [f32; 3], change_color: Option<usize>, change_colors: &[[f32; 3]; 4]) -> [f32; 3] {
    let tint = change_color
        .and_then(|channel| change_colors.get(channel))
        .copied()
        .unwrap_or([1.0; 3]);
    std::array::from_fn(|axis| color[axis] * tint[axis])
}

impl H4Light {
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.scale_by.as_str())
    }

    pub fn animates(&self) -> bool {
        let tag = &self.tag;
        // A point's cone only gates it, and an open one stays open.
        let cone = tag.kind == H4LightKind::Spot && tag.outer.animates();
        cone || [&tag.intensity, &tag.end]
            .iter()
            .any(|function| function.animates())
            || tag
                .interpolation
                .as_ref()
                .is_some_and(|function| !function.is_default() && function.animates())
    }

    /// `light_update_state`, `MidnightLightFromDefinition` and
    /// `AddDatumLightToDrawList` for this frame at game seconds `time`, or
    /// none while it does not exist or gives no light.
    pub fn lit(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        time: f32,
        eye: [f32; 3],
    ) -> Option<H4LitLight> {
        let tag = &*self.tag;
        let color = self.datum_color(values, change_colors, time)?;
        // `AddDatumLightToDrawList` (X360 0x82A27E10) asks
        // `light_color_too_dark` of the datum's colour (`light_update_state`'s
        // colour, intensity and scale in) before `MidnightLightFromDefinition`
        // mixes in the target colour, so an interpolation cannot light a
        // dark light.
        if too_dark(color) {
            return None;
        }
        let (position, forward) = posed_on(self.node, self.position, self.forward, bones);
        let (_, up) = posed_on(self.node, self.position, self.up, bones);
        // `MidnightLightFromDefinition` (X360 0x83AE3488): every other
        // function runs on `game seconds - (float)creation tick`, mixing
        // units as the code does, at range 1.
        from_definition(tag, color, time, ATTACHED_CREATION_TICK, position, forward, up, eye)
    }

    /// `light_update_state`'s colour for the datum (colour × intensity ×
    /// the attachment's scale) at game seconds `time`, or none while the
    /// light does not exist or is inactive (a directional light, which no
    /// kit object attaches, counts as none).
    pub fn datum_color(&self, values: Option<&FunctionValues>, change_colors: &[[f32; 3]; 4], time: f32) -> Option<[f32; 3]> {
        let tag = &*self.tag;
        if tag.kind == H4LightKind::Directional || (self.lone_weapon && !tag.always_on_for_weapon) {
            return None;
        }
        // While its scale is off a light gives none, `force always on` or
        // not. `attachments_update` (X360 0x84A4E458) creates the light while
        // the flag is set or the scale answers, and deletes an unforced one
        // when the scale stops answering. A forced one lives on, but
        // `light_update_state` (0x84AC6788) multiplies its intensity by the
        // scale (datum dword 22, `light_new_attached` 0x84AC4B50) every
        // update, so its colour is 0; `light_update_active_status`
        // (0x84AC6B28) leaves it inactive, and `AddDatumLightToDrawList`
        // skips it as too dark (`lit`).
        let scale = object_value(values, &self.scale_by);
        if !self.scale_by.is_empty() && scale <= 0.0 {
            return None;
        }
        // `light_update_state` (X360 0x84AC6788): the intensity on the
        // light's age in seconds, from game ticks less its creation tick,
        // through `EvaluateFunction` when it names a driver. Halo 4 MCC's
        // ticks are 60 a second (`ida_q_halo4.md` §2), so the creation tick
        // −1 is a 60th of a second back, not the X360's 30th; Halo 2
        // Anniversary multiplayer keeps 30, its binary not read.
        let age = (time * self.tick_rate - ATTACHED_CREATION_TICK) / self.tick_rate;
        let named = !tag.intensity.input.is_empty() || !tag.intensity.range.is_empty();
        // `light_update_state` hands `EvaluateIntensity` the light's age, and
        // `GetFunctionInput` (X360 0x84BCA380) reads an unnamed input as the
        // game time less that: the creation time, which stays put.
        let mut intensity = if named {
            tag.intensity.evaluate(time, age, 0.5)
        } else {
            tag.intensity.function.evaluate(age, 0.5)
        };
        let rgb = tinted(tag.color, self.change_color, change_colors);
        if !self.scale_by.is_empty() {
            intensity *= scale;
        }
        Some(rgb.map(|channel| channel * intensity))
    }

    /// The light's bounds (halo4_tag_test 0x140E60E30 with 0x140E5F250 and
    /// 0x140E5D580) at game seconds `time`: a point's position and its
    /// `Distance Attenuation End`; a spot's cone of its `Inner Cone Angle`
    /// (the angle that code reads, definition `+120`), as long as the end
    /// plus the `Distance Attenuation Start` (its apex that far behind, which
    /// the centre does not step back by): under 180° the sphere through the
    /// far rim, from 90° on `sin(a/2)·length` about `cos(a/2)·length` along.
    pub fn bounds(&self, time: f32) -> blam_tags::math::real_math::BoundingSphere {
        use blam_tags::math::real_math::BoundingSphere;
        let tag = &*self.tag;
        let end = tag.end.evaluate(time, ATTACHED_CREATION_TICK, 1.0);
        let forward = unit_unless_under_micro(self.forward);
        if tag.kind != H4LightKind::Spot {
            return BoundingSphere { center: self.position, radius: end };
        }
        let angle = 2.0 * (tag.inner.to_radians() * 0.5).tan().atan();
        let length = end + tag.start;
        let (radius, along) = if angle >= PI {
            (length, 0.0)
        } else if angle >= PI * 0.5 {
            ((angle * 0.5).sin() * length, (angle * 0.5).cos() * length)
        } else {
            let rim = length / (2.0 * (angle * 0.5).cos());
            (rim, rim)
        };
        BoundingSphere { center: std::array::from_fn(|k| self.position[k] + forward[k] * along), radius }
    }
}

/// `MidnightLightFromDefinition` (X360 0x83AE3488, MCC 0x1408DD5A0) and
/// `ApplyThrottles` for a light of definition `tag` whose datum colour
/// (colour × intensity, not too dark) is `color`, its functions run at
/// `time` less `created` at range 1, at `position` facing `forward`, seen
/// from `eye`.
#[allow(clippy::too_many_arguments)]
pub fn from_definition(
    tag: &H4LightTag,
    mut color: [f32; 3],
    time: f32,
    created: f32,
    position: [f32; 3],
    forward: [f32; 3],
    up: [f32; 3],
    eye: [f32; 3],
) -> Option<H4LitLight> {
    let end = tag.end.evaluate(time, created, 1.0);
    let outer = tag.outer.evaluate(time, created, 1.0).to_radians();
    if end <= SMALLEST || outer <= SMALLEST {
        return None;
    }
    // `EvaluateColorInterpolant` (X360 0x84BCA628): none while default.
    let interpolant = tag
        .interpolation
        .as_ref()
        .filter(|function| !function.is_default())
        .map_or(0.0, |function| function.evaluate(time, created, 1.0));
    if interpolant > 0.0 {
        let target = tag.intensity.evaluate(time, created, 0.5);
        color = std::array::from_fn(|axis| {
            (1.0 - interpolant) * color[axis] + interpolant * target * tag.target_color[axis]
        });
    }
    let spot = tag.kind == H4LightKind::Spot;
    // A spot that is neither screen space nor physically correct draws
    // forward, re-rendering what it lights (`RenderSpotlightInternal`),
    // which is not built; no kit object at rest has one.
    if spot && !tag.screenspace && !tag.physical {
        return None;
    }
    // `ApplyThrottles`: the camera fade, at a fade scale of 1.
    let [fade_start, fade_end] = tag.fade;
    let distance = (0..3)
        .map(|axis| (position[axis] - eye[axis]).powi(2))
        .sum::<f32>()
        .sqrt();
    if fade_end != 0.0 && distance >= fade_end {
        return None;
    }
    if distance > fade_start && fade_end > fade_start {
        let fade = 1.0 - (distance - fade_start) / (fade_end - fade_start);
        color = color.map(|channel| channel * fade);
    }
    Some(H4LitLight {
        physical: tag.physical,
        spot,
        specular: tag.specular,
        diffuse: tag.diffuse,
        position,
        forward: unit_unless_under_micro(forward),
        up: unit_unless_under_micro(up),
        color,
        start: tag.start.min(end),
        end,
        outer,
        inner: tag.inner.to_radians().min(outer),
    })
}

impl H4CheapLight {
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        [&self.scale_by, &self.secondary_by]
            .into_iter()
            .map(String::as_str)
    }

    pub fn animates(&self) -> bool {
        self.on_time
            && [&self.color, &self.intensity, &self.falloff_end]
                .iter()
                .any(|function| function.as_constant().is_none())
    }

    /// `render_object_attachments`' cheap light this frame (X360
    /// 0x82AD1AE8, MCC 0x14090E933), then `AddCheapLightToDrawList` (X360
    /// 0x829ECB78): an artistic, diffuse-only point. The attachment's scale
    /// is its functions' input and its gate, never its brightness.
    pub fn lit(
        &self,
        values: Option<&FunctionValues>,
        change_colors: &[[f32; 3]; 4],
        bones: Option<&[[f32; 4]]>,
        time: f32,
    ) -> Option<H4LitLight> {
        let scale = object_value(values, &self.scale_by) * object_value(values, &self.secondary_by);
        if scale <= 0.0 {
            return None;
        }
        let input = if self.on_time { time } else { scale };
        let color = self.color.evaluate_color(input, 1.0);
        let intensity = self.intensity.evaluate(input, 1.0);
        // `EvaluateFalloffEnd` (X360 0x82B121E8), unthrottled.
        let end = self.falloff_end.evaluate(input, 1.0);
        let color = tinted(
            [color.red, color.green, color.blue].map(|channel| channel * intensity),
            self.change_color,
            change_colors,
        );
        if too_dark(color) || end <= SMALLEST {
            return None;
        }
        let (position, _) = posed_on(self.node, self.position, [1.0, 0.0, 0.0], bones);
        Some(H4LitLight {
            physical: false,
            spot: false,
            specular: 0.0,
            diffuse: 1.0,
            position,
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color,
            start: end * self.begin_ratio,
            end,
            outer: 2.0 * PI,
            inner: 2.0 * PI,
        })
    }
}

/// How a light is added into the light: `SetBlendReturnColor` (MCC): added
/// while any channel is above zero, else taken away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H4LightBlend {
    Add,
    Subtract,
}

impl H4LitLight {
    /// The technique among the shader's sixteen: no gobo (none is read
    /// yet) and no shadow, the spot falloff while the cone closes, specular
    /// when asked for.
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
    /// (`RenderSSLightInternal`, `lights.md` §2.2). `pixel_to_world` is the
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

/// An object's attached `light`s and `cheap_light`s, at every marker of
/// each name, first-person-only lights left out of a third-person view.
/// `lone_weapon` is a weapon opened on its own.
pub fn read_h4_lights(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
    lone_weapon: bool,
) -> (Vec<H4Light>, Vec<H4CheapLight>) {
    let tick_rate = game_tick_rate(halo4_engine_game(reader.game())).unwrap_or(AUTHORED_TICK_RATE);
    read_attached_lights(
        object,
        markers,
        &frame,
        AttachedLightReaders {
            read_light: |path: &str| read_light_tag(reader, path),
            first_person_only: |tag: &H4LightTag| tag.first_person_only,
            read_cheap: |path: &str| read_cheap_light(reader, path),
            place_light: |attachment: &ObjectAttachment, placement: Placement, tag: &Arc<H4LightTag>| {
                let Placement { place, node, only_under } = placement;
                H4Light {
                    object: owner,
                    node,
                    marker: attachment.marker.clone(),
                    position: place.position,
                    forward: place.axes[0],
                    up: place.axes[2],
                    only_under,
                    scale_by: attachment.scale_by.clone(),
                    change_color: attachment.change_color,
                    lone_weapon,
                    tag: Arc::clone(tag),
                    tick_rate,
                }
            },
            place_cheap: |attachment: &ObjectAttachment, placement: Placement, read: &H4CheapLight| {
                let Placement { place, node, only_under } = placement;
                H4CheapLight {
                    object: owner,
                    node,
                    position: place.position,
                    only_under,
                    scale_by: attachment.scale_by.clone(),
                    secondary_by: attachment.secondary_by.clone(),
                    change_color: attachment.change_color,
                    ..read.clone()
                }
            },
        },
    )
}

pub fn read_cheap_light(reader: &TagLoader, path: &str) -> Option<H4CheapLight> {
    let tag = reader.load(path, "cheap_light", *b"gldf").ok()?;
    let root = tag.root();
    let function = |name: &str| {
        root.descend(name)
            .and_then(|holder| tag_function_at(&holder, "Mapping"))
            .map(Arc::new)
    };
    Some(H4CheapLight {
        object: 0,
        node: 0,
        position: [0.0; 3],
        only_under: None,
        scale_by: String::new(),
        secondary_by: String::new(),
        change_color: None,
        on_time: root
            .field("function input")
            .is_none_or(|input| input.enum_is("time/age")),
        color: function("color")?,
        intensity: function("intensity")?,
        falloff_end: function("Falloff End")?,
        // `cheap_light_postprocess` (X360 0x84AEFB98) clamps it.
        begin_ratio: root
            .read_real("Falloff Begin Ratio")
            .unwrap_or(0.0)
            .clamp(0.0, 1.0),
        fades: [
            root.read_real("near fade distance").unwrap_or(0.0),
            root.read_real("far fade begin").unwrap_or(0.0),
            root.read_real("far fade cutoff").unwrap_or(0.0),
        ],
    })
}

attached!(H4Light, H4CheapLight);


// What a Halo 4 level's objects light at rest: from Baboon's
// next/games/halo4/{attached_lights, lights} (engine halves).

use crate::devices::devices::{DeviceAnimation, DeviceFunctions};
use crate::objects::object_types::object_type_from_group_tag;
use crate::objects::lights::OBJECT_FUNCTION_TIME;
use crate::objects::object_lights_reach::{AttachedLightCounts, attachment_markers, world_frame};
use crate::objects::object_placement::{LevelObjects, ObjectType};
use crate::structures::structure_lighting_info_halo4::{Halo4DynamicLight, Halo4LightType};

/// H4-A's Dynamic light as the GL preview's lit light (see the module
/// doc); `None` for a forward light or one too dark to draw. A spot takes
/// this pass unless it draws forward (`RenderSpotlight` X `0x83ADEC20`:
/// screen-space or not artistic; `crate::structures::structure_lighting_info_halo4::draws_forward`).
pub fn dynamic_lit_light(light: &Halo4DynamicLight) -> Option<H4LitLight> {
    let screen = light.screen_space || (light.light_type == Halo4LightType::Spot && !crate::structures::structure_lighting_info_halo4::draws_forward(light));
    if !screen || light.colour.iter().map(|c| c.abs()).sum::<f32>() <= SMALLEST {
        return None;
    }
    let definition = &light.definition;
    Some(H4LitLight {
        physical: !definition.artistic,
        spot: light.light_type == Halo4LightType::Spot,
        specular: if definition.specular { 1.0 } else { 0.0 },
        diffuse: if definition.diffuse { 1.0 } else { 0.0 },
        position: light.position,
        forward: light.forward,
        up: light.up,
        color: light.colour,
        start: definition.attenuation_start,
        end: definition.attenuation_end,
        outer: definition.outer_cone.to_radians(),
        inner: definition.inner_cone.to_radians(),
    })
}

/// The technique a Dynamic light draws with when it has no shadow map:
/// [`shadowed_technique`] without one.
#[cfg(test)]
pub fn drawn_technique(light: &Halo4DynamicLight, gobo: bool) -> usize {
    shadowed_technique(light, gobo, false)
}

/// The technique a Dynamic light draws with here: H4-A's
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

/// How a turning gear's attached light shines at a scene time (none: dark
/// then).
pub type H4Relight = std::sync::Arc<dyn Fn(f32) -> Option<H4LitLight> + Send + Sync>;

/// An attached light of a turning gear ([`h4_attached_lights`]): the light
/// at its scale's full value (what its pass is built from: whether it adds
/// or takes away) and how it shines on the clock.
pub struct H4TurningLight {
    pub built: H4LitLight,
    pub relight: H4Relight,
}

/// Every attached light of `objects` that shines at rest (module doc), and
/// apart from them every attached light of a turning gear (`turning`, by
/// object index: Baboon's `halo3_device_poses`), lit per
/// frame from the gear's function values at its position then: the game
/// updates its objects' attachments each tick (`attachments_update`, and
/// `light_update_state` scales the intensity by the scale's value each
/// update), so a light whose scale follows the gear's `position` shines
/// and dims as it turns. Its place stays the marker's at rest
/// `[not followed: the marker riding the turning node]`.
pub fn h4_attached_lights(
    objects: &LevelObjects,
    reader: &TagLoader,
    turning: &[Option<std::sync::Arc<DeviceAnimation>>],
) -> (Vec<H4LitLight>, Vec<H4TurningLight>, AttachedLightCounts) {
    let mut counts = AttachedLightCounts::default();
    let mut out = Vec::new();
    let mut turning_out = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        let Some(definition) = objects.definition_of(index) else { continue };
        let Some(group) = definition.tag.group.map(u32::to_be_bytes).filter(|&tag| object_type_from_group_tag(blam_tags::game::GameId::Halo4, tag).is_some()) else { continue };
        let Ok(tag) = reader.load(&definition.tag.path, crate::tag_files::reference_group_name(&definition.tag), group) else { continue };
        counts.objects += 1;
        let markers = attachment_markers(objects, index, &tag);
        let loose_weapon = object.kind == ObjectType::Weapon && object.parent.is_none();
        let (lights, cheap) = read_h4_lights(reader, &tag, 0, &markers, world_frame, loose_weapon);
        let gear = turning.get(index).cloned().flatten().zip(DeviceFunctions::of(objects, index));
        for light in lights {
            counts.placed += 1;
            if let Some((animation, device)) = &gear {
                if let Some(turning) = turning_light(&light, object.change_colors, std::sync::Arc::clone(animation), device.clone()) {
                    turning_out.push(turning);
                }
                continue;
            }
            let wanted: Vec<String> = light.inputs().filter(|n| !n.is_empty()).map(str::to_owned).collect();
            let values = objects.function_values_at_rest(index, &wanted, OBJECT_FUNCTION_TIME);
            // Lit from its own place, so no camera fade (module doc): the
            // marker the light sits on is the one whose place `lit` gives
            // back as the light's.
            let at_own_place = markers.iter().find_map(|marker| {
                light
                    .lit(Some(&values), &object.change_colors, None, OBJECT_FUNCTION_TIME, marker.position)
                    .filter(|lit| (0..3).all(|k| (lit.position[k] - marker.position[k]).abs() < 1e-4))
            });
            let scale = light.inputs().next().unwrap_or_default().to_owned();
            match at_own_place {
                Some(lit) => {
                    counts.shine(&scale);
                    out.push(lit);
                }
                None => counts.darken(&scale),
            }
        }
        // `render_object_attachments`' cheap lights (X360 0x82AD1AE8): drawn
        // while the scale (times the secondary) is on, at the still's time.
        for light in cheap {
            counts.placed += 1;
            let wanted: Vec<String> = light.inputs().filter(|n| !n.is_empty()).map(str::to_owned).collect();
            let values = objects.function_values_at_rest(index, &wanted, OBJECT_FUNCTION_TIME);
            let scale = light.inputs().next().unwrap_or_default().to_owned();
            match light.lit(Some(&values), &object.change_colors, None, OBJECT_FUNCTION_TIME) {
                Some(lit) => {
                    counts.shine(&scale);
                    out.push(lit);
                }
                None => counts.darken(&scale),
            }
        }
    }
    (out, turning_out, counts)
}

/// The flares of the `light`s `objects` attach, at rest, as Halo 4's
/// `light_submit_lens_flares` (halo4_tag_test 0x140E607A0, per light of the
/// view's visible-light list, `c_lights_view::submit_attachments`
/// 0x1408B0100) submits them: Reach's rule
/// ([`reach_object_light_flares`](crate::objects::object_lights_reach::reach_object_light_flares)).
/// A tag light with a `Lens Flare` (definition `+416`), active (datum flag
/// 0x2: `light_update_active_status` 0x140E62A70 clears it for a colour of
/// 0 and a loose weapon's light not `always on for weapon`), whose
/// first-person bit (0x1000) matches the player's view (none here), puts its
/// flare at the first marker of its attachment's marker name (0x140E42F10,
/// 0x140E5C060 asking for two and keeping one), facing that marker's
/// forward, scaled by the datum's `+216` (the primary scale) and tinted by
/// its `+220` colour. Listed while the colour's magnitudes sum past 1e-4
/// (`light_visible` 0x140E60A90), by the light's bounds ([`H4Light::bounds`])
/// and Halo 4's fixed priority (near 5, far 0; 0x140E5EC90).
pub fn h4_object_light_flares(objects: &LevelObjects, reader: &TagLoader) -> Vec<crate::objects::object_lights_reach::ObjectLightFlare> {
    use crate::objects::object_lights_reach::{ObjectLightFlare, attachment_scale};
    use crate::render::render_lens_flares_reach::{HALO4_PRIORITY, ListedLight};
    let mut out = Vec::new();
    for (index, object) in objects.objects.iter().enumerate() {
        let Some(definition) = objects.definition_of(index) else { continue };
        let Some(group) = definition.tag.group.map(u32::to_be_bytes).filter(|&tag| object_type_from_group_tag(blam_tags::game::GameId::Halo4, tag).is_some()) else { continue };
        let Ok(tag) = reader.load(&definition.tag.path, crate::tag_files::reference_group_name(&definition.tag), group) else { continue };
        let markers = attachment_markers(objects, index, &tag);
        let loose_weapon = object.kind == ObjectType::Weapon && object.parent.is_none();
        let (lights, _) = read_h4_lights(reader, &tag, 0, &markers, world_frame, loose_weapon);
        for (light_index, light) in lights.iter().enumerate() {
            let Some(lens_flare) = &light.tag.lens_flare else { continue };
            let wanted: Vec<String> = light.inputs().filter(|n| !n.is_empty()).map(str::to_owned).collect();
            let values = objects.function_values_at_rest(index, &wanted, OBJECT_FUNCTION_TIME);
            let Some(color) = light.datum_color(Some(&values), &object.change_colors, OBJECT_FUNCTION_TIME) else { continue };
            if color.iter().map(|c| c.abs()).sum::<f32>() <= SMALLEST {
                continue;
            }
            let Some(first) = crate::objects::object_attachments::placed_at_markers(&markers, &light.marker, &world_frame).into_iter().next() else { continue };
            let sphere = light.bounds(OBJECT_FUNCTION_TIME);
            if sphere.radius <= SMALLEST {
                continue;
            }
            out.push(ObjectLightFlare {
                object: index as u32,
                light: light_index as u32,
                lens_flare: lens_flare.clone(),
                position: first.place.position,
                forward: unit_unless_under_micro(first.place.axes[0]),
                color,
                scale: attachment_scale(Some(&values), &light.scale_by),
                listed: ListedLight { sphere, priority: (!light.tag.never_priority_cull).then_some(HALO4_PRIORITY) },
            });
        }
    }
    out
}

/// `light` of a turning gear lit on the clock: at scene time `t` from the
/// gear's values at its position then ([`DeviceFunctions::values_at`],
/// `H4Light::lit` at its own place), built from its light at its scale's
/// full value; none for a light that is dark even then.
pub fn turning_light(light: &H4Light, change_colors: [[f32; 3]; 4], animation: std::sync::Arc<DeviceAnimation>, device: DeviceFunctions) -> Option<H4TurningLight> {
    let eye = light.position;
    let scale = light.inputs().next().unwrap_or_default().to_owned();
    let mut full = device.values_at(0.0, OBJECT_FUNCTION_TIME);
    if !scale.is_empty() {
        full.insert(scale, 1.0);
    }
    let built = light.lit(Some(&full), &change_colors, None, OBJECT_FUNCTION_TIME, eye)?;
    let light = light.clone();
    let relight: H4Relight = std::sync::Arc::new(move |time: f32| {
        let values = device.values_at(animation.position_at(time), OBJECT_FUNCTION_TIME);
        light.lit(Some(&values), &change_colors, None, OBJECT_FUNCTION_TIME, eye)
    });
    Some(H4TurningLight { built, relight })
}

/// The cheap lights (`gldf` parts) every started effect of a Halo 4 level
/// draws at rest, each with its camera fades: `EffectsSubmitCheapParts` (X360
/// 0x82F0B0D8) walks every live effect each frame and, for each event whose
/// part is a `ligh`, `gldf` or `cpem`, calls `EffectsSubmitCheapAttachment`
/// (0x82F0A568); the `gldf` case, while the event lasts (`*(event + 0x18) >
/// 0`), values the light at its `function input` (the event's age over its
/// duration, or the effect's scale A / B) and adds one at every location
/// instance of the part (`effect_get_part_to_world`), faded from the camera
/// (`h4::lights::cheap_light_fade`). The effects are the objects' started
/// attachments (`attachments_update`: while the primary scale is unset or on;
/// an event effect waits on an event a level at rest never sends) and the
/// `structure_meta` flags' (`effects::spawned_flag_effects`, read on the
/// spawn's stand-in object at the flag, its scales A and B 1 as
/// `effect_creation_data_initialize` sets them). Not ported: the effect's
/// runtime flag 29, which skips its cheap lights and is not set at rest
/// `[inferred]`.
pub fn h4_effect_cheap_lights(
    objects: &LevelObjects,
    flags: &[&crate::scenario::scenario_level_assembly_halo4::Halo4AttachedAtFlag],
    reader: &TagLoader,
    definitions: &std::path::Path,
) -> Vec<(H4LitLight, [f32; 3])> {
    let mut out = Vec::new();
    effect_hosts(objects, flags, reader, definitions, &mut |reader, tag, markers, scale_of, to_world| {
        effect_cheap_parts(reader, tag, markers, scale_of, &mut |mut light, fades| {
            if let Some(to_world) = to_world {
                light.position = blam_tags::math::matrix_math::transform_point(to_world, light.position);
            }
            out.push((light, fades));
        });
    });
    out
}

/// The marker lights (`ligh` parts) every started effect of a Halo 4 level
/// draws at rest: `EffectsSubmitCheapAttachment`'s `ligh` case (X360
/// 0x82F0A568, MCC 0x14036B960), unless the effect's runtime flag 29 is set
/// (not set at rest `[inferred]`, as the cheap lights), while the event
/// lasts, one per location instance of the part at its part-to-world frame
/// ([`H4MarkerLight::lit_at`] at the
/// still's game time). The effects are [`h4_effect_cheap_lights`]'.
pub fn h4_effect_marker_lights(
    objects: &LevelObjects,
    flags: &[&crate::scenario::scenario_level_assembly_halo4::Halo4AttachedAtFlag],
    reader: &TagLoader,
    definitions: &std::path::Path,
) -> Vec<H4LitLight> {
    use blam_tags::math::matrix_math::transform_point;
    use blam_tags::math::matrix_math::transform_vector;
    let mut out = Vec::new();
    effect_hosts(objects, flags, reader, definitions, &mut |reader, tag, markers, scale_of, to_world| {
        effect_parts_lasting(reader, tag, markers, scale_of, *b"ligh", &mut |part, _, place| {
            let Some(light) = crate::objects::object_lights_halo4::read_marker_light(reader, &part.path) else { return };
            let (mut position, mut forward, mut up) = (place.position, place.axes[0], place.axes[2]);
            if let Some(to_world) = to_world {
                position = transform_point(to_world, position);
                forward = transform_vector(to_world, forward);
                up = transform_vector(to_world, up);
            }
            out.extend(light.lit_at(OBJECT_FUNCTION_TIME, position, forward, up));
        });
    });
    out
}

/// The hosts of a level's started effects at rest: each object's started
/// attachments (`attachments_update`: while the primary scale is unset or
/// on), and each `structure_meta` flag's effect on its spawn's stand-in
/// object at the flag. `visit` takes the host's tag, its effect markers,
/// its function values at rest (an attachment's scales; the flag effect's
/// scales A and B, 1 as `effect_creation_data_initialize` sets them), and
/// a flag's frame (objects' markers are in the world already).
#[allow(clippy::type_complexity)]
pub fn effect_hosts(
    objects: &LevelObjects,
    flags: &[&crate::scenario::scenario_level_assembly_halo4::Halo4AttachedAtFlag],
    reader: &TagLoader,
    definitions: &std::path::Path,
    visit: &mut dyn FnMut(&TagLoader, &blam_tags::TagFile, &[crate::models::render_model_markers::RenderModelPreviewMarker], &dyn Fn(&str) -> f32, Option<&[f32; 12]>),
) {
    use crate::objects::object_functions::object_value;
    use crate::objects::object_lights_reach::effect_markers;
    for index in 0..objects.objects.len() {
        let Some(definition) = objects.definition_of(index) else { continue };
        let Some(group) = definition.tag.group.map(u32::to_be_bytes).filter(|&tag| object_type_from_group_tag(blam_tags::game::GameId::Halo4, tag).is_some()) else { continue };
        let Ok(tag) = reader.load(&definition.tag.path, crate::tag_files::reference_group_name(&definition.tag), group) else { continue };
        let markers = effect_markers(objects, index, &tag, reader);
        let scale_of = |name: &str| {
            if name.is_empty() {
                return 1.0;
            }
            let values = objects.function_values_at_rest(index, &[name.to_owned()], OBJECT_FUNCTION_TIME);
            object_value(Some(&values), name)
        };
        visit(reader, &tag, &markers, &scale_of, None);
    }
    for flag in flags {
        let path = flag.tag.path.as_str();
        let Ok(object) = crate::objects::object_definitions::stand_in_object(definitions, crate::game::game_rules::halo4_engine_game(reader.game()), path) else { continue };
        let Ok(effect) = reader.load(path, "effect", *b"effe") else { continue };
        let names: Vec<String> = std::iter::once(String::new())
            .chain(crate::tag_files::tag_fields::elements(effect.root(), "locations").into_iter().map(|location| crate::effects::effects::marker_name(location, "marker name")))
            .collect();
        let markers = crate::scenario::structure_meta_halo4::flag_markers(&names);
        let to_world = crate::scenario::structure_meta_halo4::flag_transform(flag.position, flag.facing);
        let scale_of = |_: &str| 1.0;
        visit(reader, &object, &markers, &scale_of, Some(&to_world));
    }
}

/// [`h4_effect_cheap_lights`] for one object (or a flag's stand-in) `tag`
/// whose effect locations are among `markers`, `scale_of` its function
/// values at rest (an attachment's primary scale; the effect's scales A and
/// B): `found` takes each lit light (placed among `markers`) and its fades.
fn effect_cheap_parts(
    reader: &TagLoader,
    tag: &blam_tags::TagFile,
    markers: &[crate::models::render_model_markers::RenderModelPreviewMarker],
    scale_of: &dyn Fn(&str) -> f32,
    found: &mut dyn FnMut(H4LitLight, [f32; 3]),
) {
    effect_parts_lasting(reader, tag, markers, scale_of, *b"gldf", &mut |part, age, place| {
        let Some(light) = crate::objects::object_lights_halo4::read_cheap_light(reader, &part.path) else { return };
        // `function input`: the age, else the effect's scale A or B (an
        // attachment's primary and secondary scale; 1 at a flag).
        let input = if light.reads_age() { age } else { scale_of(&part.effect.scale_by) };
        if let Some(lit) = light.lit_at(input, place.position) {
            found(lit, light.fades);
        }
    });
}

/// `EffectsSubmitCheapAttachment`'s walk for parts of `group`: each started
/// effect's part (not a one-shot) whose scale is on, while its event runs at
/// the still (its `*(event + 0x18) > 0` always holds once baked), at every location
/// instance (`effect_get_part_to_world`): `found` takes the part, its
/// event's age and its frame (placed among `markers`).
pub fn effect_parts_lasting(
    reader: &TagLoader,
    tag: &blam_tags::TagFile,
    markers: &[crate::models::render_model_markers::RenderModelPreviewMarker],
    scale_of: &dyn Fn(&str) -> f32,
    group: [u8; 4],
    found: &mut dyn FnMut(&crate::effects::effects::EffectPart<'_>, f32, &crate::objects::object_markers::MarkerFrame),
) {
    use crate::effects::effects::part_frame;
    use crate::effects::effects::read_part_placement;
    use crate::objects::object_lights_reach::world_frame;
    let wanted = u32::from_be_bytes(group);
    crate::effects::effects::for_each_attached_part(reader, tag, |part| {
        if part.group != wanted || part.effect.once {
            return;
        }
        if !part.effect.scale_by.is_empty() && scale_of(&part.effect.scale_by) <= 0.0 {
            return;
        }
        // The event runs at the still. Its duration (`event + 0x18`) is past
        // 0: the effect postprocess (MCC 0x1403AF650) bakes an event of no
        // duration to a tick (`bakes_event_durations`), which `age` sees at 0.
        let Some(age) = part.times.age(part.event, OBJECT_FUNCTION_TIME) else { return };
        let (offset, yaw, pitch) = read_part_placement(part.part);
        for marker in part.effect.locations(markers, &part.marker, &world_frame) {
            let (place, node) = world_frame(&marker);
            let (place, _, _) = part.placed(place, node);
            let place = part_frame(&place, offset, yaw, pitch);
            found(&part, age, &place);
        }
    });
}

#[cfg(test)]
mod dynamic_light_tests {
    use super::*;
    use crate::structures::structure_lighting_info_halo4::Halo4LightDefinition;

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

    /// A screen-space light becomes the GL preview's lit light (artistic, a
    /// spot's cone in radians); a forward light and a black one do not (the
    /// control).
    #[test]
    fn dynamic_lights_become_lit_lights() {
        let lit = dynamic_lit_light(&dynamic(true, [1.0, 0.5, 0.0], Halo4LightType::Spot)).unwrap();
        assert!(!lit.physical && lit.spot);
        assert!((lit.outer - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert_eq!((lit.start, lit.end, lit.position), (1.0, 5.0, [1.0, 2.0, 3.0]));
        assert!(dynamic_lit_light(&dynamic(false, [1.0; 3], Halo4LightType::Point)).is_none(), "forward lights are not screen-space");
        assert!(dynamic_lit_light(&dynamic(true, [0.0; 3], Halo4LightType::Point)).is_none(), "too dark");
        assert_eq!((lit.specular, lit.diffuse), (0.0, 0.0), "the definition's contributions, off");
    }

    /// The technique: spot 4 and specular 8 from H4-A's; the gobo and shadow
    /// bits dropped (the control: specular off leaves the spot alone).
    #[test]
    fn the_technique_follows_the_definition() {
        let mut spot = dynamic(true, [1.0; 3], Halo4LightType::Spot);
        spot.definition.specular = true;
        spot.definition.diffuse = true;
        spot.definition.shadows = true;
        assert_eq!(spot.screen_space_technique(), 2 | 4 | 8);
        assert_eq!(drawn_technique(&spot, false), 4 | 8);
        let lit = dynamic_lit_light(&spot).unwrap();
        assert_eq!((lit.specular, lit.diffuse), (1.0, 1.0));
        spot.definition.specular = false;
        assert_eq!(drawn_technique(&spot, false), 4);
        assert_eq!(drawn_technique(&dynamic(true, [1.0; 3], Halo4LightType::Point), false), 0);
        // The gobo bit: kept for a spot whose gobo was found, dropped when it
        // was not (the control), never for a point.
        spot.definition.gobo = Some(blam_tags_definitions::runtime::TagReference { group: Some(u32::from_be_bytes(*b"bitm")), path: "g".into() });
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
        spot.definition.gobo_placement = crate::structures::structure_lighting_info_halo4::Halo4GoboPlacement { repeat: [2.0, 1.0], ..Default::default() };
        let repeated = read(&gobo_rows(&spot), edge(spot.up));
        assert!((repeated[1] + 0.5).abs() < 1e-5, "{repeated:?}");
    }

    /// `rotate_vector_about_axis`: a quarter turn of x about z is y.
    #[test]
    fn rotation_about_an_axis_is_right_handed() {
        let v = rotate_about_axis([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, 0.0);
        assert!(v[0].abs() < 1e-6 && (v[1] - 1.0).abs() < 1e-6 && v[2].abs() < 1e-6, "{v:?}");
    }
}
