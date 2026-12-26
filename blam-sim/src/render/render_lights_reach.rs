//! Reach's lights as a view takes them: the light's numbers in the form the
//! game's own light shader wants, and which of the lights in sight it draws.
//!
//! There are three kinds. A **screen light** is drawn over the finished
//! picture; an **inline light** is five rows of constants inside the static
//! shaders; a **re-render light** draws its receivers again. They come from the
//! level's `structure_lighting_info`, from objects and from effects.
//!
//! `S` marks addresses of Reach's Sapien, `T` of reach_tag_test, `X` of the
//! 360 build.

use std::sync::Arc;

use blam_tags::math::real_math::{BoundingSphere, cross, distance, dot, unit_above_or_unchanged};
use blam_tags::{TagLoadError, TagStruct};

use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::objects::light_priority::LightPriority;
use crate::objects::object_lights_reach::{CheapFalloff, CheapLightDefinition, ReachLightMethod, ReachLitLight, light_axes};
use crate::render::render_view::View;
use crate::structures::structure_lighting_info_reach::{BungieLightType, GenericLightShape, GenericLightType, MaxLight, ScreenSpaceLightShaderOverride, StructureLightingInfo};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// Up to this a light gives nothing (`S 0x140B98720`).
const BLACK: f32 = 1e-4;
/// The far end of an inline light that names none (`X 0x826A4040`).
const DEFAULT_END: f32 = 5.0;

/// A BSP's cheap lights in the order of each cluster's marker references
/// (Sapien `0x140B95CB0`). The marker and definition are resolved at load.
pub struct StructureCheapLights {
    clusters: Vec<Vec<StructureCheapLight>>,
}

#[derive(Clone)]
struct StructureCheapLight {
    position: [f32; 3],
    definition: Arc<CheapLightDefinition>,
}

impl RuntimeTag for StructureCheapLights {
    type Params = ();
    const LAYER: u8 = layer::LEVEL;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let markers = root.elements("markers");
        let lights = root.elements("cheap light references");
        let mut resolved = vec![None; lights.len()];
        let clusters = root.elements("clusters").into_iter().map(|cluster| {
            cluster.elements("cheap light marker refs").into_iter().filter_map(|row| {
                let index = row.index("cheap light reference reference")?;
                let light = lights.get(index)?;
                let resolved = resolved.get_mut(index)?;
                resolved.get_or_insert_with(|| {
                    let marker = markers.get(light.index("marker index")?)?;
                    let definition = cx.noted(cx.runtime::<CheapLightDefinition>(light.reference("cheap light")?, &()))?;
                    Some(StructureCheapLight { position: marker.read_point3d("position").to_array(), definition })
                }).clone()
            }).collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        Ok(Self { clusters })
    }

    fn heap_bytes(&self) -> usize {
        self.clusters.capacity() * size_of::<Vec<StructureCheapLight>>()
            + self.clusters.iter().map(|cluster| cluster.capacity() * size_of::<StructureCheapLight>()).sum::<usize>()
    }
}

impl StructureCheapLights {
    /// Cheap lights of this cluster that shine. The three curves take the
    /// signed render clock (Sapien `0x140B95CB0`).
    pub fn shining(&self, cluster: u16, time: f64) -> impl Iterator<Item = ReachScreenLight> + '_ {
        let time = game_time_input(TimeWrap::Seconds7200, time);
        self.clusters.get(usize::from(cluster)).into_iter().flatten().filter_map(move |light| {
            let definition = &light.definition;
            let CheapFalloff::Share(share) = definition.falloff else { return None };
            let color = definition.color.evaluate_color(time, 1.0);
            let intensity = definition.intensity.evaluate(time, 1.0);
            let color = [color.red, color.green, color.blue].map(|channel| channel * intensity);
            let radius = definition.radius.evaluate(time, 1.0);
            color.iter().any(|&channel| channel > 0.0).then(|| ReachScreenLight::cheap(light.position, color, radius, share))
        })
    }
}

// ---------------------------------------------------------------------------
// The cone and the fades

/// Cosine of the cutoff, falloff ratio and falloff power of a
/// `structure_lighting_info` definition: only a round spot has a cone, all
/// others are full in every direction.
pub fn light_cone(light_type: GenericLightType, shape: GenericLightShape, size: f32, cutoff: f32, falloff: f32) -> [f32; 3] {
    if light_type != GenericLightType::Spot || shape != GenericLightShape::Circle {
        return [-2.0, 1.0, 1.0];
    }
    let edge = (cutoff * 0.5).cos();
    let spread = (size * 0.5).cos() - edge;
    [edge, if spread >= BLACK { 1.0 / spread } else { 1.0 }, falloff]
}

/// A spot's frustum (`light_get_geometry_from_lighting_info_definition`,
/// `X 0x82B770C0`): the tangent of its half angle to the left, and how many
/// times as far it opens upward.
pub fn light_frustum(shape: GenericLightShape, bungie: BungieLightType, aspect: f32, cutoff: f32) -> [f32; 2] {
    let square = shape == GenericLightShape::Circle || bungie == BungieLightType::InlinedLight || aspect <= 0.0;
    let up = if square { 1.0 } else { 1.0 / aspect };
    [(cutoff * 0.5).tan() / up.sqrt(), up]
}

/// The cone of an inline or re-render light, `(cosine of the cutoff, ratio)`.
/// Unlike for a screen light the shape does not count (`X 0x826A4C90`).
pub fn inline_cone(cone: Option<(f32, f32)>, falloff: f32) -> [f32; 3] {
    match cone {
        Some((cutoff, ratio)) => [cutoff, ratio, falloff],
        None => [-2.0, 1.0, falloff],
    }
}

/// How bright a structure light at `position` still is for `eye`
/// (`X 0x826A1270`). `None` from its fade out distance on, where every kind of
/// it is dropped (`X 0x82B75BB0`, `S 0x1410A2F80`).
pub fn instance_fade(position: [f32; 3], eye: [f32; 3], fade_out: f32, fade_start: f32) -> Option<f32> {
    let away = distance(position, eye);
    let span = fade_out - fade_start;
    (away < fade_out).then(|| if span > 0.0 { ((fade_out - away) / span).min(1.0) } else { 1.0 })
}

/// How bright a light `away` from the eye is by its `near fading distance`:
/// out up to that distance, whole from twice as far (tag lights
/// `S 0x140B98720`, cheap lights of effects `S 0x1405C84B0`). `None`: not
/// drawn.
pub fn near_fade(away: f32, near_fading: f32) -> Option<f32> {
    let fade = if near_fading > 0.0 { (away / near_fading - 1.0).clamp(0.0, 1.0) } else { 1.0 };
    (fade > BLACK).then_some(fade)
}

/// How strongly a tag light's shadow falls, `away` from the eye: whole up to
/// four fifths of its `shadow cutoff distance`, gone at that distance
/// (`S 0x140B98720`). `None`: the light is drawn without a map. A cutoff of 0
/// never fades it.
pub fn shadow_strength(away: f32, cutoff: f32) -> Option<f32> {
    if cutoff <= BLACK {
        return Some(1.0);
    }
    let left = (1.0 - away / cutoff) / 0.2;
    (left > 0.0).then(|| left.min(1.0))
}

/// One light of the static shaders' `simple_lights` (`initialize_simple_light`,
/// `X 0x826A3ED0`; `lights\simple_lights.hlsl`):
///
/// | Row | xyz | w |
/// |---|---|---|
/// | 0 | position | 0 |
/// | 1 | forward turned round | 0 |
/// | 2 | color, not exposed: the shaders expose all they add up | 0 |
/// | 3 | cosine of the cutoff, falloff ratio, falloff power | 0 |
/// | 4 | end squared, end, `1 / max(end - start, 1e-4)` | 0 |
///
/// `range`: end, start.
pub fn simple_light_rows(position: [f32; 3], forward: [f32; 3], color: [f32; 3], cone: [f32; 3], [end, start]: [f32; 2]) -> [[f32; 4]; 5] {
    let end = if end > 0.0 { end } else { DEFAULT_END };
    let row = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
    [row(position), row(forward.map(|v| -v)), row(color), row(cone), row([end * end, end, 1.0 / (end - start).max(BLACK)])]
}

// ---------------------------------------------------------------------------
// A light over the picture

/// A box on a light's own axes (forward, left, up) out of which it shines on
/// nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightClip {
    pub center: [f32; 3],
    pub half: [f32; 3],
}

impl LightClip {
    /// As far as a light reaches, to be [`Self::cut`].
    fn of_reach(end: f32) -> Self {
        Self { center: [0.0; 3], half: [end; 3] }
    }

    /// One axis from `negative` to `positive`, which may stand the wrong way
    /// round (`S 0x141152860`).
    fn cut(&mut self, axis: usize, positive: f32, negative: f32) {
        let (high, low) = if negative >= positive { (negative, positive) } else { (positive, negative) };
        self.half[axis] = (high - low) * 0.5;
        self.center[axis] = (high + low) * 0.5;
    }
}

/// A light as the game's screen light shader takes it (`X 0x826A1270`).
#[derive(Debug, Clone, PartialEq)]
pub struct ReachScreenLight {
    /// Where it shines from: the light, or behind it the tip of its frustum.
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    /// Before the exposure.
    pub color: [f32; 3],
    /// Falloff power of the cone.
    pub power: f32,
    /// End, `1 / (end - start)`, cosine of the cutoff, falloff ratio.
    pub attenuation: [f32; 4],
    /// As [`light_frustum`]; `None` shines all round.
    pub frustum: Option<[f32; 2]>,
    pub specular: bool,
    /// Takes the exposure whole, a tag's or a structure's light takes the
    /// scene's share.
    pub cheap: bool,
    pub clip: Option<LightClip>,
    /// The shader that a structure light names; `None` lights with the usual
    /// surface.
    pub shader: Option<ScreenSpaceLightShaderOverride>,
}

impl ReachScreenLight {
    fn cheap(position: [f32; 3], color: [f32; 3], radius: f32, share: f32) -> Self {
        let span = radius * share;
        Self {
            position,
            forward: [1.0, 0.0, 0.0],
            left: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            color,
            power: 5.0,
            attenuation: [radius, if span >= BLACK { span.recip() } else { 0.0 }, -2.0, 1.0],
            frustum: None,
            specular: false,
            cheap: true,
            clip: None,
            shader: None,
        }
    }

    /// A light of the structure. `None`: it has no definition, or no color.
    pub fn of_structure(light: &MaxLight, info: &StructureLightingInfo) -> Option<Self> {
        let instance = info.instances.get(light.instance as usize)?;
        let definition = info.definition_of(instance)?;
        let color = [light.color.red, light.color.green, light.color.blue];
        if color.iter().map(|c| c.abs()).sum::<f32>() <= BLACK {
            return None;
        }
        let forward = unit_above_or_unchanged(light.forward.to_array(), 1e-6);
        let up = unit_above_or_unchanged(light.up.to_array(), 1e-6);
        let far = definition.far_attenuation_bounds;
        let span = far.upper - far.lower;
        let [cutoff, ratio, power] =
            light_cone(definition.light_type, definition.shape, definition.hotspot_size, definition.hotspot_cutoff_size, definition.hotspot_falloff_speed);
        Some(Self {
            position: light.origin.to_array(),
            forward,
            left: unit_above_or_unchanged(cross(up, forward), 1e-6),
            up,
            color,
            power,
            attenuation: [far.upper, if span > 0.0 { 1.0 / span } else { 1.0 / BLACK }, cutoff, ratio],
            frustum: (definition.light_type == GenericLightType::Spot)
                .then(|| light_frustum(definition.shape, instance.bungie_light_type, definition.aspect, definition.hotspot_cutoff_size)),
            specular: instance.flags.screen_space_light_has_specular,
            cheap: false,
            // Only without a frustum, and always on all three axes
            // (`S 0x140B97EA0`).
            clip: (definition.flags.has_clipping_planes && definition.light_type != GenericLightType::Spot).then(|| {
                let mut clip = LightClip::of_reach(far.upper);
                for (axis, planes) in definition.clipping_planes.iter().enumerate() {
                    clip.cut(axis, planes.upper, planes.lower);
                }
                clip
            }),
            shader: info.shader_of(instance),
        })
    }

    /// A light of an object or an effect as it shines now; `details` are its
    /// tag's.
    pub fn of_lit(lit: &ReachLitLight, details: Option<&ReachLightDetails>) -> Self {
        let (forward, left, up) = if lit.cheap {
            // A cheap light has a place and nothing else.
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
        } else {
            let (left, up) = light_axes(lit.forward, lit.up);
            (lit.forward, left, up)
        };
        // Rows 0 and 1 of the rotation hold half the cotangent of either half
        // angle on their axis.
        let frustum = lit.frustum.then(|| {
            let across = 0.5 / dot(lit.rotation[1], left).abs().max(1e-6);
            let high = 0.5 / dot(lit.rotation[0], up).abs().max(1e-6);
            [across, high / across]
        });
        let clip = details.and_then(|details| details.clip).filter(|_| !lit.frustum && !lit.cheap && lit.method != ReachLightMethod::Rerender);
        Self {
            position: lit.origin,
            forward,
            left,
            up,
            color: lit.color,
            power: lit.falloff_power,
            attenuation: lit.attenuation,
            frustum,
            specular: lit.specular,
            cheap: lit.cheap,
            clip,
            // A `light` tag names no shader.
            shader: None,
        }
    }

    /// The ball all it lights lies in, and for a frustum the full angle of the
    /// round cone about its corners.
    pub fn reach(&self) -> (BoundingSphere, Option<f32>) {
        let cone = self.frustum.map(|[tangent, aspect]| 2.0 * (tangent * (1.0 + aspect * aspect).sqrt()).atan());
        (BoundingSphere { center: self.position, radius: self.attenuation[0] }, cone)
    }

    /// The eight rows the shader reads:
    ///
    /// | Row | xyz | w |
    /// |---|---|---|
    /// | 0 | position | end |
    /// | 1 | forward | `1 / (end - start)` |
    /// | 2 | left | cosine of the cutoff |
    /// | 3 | up | falloff ratio |
    /// | 4 | color | falloff power |
    /// | 5 | tangent to the left, times that upward, 1 for a frustum | 1 with a highlight |
    /// | 6 | half sides of the clip box | 1 with a box |
    /// | 7 | center of the clip box | 1 for a cheap light |
    pub fn rows(&self) -> [[f32; 4]; 8] {
        let row = |v: [f32; 3], w: f32| [v[0], v[1], v[2], w];
        let flag = |on: bool| if on { 1.0 } else { 0.0 };
        let [end, ratio, cutoff, angle_ratio] = self.attenuation;
        let [tangent, aspect] = self.frustum.unwrap_or([1.0, 1.0]);
        let clip = self.clip.unwrap_or(LightClip { center: [0.0; 3], half: [end; 3] });
        [
            row(self.position, end),
            row(self.forward, ratio),
            row(self.left, cutoff),
            row(self.up, angle_ratio),
            row(self.color, self.power),
            [tangent, aspect, flag(self.frustum.is_some()), flag(self.specular)],
            row(clip.half, flag(self.clip.is_some())),
            row(clip.center, flag(self.cheap)),
        ]
    }
}

// ---------------------------------------------------------------------------
// What only the view needs of a `light` tag

/// The fields of a `light` tag that count for how a view draws the light and
/// not for how it shines.
#[derive(Debug, Clone, PartialEq)]
pub struct ReachLightDetails {
    /// `clip flags` and the six `clip` distances. Only screen and inline lights
    /// of type `sphere` take it (`S 0x141152240`).
    pub clip: Option<LightClip>,
    /// The side named by `shadow quality`, in texels.
    shadow_side: u32,
}

impl ReachLightDetails {
    fn read(light: &TagStruct<'_>) -> Self {
        Self { clip: light_clip(light), shadow_side: shadow_side(&light.option("shadow quality")) }
    }

    /// The quality setting raises the map one step (Sapien `0x1411529A0`,
    /// `0x141152950`).
    pub fn shadow_side(&self, high_quality: bool) -> u32 {
        match (self.shadow_side, high_quality) {
            (512, true) => 800,
            (side, true) => 2 * side,
            (side, false) => side,
        }
    }
}

impl RuntimeTag for ReachLightDetails {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _params: &()) -> Result<Self, TagLoadError> {
        Ok(Self::read(&cx.own()?.root()))
    }

    fn heap_bytes(&self) -> usize {
        0
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The regular map sizes (`0x141152950`).
fn shadow_side(quality: &str) -> u32 {
    match quality {
        "shadow 256x256" => 256,
        "shadow 512x512" => 512,
        "shadow 800x800" => 800,
        _ => 128,
    }
}

/// The clip box of a light: each axis from `clip -a` to `clip +a` where its
/// flag is on and the two are the right way round, else as far as the light
/// reaches (`S 0x141152240`).
fn light_clip(light: &TagStruct<'_>) -> Option<LightClip> {
    let end = light.real("attenuation end distance");
    let mut clip = LightClip::of_reach(end);
    let mut any = false;
    let axes = [("clip x", "clip +x", "clip -x"), ("clip y", "clip +y", "clip -y"), ("clip z", "clip +z", "clip -z")];
    for (axis, (flag, positive, negative)) in axes.into_iter().enumerate() {
        if !light.has_flag("clip flags", flag) {
            continue;
        }
        clip.cut(axis, light.real(positive), light.real(negative));
        any = true;
    }
    any.then_some(clip)
}

// ---------------------------------------------------------------------------
// Which lights a view draws

/// What the priority of a listed light comes from (`S 0x1410A0500`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ReachLightRank {
    /// A structure light's is the largest there is.
    Preplaced,
    /// A `light` tag's; `None` for `never priority cull`.
    Tag(Option<LightPriority>),
}

/// What the choice of a view goes by.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachLightPlace {
    pub bounds: BoundingSphere,
    pub rank: ReachLightRank,
}

impl ReachLightPlace {
    /// How `view` takes the light; `None` where its priority keeps it off the
    /// view's list. There is no power by a transition distance.
    pub fn taken(&self, view: &View) -> Option<TakenLight> {
        match self.rank {
            ReachLightRank::Preplaced => Some(TakenLight::By(f32::MAX)),
            ReachLightRank::Tag(None) => Some(TakenLight::Always),
            ReachLightRank::Tag(Some(priority)) => {
                // The minimum distance is in world units, before the camera
                // scale. Only near and far priority enter this game.
                let away = distance(self.bounds.center, view.position).max(0.1);
                let size = (self.bounds.radius / (2.0 * away * view.fov_scale.max(0.001))).clamp(0.0, 1.0);
                let priority = (1.0 - size) * priority.far + size * priority.near;
                (priority > 0.3).then_some(TakenLight::By(priority))
            }
        }
    }
}

/// How the cap takes a light that a view lists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TakenLight {
    /// `never priority cull`: it is drawn, and fills a place.
    Always,
    /// By its priority.
    By(f32),
}

/// The lights the game's priority list holds.
const MOST_RANKED: usize = 256;

/// Which of the `listed` lights of one kind are drawn in `places`
/// (`fade_and_process_highest_priority_visible_lights`, `S 0x140B96250`): those
/// never culled, then those whose priority is **above** that of the first light
/// without a place. So lights that tie with that one all go, places or not.
/// Highest first; of equals the one listed first.
pub fn highest_priority_lights(listed: impl IntoIterator<Item = (u32, TakenLight)>, places: usize) -> Vec<u32> {
    let mut drawn = Vec::new();
    let mut ranked: Vec<(u32, f32)> = Vec::new();
    for (light, taken) in listed {
        match taken {
            TakenLight::Always => drawn.push(light),
            TakenLight::By(priority) => ranked.push((light, priority)),
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(MOST_RANKED);
    let bar = ranked.get(places.saturating_sub(drawn.len())).map_or(0.0, |&(_, priority)| priority);
    drawn.extend(ranked.into_iter().filter(|&(_, priority)| priority > bar).map(|(light, _)| light));
    drawn
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::game::GameId;
    use blam_tags::math::{RealBounds, RealRgbColor};
    use blam_tags::{TagFieldData, TagFile};

    use crate::structures::structure_lighting_info_reach::{
        GenericLightDefinition, GenericLightFlags, GenericLightInstance, lights_add_max_light_in_lighting_info,
    };

    fn by(priorities: &[f32]) -> Vec<(u32, TakenLight)> {
        priorities.iter().enumerate().map(|(light, &priority)| (light as u32, TakenLight::By(priority))).collect()
    }

    /// More lights than places: only those above the first one left out, so a
    /// tie at the bar takes the whole tie away.
    #[test]
    fn a_tie_at_the_bar_draws_none_of_the_tie() {
        assert_eq!(highest_priority_lights(by(&[1.0, 3.0, 2.0]), 2), [1, 2]);
        assert_eq!(highest_priority_lights(by(&[3.0, 2.0, 2.0]), 2), [0]);
        assert_eq!(highest_priority_lights(by(&[1.0, 1.0]), 2), [0, 1], "places for all");
        assert!(highest_priority_lights(by(&[f32::MAX, f32::MAX]), 1).is_empty());
    }

    /// A light that is never culled is drawn at any cap and takes a place from
    /// the others.
    #[test]
    fn a_light_never_culled_takes_a_place() {
        let mut listed = by(&[5.0, 4.0]);
        listed.push((2, TakenLight::Always));
        assert_eq!(highest_priority_lights(listed.clone(), 2), [2, 0]);
        assert_eq!(highest_priority_lights(listed, 0), [2]);
    }

    /// With a default tag a light is listed out to 2.8 of its radii, farther
    /// where the view's scale is smaller, and with `never priority cull` at any
    /// distance.
    #[test]
    fn the_priority_goes_by_the_scaled_distance() {
        let place = |priority| ReachLightPlace { bounds: BoundingSphere { center: [0.0; 3], radius: 1.0 }, rank: ReachLightRank::Tag(priority) };
        let view = |away: f32, fov_scale: f32| View { position: [away, 0.0, 0.0], fov_scale, ..View::default() };
        let default = place(Some(LightPriority::of(GameId::HaloReach, "default", "default", "")));
        // Weight 0 at (1 - size) * -0.5 + size * 4 = 0.3: size 8 / 45.
        let gone = 45.0 / 16.0;
        assert!(default.taken(&view(gone * 0.99, 1.0)).is_some());
        assert!(default.taken(&view(gone * 1.01, 1.0)).is_none());
        assert!(default.taken(&view(gone * 1.2, 0.785)).is_some(), "the view's scale counts");
        assert_eq!(place(None).taken(&view(1e4, 1.0)), Some(TakenLight::Always));
    }

    #[test]
    fn the_priority_clamps_world_distance_before_scaling_and_has_no_power() {
        let light = ReachLightPlace {
            bounds: BoundingSphere { center: [0.0; 3], radius: 0.05 },
            rank: ReachLightRank::Tag(Some(LightPriority { near: 2.0, far: 0.0, power: 2.0 })),
        };
        assert_eq!(light.taken(&View { fov_scale: 0.5, ..View::default() }), Some(TakenLight::By(1.0)));
    }

    #[test]
    fn fades_end_where_the_game_drops_the_light() {
        assert_eq!(instance_fade([0.0; 3], [5.0, 0.0, 0.0], 10.0, 5.0), Some(1.0));
        assert_eq!(instance_fade([0.0; 3], [7.5, 0.0, 0.0], 10.0, 5.0), Some(0.5));
        assert_eq!(instance_fade([0.0; 3], [10.0, 0.0, 0.0], 10.0, 5.0), None);
        assert_eq!(near_fade(1.0, 1.0), None);
        assert_eq!(near_fade(1.5, 1.0), Some(0.5));
        assert_eq!(near_fade(0.0, 0.0), Some(1.0));
        assert_eq!(shadow_strength(100.0, 0.0), Some(1.0), "no cutoff, no fade");
        assert_eq!(shadow_strength(8.0, 10.0).map(|s| (s * 100.0).round()), Some(100.0));
        assert_eq!(shadow_strength(9.0, 10.0).map(|s| (s * 100.0).round()), Some(50.0));
        assert_eq!(shadow_strength(10.0, 10.0), None);
    }

    /// The box of a light that clips one axis: that axis from its own pair,
    /// also when the two stand the wrong way round, the others as far as the
    /// light reaches. An untouched tag has none.
    #[test]
    fn a_clip_box_takes_the_flagged_axes_only() {
        let mut tag = TagFile::new(blam_tags::test_kits::definition("haloreach_mcc/light.json")).expect("a definition");
        let details = ReachLightDetails::read(&tag.root());
        assert_eq!(details, ReachLightDetails { clip: None, shadow_side: 128 });
        let mut set = |name: &str, value: TagFieldData| {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(name).expect("the light's field");
            field.set(value).expect("a value");
        };
        set("attenuation end distance", TagFieldData::Real(1.5));
        set("clip flags", TagFieldData::LongFlags { value: 1, names: Vec::new() });
        set("clip +x", TagFieldData::Real(-0.05));
        set("clip -x", TagFieldData::Real(1.5));
        let clip = ReachLightDetails::read(&tag.root()).clip.expect("a box");
        assert!((clip.half[0] - 0.775).abs() < 1e-6 && (clip.center[0] - 0.725).abs() < 1e-6, "{clip:?}");
        assert_eq!((&clip.half[1..], &clip.center[1..]), (&[1.5, 1.5][..], &[0.0, 0.0][..]));
    }

    /// A light of the structure takes its definition's six planes with the flag
    /// alone, a spot never; and the shader its instance names.
    #[test]
    fn a_structure_light_has_the_box_of_its_definition() {
        let light = |light_type: GenericLightType, has_clipping_planes: bool| {
            let shader = ScreenSpaceLightShaderOverride { albedo_blend: 0.5, ..ScreenSpaceLightShaderOverride::default() };
            let info = StructureLightingInfo {
                definitions: vec![GenericLightDefinition {
                    light_type,
                    flags: GenericLightFlags { has_clipping_planes, ..GenericLightFlags::default() },
                    color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
                    intensity: 1.0,
                    hotspot_cutoff_size: 1.0,
                    far_attenuation_bounds: RealBounds { lower: 1.0, upper: 9.0 },
                    // The last pair stands the wrong way round.
                    clipping_planes: [RealBounds { lower: -1.0, upper: 3.0 }, RealBounds { lower: -2.0, upper: 2.0 }, RealBounds { lower: 4.0, upper: 0.0 }],
                    ..GenericLightDefinition::default()
                }],
                instances: vec![GenericLightInstance {
                    bungie_light_type: BungieLightType::ScreenSpaceLight,
                    shader_reference_index: if has_clipping_planes { 0 } else { -1 },
                    ..GenericLightInstance::default()
                }],
                shader_overrides: vec![shader],
            };
            let made = lights_add_max_light_in_lighting_info(0, &info);
            ReachScreenLight::of_structure(&made[0], &info).expect("a light")
        };
        let cut = light(GenericLightType::Omni, true);
        assert_eq!(cut.clip, Some(LightClip { center: [1.0, 0.0, 2.0], half: [2.0, 2.0, 2.0] }));
        assert_eq!(cut.shader.map(|shader| shader.albedo_blend), Some(0.5));
        let whole = light(GenericLightType::Omni, false);
        assert_eq!((whole.clip, whole.shader), (None, None));
        assert_eq!(light(GenericLightType::Spot, true).clip, None);
    }

    #[test]
    fn high_quality_uses_the_next_shadow_map_size() {
        let sides = [128, 256, 512, 800].map(|shadow_side| ReachLightDetails { clip: None, shadow_side });
        assert_eq!(sides.map(|details| details.shadow_side(true)), [256, 512, 800, 1600]);
    }

    #[test]
    fn inline_rows_give_a_light_without_an_end_five_units() {
        let rows = simple_light_rows([1.0, 2.0, 3.0], [1.0, 0.0, 0.0], [0.5; 3], inline_cone(None, 1.0), [0.0, 0.0]);
        assert_eq!(rows[1][0], -1.0);
        assert_eq!(rows[3], [-2.0, 1.0, 1.0, 0.0]);
        assert_eq!(rows[4], [25.0, 5.0, 0.2, 0.0]);
    }

    /// A lit light as `ReachLightDefinition::lit` builds it: a frustum's first
    /// two rotation rows hold half the cotangent of each half angle along up
    /// and left (`render_screenspace_light_internal`).
    fn lit(frustum: bool) -> ReachLitLight {
        let (forward, up, left) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]);
        let (cot, height) = (2.0f32, 0.5f32);
        let row = |side: [f32; 3], by: f32| -> [f32; 3] { std::array::from_fn(|axis| 0.5 * (forward[axis] - side[axis] * by)) };
        ReachLitLight {
            method: ReachLightMethod::Screenspace,
            specular: true,
            frustum,
            cheap: false,
            origin: [1.0, 2.0, 3.0],
            position: [1.5, 2.0, 3.0],
            forward,
            up,
            color: [2.0, 4.0, 8.0],
            falloff_power: 3.0,
            attenuation: [5.0, 0.25, 0.8, 4.0],
            rotation: if frustum { [row(up, cot / height), row(left, cot), forward] } else { [up, left, forward] },
            range: [5.0, 1.0],
            near_fading: 0.0,
            gel: None,
        }
    }

    /// A frustum's tangent (1 / cot) and its height over its width come back
    /// from its rotation rows; its axes are the light's, and its origin,
    /// attenuation and color pass through. The control: a sphere has no
    /// frustum.
    #[test]
    fn a_frustums_shape_comes_back_from_its_rotation_rows() {
        let light = ReachScreenLight::of_lit(&lit(true), None);
        let [tangent, aspect] = light.frustum.expect("a frustum");
        assert!((tangent - 0.5).abs() < 1e-6 && (aspect - 0.5).abs() < 1e-6, "{tangent} {aspect}");
        assert_eq!((light.left, light.up), ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]));
        assert_eq!((light.position, light.attenuation, light.color), ([1.0, 2.0, 3.0], [5.0, 0.25, 0.8, 4.0], [2.0, 4.0, 8.0]));
        let rows = light.rows();
        assert_eq!(rows[5], [tangent, aspect, 1.0, 1.0]);
        let sphere = ReachScreenLight::of_lit(&lit(false), None);
        assert_eq!(sphere.frustum, None);
        assert_eq!(sphere.rows()[5], [1.0, 1.0, 0.0, 1.0]);
    }
}
