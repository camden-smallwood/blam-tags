//! A `light` of Halo 3 and ODST as it stands in the world: its shape, where it
//! points, and the two spheres the game keeps for it. Its tag is
//! [`object_lights_halo3`](crate::objects::object_lights_halo3); which lights a
//! view draws, and how, is [`render_lights`](crate::render::render_lights).
//!
//! Where a level's lights come from:
//! - scenario `light volumes[]` (`light_new_from_scenario`, Ares
//!   `objects/lights.cpp:1909`, G `0x18039DCF8`): every element, `not
//!   automatically` too, except `lightmap type` = `lightmaps only` without a
//!   `Lens Flare`;
//! - each active BSP's `markers[]` with a `marker light palette index`
//!   (`structure_bsp_light_place`, Ares `lights.cpp:2014`, G `0x18039D81C`);
//! - `ligh` attachments of objects and effects' light parts
//!   ([`light_world`](crate::objects::light_world)).

use crate::effects::effect_world::CarriedNow;
use crate::effects::tag_image::TagImage;
use crate::math::function_definitions::NamedFunction;
use crate::objects::light_rules::UnnamedInput;
use crate::objects::object_functions::names::{FunctionName, FunctionsAt};
use crate::scenario::scenario_constants::BspIndex;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::BuildContext;
use blam_tags::TagReferenceAt;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::real_math::{BoundingSphere, cross, dot, length, plus_scaled, unit_or_unchanged as normalize};
use blam_tags_definitions::runtime::TagReference;

/// Where a light came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightSource {
    /// A scenario `light volumes` element.
    Scenario(u32),
    /// A BSP marker.
    Marker { bsp: BspIndex, marker: u32 },
    /// An object's attachment: the object's number in the level
    /// ([`ObjectIndex`](crate::objects::object_placement::ObjectIndex)) and the
    /// attachment's.
    Object { object: u32, attachment: u32 },
    /// A `light` part of the effect an object's attachment starts.
    Effect { object: u32, attachment: u32 },
}

/// A light's shape as placed.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LightGeometry {
    pub frustum: bool,
    /// Sphere radius, or the frustum's cutoff.
    pub radius: f32,
    pub near_width: f32,
    /// Height over width, the gel's picture counted in ([`gel_aspect`]).
    pub height_scale: f32,
    /// Radians.
    pub field_of_view: f32,
    pub falloff: f32,
    pub cutoff: f32,
}

/// The field of view's bounds, just inside 0 and π.
const FIELD_OF_VIEW: [f32; 2] = [0.005_555_555_7, 3.136_037];
/// The narrowest a frustum starts, and the least way along its forward a
/// target may lie for the light to lean toward it.
const LEAST_WIDTH: f32 = 1e-4;

impl LightGeometry {
    /// A frustum's width and height `along` its way from the light.
    fn size_at(&self, along: f32) -> [f32; 2] {
        let width = self.near_width.max(LEAST_WIDTH) + (self.field_of_view.clamp(FIELD_OF_VIEW[0], FIELD_OF_VIEW[1]) * 0.5).tan() * 2.0 * along;
        [width, self.height_scale * width]
    }
}

/// A light as it shines: placed, with the color of the moment.
#[derive(Debug, Clone)]
pub struct Halo3Light {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The middle of its far end; off the forward for a scenario light that
    /// aims at a point ([`aim`]).
    pub target: [f32; 3],
    pub geometry: LightGeometry,
    /// The color function times the intensity function, times an attached
    /// light's change color and scale.
    pub color: [f32; 3],
    pub gel: Option<TagImage>,
}

impl Halo3Light {
    /// The way to its target per unit along its forward: the forward itself
    /// for a light that does not lean.
    fn skew(&self) -> [f32; 3] {
        let delta: [f32; 3] = std::array::from_fn(|i| self.target[i] - self.position[i]);
        let along = dot(delta, self.forward);
        if along > LEAST_WIDTH { delta.map(|v| v / along) } else { self.forward }
    }

    /// Its bounding sphere about `point`, `offset` along the way to its
    /// target (`light_update_bounding_sphere`, Ares `lights.cpp:2247`): a
    /// sphere's own radius and the offset, or for a frustum the distance to
    /// the far corner its skew leans to. What the view test and the clusters
    /// ask.
    pub fn bounds_at(&self, point: [f32; 3], offset: f32) -> BoundingSphere {
        let g = &self.geometry;
        if !g.frustum {
            return BoundingSphere { center: point, radius: offset + g.radius };
        }
        let skew = self.skew();
        let right = cross(self.forward, self.up);
        let [width, height] = g.size_at(g.cutoff);
        let sideways = if dot(right, skew) >= 0.0 { width } else { -width };
        let upward = if dot(self.up, skew) < 0.0 { -height } else { height };
        let corner = plus_scaled(plus_scaled(normalize(skew).map(|v| v * g.cutoff), right, sideways * 0.5), self.up, upward * 0.5);
        BoundingSphere { center: point, radius: length(corner) }
    }

    /// The sphere its priority and its fade by distance go by: the sphere's
    /// own, or for a frustum the smallest one round its eight corners (Halo 3
    /// Sapien `0x140968430`, with the corners of `0x140966350` and the fit of
    /// `0x140C48980`). Not its [bounds](Self::bounds_at).
    pub fn size_sphere(&self) -> BoundingSphere {
        let g = &self.geometry;
        if !g.frustum {
            return BoundingSphere { center: self.position, radius: g.radius };
        }
        let skew = self.skew();
        let axes = [cross(self.forward, self.up), self.up];
        let near = g.size_at(0.0).map(|side| side * 0.5);
        let far = g.size_at(g.cutoff).map(|side| side * 0.5);
        let lean = axes.map(|axis| dot(skew, axis) * g.cutoff);
        // The two ends are rectangles across the forward. The point whose
        // farthest corner of the near end, counted `share`, and of the far
        // end, counted the rest, are nearest: each axis by itself.
        let middle = |share: f32| {
            let across: [f32; 2] = std::array::from_fn(|i| {
                let reach = lean[i].abs();
                let from_near = (1.0 - share) * (reach + far[i]) - share * near[i];
                from_near.max(0.0).min(reach) * lean[i].signum()
            });
            (across, (1.0 - share) * g.cutoff)
        };
        let to_corners = |(across, along): ([f32; 2], f32)| {
            let squared = |half: [f32; 2], from: [f32; 2], way: f32| {
                let side = |i: usize| ((across[i] - from[i]).abs() + half[i]).powi(2);
                side(0) + side(1) + way * way
            };
            [squared(near, [0.0; 2], along), squared(far, lean, g.cutoff - along)]
        };
        // The more the near end counts, the nearer its corners are and the
        // farther the far end's: the sphere is where both are as far, or
        // stands in the far end, which is the wider one.
        let (mut low, mut high) = (0.0f32, 1.0f32);
        for _ in 0..24 {
            let share = 0.5 * (low + high);
            let [to_near, to_far] = to_corners(middle(share));
            if to_near > to_far { low = share } else { high = share }
        }
        let (across, along) = middle(high);
        let [to_near, to_far] = to_corners((across, along));
        let center = plus_scaled(plus_scaled(plus_scaled(self.position, axes[0], across[0]), axes[1], across[1]), self.forward, along);
        BoundingSphere { center, radius: to_near.max(to_far).sqrt() }
    }
}

/// The height over the width of a gel's picture, which the game stretches the
/// light's frustum by (Halo 3 Sapien `0x140964730`; Ares
/// `light_build_intermediate_geometry`): 1 without a picture to ask.
pub fn gel_aspect(tags: &Tags, gel: &TagImage) -> f32 {
    let Some(header) = tags.noted(tags.runtime::<BitmapHeader>(&gel.bitmap, &())) else { return 1.0 };
    match header.image(gel.image, tags.rules().bitmaps.past_end) {
        Some((_, image)) if image.width > 0 && image.height > 0 => f32::from(image.height) / f32::from(image.width),
        _ => 1.0,
    }
}

/// `light_new_from_scenario`'s aim: `t = normalize(target − position)`, zero
/// length → forward; a frustum with `t·forward < 0.5` → forward; the target
/// at `t × (sphere ? radius : (forward·t) × cutoff)`; a `shadow casting`
/// tag moves the position 0.001 along `t`. Returns (position, target).
pub fn aim(position: [f32; 3], forward: [f32; 3], target_point: [f32; 3], geometry: &LightGeometry, shadow_casting: bool) -> ([f32; 3], [f32; 3]) {
    let delta: [f32; 3] = std::array::from_fn(|i| target_point[i] - position[i]);
    let mut t = if length(delta) == 0.0 { forward } else { normalize(delta) };
    if geometry.frustum && dot(t, forward) < 0.5 {
        t = forward;
    }
    let distance = if geometry.frustum { dot(forward, t) * geometry.cutoff } else { geometry.radius };
    let target = std::array::from_fn(|i| position[i] + t[i] * distance);
    let position = if shadow_casting { std::array::from_fn(|i| position[i] + t[i] * 0.001) } else { position };
    (position, target)
}

/// A light tag's reference as a definition keeps it.
pub(super) fn reference_of(at: TagReferenceAt<'_>) -> TagReference {
    TagReference { group: Some(at.group), path: at.name.to_owned() }
}

/// The reference to the tag that is being read.
pub(super) fn own_reference(cx: &BuildContext<'_>) -> TagReference {
    TagReference { group: Some(cx.key().group), path: cx.key().name.to_string() }
}

/// What a light's function reads as its input when it names none
/// (`light_update_state`, Halo 3 Sapien `0x140968990`, Reach X `0x82B75170`).
/// An attached light by the game's `rule`; its clock is the game's, since
/// `light_new_attached` leaves its creation time at -1. One that an effect's
/// part made has its age, over `destroy_after` where it lasts only so long
/// (`light_new_unattached`, `0x1409670A0`, alone sets the bit that divides).
pub(super) fn unnamed_input(rule: UnnamedInput, now: &CarriedNow<'_>, destroy_after: f32) -> f32 {
    if now.made_by_effect {
        return if destroy_after > 0.0 { now.age / destroy_after.max(1e-4) } else { now.age };
    }
    match rule {
        UnnamedInput::Age | UnnamedInput::GameTime => now.time as f32,
        UnnamedInput::One | UnnamedInput::NoFunction => 1.0,
    }
}

/// The input or the range `name` gives: the object's function, 0 where it is
/// off or unknown, or `unnamed` for no name.
pub(super) fn named_or(functions: FunctionsAt<'_>, name: FunctionName, unnamed: f32) -> f32 {
    if name.is_none() { unnamed } else { functions.get(name).or_zero() }
}

/// The object functions `functions` read, each once.
pub(super) fn function_names<'a>(functions: impl IntoIterator<Item = &'a NamedFunction>) -> Vec<FunctionName> {
    let mut names = Vec::new();
    for name in functions.into_iter().flat_map(|function| [function.input, function.range]) {
        if !name.is_none() && !names.contains(&name) {
            names.push(name);
        }
    }
    names
}

/// An attached light's change color; an effect's light has none.
pub(super) fn tint_of(now: &CarriedNow<'_>) -> [f32; 3] {
    now.change_color.filter(|_| !now.made_by_effect).unwrap_or([1.0; 3])
}

/// A light's place, forward and up at its marker, the marker's scale off its
/// axes.
pub(super) fn place_of(now: &CarriedNow<'_>) -> [[f32; 3]; 3] {
    let row = |at: usize| [now.frame[at], now.frame[at + 1], now.frame[at + 2]];
    [row(9), normalize(row(0)), normalize(row(6))]
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::objects::object_functions::names::FunctionValue;
    use blam_tags::TagFunction;
    use blam_tags::math::real_math::distance;
    use std::sync::Arc;

    /// A constant curve, or one whose value is its input.
    pub(in crate::objects) fn curve(constant: Option<f32>) -> Arc<TagFunction> {
        // The type (0 identity, 1 constant), then the output's two ends.
        let mut bytes = [0u8; 32];
        let [low, high] = constant.map_or([0.0, 1.0], |value| [value; 2]);
        bytes[0] = u8::from(constant.is_some());
        bytes[4..8].copy_from_slice(&low.to_le_bytes());
        bytes[8..12].copy_from_slice(&high.to_le_bytes());
        Arc::new(TagFunction::parse(&bytes).expect("a function"))
    }

    /// A light half on, a quarter of a second old, at 0.8 seconds.
    pub(in crate::objects) fn now(functions: FunctionsAt<'_>, made_by_effect: bool) -> CarriedNow<'_> {
        CarriedNow {
            object: None,
            frame: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 5.0, 6.0, 7.0],
            functions,
            change_color: Some([1.0, 0.5, 0.0]),
            scales: [FunctionValue { value: 0.5, on: true }, FunctionValue::ON],
            time: 0.8,
            age: 0.25,
            made_by_effect,
        }
    }

    fn frustum(field_of_view: f32, near_width: f32, target: [f32; 3]) -> Halo3Light {
        let geometry = LightGeometry { frustum: true, radius: 4.0, near_width, height_scale: 0.5, field_of_view, falloff: 4.0, cutoff: 4.0 };
        Halo3Light { position: [1.0, 2.0, 3.0], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], target, geometry, color: [1.0; 3], gel: None }
    }

    fn corners(light: &Halo3Light) -> Vec<[f32; 3]> {
        let right = cross(light.forward, light.up);
        let mut corners = Vec::new();
        for (middle, along) in [(light.position, 0.0), (light.target, light.geometry.cutoff)] {
            let [width, height] = light.geometry.size_at(along).map(|side| side * 0.5);
            for (sideways, upward) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                corners.push(plus_scaled(plus_scaled(middle, right, width * sideways), light.up, height * upward));
            }
        }
        corners
    }

    /// The size sphere of a frustum holds its eight corners and is no larger
    /// than any sphere about a point near its own middle. A wide one stands in
    /// its far end; a slim one between the two.
    #[test]
    fn the_size_sphere_is_the_smallest_round_the_corners() {
        for (light, stands_in_far_end) in [
            (frustum(2.0, 0.1, [5.0, 2.0, 3.0]), true),
            (frustum(0.4, 0.5, [5.0, 2.0, 3.0]), false),
            (frustum(0.4, 0.5, [5.0, 4.0, 2.5]), false),
        ] {
            let sphere = light.size_sphere();
            let corners = corners(&light);
            let reach = |center: [f32; 3]| corners.iter().map(|corner| distance(*corner, center)).fold(0.0, f32::max);
            assert!((reach(sphere.center) - sphere.radius).abs() < 1e-3, "{sphere:?}");
            for axis in 0..3 {
                for step in [-0.05, 0.05] {
                    let mut aside = sphere.center;
                    aside[axis] += step;
                    assert!(reach(aside) > sphere.radius - 1e-4, "smaller about {aside:?}: {sphere:?}");
                }
            }
            assert_eq!((sphere.center[0] - 5.0).abs() < 1e-3, stands_in_far_end, "{sphere:?}");
        }
        let round = Halo3Light { geometry: LightGeometry { frustum: false, ..frustum(1.0, 0.1, [0.0; 3]).geometry }, ..frustum(1.0, 0.1, [0.0; 3]) };
        assert_eq!(round.size_sphere(), BoundingSphere { center: [1.0, 2.0, 3.0], radius: 4.0 });
    }

    /// A light that leans is as long as the way to the corner it leans to; a
    /// sphere's bounds grow by the way it was moved to get into the world.
    #[test]
    fn bounds_reach_the_corner_a_light_leans_to() {
        let straight = frustum(1.0, 0.0, [5.0, 2.0, 3.0]);
        let half = 0.5f32.tan() * 4.0 + LEAST_WIDTH * 0.5;
        let expected = (16.0 + half * half * 1.25).sqrt();
        let bounds = straight.bounds_at(straight.position, 0.0);
        assert!((bounds.radius - expected).abs() < 1e-3, "{} against {expected}", bounds.radius);
        let round = Halo3Light { geometry: LightGeometry { frustum: false, ..straight.geometry }, ..straight };
        assert_eq!(round.bounds_at([0.0; 3], 0.25), BoundingSphere { center: [0.0; 3], radius: 4.25 });
    }
}
