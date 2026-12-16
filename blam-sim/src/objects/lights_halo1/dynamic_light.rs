//! Halo CE's dynamic lights on a level's objects (`lights_preprocess_scene`,
//! MCC `0x7FB590`): each `light` attachment CE-E read, placed at its marker
//! with its tag's look (colour interpolation, gel and the gel's turning
//! functions), its value, colour, radius and point rows at a time, and the
//! two each object takes (`lights_prepare_for_object_dynamic`).

use std::collections::HashMap;
use std::sync::Arc;

use crate::bitmaps::bitmap_images::{Image, decode_game_image};
use blam_tags::math::real_math::unit_or_unchanged;
use blam_tags::math::matrix_math::{transform_point, transform_vector};
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use crate::math::periodic_functions_halo1::periodic_evaluate;
use crate::objects::lights_halo1::HeldLightColor;
use crate::objects::lights_halo1::light::light_color;
use crate::objects::object_attachments_halo1::{Halo1Attachment, halo1_gel_basis};
use crate::objects::object_functions::object_functions_halo1::CeObjectFunctionState;
use crate::objects::object_markers_halo1::CeObjectMarkers;
use crate::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;
use blam_tags::math::color_math::rgb_brightness_halo1;
use crate::scenario::scenario_level_assembly_halo1::{Halo1LevelAssembly, Halo1LightDefinition};
use crate::tag_files::tag_fields::has_flag;
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::tag_options_halo1::{CeOption as _, PeriodicFunction};
use blam_tags::bitmap::SamplerKind;

/// What a `light` tag adds to CE-E's definition for drawing it: the colour
/// interpolation, the gel and the gel's turning functions.
#[derive(Debug, Clone)]
pub struct CeLightLook {
    pub interpolation: RgbInterpolation,
    /// `primary cube map`, decoded as a cube.
    pub gel: Option<Arc<Image>>,
    /// `yaw function`/`period`, `pitch …`, `roll …` (a 0 period reads 1, as
    /// the block proc leaves it).
    pub yaw: (PeriodicFunction, f32),
    pub pitch: (PeriodicFunction, f32),
    pub roll: (PeriodicFunction, f32),
}

impl Default for CeLightLook {
    fn default() -> Self {
        Self {
            interpolation: RgbInterpolation { hsv: false, long_way: false },
            gel: None,
            yaw: (PeriodicFunction::One, 1.0),
            pitch: (PeriodicFunction::One, 1.0),
            roll: (PeriodicFunction::One, 1.0),
        }
    }
}

/// Light tags read once each.
#[derive(Default)]
pub struct CeLightLooks {
    known: HashMap<String, Arc<CeLightLook>>,
}

impl CeLightLooks {
    /// `path`'s look, read through `reader` the first time.
    pub fn get(&mut self, reader: &TagLoader, path: &str) -> Arc<CeLightLook> {
        let key = path.to_ascii_lowercase();
        if let Some(known) = self.known.get(&key) {
            return Arc::clone(known);
        }
        let look = Arc::new(read_light_look(reader, path).unwrap_or_default());
        self.known.insert(key, Arc::clone(&look));
        look
    }
}

fn read_light_look(reader: &TagLoader, path: &str) -> Option<CeLightLook> {
    let tag = reader.load(path, "light", *b"ligh").ok()?;
    let root = tag.root();
    let function = |name: &str| {
        let period = root.read_real(&format!("{name} period")).filter(|p| *p != 0.0).unwrap_or(1.0);
        (PeriodicFunction::read(root, &format!("{name} function")).unwrap_or(PeriodicFunction::One), period)
    };
    let gel = root.read_tag_ref_path("primary cube map").filter(|p| !p.is_empty()).and_then(|p| decode_game_image(reader, &p, SamplerKind::Cube, 0));
    Some(CeLightLook {
        interpolation: RgbInterpolation {
            hsv: has_flag(root, "interpolation flags", "blend in hsv"),
            long_way: has_flag(root, "interpolation flags", "...more colors"),
        },
        gel,
        yaw: function("yaw"),
        pitch: function("pitch"),
        roll: function("roll"),
    })
}

/// CE-E's `(a, r, g, b)` as `(r, g, b, a)`.
fn rgba(argb: [f32; 4]) -> [f32; 4] {
    [argb[1], argb[2], argb[3], argb[0]]
}

/// One dynamic light on a level object, in the world.
#[derive(Debug, Clone)]
pub struct CeDynamicLight {
    /// Its object's [`Level::objects`](crate::scenario::scenario_zone_state::Level::objects) index.
    pub object: usize,
    pub definition: Halo1LightDefinition,
    pub look: Arc<CeLightLook>,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub primary: Option<u8>,
    pub change_color: Option<u8>,
    pub change_colors: [[f32; 3]; 4],
    pub functions: Option<Arc<CeObjectFunctionState>>,
    /// A light an effect made (`light_new_unattached`): the value its age
    /// gives it (`1 − falloff(age / duration)` × the part's scale), in
    /// place of a function's, and a colour of the bounds alone.
    pub fixed: Option<f32>,
    /// An effect's light on the level clock: the value the light at its
    /// place has now, none while there is none (it then lights nothing).
    pub live: Option<Arc<CeLiveLight>>,
    /// Its colour from frame to frame, as its datum keeps it.
    pub held: HeldLightColor,
}

/// An effect light's place on the level clock (CE-FX-AUDIT): what the
/// effect scenery's feed found there at its last step
/// (the host's `CeParticleField::light_value_at`).
#[derive(Debug, Default)]
pub struct CeLiveLight(std::sync::Mutex<Option<f32>>);

impl CeLiveLight {
    pub fn set(&self, value: Option<f32>) {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = value;
    }

    pub fn get(&self) -> Option<f32> {
        *self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl CeDynamicLight {
    /// Whether it lights at all: a live light only while one is at its place.
    pub fn present(&self) -> bool {
        self.live.as_ref().is_none_or(|live| live.get().is_some())
    }

    /// What `object_get_function_value` gives it at `time`: 1 with no
    /// `primary scale`, else its output (0 for an object without functions).
    pub fn value(&self, time: f32) -> f32 {
        if let Some(live) = &self.live {
            return live.get().unwrap_or(0.0);
        }
        if let Some(value) = self.fixed {
            return value;
        }
        let Some(slot) = self.primary else { return 1.0 };
        self.functions.as_ref().map_or(0.0, |f| f.outputs(time)[usize::from(slot)])
    }

    pub fn color(&self, time: f32) -> [f32; 3] {
        let d = &self.definition;
        if !self.present() {
            return [0.0; 3];
        }
        let change = self.change_color.map_or([1.0; 3], |k| self.change_colors[usize::from(k)]);
        let value = self.value(time);
        self.held.frame([value, change[0], change[1], change[2]], |mut held| {
            if self.fixed.is_some() || self.live.is_some() {
                let rgb = |c: [f32; 4]| [c[1], c[2], c[3]];
                // `light_new_unattached`'s: into the light's colour, kept at a
                // hue of exactly 1 ([`HeldLightColor`]).
                rgb_colors_interpolate_halo1(self.look.interpolation, rgb(d.color_lower), rgb(d.color_upper), value, &mut held);
                return held;
            }
            light_color(self.look.interpolation, rgba(d.color_lower), rgba(d.color_upper), change, value, held)
        })
    }

    /// `radius × lerp(radius modifier)`.
    pub fn radius(&self, time: f32) -> f32 {
        if !self.present() {
            return 0.0;
        }
        let (lo, hi) = self.definition.radius_modifier;
        self.definition.radius * (lo + (hi - lo) * self.value(time))
    }

    /// The largest radius its value can give it.
    pub fn reach(&self) -> f32 {
        let (lo, hi) = self.definition.radius_modifier;
        self.definition.radius * lo.max(hi).max(0.0)
    }

    /// The gel's frame at `time` (MCC `0x847FA0`).
    pub fn gel_basis(&self, time: f32) -> [[f32; 3]; 3] {
        let at = |(function, period): (PeriodicFunction, f32)| periodic_evaluate(function, time / period);
        halo1_gel_basis(self.forward, self.up, at(self.look.yaw), at(self.look.pitch), at(self.look.roll))
    }

    /// `rasterizer_set_model_lighting_point_light`'s three rows: position
    /// with `1/r²`, forward with spot A, colour with spot B; and the radius.
    /// `None` when it is black or has no radius.
    pub fn point_rows(&self, time: f32) -> Option<([[f32; 4]; 3], f32)> {
        let color = self.color(time);
        let radius = self.radius(time);
        if color == [0.0; 3] || radius <= 0.0 {
            return None;
        }
        let (a, b) = self.definition.spot_terms();
        let [x, y, z] = self.position;
        let [i, j, k] = self.forward;
        let [r, g, bl] = color;
        Some(([[x, y, z, 1.0 / (radius * radius)], [i, j, k, a], [r, g, bl, b]], radius))
    }
}

/// The dynamic lights `attachments` hang on object `object`, placed by its
/// `transform` at its `markers`: each `light` attachment whose tag CE-E
/// read and is `dynamic`.
#[allow(clippy::too_many_arguments)]
pub fn ce_object_lights(
    object: usize,
    attachments: &[Halo1Attachment],
    assembly: &Halo1LevelAssembly,
    markers: &CeObjectMarkers,
    transform: &[f32; 12],
    change_colors: [[f32; 3]; 4],
    functions: Option<&Arc<CeObjectFunctionState>>,
    reader: &TagLoader,
    looks: &mut CeLightLooks,
) -> Vec<CeDynamicLight> {
    let mut out = Vec::new();
    for attachment in attachments.iter().filter(|a| a.tag.group == Some(u32::from_be_bytes(*b"ligh"))) {
        let Some(definition) = assembly.lights.iter().find(|l| l.tag.path.eq_ignore_ascii_case(&attachment.tag.path)) else { continue };
        if !definition.dynamic {
            continue;
        }
        let at = markers.get(&attachment.marker, 1).first();
        out.push(CeDynamicLight {
            object,
            definition: definition.clone(),
            look: looks.get(reader, &attachment.tag.path),
            position: transform_point(transform, at.position),
            forward: unit_or_unchanged(transform_vector(transform, at.axes[0])),
            up: unit_or_unchanged(transform_vector(transform, at.axes[2])),
            primary: attachment.primary_scale,
            change_color: attachment.change_color,
            change_colors,
            functions: functions.cloned(),
            fixed: None,
            live: None,
            held: crate::objects::lights_halo1::HeldLightColor::default(),
        });
    }
    out
}

/// `lights_prepare_for_object_dynamic` for object `object` whose sphere is
/// at `center` of `reach` (2-ce §2.7): two lights kept as the game keeps
/// them (`find_point_lights_for_object_in_cluster` `0x7F94E0`,
/// [`point_light_rows`](crate::objects::lights_halo1::point::point_light_rows)'s
/// keep: found order, a later light replacing the lowest-scored slot only
/// when it scores higher; no sort), as the model stages' six rows in slot
/// order; unused rows zero. `lights` is in discovery order.
pub fn ce_object_point_lights(lights: &[CeDynamicLight], object: usize, center: [f32; 3], reach: f32, time: f32) -> [[f32; 4]; CE_POINT_LIGHT_ROWS] {
    let mut found: Vec<([[f32; 4]; 3], f32)> = Vec::with_capacity(2);
    for light in lights {
        if light.definition.dont_light_own_object && light.object == object {
            continue;
        }
        let Some((rows, radius)) = light.point_rows(time) else { continue };
        let d: [f32; 3] = std::array::from_fn(|k| rows[0][k] - center[k]);
        let distance = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if distance >= radius + reach {
            continue;
        }
        let score = rgb_brightness_halo1([rows[2][0], rows[2][1], rows[2][2]]) * (1.0 - distance * distance / (radius * radius));
        crate::objects::lights_halo1::point::keep_light(&mut found, rows, score);
    }
    let mut out = [[0.0; 4]; CE_POINT_LIGHT_ROWS];
    for (index, (rows, _)) in found.iter().enumerate() {
        out[index * 3..index * 3 + 3].copy_from_slice(rows);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CE-FX-AUDIT: an effect's light (`fixed`) takes its age's value for
    /// its colour (the bounds alone) and radius, whatever its primary scale
    /// says; control: the same light attached, with a primary scale and no
    /// functions, reads 0.
    #[test]
    fn an_effect_light_takes_its_fixed_value() {
        let mut fading = light([1.0, 1.0, 0.0, 0.0], 4.0);
        fading.definition.color_lower = [1.0, 0.0, 0.0, 0.0];
        fading.definition.color_upper = [1.0, 1.0, 1.0, 1.0];
        fading.primary = Some(0);
        fading.fixed = Some(0.5);
        assert_eq!(fading.value(3.0), 0.5);
        assert_eq!(fading.color(3.0), [0.5, 0.5, 0.5]);
        let attached = CeDynamicLight { fixed: None, ..fading };
        assert_eq!(attached.value(3.0), 0.0, "control: a primary scale with no functions reads 0");
    }

    /// CE-FX-AUDIT: an effect light on the level clock lights with the
    /// value its place has now, and not at all (no radius, black, no point
    /// rows) while no light is there; control: the same light, there again,
    /// lights.
    #[test]
    fn a_live_effect_light_lights_only_while_its_light_is_there() {
        let mut fading = light([1.0, 1.0, 1.0, 1.0], 4.0);
        fading.definition.color_lower = [1.0, 0.0, 0.0, 0.0];
        let live = Arc::new(CeLiveLight::default());
        fading.live = Some(Arc::clone(&live));
        assert_eq!((fading.radius(0.0), fading.color(0.0)), (0.0, [0.0; 3]), "none there: it lights nothing");
        assert!(fading.point_rows(0.0).is_none());
        live.set(Some(0.25));
        assert_eq!(fading.value(0.0), 0.25);
        assert_eq!(fading.color(0.0), [0.25; 3]);
        assert_eq!(fading.radius(0.0), 4.0);
        assert!(fading.point_rows(0.0).is_some(), "control: there again, it lights");
    }

    fn light(color: [f32; 4], radius: f32) -> CeDynamicLight {
        CeDynamicLight {
            object: 0,
            definition: Halo1LightDefinition {
                dynamic: true,
                radius,
                radius_modifier: (1.0, 1.0),
                cos_falloff: -1.0,
                cos_cutoff: -1.0,
                color_lower: color,
                color_upper: color,
                ..Halo1LightDefinition::default()
            },
            look: Arc::new(CeLightLook::default()),
            position: [0.0; 3],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            fixed: None,
            live: None,
            held: crate::objects::lights_halo1::HeldLightColor::default(),
            primary: None,
            change_color: None,
            change_colors: [[1.0; 3]; 4],
            functions: None,
        }
    }

    /// The change colour tints by the bounds' alphas: none at alpha 0
    /// (multiplied in), wholly the light's own at alpha 1.
    #[test]
    fn light_colours_follow_the_bounds_alphas() {
        let flat = RgbInterpolation { hsv: false, long_way: false };
        assert_eq!(light_color(flat, [1.0, 0.5, 0.0, 0.0], [1.0, 0.5, 0.0, 0.0], [0.5, 1.0, 1.0], 0.5, [0.0; 3]), [0.5, 0.5, 0.0]);
        assert_eq!(light_color(flat, [1.0, 0.5, 0.0, 1.0], [1.0, 0.5, 0.0, 1.0], [0.5, 1.0, 1.0], 0.5, [0.0; 3]), [1.0, 0.5, 0.0]);
    }

    /// An object takes two lights that reach it, kept as the game keeps them
    /// (`0x7F94E0`, settled in stage 1's IDA pass): in the order found, not
    /// sorted (this used to sort, brightest first); a later light replaces the
    /// lowest-scored slot only when it scores higher. One out of reach, and
    /// its own under `don't light own object`, are left out.
    #[test]
    fn objects_take_the_two_best_lights_in_reach() {
        let mut near = light([0.0, 1.0, 1.0, 1.0], 10.0);
        near.position = [2.0, 0.0, 0.0];
        let mut dim = light([0.0, 0.2, 0.2, 0.2], 10.0);
        dim.position = [1.0, 0.0, 0.0];
        let mut far = light([0.0, 1.0, 1.0, 1.0], 1.0);
        far.position = [50.0, 0.0, 0.0];
        let mut own = light([0.0, 1.0, 1.0, 1.0], 10.0);
        own.object = 7;
        own.definition.dont_light_own_object = true;
        let rows = ce_object_point_lights(&[dim.clone(), far, near.clone(), own.clone()], 7, [0.0; 3], 0.5, 0.0);
        assert_eq!(rows[0][..3], [1.0, 0.0, 0.0], "the dim one, found first, keeps slot 0");
        assert_eq!(rows[3][..3], [2.0, 0.0, 0.0], "then the bright one");
        assert_eq!(rows[3][3], 0.01, "1 / r²");
        // The control: for another object its own light counts.
        let other = ce_object_point_lights(&[dim.clone(), own.clone()], 3, [0.0; 3], 0.5, 0.0);
        assert_eq!(other[0][..3], [1.0, 0.0, 0.0]);
        assert_eq!(other[3][..3], [0.0, 0.0, 0.0]);
        assert_eq!(other[3][3], 0.01);
        assert_eq!(other[5][..3], [1.0, 1.0, 1.0]);
        // A third light that scores higher replaces the lowest slot (dim's);
        // one scoring lower than both is dropped.
        let third = ce_object_point_lights(&[dim.clone(), near.clone(), own], 3, [0.0; 3], 0.5, 0.0);
        assert_eq!(third[0][..3], [0.0, 0.0, 0.0], "own replaced dim in slot 0");
        assert_eq!(third[3][..3], [2.0, 0.0, 0.0]);
        let mut dimmer = dim.clone();
        dimmer.definition.color_lower = [0.0, 0.1, 0.1, 0.1];
        dimmer.definition.color_upper = [0.0, 0.1, 0.1, 0.1];
        let kept = ce_object_point_lights(&[near, dim, dimmer], 7, [0.0; 3], 0.5, 0.0);
        assert_eq!(kept[0][..3], [2.0, 0.0, 0.0]);
        assert_eq!(kept[3][..3], [1.0, 0.0, 0.0], "the dimmer third is dropped");
    }

    /// A light whose `primary scale` reads an object without functions
    /// takes value 0: its colour is the lower bound's
    /// (`lights_preprocess_scene` MCC `0x7FB590`: `object_get_function_value`
    /// `0x803500` reads the object's stored output, 0, then
    /// `rgb_colors_interpolate_and_scale` `0x4E7030`), so a light whose lower
    /// bound is black is off (the game skips a black light), and one whose
    /// bounds agree stays on (the must-disagree case: value 0 alone turns
    /// nothing off). With no `primary scale` the value is 1.
    #[test]
    fn a_light_scaled_by_a_missing_output_is_off() {
        let mut l = light([0.0, 1.0, 1.0, 1.0], 4.0);
        l.definition.color_lower = [0.0; 4];
        assert_eq!(l.value(0.0), 1.0);
        assert!(l.point_rows(0.0).is_some(), "value 1: the upper bound, lit");
        l.primary = Some(1);
        assert_eq!(l.value(0.0), 0.0);
        assert_eq!(l.color(0.0), [0.0; 3]);
        assert!(l.point_rows(0.0).is_none(), "value 0: the black lower bound, off");
        // The control: bounds that agree keep their colour at value 0.
        let mut steady = light([0.0, 1.0, 1.0, 1.0], 4.0);
        steady.primary = Some(1);
        assert_eq!(steady.value(0.0), 0.0);
        assert!(steady.point_rows(0.0).is_some(), "value 0 with a lit lower bound stays on");
    }
}
