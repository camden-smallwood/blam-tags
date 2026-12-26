//! Halo CE object lighting in a level. No Ares counterpart: Halo CE's
//! `object_lights.c`.
//!
//! An object's lighting is a `render_lighting` (116 bytes: ambient, two
//! distant lights, reflection tint, shadow vector and color), sampled from
//! the lightmap under the object:
//!
//! - `lights_distant_lighting_at_point` (MCC `0x7FA2E0`, read): start from
//!   the BSP's `default *` block with its count forced to 2 when `default
//!   ambient color` red is not 0, else the global default; cast 10 wu down
//!   (four sideways rays for elevator machines) onto the structure. The
//!   surface there, its base map's texel and its lightmap's
//!   ([`crate::geometry::geometry_sampling_halo1`]) go to
//!   `build_distant_lights` (MCC `0x7F8EF0`, read).
//! - `lights_prepare_for_object_static` (MCC `0x7FAEE0`, read): objects
//!   without object flag `0x4000` (scenery, light fixtures, controls, sound
//!   scenery, machines that are not elevators) average the center and four
//!   corner samples; the others take the center alone.
//! - The rays meet the structure and never another object.

use std::f32::consts::FRAC_1_SQRT_2;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::math::RealPoint3d;
use blam_tags::math::color_math::rgb_brightness_halo1;
use blam_tags::math::real_math::{normalize3d, saturate};

use crate::effects::surroundings::SurroundingLight;
use crate::geometry::geometry_sampling::sampled_bsps;
use crate::geometry::geometry_sampling_halo1::{Halo1LightingBsp, Halo1Sampling, halo1_sampling_load, light_particle, structure_test_vector};
use crate::objects::object_placement::{LevelObjects, ObjectIndex, ObjectType};
use crate::physics::collisions::{BspCollision, LevelCollision};
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::Tags;

/// `object_light_ambient_base` (MCC `0xC4FD58`).
const AMBIENT_BASE: f32 = 0.03;
/// `object_light_ambient_scale` (MCC `0xC4FD5C`).
const AMBIENT_SCALE: f32 = 0.4;
/// `object_light_secondary_scale` (MCC `0xC4FD60`).
const SECONDARY_SCALE: f32 = 1.0;
/// `lightmap_sample_raycast_down` (MCC `0xB2850C`).
const RAY_DOWN: [[f32; 3]; 1] = [[0.0, 0.0, -10.0]];
/// `lightmap_sample_raycast_sideways` (MCC `0xB28518`), tried in order.
const RAY_SIDEWAYS: [[f32; 3]; 4] = [[-10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, -10.0, 0.0], [0.0, 10.0, 0.0]];
/// The one object MCC dims after its static lighting.
const HALO_CLOSEUP: &str = "cinematics\\scenery\\planets\\halo_closeup\\halo_closeup";

/// One distant light: its color and the direction it travels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DistantLight {
    pub color: [f32; 3],
    pub direction: [f32; 3],
}

/// `render_lighting` without its point lights: what the model
/// shaders read as c21–c25, the reflection tint and the shadow.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RenderLighting {
    pub ambient: [f32; 3],
    pub distant_light_count: u16,
    pub distant: [DistantLight; 2],
    /// `(a, r, g, b)`.
    pub reflection_tint: [f32; 4],
    pub shadow_vector: [f32; 3],
    pub shadow_color: [f32; 3],
}

/// `default_object_lighting` (MCC `0xB28498`): the lighting of an
/// object with no sample and no BSP default.
pub const DEFAULT_OBJECT_LIGHTING: RenderLighting = RenderLighting {
    ambient: [0.2, 0.2, 0.2],
    distant_light_count: 2,
    distant: [
        DistantLight { color: [1.0, 1.0, 1.0], direction: [-0.577, -0.577, -0.577] },
        DistantLight { color: [0.4, 0.4, 0.5], direction: [0.0, 0.0, 1.0] },
    ],
    reflection_tint: [0.5, 1.0, 1.0, 1.0],
    shadow_vector: [0.0, 0.0, -1.0],
    shadow_color: [0.0, 0.0, 0.0],
};

impl RenderLighting {
    /// c21 to c25 as the model upload writes them (MCC Sapien `0x4C2690`,
    /// the `0xB`-row write from c15 at `0x4C2967`): each distant light's
    /// direction then color, both 0 for a light past the count, then the
    /// ambient color. `model.vsh` reads them as light 2 and light 3, then
    /// ambient. The upload leaves `w` unset; it is 0 here.
    pub fn vertex_rows(&self) -> [[f32; 4]; 5] {
        let row = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
        let light = |at: usize| {
            if at < usize::from(self.distant_light_count) {
                [row(self.distant[at].direction), row(self.distant[at].color)]
            } else {
                [[0.0; 4]; 2]
            }
        };
        let [[dir0, color0], [dir1, color1]] = [light(0), light(1)];
        [dir0, color0, dir1, color1, row(self.ambient)]
    }

    /// A `render_lighting` block as stored in a tag: the sbsp's `default *`
    /// fields with `prefix` `"default "`, a material's with `""`.
    pub fn read(s: &TagStruct<'_>, prefix: &str) -> RenderLighting {
        let rgb = |name: &str| s.rgb(&format!("{prefix}{name}"));
        let vector = |name: &str| s.read_vec3(&format!("{prefix}{name}")).to_array();
        let light = |number: u8| DistantLight {
            color: rgb(&format!("distant light {number} color")),
            direction: vector(&format!("distant light {number} direction")),
        };
        let [red, green, blue, alpha] = s.argb(&format!("{prefix}reflection tint"));
        RenderLighting {
            ambient: rgb("ambient color"),
            // At most the two there are.
            distant_light_count: match s.int(&format!("{prefix}distant light count")) {
                ..=0 => 0,
                1 => 1,
                2.. => 2,
            },
            distant: [light(0), light(1)],
            reflection_tint: [alpha, red, green, blue],
            shadow_vector: vector("shadow vector"),
            shadow_color: rgb("shadow color"),
        }
    }
}

/// The `brighter than it should be` boost of `build_distant_lights`: the
/// color is scaled by `1 + f`, by `1/m` when that passes 1, or by `f/m`
/// when it stays under `f` (`m` its largest component; nothing when `m` is
/// 0).
fn brighten(c: [f32; 3], f: f32) -> [f32; 3] {
    let m = c[0].max(c[1]).max(c[2]);
    let scale = if m == 0.0 {
        1.0
    } else if m * (1.0 + f) > 1.0 {
        1.0 / m
    } else if m * (1.0 + f) < f {
        f / m
    } else {
        1.0 + f
    };
    c.map(|v| v * scale)
}

/// `build_distant_lights` (MCC `0x7F8EF0`): the lighting of a
/// sample with normal `n`, surface color `d`, incident radiosity direction
/// `r` of accuracy `a`, and lightmap color `l`. `flags` bit 2 is the object
/// tag's `brighter than it should be`.
fn build_distant_lights(flags: u8, n: [f32; 3], d: [f32; 3], r: [f32; 3], a: f32, l: [f32; 3]) -> RenderLighting {
    let b = rgb_brightness_halo1(l);
    let secondary = SECONDARY_SCALE * b;
    let dir0 = r.map(|v| -v);
    let tint_rgb = [0, 1, 2].map(|k| saturate(d[k] * 3.0 + 0.5) * saturate(l[k] + l[k] + 0.25));
    let k = a.powf(0.25);
    let (mut sx, mut sy) = (dir0[0] * k, dir0[1] * k);
    let len = (sx * sx + sy * sy).sqrt();
    let sz = if len >= 0.707 {
        sx *= 0.707 / len;
        sy *= 0.707 / len;
        -0.707
    } else {
        -(1.0 - len * len).sqrt()
    };
    let shadow_term = (1.0 - a) * 0.5;
    let shadow = [0, 1, 2].map(|c| {
        let v = (1.0 - l[c] * 1.3) + shadow_term;
        if AMBIENT_BASE <= v { v.min(1.0) } else { AMBIENT_BASE }
    });
    let mut out = RenderLighting {
        ambient: l.map(|c| c * AMBIENT_SCALE + AMBIENT_BASE),
        distant_light_count: 2,
        distant: [DistantLight { color: l, direction: dir0 }, DistantLight { color: d.map(|c| secondary * c), direction: n }],
        reflection_tint: [saturate(b * 1.5 + 0.25), tint_rgb[0], tint_rgb[1], tint_rgb[2]],
        shadow_vector: [sx, sy, sz],
        shadow_color: shadow,
    };
    if flags & 4 != 0 {
        out.ambient = brighten(out.ambient, 0.2);
        out.distant[0].color = brighten(out.distant[0].color, 0.3);
        out.distant[1].color = brighten(out.distant[1].color, 0.2);
        let tint = brighten([out.reflection_tint[1], out.reflection_tint[2], out.reflection_tint[3]], 0.5);
        out.reflection_tint = [1.0, tint[0], tint[1], tint[2]];
    }
    out
}

/// `lights_distant_lighting_at_point` (MCC `0x7FA2E0`, read): `(hit,
/// lighting)`. `flags` bit 0 casts the four sideways rays (elevator
/// machines), bit 2 brightens (`brighter than it should be`). Without a
/// usable sample the lighting is the starting one.
pub fn lights_distant_lighting_at_point(bsp: &Halo1LightingBsp, collision: &BspCollision, flags: u8, point: [f32; 3]) -> (bool, RenderLighting) {
    let rays: &[[f32; 3]] = if flags & 1 != 0 { &RAY_SIDEWAYS } else { &RAY_DOWN };
    let hit = rays.iter().find_map(|&ray| structure_test_vector(bsp, collision, point, ray));
    match hit.and_then(|hit| bsp.surface_sample(&hit)) {
        Some(at) => (true, build_distant_lights(flags, at.normal, at.diffuse, at.radiosity, at.accuracy, at.light)),
        None => (false, bsp.starting_lighting()),
    }
}

fn add_lighting(sum: &mut RenderLighting, x: &RenderLighting) {
    let add3 = |a: &mut [f32; 3], b: [f32; 3]| {
        for (s, v) in a.iter_mut().zip(b) {
            *s += v;
        }
    };
    add3(&mut sum.ambient, x.ambient);
    for (s, v) in sum.reflection_tint.iter_mut().zip(x.reflection_tint) {
        *s += v;
    }
    for (s, v) in sum.distant.iter_mut().zip(x.distant) {
        add3(&mut s.color, v.color);
        add3(&mut s.direction, v.direction);
    }
    add3(&mut sum.shadow_color, x.shadow_color);
    add3(&mut sum.shadow_vector, x.shadow_vector);
}

/// How an object's lighting was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Halo1LightingSource {
    /// This many of the samples hit lit structure (1 for a center-only
    /// object).
    Sampled(u8),
    /// No sample hit: the BSP's default.
    BspDefault,
    /// No sample hit and the BSP has no default.
    GlobalDefault,
    /// The object is in no loaded BSP, or in no level at all.
    NoBsp,
}

/// What `lights_prepare_for_object_static` needs to know of an object.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Halo1LightingSubject {
    /// The bounding sphere.
    center: [f32; 3],
    radius: f32,
    /// Object flag `0x4000`: units, items and elevator machines take one
    /// sample.
    center_only: bool,
    /// Object flag `0x8000`: elevator machines cast sideways.
    elevator: bool,
    /// Object tag flag `brighter than it should be`.
    brighter: bool,
    /// The definition is `halo_closeup` (MCC dims it).
    halo_closeup: bool,
}

/// `lights_prepare_for_object_static` (MCC `0x7FAEE0`, read).
fn lights_prepare_for_object_static(bsp: &Halo1LightingBsp, collision: &BspCollision, o: &Halo1LightingSubject) -> (RenderLighting, Halo1LightingSource) {
    let flags = u8::from(o.elevator) | if o.brighter { 4 } else { 0 };
    let fallback = if bsp.default_lighting.is_some() { Halo1LightingSource::BspDefault } else { Halo1LightingSource::GlobalDefault };
    let (center_hit, mut out) = lights_distant_lighting_at_point(bsp, collision, flags, o.center);
    if o.center_only {
        return (out, if center_hit { Halo1LightingSource::Sampled(1) } else { fallback });
    }
    let mut hits = u8::from(center_hit);
    if !center_hit {
        out = RenderLighting { distant_light_count: 2, ..RenderLighting::default() };
    }
    let mut last = out;
    for n in 0..4u8 {
        let dx = if n & 1 != 0 { FRAC_1_SQRT_2 } else { -FRAC_1_SQRT_2 };
        let dy = if n & 2 != 0 { FRAC_1_SQRT_2 } else { -FRAC_1_SQRT_2 };
        let at = [o.radius * dx + o.center[0], o.radius * dy + o.center[1], o.center[2]];
        let (hit, sample) = lights_distant_lighting_at_point(bsp, collision, flags, at);
        last = sample;
        if hit {
            hits += 1;
            add_lighting(&mut out, &sample);
        }
    }
    let source = if hits == 0 { fallback } else { Halo1LightingSource::Sampled(hits) };
    if hits == 0 {
        out = last;
    } else if hits > 1 {
        let k = 1.0 / f32::from(hits);
        let scale = |v: &mut [f32; 3]| *v = v.map(|x| x * k);
        scale(&mut out.ambient);
        out.reflection_tint = out.reflection_tint.map(|x| x * k);
        for d in &mut out.distant {
            scale(&mut d.color);
            scale(&mut d.direction);
            d.direction = normalize3d(d.direction).0;
        }
        scale(&mut out.shadow_color);
        scale(&mut out.shadow_vector);
        out.shadow_vector = normalize3d(out.shadow_vector).0;
    }
    if o.halo_closeup {
        out.distant[0].color = [0.15; 3];
    }
    (out, source)
}

// ---------------------------------------------------------------- objects

/// One object's lighting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo1ObjectLight {
    pub lighting: RenderLighting,
    pub source: Halo1LightingSource,
    /// What its tag and its type say (object flag `0x40000` clear). Whether a
    /// frame draws it also needs its size on screen and the shadow's darkness
    /// ([`crate::render::render_lightmap_shadows`]).
    pub casts_shadow: bool,
}

impl Halo1ObjectLight {
    /// One step toward `sampled` of an object that moves (Sapien `0x5E7960`):
    /// every component at most 0.03, a direction then made unit length
    /// (`0x5E7F50`). `None`: there.
    pub(crate) fn toward(&self, sampled: &Self) -> Option<Self> {
        const STEP: f32 = 0.03;
        const NEAR: f32 = 0.0001;
        fn step<const N: usize>(shown: &mut [f32; N], to: &[f32; N], away: &mut f32) {
            for (shown, to) in shown.iter_mut().zip(to) {
                *away = away.max((to - *shown).abs());
                *shown += (to - *shown).clamp(-STEP, STEP);
            }
        }
        let (mut light, to, mut away) = (self.lighting, &sampled.lighting, 0.0f32);
        step(&mut light.ambient, &to.ambient, &mut away);
        for (shown, to) in light.distant.iter_mut().zip(&to.distant) {
            step(&mut shown.color, &to.color, &mut away);
            step(&mut shown.direction, &to.direction, &mut away);
            shown.direction = normalize3d(shown.direction).0;
        }
        step(&mut light.reflection_tint, &to.reflection_tint, &mut away);
        step(&mut light.shadow_vector, &to.shadow_vector, &mut away);
        light.shadow_vector = normalize3d(light.shadow_vector).0;
        step(&mut light.shadow_color, &to.shadow_color, &mut away);
        if away <= NEAR && self.lighting.distant_light_count == to.distant_light_count {
            return None;
        }
        light.distant_light_count = to.distant_light_count;
        Some(Self { lighting: light, source: sampled.source, casts_shadow: self.casts_shadow })
    }
}

/// What lights the objects of a Halo CE level: the light data of its BSPs and
/// the structure the rays meet.
#[derive(Debug)]
pub(crate) struct Halo1ObjectLighter {
    sampling: Halo1Sampling,
    collision: Arc<LevelCollision>,
    active: BspMask,
}

impl Halo1ObjectLighter {
    pub(crate) fn new(level: &Level, collision: Arc<LevelCollision>, tags: &Tags) -> Self {
        Self { sampling: halo1_sampling_load(sampled_bsps(level), tags), collision, active: level.active }
    }

    /// `object`'s light where `transform` puts it, from the first loaded BSP
    /// it belongs to (Halo CE draws one BSP).
    pub(crate) fn light(&self, objects: &LevelObjects, object: ObjectIndex, transform: &[f32; 12]) -> Halo1ObjectLight {
        let (Some(row), Some(definition)) = (objects.get(object), objects.definition_of(object)) else {
            // Without a definition it draws nothing.
            return Halo1ObjectLight { lighting: DEFAULT_OBJECT_LIGHTING, source: Halo1LightingSource::NoBsp, casts_shadow: false };
        };
        let sphere = definition.lighting_bounds.world(transform);
        let found = self.sampling.bsps.iter().filter(|bsp| row.bsps.contains(bsp.bsp)).find_map(|bsp| Some((bsp, self.collision.bsp(bsp.bsp)?)));
        let (lighting, source) = match found {
            Some((bsp, collision)) => {
                let flags = &definition.lighting;
                let subject = Halo1LightingSubject {
                    center: sphere.center,
                    radius: sphere.radius,
                    center_only: flags.sample_center_only,
                    // The only machines with one sample.
                    elevator: definition.kind == ObjectType::Machine && flags.sample_center_only,
                    brighter: flags.brighter,
                    halo_closeup: definition.tag.path.eq_ignore_ascii_case(HALO_CLOSEUP),
                };
                lights_prepare_for_object_static(bsp, collision, &subject)
            }
            None => (DEFAULT_OBJECT_LIGHTING, Halo1LightingSource::NoBsp),
        };
        Halo1ObjectLight { lighting, source, casts_shadow: !definition.shadow.does_not_cast }
    }

    /// The light a particle made at `point` takes ([`light_particle`]): the
    /// lightmap's color under it and the surface's.
    pub(crate) fn point_light(&self, point: [f32; 3]) -> SurroundingLight {
        /// `global_real_rgb_grey` (`0xA4782C`): what both start as.
        const GRAY: [f32; 3] = [0.5; 3];
        let [x, y, z] = point;
        let place = self.collision.leaf_at(self.active, RealPoint3d { x, y, z });
        let bsp = place.and_then(|(index, _)| Some((self.sampling.bsp(index)?, self.collision.bsp(index)?)));
        let (ambient, diffuse) = bsp.map_or((GRAY, GRAY), |(bsp, collision)| light_particle(bsp, collision, point));
        SurroundingLight { diffuse, ambient, probe: [[0.0; 4]; 10], intensity: None, color: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_vertex_rows_are_the_distant_lights_then_the_ambient() {
        let light = DEFAULT_OBJECT_LIGHTING;
        let row = |[x, y, z]: [f32; 3]| [x, y, z, 0.0];
        assert_eq!(light.vertex_rows(), [
            row(light.distant[0].direction),
            row(light.distant[0].color),
            row(light.distant[1].direction),
            row(light.distant[1].color),
            row(light.ambient),
        ]);
        let one = RenderLighting { distant_light_count: 1, ..DEFAULT_OBJECT_LIGHTING };
        assert_eq!(one.vertex_rows()[2..4], [[0.0; 4]; 2], "a light past the count is all 0, direction too");
        assert_eq!(one.vertex_rows()[4], row(light.ambient));
    }

    #[test]
    fn brighten_follows_its_three_cases() {
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-6);
        // Scaled by 1 + f inside the band.
        assert!(near(brighten([0.5, 0.25, 0.0], 0.2), [0.6, 0.3, 0.0]));
        // Capped at 1.
        assert!(near(brighten([0.9, 0.45, 0.0], 0.2), [1.0, 0.5, 0.0]));
        // Lifted to f.
        assert!(near(brighten([0.1, 0.05, 0.0], 0.2), [0.2, 0.1, 0.0]));
        assert_eq!(brighten([0.0; 3], 0.2), [0.0; 3]);
    }

    #[test]
    fn a_white_lightmap_gives_a_faint_shadow_and_a_dark_one_a_strong_one() {
        let up = [0.0, 0.0, 1.0];
        let lit = build_distant_lights(0, up, [0.5; 3], [0.0, 0.0, 1.0], 1.0, [1.0; 3]);
        assert!(lit.ambient.iter().all(|&c| (c - 0.43).abs() < 1e-6));
        // The key light travels down into the surface.
        assert_eq!(lit.distant[0].direction, [-0.0, -0.0, -1.0]);
        assert_eq!(lit.shadow_color, [0.03; 3]);
        let dark = build_distant_lights(0, up, [0.5; 3], [0.0, 0.0, 1.0], 1.0, [0.0; 3]);
        assert_eq!(dark.shadow_color, [1.0; 3]);
        // A grazing radiosity direction is held at 45 degrees.
        let grazing = build_distant_lights(0, up, [0.5; 3], [1.0, 0.0, 0.0], 1.0, [1.0; 3]);
        assert!((grazing.shadow_vector[0] + 0.707).abs() < 1e-6 && grazing.shadow_vector[2] == -0.707);
        // The control: an inaccurate direction (a = 0) lightens the shadow by
        // 0.5.
        let vague = build_distant_lights(0, up, [0.5; 3], [0.0, 0.0, 1.0], 0.0, [0.5; 3]);
        assert!((vague.shadow_color[0] - 0.85).abs() < 1e-6);
    }
}
