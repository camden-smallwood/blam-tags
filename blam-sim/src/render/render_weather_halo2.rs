//! Halo 2's weather: the `weather_system` tag, which systems a view draws, and
//! the particles and background plates each draws (MCC `halo2_tag_test.exe`,
//! `render\render_weather.cpp`, `rasterizer\dx11\rasterizer_dx11_weather.cpp`).
//! No Ares counterpart.
//!
//! **Which systems** (`render_weather` M `0x6ABA80`, step 19 of
//! `render_scene`): over the view's visible clusters whose `weather` names a
//! palette entry with a `weather system`, that entry is drawn, weighted −1
//! when the camera's own cluster names it, else by the smallest distance
//! from the camera to the plane of a camera-cluster portal that touches the
//! cluster (32767 when none does) ([`weather_cluster_weights`]). Which entry a
//! cluster takes is the level assembly's `weather`.
//!
//! **The particles** (`M 0x6ACD90`, Sapien `0x80F960`, update; `M 0x6AACA0`,
//! draw), per particle system of the tag, `maximum number of particles` of them
//! (one view: the game splits them over the views, `sub_440970` clamped 1..4;
//! a scripted fade, which nothing here runs, would keep the first
//! `count × strength`):
//!
//! - spawn: mass in `min..max mass`, velocity a random fraction of `initial
//!   velocity` per axis, size in `min..max size`, a turbulence state in
//!   −1..1 per axis, the position the camera's plus `±1 × (depth, width,
//!   height)` per world axis;
//! - update each drawn frame, once, by the whole time since the last one, at
//!   most ten seconds and nothing when the clock ran back (Sapien `0x80E650`):
//!   the turbulence state walks by `±turbulence rate × dt` (clamped to −1..1);
//!   the velocity gains `((turbulence scale ⊙ state + wind) / mass − (0, 0,
//!   gravity)) × dt`, is clamped to `max velocity`; the position moves by it,
//!   then wraps into the view box in camera space: x in ±width/2, y in
//!   ±height/2, z in (−depth, 0] (in front of the camera);
//! - a particle in one of the structure's `weather polyhedra`, or within
//!   `exclusion radius` of the camera, dies: it is not drawn, and the next
//!   update makes it again elsewhere (`weather_polyhedra_near` says which
//!   polyhedra are asked);
//! - draw, `type` rain (2): a streak from the particle back along its
//!   velocity × `rain streak scale` / 30, `rain line width` wide in pixels
//!   (× 500 when below 0.1; clamped to `height/480 .. 64·height/480`
//!   pixels), alpha `mininum opacity` at the head, `maxinum opacity` at the
//!   tail (each `(int)(o·256)` in the color's top byte), the vertex color
//!   alone; any other type: a camera-facing sprite of half-size `(frustum
//!   height at unit depth / 2 / 480) × size × 1000` (× 0.0005 when `max size`
//!   exceeds 0.1), its projected size clamped the same way, the `sprites` bitmap.
//!   Within 0.2 wu of the camera a sprite fades: alpha `d²/0.04 × fade`,
//!   `fade = 1 − min(weight / fade radius, 1)` for a positive weight, else 1.
//!   Blend SRCALPHA / INVSRCALPHA, depth test LESSEQUAL, no depth write.
//!
//! **The background plates** (drawn before the particles, one full-screen pass
//! per plate element): [`PlateLive`].
//!
//! **The wind** both read is the tag's own `wind model` ([`WindState`]), one for
//! a tag ([`TagWind`]); the scenario's `wind` tags move other things.
//!
//! A view's weather does not begin empty: its particles start spread over the
//! box, their velocities run for one second (`weather_field`).

use blam_tags::TagStruct;
use blam_tags::math::real_math::{checked_unit_or_unchanged, cross, dot};
use blam_tags_definitions::runtime::TagReference;

// `Random`'s draws are the game's `real_random` (the high 16 bits over 65535);
// a signed one is `sub_497FE0(seed, 0, 15, −1, 1)`, read as a uniform −1..1
// draw (what its bit range does was not traced).
use crate::math::random_math::Random;
use crate::render::render_view::View;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_cluster_palettes::WeatherPolyhedron;
use crate::tag_files::{TagLoadError, Tags};
use crate::visibility::visibility_collection::PortalGraph;

/// A weather particle system's `type`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WeatherKind {
    #[default]
    Generic,
    Snow,
    Rain,
    RainSplash,
    Bugs,
    SandStorm,
    Debris,
    Bubbles,
}

impl WeatherKind {
    fn from_name(name: &str) -> WeatherKind {
        match name {
            "snow" => WeatherKind::Snow,
            "rain" => WeatherKind::Rain,
            "rain splash" => WeatherKind::RainSplash,
            "bugs" => WeatherKind::Bugs,
            "sand storm" => WeatherKind::SandStorm,
            "debris" => WeatherKind::Debris,
            "bubbles" => WeatherKind::Bubbles,
            _ => WeatherKind::Generic,
        }
    }

    /// Whether it draws as streaks (`type` 2), else as sprites.
    pub fn streaks(self) -> bool {
        self == WeatherKind::Rain
    }
}

/// One `particle system` element of a `weather_system` tag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherParticleSystem {
    pub sprites: Option<TagReference>,
    /// `view box width`, `height`, `depth`.
    pub view_box: [f32; 3],
    pub exclusion_radius: f32,
    pub max_velocity: f32,
    pub mass: (f32, f32),
    pub size: (f32, f32),
    pub max_particles: u32,
    pub initial_velocity: [f32; 3],
    pub kind: WeatherKind,
    /// `mininum opacity`, `maxinum opacity` (rain: head, tail).
    pub opacity: (f32, f32),
    pub rain_streak_scale: f32,
    pub rain_line_width: f32,
    /// The tag's `wind model` terms the update reads (copied from the tag
    /// onto each system so a system can be stepped alone, [`WeatherLive`]).
    pub wind: WeatherWind,
}

/// The `wind model` terms the particle update reads (`M 0x6ACD90`'s `a2`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WeatherWind {
    pub turbulence_scale: [f32; 3],
    pub turbulence_rate: f32,
    pub gravity: f32,
    /// The wind itself ([`WindState`]).
    pub model: WindModel,
}

/// The `wind model`'s authored wind (`global_wind_model_struct_2`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WindModel {
    /// `wind primary heading/pitch/strength` (radians as stored, the game
    /// takes them raw).
    pub primary: [f32; 3],
    pub primary_rate: f32,
    pub primary_min_strength: f32,
    /// `wind gusting heading/pitch/strength`.
    pub gust: [f32; 3],
    pub gust_direction_rate: f32,
    pub gust_strength_rate: f32,
    pub gust_cone_angle: f32,
}

/// A heading/pitch pair as a unit vector (`sub_6D25B0`: `s = sin(π/2 −
/// pitch)`, `(cos h·s, sin h·s, cos(π/2 − pitch))`).
fn heading_pitch(heading: f32, pitch: f32) -> [f32; 3] {
    let s = (std::f32::consts::FRAC_PI_2 - pitch).sin();
    [heading.cos() * s, heading.sin() * s, (std::f32::consts::FRAC_PI_2 - pitch).cos()]
}

/// The wind model's runtime state (the struct's pads), set up by the
/// `weather_system` postprocess (`0x6B3980` → `sub_6D25B0` on `+0x18`) and
/// stepped each frame before the plates and particles (`render_weather` →
/// `sub_6D2900`):
///
/// - **Postprocess**: the primary direction from its heading/pitch, the
///   maximum strength its strength (the minimum clamped to it); the gust
///   direction `G` likewise, the gust strength its strength; the cone
///   `tan(gust cone angle)`; the primary state and the gust strength state
///   `real_random` 0..1, the two gust angles `real_random_range` −1..1; the
///   gust's sideways axes `A = normalize(G × (0, 0, 1))`, `B = normalize(A ×
///   G)`.
/// - **Step** (`dt` the frame's): the primary state walks `± rate × dt`
///   (0..1), the wind is `direction × (min + (max − min) × state)`; the gust
///   angles walk `± gust directional rate × dt` (−1..1), the gust strength
///   state `± gust strength rate × dt` (0..1); the wind gains `normalize(G +
///   B·a·cone + A·b·cone) × gust strength × state`.
///
/// One state per tag, stepped once a frame ([`TagWind`]), as the game
/// steps it before the tag's plates and particle systems.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindState {
    direction: [f32; 3],
    min: f32,
    max: f32,
    primary_rate: f32,
    primary: f32,
    gust: [f32; 3],
    gust_strength: f32,
    cone: f32,
    gust_direction_rate: f32,
    gust_strength_rate: f32,
    angles: [f32; 2],
    gusting: f32,
    across: [[f32; 3]; 2],
    /// The wind this step (`+32`).
    pub wind: [f32; 3],
}

impl WindState {
    /// The postprocess (above).
    pub fn new(model: &WindModel, random: &mut Random) -> WindState {
        let direction = heading_pitch(model.primary[0], model.primary[1]);
        let max = model.primary[2];
        let gust = heading_pitch(model.gust[0], model.gust[1]);
        let primary = random.next();
        let gusting = random.next();
        let cone = model.gust_cone_angle.tan();
        let angles = [random.range(-1.0, 1.0), random.range(-1.0, 1.0)];
        let a = checked_unit_or_unchanged(cross(gust, [0.0, 0.0, 1.0]));
        let b = checked_unit_or_unchanged(cross(a, gust));
        WindState {
            direction,
            min: model.primary_min_strength.min(max),
            max,
            primary_rate: model.primary_rate,
            primary,
            gust,
            gust_strength: model.gust[2],
            cone,
            gust_direction_rate: model.gust_direction_rate,
            gust_strength_rate: model.gust_strength_rate,
            angles,
            gusting,
            across: [b, a],
            wind: [0.0; 3],
        }
    }

    /// One frame's step (above); returns the wind.
    pub fn step(&mut self, dt: f32, random: &mut Random) -> [f32; 3] {
        self.primary = (self.primary + random.range(-1.0, 1.0) * self.primary_rate * dt).clamp(0.0, 1.0);
        let strength = self.min + (self.max - self.min) * self.primary;
        let mut wind = self.direction.map(|v| v * strength);
        self.angles[0] = (self.angles[0] + random.range(-1.0, 1.0) * self.gust_direction_rate * dt).clamp(-1.0, 1.0);
        self.angles[1] = (self.angles[1] + random.range(-1.0, 1.0) * self.gust_direction_rate * dt).clamp(-1.0, 1.0);
        self.gusting = (self.gusting + random.range(-1.0, 1.0) * self.gust_strength_rate * dt).clamp(0.0, 1.0);
        let [b, a] = self.across;
        let k0 = self.angles[0] * self.cone;
        let k1 = self.angles[1] * self.cone;
        let gust = checked_unit_or_unchanged(std::array::from_fn(|i| self.gust[i] + b[i] * k0 + a[i] * k1));
        let k = self.gust_strength * self.gusting;
        for i in 0..3 {
            wind[i] += gust[i] * k;
        }
        self.wind = wind;
        wind
    }
}

/// A weather tag's one wind (`render_weather`: `sub_6D2900` on the tag
/// once a frame, before its plates and particle systems read `+32`):
/// stepped by the time since the clock it last saw, ten seconds at most; a
/// clock that stood still (or ran back) steps nothing and reads the same wind.
/// The first read steps by 0 (the game's first frame after its clock is reset).
#[derive(Debug, Clone)]
pub struct TagWind {
    state: WindState,
    random: Random,
    clock: WeatherClock,
}

impl TagWind {
    /// The tag's postprocess on `model`, drawing from `seed`.
    pub fn new(model: &WindModel, seed: u32) -> TagWind {
        let mut random = Random(seed);
        let state = WindState::new(model, &mut random);
        TagWind { state, random, clock: WeatherClock::default() }
    }

    /// The wind at clock `time`.
    pub fn at(&mut self, time: f64) -> [f32; 3] {
        let first = self.clock.0.is_none();
        let dt = self.clock.step(time);
        if first || dt > 0.0 { self.state.step(dt, &mut self.random) } else { self.state.wind }
    }
}

/// The longest step of the weather, seconds (Sapien `0x80E650`): a view that
/// was hidden for an hour goes on from where it was.
const LONGEST_STEP: f64 = 10.0;

/// The clock a state last saw.
#[derive(Debug, Clone, Copy, Default)]
struct WeatherClock(Option<f64>);

impl WeatherClock {
    /// The time since the last call: 0 on the first and when the clock stood
    /// still or ran back, at most [`LONGEST_STEP`].
    fn step(&mut self, time: f64) -> f32 {
        let elapsed = self.0.map_or(0.0, |last| time - last);
        self.0 = Some(time);
        if elapsed > 0.0 { elapsed.min(LONGEST_STEP) as f32 } else { 0.0 }
    }
}

/// A `weather_system` tag: its particle systems and the wind model's terms
/// the particles read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherSystem {
    pub tag: TagReference,
    pub systems: Vec<WeatherParticleSystem>,
    /// Background plates in the tag.
    pub plates: usize,
    /// The plates themselves ([`PlateLive`]).
    pub background_plates: Vec<WeatherBackgroundPlate>,
    pub turbulence_scale: [f32; 3],
    pub turbulence_rate: f32,
    pub gravity: f32,
    pub fade_radius: f32,
}

fn vec3(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

fn pair(s: &TagStruct<'_>, lower: &str, upper: &str) -> (f32, f32) {
    (s.real(lower), s.real(upper))
}

fn reference(s: &TagStruct<'_>, name: &str) -> Option<TagReference> {
    s.reference(name).map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() })
}

impl WeatherSystem {
    pub fn from_tag(r: &TagReference, root: &TagStruct<'_>) -> WeatherSystem {
        let wind = root.field("wind model").and_then(|f| f.as_struct()).map(|w| WeatherWind {
            turbulence_scale: vec3(&w, "turbulence_scale x, y, z"),
            turbulence_rate: w.real("turbulance rate of change"),
            gravity: w.real("gravity constant"),
            model: WindModel {
                primary: vec3(&w, "wind primary heading/pitch/strength"),
                primary_rate: w.real("primary rate of change"),
                primary_min_strength: w.real("primary min strength"),
                gust: vec3(&w, "wind gusting heading/pitch/strength"),
                gust_direction_rate: w.real("gust diretional rate of change"),
                gust_strength_rate: w.real("gust strength rate of change"),
                gust_cone_angle: w.real("gust cone angle"),
            },
        });
        let wind = wind.unwrap_or_default();
        let system = |e: &TagStruct<'_>| WeatherParticleSystem {
            sprites: reference(e, "sprites"),
            view_box: [e.real("view box width"), e.real("view box height"), e.real("view box depth")],
            exclusion_radius: e.real("exclusion radius"),
            max_velocity: e.real("max velocity"),
            mass: pair(e, "min mass", "max mass"),
            size: pair(e, "min size", "max size"),
            max_particles: e.int("maximum number of particles").clamp(0, 1 << 16) as u32,
            initial_velocity: vec3(e, "initial velocity"),
            kind: WeatherKind::from_name(&e.option("type")),
            opacity: pair(e, "mininum opacity", "maxinum opacity"),
            rain_streak_scale: e.real("rain streak scale"),
            rain_line_width: e.real("rain line width"),
            wind,
        };
        let background_plates: Vec<WeatherBackgroundPlate> =
            root.elements("background plates").iter().map(|e| WeatherBackgroundPlate { wind, ..WeatherBackgroundPlate::from_element(e) }).collect();
        WeatherSystem {
            tag: r.clone(),
            systems: root.elements("particle system").iter().map(system).collect(),
            plates: background_plates.len(),
            background_plates,
            turbulence_scale: wind.turbulence_scale,
            turbulence_rate: wind.turbulence_rate,
            gravity: wind.gravity,
            fade_radius: root.real("fade radius"),
        }
    }
}

/// The `weather_system` tag `r`.
pub fn halo2_weather_system_load(tags: &Tags, r: &TagReference) -> Result<WeatherSystem, TagLoadError> {
    let tag = tags.tag(r)?;
    Ok(WeatherSystem::from_tag(r, &tag.root()))
}

/// `render_weather`'s weights (module doc): each palette index drawn, with
/// the smallest weight any visible cluster naming it gives. `weather_of`
/// is a cluster's palette index with a weather system (else `None`).
pub fn weather_cluster_weights(
    graph: &PortalGraph,
    camera: ClusterReference,
    eye: [f32; 3],
    visible: &[ClusterReference],
    weather_of: &dyn Fn(ClusterReference) -> Option<usize>,
) -> Vec<(usize, f32)> {
    let mut out: Vec<(usize, f32)> = Vec::new();
    let camera_portals = graph.bsp(camera.bsp).and_then(|b| b.clusters.get(camera.cluster as usize).map(|c| (b, c)));
    for &c in visible {
        let Some(palette) = weather_of(c) else { continue };
        let weight = if c == camera {
            -1.0
        } else {
            let mut nearest = 32767.0f32;
            if let Some((bsp, cluster)) = camera_portals.filter(|_| c.bsp == camera.bsp) {
                for &index in &cluster.portals {
                    let Some(portal) = bsp.portals.get(index as usize) else { continue };
                    if portal.back != c.cluster && portal.front != c.cluster {
                        continue;
                    }
                    let n = portal.plane;
                    let d = (n.i * eye[0] + n.j * eye[1] + n.k * eye[2] - n.d).abs();
                    nearest = nearest.min(d);
                }
            }
            nearest
        };
        match out.iter_mut().find(|(p, _)| *p == palette) {
            Some((_, w)) => *w = w.min(weight),
            None => out.push((palette, weight)),
        }
    }
    out
}

/// Ticks the still field's velocities run (one second at 30 Hz).
const STILL_TICKS: u32 = 30;
/// The still field's tick, seconds.
const STILL_DT: f32 = 1.0 / 30.0;

/// One particle of the still field.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StillParticle {
    /// In camera space: x right, y up, z ≤ 0 in front (the wrap's box).
    camera: [f32; 3],
    /// In the world.
    velocity: [f32; 3],
    size: f32,
}

/// The still field of `system` (module doc): positions spread over the
/// camera-space box, velocities run `STILL_TICKS` ticks from spawn.
fn weather_field(system: &WeatherParticleSystem, seed: u32) -> Vec<StillParticle> {
    let mut random = Random(seed);
    let [w, h, d] = system.view_box;
    let terms = &system.wind;
    // The wind each tick ([`WindState`]), from a generator of its own.
    let mut wind_random = Random(seed ^ 0x57_1D00);
    let mut wind = WindState::new(&system.wind.model, &mut wind_random);
    let winds: Vec<[f32; 3]> = (0..STILL_TICKS).map(|_| wind.step(STILL_DT, &mut wind_random)).collect();
    let mut out = Vec::with_capacity(system.max_particles as usize);
    for _ in 0..system.max_particles {
        let mut mass = random.range(system.mass.0, system.mass.1);
        let mut velocity = system.initial_velocity.map(|v| random.next() * v);
        let size = random.range(system.size.0, system.size.1);
        let mut state = [random.range(-1.0, 1.0), random.range(-1.0, 1.0), random.range(-1.0, 1.0)];
        let camera = [(random.next() - 0.5) * w, (random.next() - 0.5) * h, -random.next() * d];
        for tick_wind in &winds {
            for s in &mut state {
                *s = (*s + random.range(-1.0, 1.0) * terms.turbulence_rate * STILL_DT).clamp(-1.0, 1.0);
            }
            if mass <= 1e-4 {
                mass = random.next() * 0.7 + 0.1;
            }
            let force: [f32; 3] = std::array::from_fn(|k| terms.turbulence_scale[k] * state[k] + tick_wind[k]);
            velocity[0] += force[0] / mass * STILL_DT;
            velocity[1] += force[1] / mass * STILL_DT;
            velocity[2] += (force[2] / mass - terms.gravity) * STILL_DT;
            let speed2 = velocity.iter().map(|v| v * v).sum::<f32>();
            let max = system.max_velocity;
            if speed2 > max * max && speed2 > 1e-8 {
                let k = max / speed2.sqrt();
                velocity = velocity.map(|v| v * k);
            }
        }
        out.push(StillParticle { camera, velocity, size });
    }
    out
}

/// The near fade's factor for a system drawn at `weight`
/// (`v97`: 1 for the camera's cluster).
pub fn weather_fade(weight: f32, fade_radius: f32) -> f32 {
    if weight <= 0.0 {
        1.0
    } else if fade_radius <= 0.0 {
        0.0
    } else {
        1.0 - (weight / fade_radius).min(1.0)
    }
}

/// The camera a view draws the field with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherCamera {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// Pixels per world unit at unit depth: the projection's vertical
    /// scale × half the viewport height.
    pub pixel_scale: f32,
    /// The viewport's height in pixels.
    pub height: f32,
    /// The frustum's height at unit depth (`2·tan(fovy/2)`).
    pub frustum_height: f32,
}

impl WeatherCamera {
    pub fn of(view: &View) -> WeatherCamera {
        let scale = view.projection[1][1];
        let height = view.size[1].max(1) as f32;
        WeatherCamera {
            position: view.position,
            forward: view.forward,
            up: [view.view[0][1], view.view[1][1], view.view[2][1]],
            pixel_scale: scale * height * 0.5,
            height,
            frustum_height: if scale != 0.0 { 2.0 / scale } else { 1.0 },
        }
    }

    /// Right (`forward × up`), up, forward.
    fn axes(&self) -> [[f32; 3]; 3] {
        [cross(self.forward, self.up), self.up, self.forward]
    }
}

/// A drawn particle: white, a sprite that faces the camera or a streak.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeatherQuad {
    Sprite { center: [f32; 3], half: f32, alpha: f32 },
    /// A band from `head` to `tail`, turned to the camera, `half` its width
    /// to either side. The alphas are its ends'.
    Streak { head: [f32; 3], tail: [f32; 3], half: f32, alpha: [f32; 2] },
}

/// A color's top byte as `(int)(o·256)` stores it.
fn opacity_byte(o: f32) -> f32 {
    ((o * 256.0) as i32 & 0xFF) as f32 / 255.0
}

/// A camera-space point (x right, y up, z ≤ 0 in front) in the world.
fn weather_camera_to_world(camera: &WeatherCamera, c: [f32; 3]) -> [f32; 3] {
    let [right, up, f] = camera.axes();
    std::array::from_fn(|k| camera.position[k] + right[k] * c[0] + up[k] * c[1] - f[k] * c[2])
}

/// A world point in camera space (the inverse of [`weather_camera_to_world`]).
fn weather_world_to_camera(camera: &WeatherCamera, p: [f32; 3]) -> [f32; 3] {
    let [right, up, f] = camera.axes();
    let d: [f32; 3] = std::array::from_fn(|k| p[k] - camera.position[k]);
    [dot(d, right), dot(d, up), -dot(d, f)]
}

/// How `particle` is drawn from `camera` (module doc; `M 0x6AACA0`), `fade` the
/// near fade's factor.
fn particle_quad(system: &WeatherParticleSystem, particle: &WeatherParticle, camera: &WeatherCamera, fade: f32) -> WeatherQuad {
    let p = particle.world;
    let min_px = camera.height / 480.0;
    let max_px = min_px * 64.0;
    let rel: [f32; 3] = std::array::from_fn(|k| p[k] - camera.position[k]);
    let depth = dot(camera.forward, rel).abs().max(0.1);
    // Pixels a sphere of radius `r` covers at the particle.
    let pixels = |r: f32| 2.0 * r * camera.pixel_scale / depth;
    if system.kind.streaks() {
        let k = system.rain_streak_scale / 30.0;
        let scale = if system.rain_line_width < 0.1 { 500.0 } else { 1.0 };
        let wanted = system.rain_line_width * scale;
        let px = if min_px > wanted { min_px } else { max_px.min(wanted) };
        return WeatherQuad::Streak {
            head: p,
            tail: std::array::from_fn(|i| p[i] - particle.velocity[i] * k),
            half: px / pixels(0.5) * 0.5,
            alpha: [opacity_byte(system.opacity.0), opacity_byte(system.opacity.1)],
        };
    }
    let near = dot(rel, rel);
    let alpha = if near < 0.04 { opacity_byte(near / 0.04 * fade) } else { 1.0 };
    let scale = if system.size.1 > 0.1 { 0.0005 } else { 1.0 };
    let mut half = camera.frustum_height * 0.5 / 480.0 * particle.size * scale * 1000.0;
    let projected = pixels(half);
    if projected > 0.0 && min_px > projected {
        half *= min_px / projected;
    }
    if projected > max_px {
        half *= max_px / projected;
    }
    WeatherQuad::Sprite { center: p, half, alpha }
}

/// The view box's wrap (`M 0x6ACD90`, after the move): the particle's world
/// position `p` in camera space; per axis `t = v/extent − trunc(v/extent)`,
/// x and y brought into ±0.5 (one added below −0.5, one taken above 0.5),
/// z into (−1, 0] (one taken above 0); then `× extent`. Only when an
/// adjustment was made (or z lay past `−depth`) is the wrapped point turned
/// back into the world and kept: `Some` of it; else the world position
/// stays as it was (`None`), even a point a whole box away in x or y whose
/// fraction needs no adjustment (as the game does). No wrap when any extent
/// is ≤ 0.0001.
fn weather_wrap(view_box: [f32; 3], camera: &WeatherCamera, p: [f32; 3]) -> Option<[f32; 3]> {
    let [w, h, d] = view_box;
    if w <= 1e-4 || h <= 1e-4 || d <= 1e-4 {
        return None;
    }
    let c = weather_world_to_camera(camera, p);
    let mut wrapped = false;
    let mut centered = |v: f32, extent: f32| {
        let mut t = v / extent - (v / extent).trunc();
        if t < -0.5 {
            t += 1.0;
            wrapped = true;
        } else if t > 0.5 {
            t -= 1.0;
            wrapped = true;
        }
        t * extent
    };
    let x = centered(c[0], w);
    let y = centered(c[1], h);
    if -d > c[2] {
        wrapped = true;
    }
    let mut t = c[2] / d - (c[2] / d).trunc();
    if t > 0.0 {
        t -= 1.0;
        wrapped = true;
    }
    let z = t * d;
    wrapped.then(|| weather_camera_to_world(camera, [x, y, z]))
}

/// One particle (`M 0x6ACD90`'s two records: position and color at 20 bytes,
/// velocity, turbulence state, mass at 32).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherParticle {
    /// In the world (`+0`): it stays there as the camera turns.
    pub world: [f32; 3],
    pub velocity: [f32; 3],
    /// The turbulence state, −1..1 per axis (`+12`).
    pub turbulence: [f32; 3],
    pub mass: f32,
    pub size: f32,
    /// Killed by the last update (a lifetime of −1): not drawn, and made again
    /// by the next one.
    pub dead: bool,
}

impl WeatherParticle {
    /// Made anew somewhere around the camera (module doc).
    fn spawn(system: &WeatherParticleSystem, camera: &WeatherCamera, random: &mut Random) -> Self {
        let [w, h, d] = system.view_box;
        let mass = random.range(system.mass.0, system.mass.1);
        let velocity = system.initial_velocity.map(|v| random.unit() * v);
        let size = random.range(system.size.0, system.size.1);
        let turbulence = [random.range(-1.0, 1.0), random.range(-1.0, 1.0), random.range(-1.0, 1.0)];
        let away = [random.range(-1.0, 1.0) * d, random.range(-1.0, 1.0) * w, random.range(-1.0, 1.0) * h];
        let world = std::array::from_fn(|k| camera.position[k] + away[k]);
        Self { world, velocity, turbulence, mass, size, dead: false }
    }
}

/// Where no particle may be: the polyhedra in reach of the camera
/// ([`weather_polyhedra_near`](crate::structures::structure_cluster_palettes::weather_polyhedra_near)).
pub type DryPlaces<'a> = [&'a WeatherPolyhedron];

/// A system's particles kept between a view's frames, as the game keeps them:
/// world positions moved by their velocities each frame and wrapped into the
/// view box around the camera of the moment. Turning the camera leaves them in
/// the world (they move across the screen); the ones the turned box no longer
/// holds wrap into it.
#[derive(Debug, Clone)]
pub struct WeatherLive {
    pub particles: Vec<WeatherParticle>,
    random: Random,
    clock: WeatherClock,
}

impl WeatherLive {
    /// The particles of `system` spread over the box of `camera`, falling
    /// already, their masses and turbulence states as the spawn draws them.
    pub fn new(system: &WeatherParticleSystem, camera: &WeatherCamera, seed: u32) -> WeatherLive {
        let mut random = Random(seed ^ 0x11FE_0000);
        let particles = weather_field(system, seed)
            .iter()
            .map(|p| WeatherParticle {
                world: weather_camera_to_world(camera, p.camera),
                velocity: p.velocity,
                mass: random.range(system.mass.0, system.mass.1),
                turbulence: [random.range(-1.0, 1.0), random.range(-1.0, 1.0), random.range(-1.0, 1.0)],
                size: p.size,
                dead: false,
            })
            .collect();
        WeatherLive { particles, random, clock: WeatherClock::default() }
    }

    /// The frame's one update at clock `time` from `camera` (module doc): the
    /// turbulence walks (z, x, y as the game draws them), the velocity gains
    /// the forces (`blowing`, the tag's wind this frame, [`TagWind`]) and is
    /// clamped, the position moves by it, then the box's wrap, then death in
    /// `dry` and near the camera. On a clock that stood still the particles
    /// still wrap and die.
    pub fn advance(&mut self, system: &WeatherParticleSystem, time: f64, camera: &WeatherCamera, blowing: [f32; 3], dry: &DryPlaces<'_>) {
        self.step(system, time, camera, blowing, dry, |_| false);
    }

    /// Steps the population for a viewport with a loaded collision shelter map.
    pub fn advance_with_shelter(
        &mut self,
        system: &WeatherParticleSystem,
        time: f64,
        camera: &WeatherCamera,
        blowing: [f32; 3],
        dry: &DryPlaces<'_>,
        shelter: &crate::sky_atm::weather_shelter::WeatherShelter,
    ) {
        self.step(system, time, camera, blowing, dry, |point| shelter.covered(point));
    }

    fn step(
        &mut self,
        system: &WeatherParticleSystem,
        time: f64,
        camera: &WeatherCamera,
        blowing: [f32; 3],
        dry: &DryPlaces<'_>,
        covered: impl Fn([f32; 3]) -> bool,
    ) {
        let dt = self.clock.step(time);
        let wind = system.wind;
        let apart = system.exclusion_radius * system.exclusion_radius;
        for p in &mut self.particles {
            if p.dead {
                *p = WeatherParticle::spawn(system, camera, &mut self.random);
            }
            for axis in [2, 0, 1] {
                p.turbulence[axis] = (p.turbulence[axis] + self.random.range(-1.0, 1.0) * wind.turbulence_rate * dt).clamp(-1.0, 1.0);
            }
            if p.mass <= 1e-4 {
                p.mass = self.random.unit() * 0.7 + 0.1;
            }
            let force: [f32; 3] = std::array::from_fn(|k| wind.turbulence_scale[k] * p.turbulence[k] + blowing[k]);
            p.velocity[0] += force[0] / p.mass * dt;
            p.velocity[1] += force[1] / p.mass * dt;
            p.velocity[2] += (force[2] / p.mass - wind.gravity) * dt;
            let speed2 = dot(p.velocity, p.velocity);
            let max = system.max_velocity;
            if speed2 > max * max && speed2 > 1e-8 {
                let k = max / speed2.sqrt();
                p.velocity = p.velocity.map(|v| v * k);
            }
            for k in 0..3 {
                p.world[k] += p.velocity[k] * dt;
            }
            if let Some(world) = weather_wrap(system.view_box, camera, p.world) {
                p.world = world;
            }
            let away: [f32; 3] = std::array::from_fn(|k| p.world[k] - camera.position[k]);
            p.dead = dot(away, away) < apart || dry.iter().any(|place| place.contains_drop(p.world)) || covered(p.world);
        }
    }

    /// What of it is drawn from `camera` for an entry of `weight` whose tag has
    /// `fade_radius`.
    pub fn quads(&self, system: &WeatherParticleSystem, camera: &WeatherCamera, weight: f32, fade_radius: f32) -> impl Iterator<Item = WeatherQuad> {
        let fade = weather_fade(weight, fade_radius);
        self.particles.iter().filter(|p| !p.dead).map(move |p| particle_quad(system, p, camera, fade))
    }
}

/// `background plates/flags` bit 0, `forward motion`: the plates ride a
/// ring between `plate z near` and `far` that the camera's forward motion
/// turns.
pub const PLATE_FORWARD_MOTION: u32 = 1 << 0;
/// Bit 1, `auto position planes`: the three plates sit at 0.25, 0.5 and 0.75
/// of the ring whatever their `plate positions` say.
pub const PLATE_AUTO_POSITION: u32 = 1 << 1;
/// Bit 2, `auto scale planes` (the definition's option runs two names
/// together): a plate's texture scale is multiplied by the frustum's height
/// at the plate's distance.
pub const PLATE_AUTO_SCALE: u32 = 1 << 2;

/// The positions `auto position planes` writes (`sub_6AC660`: 0.25, 0.5,
/// 0.75 into +48..+56).
const PLATE_AUTO_POSITIONS: [f32; 3] = [0.25, 0.5, 0.75];

/// The weather's global intensity (`dword_E953E4`): `sub_6AAB70`, the reset at
/// a BSP's load, writes 1, and only the scripted weather fade (`sub_6ADC30`)
/// changes it.
const WEATHER_INTENSITY: f32 = 1.0;

/// One `background plates` element of a `weather_system` (tag fields; the
/// game keeps its runtime state in the element's 736-byte pad, four
/// 184-byte windows from +224, reset by `sub_6ABF80` at BSP load).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherBackgroundPlate {
    /// `texture 0..2`, sampled on stages 1..3.
    pub textures: [Option<TagReference>; 3],
    pub positions: [f32; 3],
    /// `move speed 0..2`: each plate's starting velocity (the game moves it
    /// in place, `sub_6AC660`).
    pub move_speed: [[f32; 3]; 3],
    pub texture_scale: [f32; 3],
    /// `plate z near`, `plate z far`.
    pub plate_z: (f32, f32),
    /// `depth blend z near`, `depth blend z far`.
    pub depth_blend_z: (f32, f32),
    pub opacity: [f32; 3],
    pub flags: u32,
    /// `tint color0..2` (only color 0 reaches the pass, [`PlateFrame`]).
    pub tint: [[f32; 3]; 3],
    /// `mass 1..3`.
    pub mass: [f32; 3],
    /// The tag's `wind model` terms ([`PlateLive`]); not an element field.
    pub wind: WeatherWind,
}

impl WeatherBackgroundPlate {
    pub fn from_element(e: &TagStruct<'_>) -> WeatherBackgroundPlate {
        let real = |name: &str| e.real(name);
        WeatherBackgroundPlate {
            textures: std::array::from_fn(|i| reference(e, &format!("texture {i}"))),
            positions: std::array::from_fn(|i| real(&format!("plate positions {i}"))),
            move_speed: std::array::from_fn(|i| vec3(e, &format!("move speed {i}"))),
            texture_scale: std::array::from_fn(|i| real(&format!("texture scale {i}"))),
            plate_z: (real("plate z near"), real("plate z far")),
            depth_blend_z: (real("depth blend z near"), real("depth blend z far")),
            opacity: std::array::from_fn(|i| real(&format!("opacity {i}"))),
            flags: e.int("flags") as u32,
            tint: std::array::from_fn(|i| e.rgb(&format!("tint color{i}"))),
            mass: std::array::from_fn(|i| real(&format!("mass {}", i + 1))),
            wind: WeatherWind::default(),
        }
    }
}

/// What a plate's pass reads of the camera (`render_camera` at
/// `0x1B9C898`: position +0, forward +12, vertical field of view +40 as in
/// Halo 3's `render_camera`, Ares `render_cameras.h`, far clip +68).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlateCamera {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// The view's up (the camera space [`PlateLive`] scrolls in).
    pub up: [f32; 3],
    /// The frustum's height at unit depth, `2·tan(fovy/2)`.
    pub frustum_height: f32,
    /// `dword_1B9C8DC`, the far clip the depth digits are scaled by.
    pub z_far: f32,
}

impl PlateCamera {
    /// The camera of a view whose far plane is at `z_far`.
    pub fn of(camera: &WeatherCamera, z_far: f32) -> PlateCamera {
        PlateCamera { position: camera.position, forward: camera.forward, up: camera.up, frustum_height: camera.frustum_height, z_far }
    }
}

/// One plate element's pass for one view: `cb0` of `weather.rain_snow`
/// (`tint_colors[3]`, `dot_factors[3]`) and the vertex side's coordinates.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PlateFrame {
    pub tint_colors: [[f32; 4]; 3],
    pub dot_factors: [[f32; 4]; 3],
    /// TEXCOORD1, the same at every corner: `(z_far/(f−n), 0, −n/(f−n))`
    /// of the depth blend's bounds.
    pub depth: [f32; 3],
    /// TEXCOORD2..4 = `offset + corner × scale`, per plate.
    pub uv_offset: [[f32; 2]; 3],
    pub uv_scale: [f32; 3],
    /// Each plate's distance from the camera and its opacity this frame.
    pub distance: [f32; 3],
    pub opacity: [f32; 3],
}

/// `x − trunc(x)`, then 1 added below 0: the forward ring's wrap.
fn ring_fraction(x: f32) -> f32 {
    let f = x - x.trunc();
    if f < 0.0 { f + 1.0 } else { f }
}

/// A plate's pass at ring offset `offset` with screen scrolls `scroll`
/// (`rasterizer_fullscreen_pass_draw(0, sub_6ADF40, sub_6ADDF0, sub_6AE210,
/// plate, 5 stages, 1)`):
///
/// - **State** (`sub_6AC660`): per plate i its position `p` (`auto position`:
///   0.25/0.5/0.75); with `forward motion` `p += 1` when the offset exceeds
///   it, `p −= offset`, opacity `(1 − (2p − 1)²) × opacity i`; distance
///   `d = p·(far − near) + near`; texture scale `scale i` (`auto scale`:
///   × `2d·tan(fovy/2)`, +332 + 4i).
/// - **Constants** (`sub_6ADF40`): three rows of `clamp01(tint color0)`, 1
///   (as read: the loop reads +176 for every row), and per plate
///   `clamp01(opacity × intensity (+356 ← dword_E953E4) × +352)` in `.x`; +352
///   is 1 from the load on.
/// - **Coordinates** (`sub_6ADDF0`): case 2 the depth blend; cases 3..5
///   `scroll i × texture scale i + corner × scale i`.
fn plate_values(plate: &WeatherBackgroundPlate, camera: &PlateCamera, offset: f32, scroll: [[f32; 2]; 3]) -> PlateFrame {
    let (near, far) = plate.plate_z;
    let range = far - near;
    let positions = if plate.flags & PLATE_AUTO_POSITION != 0 { PLATE_AUTO_POSITIONS } else { plate.positions };
    let forward = plate.flags & PLATE_FORWARD_MOTION != 0;
    let mut out = PlateFrame::default();
    let tint = plate.tint[0].map(|c| c.clamp(0.0, 1.0));
    for (i, &position) in positions.iter().enumerate() {
        let (p, opacity) = if forward {
            let mut p = position;
            if offset > p {
                p += 1.0;
            }
            p -= offset;
            let s = 2.0 * p - 1.0;
            (p, (1.0 - s * s) * plate.opacity[i])
        } else {
            (position, plate.opacity[i])
        };
        let d = p * range + near;
        let scale = if plate.flags & PLATE_AUTO_SCALE != 0 { plate.texture_scale[i] * camera.frustum_height * d } else { plate.texture_scale[i] };
        out.distance[i] = d;
        out.opacity[i] = opacity;
        out.uv_scale[i] = scale;
        out.uv_offset[i] = scroll[i].map(|v| v * plate.texture_scale[i]);
        out.tint_colors[i] = [tint[0], tint[1], tint[2], 1.0];
        out.dot_factors[i] = [(opacity * WEATHER_INTENSITY).clamp(0.0, 1.0), 0.0, 0.0, 0.0];
    }
    let (blend_near, blend_far) = plate.depth_blend_z;
    let blend = (blend_far - blend_near).max(1e-4);
    out.depth = [camera.z_far / blend, 0.0, -blend_near / blend];
    out
}

/// A plate element's runtime state kept between frames (`sub_6AC660`, one
/// view's 184-byte window; reset by `sub_6ABF80`):
///
/// - the ring offset (+344) gains `dot(camera − previous camera (+296),
///   forward) / (far − near)` each frame (`forward motion`), wrapped 0..1;
/// - per plate i, the point straight ahead at its distance, `P = camera +
///   forward·d` (+224 + 12i, world); its turbulence state (−1..1 per axis,
///   random at reset) walks; its velocity (the tag's `move speed i` at load,
///   updated in place) gains `(turbulence scale ⊙ state + wind − (0, 0,
///   gravity)) / mass i × 30 × dt` (the mass only above 0.0001), clamped to
///   `|move speed i|` at load (+396 + 4i, `sub_6ABF80`);
/// - the screen scroll (+308 + 8i) gains, in the current camera's space,
///   `x: P.x − Q.x`, `y: Q.y − P.y` for `Q` the *previous* frame's point
///   moved by `velocity × dt`. So the plate scrolls with the camera's turn
///   and motion (the world at its distance slides across the screen) and
///   with its fall; the texture offset is `scroll × texture scale i`.
///
/// At reset the game's previous point is the world origin, which gives the
/// scroll a one-off phase; here it is the first frame's own point. The
/// turbulence walk is taken as `± rate × dt`, as the particles' is (the update
/// multiplies by the wind model's `+180`).
#[derive(Debug, Clone)]
pub struct PlateLive {
    velocity: [[f32; 3]; 3],
    max_speed: [f32; 3],
    turbulence: [[f32; 3]; 3],
    scroll: [[f32; 2]; 3],
    ring: f32,
    previous_camera: [f32; 3],
    previous_point: Option<[[f32; 3]; 3]>,
    random: Random,
    clock: WeatherClock,
}

impl PlateLive {
    /// The state at reset (`sub_6ABF80`) for `plate`.
    pub fn new(plate: &WeatherBackgroundPlate, seed: u32) -> PlateLive {
        let mut random = Random(seed);
        let turbulence = std::array::from_fn(|_| [random.range(-1.0, 1.0), random.range(-1.0, 1.0), random.range(-1.0, 1.0)]);
        PlateLive {
            velocity: plate.move_speed,
            max_speed: plate.move_speed.map(|v| dot(v, v).sqrt()),
            turbulence,
            scroll: [[0.0; 2]; 3],
            ring: 0.0,
            previous_camera: [0.0; 3],
            previous_point: None,
            random,
            clock: WeatherClock::default(),
        }
    }

    /// The frame's pass from `camera` at clock `time`: the update above with
    /// the time since the last call and the tag's wind this frame `blowing`
    /// ([`TagWind`]).
    pub fn frame(&mut self, plate: &WeatherBackgroundPlate, camera: &PlateCamera, time: f64, blowing: [f32; 3]) -> PlateFrame {
        let dt = self.clock.step(time);
        let (near, far) = plate.plate_z;
        let range = far - near;
        if plate.flags & PLATE_FORWARD_MOTION != 0 && range != 0.0 {
            let moved: [f32; 3] = std::array::from_fn(|k| camera.position[k] - self.previous_camera[k]);
            self.ring = ring_fraction(self.ring + dot(moved, camera.forward) / range);
        }
        self.previous_camera = camera.position;
        let values = plate_values(plate, camera, self.ring, self.scroll);
        let view = WeatherCamera { position: camera.position, forward: camera.forward, up: camera.up, pixel_scale: 0.0, height: 0.0, frustum_height: camera.frustum_height };
        let points: [[f32; 3]; 3] = std::array::from_fn(|i| weather_camera_to_world(&view, [0.0, 0.0, -values.distance[i]]));
        let previous = self.previous_point.unwrap_or(points);
        let wind = plate.wind;
        for i in 0..3 {
            for axis in [2, 0, 1] {
                self.turbulence[i][axis] = (self.turbulence[i][axis] + self.random.range(-1.0, 1.0) * wind.turbulence_rate * dt).clamp(-1.0, 1.0);
            }
            let mut force: [f32; 3] = std::array::from_fn(|k| wind.turbulence_scale[k] * self.turbulence[i][k] + blowing[k]);
            force[2] -= wind.gravity;
            if plate.mass[i] > 1e-4 {
                force = force.map(|f| f / plate.mass[i]);
            }
            for k in 0..3 {
                self.velocity[i][k] += force[k] * 30.0 * dt;
            }
            let speed = dot(self.velocity[i], self.velocity[i]).sqrt();
            if speed > self.max_speed[i] && speed.abs() >= 1e-4 {
                self.velocity[i] = self.velocity[i].map(|v| v / speed * self.max_speed[i]);
            }
            let q: [f32; 3] = std::array::from_fn(|k| previous[i][k] + self.velocity[i][k] * dt);
            let q = weather_world_to_camera(&view, q);
            let p = weather_world_to_camera(&view, points[i]);
            self.scroll[i][0] += p[0] - q[0];
            self.scroll[i][1] += q[1] - p[1];
        }
        self.previous_point = Some(points);
        plate_values(plate, camera, self.ring, self.scroll)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Looking down +x, up +z, a 90° vertical field of view at 480 lines.
    fn camera() -> WeatherCamera {
        WeatherCamera { position: [0.0; 3], forward: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0], pixel_scale: 240.0, height: 480.0, frustum_height: 2.0 }
    }

    fn rain() -> WeatherParticleSystem {
        WeatherParticleSystem {
            view_box: [5.0; 3],
            max_velocity: 4.0,
            mass: (0.5, 1.0),
            size: (0.005, 0.007),
            max_particles: 64,
            kind: WeatherKind::Rain,
            opacity: (0.03, 0.05),
            rain_streak_scale: 0.5,
            rain_line_width: 0.75,
            wind: WeatherWind { turbulence_scale: [0.5, 0.5, 0.0], turbulence_rate: 1.0, gravity: 9.8, ..WeatherWind::default() },
            ..WeatherParticleSystem::default()
        }
    }

    /// Everything beyond `x`.
    fn beyond(x: f32) -> WeatherPolyhedron {
        WeatherPolyhedron { center: [0.0; 3], radius: 100.0, planes: vec![[1.0, 0.0, 0.0, x]] }
    }

    #[test]
    fn particles_in_a_polyhedron_die_and_come_back_outside_it() {
        let (system, camera, roof) = (rain(), camera(), beyond(2.5));
        let mut live = WeatherLive::new(&system, &camera, 1);
        let inside = live.particles.iter().filter(|p| p.world[0] > 2.6).count();
        assert!(inside > 0, "the box reaches 5 ahead");
        live.advance(&system, 0.0, &camera, [0.0; 3], &[&roof]);
        assert!(live.particles.iter().all(|p| p.dead == roof.contains_drop(p.world)));
        assert_eq!(live.quads(&system, &camera, -1.0, 0.0).count(), live.particles.iter().filter(|p| !p.dead).count());
        for _ in 0..40 {
            live.advance(&system, 0.0, &camera, [0.0; 3], &[&roof]);
        }
        assert!(live.particles.iter().all(|p| !p.dead), "each found a place in the open");
        // Without the polyhedron none dies, and close to the camera all do.
        live.advance(&system, 0.0, &camera, [0.0; 3], &[]);
        assert!(live.particles.iter().all(|p| !p.dead));
        let shy = WeatherParticleSystem { exclusion_radius: 20.0, ..system };
        live.advance(&shy, 0.0, &camera, [0.0; 3], &[]);
        assert!(live.particles.iter().all(|p| p.dead));
    }

    #[test]
    fn a_long_gap_is_one_step_of_ten_seconds_at_most() {
        let mut clock = WeatherClock::default();
        assert_eq!([5.0, 5.5, 3600.0, 60.0, 60.0].map(|time| clock.step(time)), [0.0, 0.5, 10.0, 0.0, 0.0]);
    }

    #[test]
    fn the_particles_stay_in_the_box_and_fall() {
        let (system, camera) = (rain(), camera());
        let mut live = WeatherLive::new(&system, &camera, 1);
        for time in [0.0, 0.1, 0.2, 0.3] {
            live.advance(&system, time, &camera, [0.0; 3], &[]);
            for p in &live.particles {
                let c = weather_world_to_camera(&camera, p.world);
                assert!(c[0].abs() <= 2.501 && c[1].abs() <= 2.501 && (-5.001..=0.001).contains(&c[2]), "{c:?}");
                assert!(p.velocity[2] < -3.5, "{p:?}");
            }
        }
    }

    #[test]
    fn sizes_and_opacities_follow_the_draw() {
        let at = |x: f32| WeatherParticle { world: [x, 0.0, 0.0], velocity: [0.0, 0.0, -4.0], turbulence: [0.0; 3], mass: 1.0, size: 0.01, dead: false };
        let snow = WeatherParticleSystem { kind: WeatherKind::Snow, size: (0.01, 0.01), ..WeatherParticleSystem::default() };
        let sprite = |x: f32| match particle_quad(&snow, &at(x), &camera(), 1.0) {
            WeatherQuad::Sprite { half, alpha, .. } => (half, alpha),
            WeatherQuad::Streak { .. } => panic!("snow is sprites"),
        };
        // (2·0.5/480)·0.01·1000 at 2 wu: 5 pixels, kept; far away held at one.
        assert!((sprite(2.0).0 - 0.020_833).abs() < 1e-4);
        assert!((2.0 * sprite(100.0).0 * 240.0 / 100.0 - 1.0).abs() < 1e-3);
        assert_eq!((sprite(2.0).1, sprite(0.1).1), (1.0, opacity_byte(0.25)));
        let WeatherQuad::Streak { head, tail, half, alpha } = particle_quad(&rain(), &at(2.0), &camera(), 1.0) else { panic!("rain is streaks") };
        assert_eq!(head, [2.0, 0.0, 0.0]);
        assert!((tail[2] - 4.0 * 0.5 / 30.0).abs() < 1e-5);
        // 0.75 pixels are under one, so one: 1/120 wu at 2 wu.
        assert!((half - 1.0 / 240.0).abs() < 1e-5, "{half}");
        assert_eq!(alpha, [opacity_byte(0.03), opacity_byte(0.05)]);
    }

    /// A background plate is kept between frames: the first frame is the
    /// still, and a turn of the camera with the clock standing scrolls every
    /// plate (the world at its distance slides past). The control: a second
    /// frame from the same camera scrolls nothing. The plate's update is
    /// `sub_6ABB70` (H2 Sapien, called at `0x6AC673`), read as
    /// [`PlateLive`] says.
    #[test]
    fn a_plate_slides_when_the_camera_turns_with_the_clock_standing() {
        let plate = WeatherBackgroundPlate {
            plate_z: (5.0, 50.0),
            depth_blend_z: (10.0, 60.0),
            opacity: [1.0; 3],
            flags: PLATE_AUTO_POSITION | PLATE_AUTO_SCALE,
            tint: [[1.0; 3]; 3],
            texture_scale: [0.3, 0.2, 0.03],
            ..WeatherBackgroundPlate::default()
        };
        let ahead = PlateCamera::of(&camera(), 1024.0);
        let mut live = PlateLive::new(&plate, 1);
        let still = live.frame(&plate, &ahead, 1.0, [0.0; 3]);
        assert_eq!(still.uv_offset, [[0.0; 2]; 3], "the first frame is the still");
        assert_eq!(live.frame(&plate, &ahead, 1.0, [0.0; 3]).uv_offset, [[0.0; 2]; 3], "the control: the same camera scrolls nothing");
        let (sin, cos) = 0.2f32.sin_cos();
        let turned = PlateCamera { forward: [cos, sin, 0.0], ..ahead };
        let after = live.frame(&plate, &turned, 1.0, [0.0; 3]);
        assert!(after.uv_offset.iter().all(|offset| offset[0].abs() > 1e-3), "a turn scrolls: {:?}", after.uv_offset);
        assert!(after.uv_offset.iter().all(|offset| offset[1].abs() < 1e-4), "a turn about up scrolls across: {:?}", after.uv_offset);
    }
}
