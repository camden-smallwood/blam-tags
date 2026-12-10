//! Halo 2's weather particles: the `weather_system` tag, which clusters'
//! systems a view draws, and the particles each draws (MCC
//! `halo2_tag_test.exe`, `render\render_weather.cpp`,
//! `rasterizer\dx11\rasterizer_dx11_weather.cpp`; read for package W9b).
//! No Ares counterpart.
//!
//! **Which systems** (`render_weather` M `0x6ABA80`, step 19 of
//! `render_scene`): over the view's visible clusters whose `weather` names a
//! palette entry with a `weather system`, that entry is drawn, weighted −1
//! when the camera's own cluster names it, else by the smallest distance
//! from the camera to the plane of a camera-cluster portal that touches the
//! cluster (32767 when none does) ([`weather_cluster_weights`]). The kit's
//! data: the scenario's (or its cluster data resource's) `cluster data[bsp]
//! /weather properties[cluster]/type` into its `weather palette` (W9's
//! finding; the sbsp's own palette is empty in the loose kit).
//!
//! **The particles** (`M 0x6ACD90`, update; `M 0x6AACA0`, draw), per
//! particle system of the tag, `maximum number of particles` of them (one
//! view: the game splits them over the views, `sub_440970` clamped 1..4):
//!
//! - spawn: mass in `min..max mass`, velocity a random fraction of `initial
//!   velocity` per axis, size in `min..max size`, a turbulence state in
//!   −1..1 per axis, the position the camera's plus `±1 × (depth, width,
//!   height)` per world axis;
//! - update each tick: the turbulence state walks by `±turbulence rate × dt`
//!   (clamped to −1..1); the velocity gains `((turbulence scale ⊙ state +
//!   wind) / mass − (0, 0, gravity)) × dt`, is clamped to `max velocity`; the
//!   position moves by it, then wraps into the view box in camera space:
//!   x in ±width/2, y in ±height/2, z in (−depth, 0] (in front of the
//!   camera). A particle within 0.2 wu of the camera (camera space) fades:
//!   alpha `d²/0.04 × fade`, `fade = 1 − min(weight / fade radius, 1)` for a
//!   positive weight, else 1.
//! - draw, `type` rain (2): a streak from the particle back along its
//!   velocity × `rain streak scale` / 30, `rain line width` wide in pixels
//!   (× 500 when below 0.1; clamped to `height/480 .. 64·height/480`
//!   pixels), alpha `mininum opacity` at the head, `maxinum opacity` at the
//!   tail (each `(int)(o·256)` in the colour's top byte), the vertex colour
//!   blob (`shared.vertex_color`); any other type: a camera-facing sprite of
//!   half-size `(frustum height at unit depth / 2 / 480) × size × 1000`
//!   (× 0.0005 when `max size` > 0.1), its projected size clamped the same
//!   way, the `sprites` bitmap through `weather.tinted` (stage 3). Blend
//!   SRCALPHA / INVSRCALPHA, alpha test > 0, depth test LESSEQUAL, no depth
//!   write.
//!
//! **The background plates** (G-H2; drawn before the particles, one
//! full-screen pass per plate element): see [`plate_still`].
//!
//! Divergences (labelled): the wind model (`sub_6D2900`, the tag's
//! `heading/pitch/strength` turned into a vector by a postprocess not read)
//! is left at rest, so the wind term is 0; `weather polyhedra` and
//! `exclusion radius` (which kill particles) are not applied; the field is a
//! still: particles placed by the game's generator in the box and their
//! velocities run [`STILL_TICKS`] ticks.

use blam_tags::TagStruct;

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};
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
    pub sprites: Option<TagRef>,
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
}

/// A `weather_system` tag: its particle systems and the wind model's terms
/// the particles read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherSystem {
    pub tag: TagRef,
    pub systems: Vec<WeatherParticleSystem>,
    /// Background plates in the tag.
    pub plates: usize,
    /// The plates themselves ([`plate_still`]).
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

impl WeatherSystem {
    pub fn from_tag(r: &TagRef, root: &TagStruct<'_>) -> WeatherSystem {
        let real = |s: &TagStruct<'_>, name: &str| s.read_real(name).unwrap_or(0.0);
        let systems = root
            .field("particle system")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|e| WeatherParticleSystem {
                        sprites: tag_ref_field(&e, "sprites"),
                        view_box: [real(&e, "view box width"), real(&e, "view box height"), real(&e, "view box depth")],
                        exclusion_radius: real(&e, "exclusion radius"),
                        max_velocity: real(&e, "max velocity"),
                        mass: (real(&e, "min mass"), real(&e, "max mass")),
                        size: (real(&e, "min size"), real(&e, "max size")),
                        max_particles: e.read_int_any("maximum number of particles").map_or(0, |v| v.clamp(0, 1 << 16) as u32),
                        initial_velocity: vec3(&e, "initial velocity"),
                        kind: e.read_enum_name("type").map_or(WeatherKind::Generic, |n| WeatherKind::from_name(&n)),
                        opacity: (real(&e, "mininum opacity"), real(&e, "maxinum opacity")),
                        rain_streak_scale: real(&e, "rain streak scale"),
                        rain_line_width: real(&e, "rain line width"),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let wind = root.field("wind model").and_then(|f| f.as_struct());
        let wind_real = |name: &str| wind.as_ref().and_then(|w| w.read_real(name)).unwrap_or(0.0);
        WeatherSystem {
            tag: r.clone(),
            systems,
            plates: root.field("background plates").and_then(|f| f.as_block()).map_or(0, |b| b.len()),
            background_plates: root
                .field("background plates")
                .and_then(|f| f.as_block())
                .map(|b| b.iter().map(|e| WeatherBackgroundPlate::from_element(&e)).collect())
                .unwrap_or_default(),
            turbulence_scale: wind.as_ref().map_or([0.0; 3], |w| vec3(w, "turbulence_scale x, y, z")),
            turbulence_rate: wind_real("turbulance rate of change"),
            gravity: wind_real("gravity constant"),
            fade_radius: real(root, "fade radius"),
        }
    }
}

/// The `weather_system` tag `r`.
pub fn halo2_weather_system_load(p: &mut dyn TagProvider, r: &TagRef) -> Result<WeatherSystem, String> {
    let tag = p.read_tag("weather_system", &r.path).map_err(|e| format!("weather system {}: {e}", r.path))?;
    Ok(WeatherSystem::from_tag(r, &tag.root()))
}

/// Each cluster's weather palette index (into
/// `level.scenario.weather_palette`), from the scenario's cluster data:
/// the element whose `bsp` names the BSP, else the BSP's own index.
pub fn halo2_cluster_weather(level: &Level, bsp: BspIndex, cluster: u16) -> Option<usize> {
    let loaded = level.bsps.iter().find(|b| b.index == bsp)?;
    let path = level.scenario.bsps.get(bsp as usize).and_then(|b| b.structure.as_ref()).map(|r| r.path.as_str());
    let data = level
        .scenario
        .cluster_data
        .iter()
        .find(|d| d.bsp.as_ref().zip(path).is_some_and(|(r, p)| r.path.eq_ignore_ascii_case(p)))
        .or_else(|| level.scenario.cluster_data.get(loaded.index as usize))?;
    data.weather.get(cluster as usize).copied().flatten().map(usize::from)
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

/// The game's generator (`real_random`: `s = 1664525·s + 1013904223`,
/// the high 16 bits over 65535).
#[derive(Debug, Clone, Copy)]
pub struct WeatherRandom(pub u32);

impl WeatherRandom {
    pub fn next_unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 16) as f32 / 65535.0
    }

    pub fn range(&mut self, lower: f32, upper: f32) -> f32 {
        self.next_unit() * (upper - lower) + lower
    }

    /// `sub_497FE0(seed, 0, 15, −1, 1)` `[inferred: read as a uniform −1..1
    /// draw; the bit-range arguments were not traced]`.
    pub fn signed(&mut self) -> f32 {
        self.range(-1.0, 1.0)
    }
}

/// Ticks the still field's velocities run (one second at 30 Hz).
pub const STILL_TICKS: u32 = 30;
/// The tick (`dword_122FE40` is the frame's time step; 30 Hz here).
pub const STILL_DT: f32 = 1.0 / 30.0;

/// One particle of the still field.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherParticle {
    /// In camera space: x right, y up, z ≤ 0 in front (the wrap's box).
    pub camera: [f32; 3],
    /// In the world.
    pub velocity: [f32; 3],
    pub size: f32,
}

/// The still field of `system` (module doc): positions spread over the
/// camera-space box, velocities run `STILL_TICKS` ticks from spawn.
pub fn weather_field(weather: &WeatherSystem, system: &WeatherParticleSystem, seed: u32) -> Vec<WeatherParticle> {
    let mut random = WeatherRandom(seed);
    let [w, h, d] = system.view_box;
    let mut out = Vec::with_capacity(system.max_particles as usize);
    for _ in 0..system.max_particles {
        let mut mass = random.range(system.mass.0, system.mass.1);
        let mut velocity = system.initial_velocity.map(|v| random.next_unit() * v);
        let size = random.range(system.size.0, system.size.1);
        let mut state = [random.signed(), random.signed(), random.signed()];
        let camera = [(random.next_unit() - 0.5) * w, (random.next_unit() - 0.5) * h, -random.next_unit() * d];
        for _ in 0..STILL_TICKS {
            for s in &mut state {
                *s = (*s + random.signed() * weather.turbulence_rate * STILL_DT).clamp(-1.0, 1.0);
            }
            if mass <= 1e-4 {
                mass = random.next_unit() * 0.7 + 0.1;
            }
            let force: [f32; 3] = std::array::from_fn(|k| weather.turbulence_scale[k] * state[k]);
            velocity[0] += force[0] / mass * STILL_DT;
            velocity[1] += force[1] / mass * STILL_DT;
            velocity[2] += (force[2] / mass - weather.gravity) * STILL_DT;
            let speed2 = velocity.iter().map(|v| v * v).sum::<f32>();
            let max = system.max_velocity;
            if speed2 > max * max && speed2 > 1e-8 {
                let k = max / speed2.sqrt();
                velocity = velocity.map(|v| v * k);
            }
        }
        out.push(WeatherParticle { camera, velocity, size });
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

/// One corner of a drawn particle: world position, texture coordinate and
/// colour (RGBA 0..1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherCorner {
    pub position: [f32; 3],
    pub uv: [f32; 2],
    pub color: [f32; 4],
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// A colour's top byte as `(int)(o·256)` stores it.
pub fn opacity_byte(o: f32) -> f32 {
    ((o * 256.0) as i32 & 0xFF) as f32 / 255.0
}

/// The six corners (two triangles) of every particle of `field` drawn from
/// `camera` (module doc), `fade` the near fade's factor.
pub fn weather_corners(system: &WeatherParticleSystem, field: &[WeatherParticle], camera: &WeatherCamera, fade: f32) -> Vec<WeatherCorner> {
    let f = camera.forward;
    let up = camera.up;
    let right = cross(f, up);
    let min_px = camera.height / 480.0;
    let max_px = min_px * 64.0;
    let mut out = Vec::with_capacity(field.len() * 6);
    for particle in field {
        let [cx, cy, cz] = particle.camera;
        let p: [f32; 3] = std::array::from_fn(|k| camera.position[k] + right[k] * cx + up[k] * cy - f[k] * cz);
        let depth = dot(f, std::array::from_fn(|k| p[k] - camera.position[k])).abs().max(0.1);
        // Pixels a sphere of radius `r` covers at the particle.
        let pixels = |r: f32| 2.0 * r * camera.pixel_scale / depth;
        let near = cx * cx + cy * cy + cz * cz;
        let alpha = if !system.kind.streaks() && near < 0.04 { opacity_byte(near / 0.04 * fade) } else { 1.0 };
        if system.kind.streaks() {
            let k = system.rain_streak_scale / 30.0;
            let tail: [f32; 3] = std::array::from_fn(|i| p[i] - particle.velocity[i] * k);
            let along: [f32; 3] = std::array::from_fn(|i| tail[i] - p[i]);
            let mut side = cross(along, f);
            let length = dot(side, side).sqrt();
            if length.abs() >= 1e-4 {
                side = side.map(|v| v / length);
            }
            let scale = if system.rain_line_width < 0.1 { 500.0 } else { 1.0 };
            let wanted = system.rain_line_width * scale;
            let px = if min_px > wanted { min_px } else { max_px.min(wanted) };
            let half = px / pixels(0.5) * 0.5;
            let head_alpha = opacity_byte(system.opacity.0);
            let tail_alpha = opacity_byte(system.opacity.1);
            let at = |base: [f32; 3], s: f32, a: f32| WeatherCorner { position: std::array::from_fn(|i| base[i] + side[i] * s * half), uv: [0.0, 0.0], color: [1.0, 1.0, 1.0, a] };
            out.extend([at(p, -1.0, head_alpha), at(p, 1.0, head_alpha), at(tail, 1.0, tail_alpha), at(p, -1.0, head_alpha), at(tail, 1.0, tail_alpha), at(tail, -1.0, tail_alpha)]);
        } else {
            let scale = if system.size.1 > 0.1 { 0.0005 } else { 1.0 };
            let mut r = camera.frustum_height * 0.5 / 480.0 * particle.size * scale * 1000.0;
            let projected = pixels(r);
            if projected > 0.0 && min_px > projected {
                r *= min_px / projected;
            }
            if projected > max_px {
                r *= max_px / projected;
            }
            let at = |sx: f32, sy: f32, uv: [f32; 2]| WeatherCorner {
                position: std::array::from_fn(|i| p[i] + right[i] * sx * r + up[i] * sy * r),
                uv,
                color: [1.0, 1.0, 1.0, alpha],
            };
            out.extend([
                at(-1.0, 1.0, [0.0, 0.0]),
                at(1.0, 1.0, [1.0, 0.0]),
                at(-1.0, -1.0, [0.0, 1.0]),
                at(1.0, 1.0, [1.0, 0.0]),
                at(1.0, -1.0, [1.0, 1.0]),
                at(-1.0, -1.0, [0.0, 1.0]),
            ]);
        }
    }
    out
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
pub const PLATE_AUTO_POSITIONS: [f32; 3] = [0.25, 0.5, 0.75];

/// The weather's global intensity (`dword_E953E4`) when a BSP loads:
/// `sub_6AAB70` (the BSP's weather reset) writes 1, and only the scripted
/// weather fade (`sub_6ADC30`) changes it. No scripts run here.
pub const WEATHER_INTENSITY_AT_LOAD: f32 = 1.0;

/// One `background plates` element of a `weather_system` (tag fields; the
/// game keeps its runtime state in the element's 736-byte pad, four
/// 184-byte windows from +224, reset by `sub_6ABF80` at BSP load).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherBackgroundPlate {
    /// `texture 0..2`, sampled on stages 1..3.
    pub textures: [Option<TagRef>; 3],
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
    /// `tint color0..2` (only colour 0 reaches the pass, [`plate_still`]).
    pub tint: [[f32; 3]; 3],
    /// `mass 1..3`.
    pub mass: [f32; 3],
}

impl WeatherBackgroundPlate {
    pub fn from_element(e: &TagStruct<'_>) -> WeatherBackgroundPlate {
        let real = |name: &str| e.read_real(name).unwrap_or(0.0);
        let rgb = |name: &str| {
            let c = e.read_rgb(name);
            [c.red, c.green, c.blue]
        };
        WeatherBackgroundPlate {
            textures: std::array::from_fn(|i| tag_ref_field(e, &format!("texture {i}"))),
            positions: std::array::from_fn(|i| real(&format!("plate positions {i}"))),
            move_speed: std::array::from_fn(|i| vec3(e, &format!("move speed {i}"))),
            texture_scale: std::array::from_fn(|i| real(&format!("texture scale {i}"))),
            plate_z: (real("plate z near"), real("plate z far")),
            depth_blend_z: (real("depth blend z near"), real("depth blend z far")),
            opacity: std::array::from_fn(|i| real(&format!("opacity {i}"))),
            flags: e.read_int_any("flags").map_or(0, |v| v as u32),
            tint: std::array::from_fn(|i| rgb(&format!("tint color{i}"))),
            mass: std::array::from_fn(|i| real(&format!("mass {}", i + 1))),
        }
    }
}

/// What a plate's pass reads of the camera (`render_camera` at
/// `0x1B9C898`: position +0, forward +12, vertical field of view +40
/// `[inferred: Halo 3's render_camera layout, Ares render_cameras.h]`, far
/// clip +68).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlateCamera {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    /// The frustum's height at unit depth, `2·tan(fovy/2)`.
    pub frustum_height: f32,
    /// `dword_1B9C8DC`, the far clip the depth digits are scaled by.
    pub z_far: f32,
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

/// A plate element's pass on the first frame after its BSP loads, the
/// still this preview draws (`render_weather` M `0x6ABA80` runs, per plate,
/// `sub_6AC660` then `rasterizer_fullscreen_pass_draw(0, sub_6ADF40,
/// sub_6ADDF0, sub_6AE210, plate, 5 stages, 1)`, before the particles):
///
/// - **State** (`sub_6AC660`, window 0): the frame's time step is 0 (the
///   first frame after `sub_6AAB70` zeroes the clock), so each plate's
///   velocity integration and screen scroll (+308 + 8i, the difference of
///   two projections of the same point) stay 0. `forward motion`: the ring
///   offset (+344, zero at load) gains `dot(camera − previous camera,
///   forward) / (z far − z near)`, the previous camera (+296) being 0 at
///   load; wrapped to 0..1. Per plate i: position `p` (`auto position`:
///   0.25/0.5/0.75); with forward motion `p += 1` when the offset exceeds
///   it, `p −= offset`, opacity `(1 − (2p − 1)²) × opacity i`; distance
///   `d = p·(far − near) + near`; texture scale `scale i` (`auto scale`:
///   × `2d·tan(fovy/2)`, +332 + 4i).
/// - **Constants** (`sub_6ADF40`): three rows of `clamp01(tint color0)`, 1
///   (as read: the loop reads +176 for every row), and per plate
///   `clamp01(opacity × intensity (+356 ← dword_E953E4) × +352 (1 at
///   load))` in `.x`.
/// - **Coordinates** (`sub_6ADDF0`): case 2 the depth blend; cases 3..5
///   `scroll i × texture scale i + corner × scale i`.
pub fn plate_still(plate: &WeatherBackgroundPlate, camera: &PlateCamera, intensity: f32) -> PlateFrame {
    let (near, far) = plate.plate_z;
    let range = far - near;
    let positions = if plate.flags & PLATE_AUTO_POSITION != 0 { PLATE_AUTO_POSITIONS } else { plate.positions };
    let forward = plate.flags & PLATE_FORWARD_MOTION != 0;
    let offset = if forward && range != 0.0 { ring_fraction(dot(camera.position, camera.forward) / range) } else { 0.0 };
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
        out.tint_colors[i] = [tint[0], tint[1], tint[2], 1.0];
        // +352 is 1 from the load on (no code writes it again).
        out.dot_factors[i] = [(opacity * intensity).clamp(0.0, 1.0), 0.0, 0.0, 0.0];
    }
    let (blend_near, blend_far) = plate.depth_blend_z;
    let blend = (blend_far - blend_near).max(1e-4);
    out.depth = [camera.z_far / blend, 0.0, -blend_near / blend];
    out
}

/// What `weather.rain_snow` computes at one pixel (its DXBC, `0xCBD248`):
/// `t0` the depth digits (`d = r + g/256 + b/65536`, saturated), the depth
/// fade `sat(d·depth.x + depth.z)`, `a = 1 − Π(1 − mask_i·factor_i)` over
/// the three plates' alpha masks, out `(a·fade·tint, a·fade)`. Used by tests
/// to state the pass's expected result.
pub fn plate_pixel(frame: &PlateFrame, digits: [f32; 3], masks: [f32; 3]) -> [f32; 4] {
    let d = (digits[0] + digits[1] / 256.0 + digits[2] / 65536.0).clamp(0.0, 1.0);
    let fade = (d * frame.depth[0] + frame.depth[1] + frame.depth[2]).clamp(0.0, 1.0);
    let keep: f32 = (0..3).map(|i| 1.0 - masks[i] * frame.dot_factors[i][0]).product();
    let a = (1.0 - keep) * fade;
    let t = frame.tint_colors[0];
    [a * t[0], a * t[1], a * t[2], a]
}
