//! Halo CE weather: which `weather palette` entry a camera sees, the
//! particle systems' definitions, and a still frame of their particles.
//! Package CE-E (no Ares counterpart: Halo CE's `weather_particle_systems.c`).
//!
//! Rules (3-ce §D.1):
//!
//! - The palette entry (`weather_particle_systems_render` MCC `0x531430`,
//!   §D.1.2): the fog region the camera is in (its cluster's region, or a
//!   fog plane's front region while the camera is under the plane) gives its
//!   `weather palette` and the underwater flag; a region with none, or no
//!   region, falls back to the cluster's `weather`.
//! - The population (§D.1.3–D.1.4): per type a density drawn from `particle
//!   count`, a box `fade-out end distance` wide, `density × w³ × height
//!   factor` particles uniform in the box (512 shared at most). Particles are
//!   wrapped, never respawned, so the population is uniform in the box at
//!   any time: a still needs no simulation.
//! - The frame (§D.1.7): 27 boxes around the camera; each particle in the
//!   first box where it passes the clip planes (the frustum's sides, given by
//!   the caller, and a far plane `w` ahead); a depth fade; no particle inside
//!   a nearby `weather polyhedron`.

use blam_tags::TagStruct;
use blam_tags::fields::TagFieldData;
use blam_tags_definitions::runtime::fold;

use crate::render::render_fog_halo1::halo1_tag_ref_field;
use crate::tag_files::TagRef;

/// The weather pool's size (`data_new("weather particles", 512, …)`, MCC
/// `0x5313C0`).
pub const WEATHER_PARTICLE_POOL: usize = 512;
/// Most polyhedra a frame collects.
pub const MAXIMUM_VISIBLE_POLYHEDRA: usize = 8;

/// One `weather palette` entry of a structure BSP.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherPaletteEntry {
    pub name: String,
    pub particle_system: Option<TagRef>,
    pub wind: Option<TagRef>,
    /// The `wind` tag read (filled by the caller that reads tags).
    pub wind_definition: Option<WeatherWindDefinition>,
    pub wind_direction: [f32; 3],
    pub wind_magnitude: f32,
}

/// One `weather polyhedra` element: a bounding sphere and planes; a point on
/// the positive side of every plane is inside.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherPolyhedron {
    pub center: [f32; 3],
    pub radius: f32,
    /// `(n, d)`.
    pub planes: Vec<[f32; 4]>,
}

impl WeatherPolyhedron {
    /// Whether `p` is inside: `n·p − d >= 0` on every plane.
    pub fn contains(&self, p: [f32; 3]) -> bool {
        !self.planes.is_empty() && self.planes.iter().all(|q| q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - q[3] >= 0.0)
    }
}

/// A structure BSP's weather palette and polyhedra.
pub fn weather_palette_read(root: &TagStruct<'_>) -> (Vec<WeatherPaletteEntry>, Vec<WeatherPolyhedron>) {
    let palette = root
        .field("weather palette")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let d = e.read_vec3("wind direction");
                    WeatherPaletteEntry {
                        name: e.read_string("name").unwrap_or_default(),
                        particle_system: halo1_tag_ref_field(&e, "particle system"),
                        wind: halo1_tag_ref_field(&e, "wind"),
                        wind_definition: None,
                        wind_direction: [d.i, d.j, d.k],
                        wind_magnitude: e.read_real("wind magnitude").unwrap_or(0.0),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    let polyhedra = root
        .field("weather polyhedra")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let c = e.read_point3d("bounding sphere center");
                    WeatherPolyhedron {
                        center: [c.x, c.y, c.z],
                        radius: e.read_real("bounding sphere radius").unwrap_or(0.0),
                        planes: e
                            .field("planes")
                            .and_then(|f| f.as_block())
                            .map(|p| {
                                p.iter()
                                    .map(|q| {
                                        let q = q.read_plane3d("plane");
                                        [q.i, q.j, q.k, q.d]
                                    })
                                    .collect()
                            })
                            .unwrap_or_default(),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    (palette, polyhedra)
}

/// What the palette choice needs of the camera's cluster's fog.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraFogRegion {
    /// The cluster has no fog.
    None,
    /// The cluster is inside region `region`.
    Region { region: usize },
    /// Under the plane `(n, d)` the camera is in `region` (`water_offset` is
    /// the region's fog tag's `distance to water plane` when it `is water`,
    /// else 0).
    Plane { plane: [f32; 4], region: Option<usize>, water_offset: f32 },
}

/// One `fog regions` element as the weather reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeatherFogRegion {
    pub weather_palette: Option<u16>,
    /// The region's fog tag `is water`.
    pub under_water: bool,
}

/// The palette entry a camera sees and whether it is under water (§D.1.2).
pub fn weather_palette_index(camera: [f32; 3], fog: CameraFogRegion, regions: &[WeatherFogRegion], cluster_weather: Option<u16>) -> (Option<u16>, bool) {
    let region = match fog {
        CameraFogRegion::None => None,
        CameraFogRegion::Region { region } => Some(region),
        CameraFogRegion::Plane { plane, region, water_offset } => {
            let height = plane[0] * camera[0] + plane[1] * camera[1] + plane[2] * camera[2] - plane[3] + water_offset;
            region.filter(|_| height < 0.0)
        }
    };
    match region.and_then(|r| regions.get(r)) {
        Some(r) => (r.weather_palette.or(cluster_weather), r.under_water),
        None => (cluster_weather, false),
    }
}

/// One particle type of a `weather_particle_system`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherParticleType {
    pub name: String,
    pub interpolate_in_hsv: bool,
    pub long_hue_path: bool,
    pub random_rotation: bool,
    /// `(fade-in start, fade-in end, fade-out start, fade-out end)`
    /// distances.
    pub fade_distance: [f32; 4],
    /// The same four heights.
    pub fade_height: [f32; 4],
    pub particle_count: (f32, f32),
    pub physics: Option<TagRef>,
    pub acceleration_magnitude: (f32, f32),
    /// `acceleration turning rate` (+212).
    pub acceleration_turning_rate: f32,
    /// `acceleration change rate` (+216).
    pub acceleration_change_rate: f32,
    /// `physics` read (filled by the caller that reads tags).
    pub point_physics: Option<WeatherPointPhysics>,
    pub particle_radius: (f32, f32),
    pub animation_rate: (f32, f32),
    pub rotation_rate: (f32, f32),
    /// `(a, r, g, b)`.
    pub color_lower: [f32; 4],
    pub color_upper: [f32; 4],
    pub sprite_bitmap: Option<TagRef>,
    /// 0 screen facing, 1 parallel to direction, 2 perpendicular.
    pub render_mode: u8,
    /// 0 from velocity, 1 from acceleration.
    pub render_direction_source: u8,
    pub sort_bias: bool,
    pub nonlinear_tint: bool,
    /// 0 alpha blend … 7 alpha-multiply add.
    pub blend_function: u8,
    /// 0 none, 1 fade when perpendicular, 2 fade when parallel.
    pub fade_mode: u8,
    /// Per sequence of the sprite bitmap, its sprite count, and whether its
    /// `first bitmap index` is −1 (never drawn); filled by the caller.
    pub sequences: Vec<(usize, bool)>,
}

impl WeatherParticleType {
    /// The box width: `fade-out end distance`.
    pub fn box_width(&self) -> f32 {
        self.fade_distance[3]
    }
}

/// A `weather_particle_system` tag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherSystemDefinition {
    pub tag: TagRef,
    pub types: Vec<WeatherParticleType>,
}

fn option_index(name: Option<String>, options: &[&str]) -> u8 {
    name.map(|n| fold(&n)).and_then(|n| options.iter().position(|o| fold(o) == n)).unwrap_or(0) as u8
}

fn argb(s: &TagStruct<'_>, name: &str) -> [f32; 4] {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealArgbColor(c)) => [c.alpha, c.red, c.green, c.blue],
        _ => [0.0; 4],
    }
}

/// A `weather_particle_system` tag's root.
pub fn weather_system_read(tag: TagRef, root: &TagStruct<'_>) -> WeatherSystemDefinition {
    let types = root
        .field("particle types")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|t| {
                    let flags: Vec<String> = t.read_flag_names("flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
                    let shader: Vec<String> = t.read_flag_names("shader flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
                    let real = |name: &str| t.read_real(name).unwrap_or(0.0);
                    let bounds = |name: &str| {
                        let b = t.read_real_bounds(name);
                        (b.lower, b.upper)
                    };
                    let angles = t.read_angle_bounds("rotation rate");
                    WeatherParticleType {
                        name: t.read_string("name").unwrap_or_default(),
                        interpolate_in_hsv: flags.contains(&fold("interpolate colors in hsv")),
                        long_hue_path: flags.contains(&fold("... along long hue path")),
                        random_rotation: flags.contains(&fold("random rotation")),
                        fade_distance: [real("fade-in start distance"), real("fade-in end distance"), real("fade-out start distance"), real("fade-out end distance")],
                        fade_height: [real("fade-in start height"), real("fade-in end height"), real("fade-out start height"), real("fade-out end height")],
                        particle_count: bounds("particle count"),
                        physics: halo1_tag_ref_field(&t, "physics"),
                        acceleration_magnitude: bounds("acceleration magnitude"),
                        acceleration_turning_rate: real("acceleration turning rate"),
                        acceleration_change_rate: real("acceleration change rate"),
                        point_physics: None,
                        particle_radius: bounds("particle radius"),
                        animation_rate: bounds("animation rate"),
                        rotation_rate: (angles.lower, angles.upper),
                        color_lower: argb(&t, "color lower bound"),
                        color_upper: argb(&t, "color upper bound"),
                        sprite_bitmap: halo1_tag_ref_field(&t, "sprite bitmap"),
                        render_mode: option_index(t.read_enum_name("render mode"), &["screen facing", "parallel to direction", "perpendicular to direction"]),
                        render_direction_source: option_index(t.read_enum_name("render direction source"), &["from velocity", "from acceleration"]),
                        sort_bias: shader.contains(&fold("sort bias")),
                        nonlinear_tint: shader.contains(&fold("nonlinear tint")),
                        blend_function: option_index(
                            t.read_enum_name("framebuffer blend function"),
                            &["alpha blend", "multiply", "double multiply", "add", "subtract", "component min", "component max", "alpha-multiply add"],
                        ),
                        fade_mode: option_index(t.read_enum_name("framebuffer fade mode"), &["none", "fade when perpendicular", "fade when parallel"]),
                        sequences: Vec::new(),
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    WeatherSystemDefinition { tag, types }
}

/// The weather generator: the local seed's LCG (§D.1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeatherRandom(pub u32);

impl WeatherRandom {
    fn high(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 16
    }

    /// A real in `[lo, hi]`: `lo + (high / 65535) × (hi − lo)`.
    pub fn real(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.high() as f32 / 65535.0) * (hi - lo)
    }

    /// `random_range(a, b)`: `a + (((b − a) × high) >> 16)`.
    pub fn range(&mut self, a: i32, b: i32) -> i32 {
        a + ((i64::from(b - a) * i64::from(self.high())) >> 16) as i32
    }

    /// A unit vector from two draws (uniform on the sphere) `[inferred: the
    /// game's random direction is not transcribed; only the distribution
    /// matters to a still]`.
    pub fn unit_vector(&mut self) -> [f32; 3] {
        let z = self.real(-1.0, 1.0);
        let a = self.real(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        [r * a.cos(), r * a.sin(), z]
    }
}

/// One weather particle, its position local to its box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherParticle {
    /// Each axis in `[0, box width)`.
    pub position: [f32; 3],
    /// 0 when made (`weather_particle_system_new_particle`).
    pub velocity: [f32; 3],
    pub acceleration: [f32; 3],
    /// Its datum's index in the 512 pool: its spin's sign (even +, odd −)
    /// and its drift's seed.
    pub slot: u16,
    pub radius: f32,
    pub animation_rate: f32,
    pub rotation_rate: f32,
    pub rotation: f32,
    pub sequence: usize,
    pub sprite: f32,
    /// `(a, r, g, b)`.
    pub color: [f32; 4],
}

/// One type's particles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherTypePopulation {
    pub density: f32,
    pub box_width: f32,
    pub particles: Vec<WeatherParticle>,
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// The height factor `hin × (1 − hout)` at camera height `z` (§D.1.4).
pub fn weather_height_factor(t: &WeatherParticleType, z: f32) -> f32 {
    let ramp = |a: f32, b: f32| if b != a { clamp01((z - a) / (b - a)) } else if z >= a { 1.0 } else { 0.0 };
    ramp(t.fade_height[0], t.fade_height[1]) * (1.0 - ramp(t.fade_height[2], t.fade_height[3]))
}

/// A still population of `system` for a camera at height `camera_z`: per
/// type a density from `particle count`, `int(density × w³ × height
/// factor)` particles (the 512 pool shared in type order), each drawn as
/// `weather_particle_system_new_particle` (MCC `0x52FEA0`) draws them.
pub fn weather_still_population(system: &WeatherSystemDefinition, camera_z: f32, seed: u32) -> Vec<WeatherTypePopulation> {
    let mut rng = WeatherRandom(seed);
    let mut left = WEATHER_PARTICLE_POOL;
    system
        .types
        .iter()
        .map(|t| {
            let density = rng.real(t.particle_count.0, t.particle_count.1);
            let w = t.box_width();
            let target = (density * w * w * w * weather_height_factor(t, camera_z)).max(0.0) as usize;
            let n = target.min(left);
            let first = WEATHER_PARTICLE_POOL - left;
            left -= n;
            let particles = (0..n)
                .map(|k| {
                    let position = [rng.real(0.0, w), rng.real(0.0, w), rng.real(0.0, w)];
                    let dir = rng.unit_vector();
                    let magnitude = rng.real(t.acceleration_magnitude.0, t.acceleration_magnitude.1);
                    let radius = rng.real(t.particle_radius.0, t.particle_radius.1);
                    let animation_rate = rng.real(t.animation_rate.0, t.animation_rate.1);
                    let rotation_rate = rng.real(t.rotation_rate.0, t.rotation_rate.1);
                    let rotation = if t.random_rotation { rng.real(0.0, std::f32::consts::TAU) } else { 0.0 };
                    let sequence = usize::try_from(rng.range(0, t.sequences.len() as i32)).unwrap_or(0);
                    let sprites = t.sequences.get(sequence).map_or(0, |s| s.0);
                    let sprite = rng.real(0.0, sprites as f32);
                    let u = rng.real(0.0, 1.0);
                    let rgb = crate::structures::structure_runtime_decals_halo1::rgb_colors_interpolate(
                        t.interpolate_in_hsv,
                        t.long_hue_path,
                        [t.color_lower[1], t.color_lower[2], t.color_lower[3]],
                        [t.color_upper[1], t.color_upper[2], t.color_upper[3]],
                        u,
                    );
                    let alpha = rng.real(t.color_lower[0], t.color_upper[0]);
                    WeatherParticle {
                        position,
                        velocity: [0.0; 3],
                        acceleration: dir.map(|c| c * magnitude),
                        slot: (first + k) as u16,
                        radius,
                        animation_rate,
                        rotation_rate,
                        rotation,
                        sequence,
                        sprite,
                        color: [alpha, rgb[0], rgb[1], rgb[2]],
                    }
                })
                .collect();
            WeatherTypePopulation { density, box_width: w, particles }
        })
        .collect()
}

/// A particle placed in the world for one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherSprite {
    /// Index into the type's particles.
    pub particle: usize,
    pub position: [f32; 3],
    /// The depth fade, `(0, 1]`.
    pub fade: f32,
}

/// One type's particles placed around a camera (§D.1.7): box origin
/// `floor(camera / w) × w`, the box itself then its 26 neighbours (x outer,
/// z inner); each particle in the first box where it passes `side_planes`
/// (inside where `n·p − d < 0`; the frustum's four sides, or none) and the
/// far plane `w` ahead; drawn when its depth is past the fade-in start and
/// short of `min(w, fade-out end)`; not inside any of the first 8 polyhedra
/// within `radius + w` of the camera.
pub fn weather_sprites_for_view(
    t: &WeatherParticleType,
    population: &WeatherTypePopulation,
    camera: [f32; 3],
    forward: [f32; 3],
    side_planes: &[[f32; 4]],
    polyhedra: &[WeatherPolyhedron],
) -> Vec<WeatherSprite> {
    let w = population.box_width;
    if w <= 0.0 {
        return Vec::new();
    }
    let near: Vec<&WeatherPolyhedron> = polyhedra
        .iter()
        .filter(|p| {
            let d = [p.center[0] - camera[0], p.center[1] - camera[1], p.center[2] - camera[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < (p.radius + w) * (p.radius + w)
        })
        .take(MAXIMUM_VISIBLE_POLYHEDRA)
        .collect();
    let origin = camera.map(|c| (c / w).floor() * w);
    let mut boxes = vec![origin];
    for i in [-1.0f32, 0.0, 1.0] {
        for j in [-1.0f32, 0.0, 1.0] {
            for k in [-1.0f32, 0.0, 1.0] {
                if (i, j, k) != (0.0, 0.0, 0.0) {
                    boxes.push([origin[0] + i * w, origin[1] + j * w, origin[2] + k * w]);
                }
            }
        }
    }
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let far_d = dot(forward, [camera[0] + forward[0] * w, camera[1] + forward[1] * w, camera[2] + forward[2] * w]);
    let inside = |p: [f32; 3]| dot(forward, p) - far_d < 0.0 && side_planes.iter().all(|q| q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - q[3] < 0.0);
    let [fis, fie, fos, foe] = t.fade_distance;
    let far = w.min(foe);
    let ramp = |v: f32, a: f32, b: f32| if b != a { clamp01((v - a) / (b - a)) } else if v >= a { 1.0 } else { 0.0 };
    let mut out = Vec::new();
    for (index, particle) in population.particles.iter().enumerate() {
        let Some(p) = boxes.iter().map(|b| [b[0] + particle.position[0], b[1] + particle.position[1], b[2] + particle.position[2]]).find(|&p| inside(p)) else {
            continue;
        };
        let depth = dot([p[0] - camera[0], p[1] - camera[1], p[2] - camera[2]], forward);
        if depth <= fis || depth >= far {
            continue;
        }
        let fade = ramp(depth, fis, fie) * (1.0 - ramp(depth, fos, far));
        if near.iter().any(|h| h.contains(p)) {
            continue;
        }
        out.push(WeatherSprite { particle: index, position: p, fade });
    }
    out
}

// ---------------------------------------------------------------------------
// Motion (§D.1.5) and wind (§D.1.6), read in MCC `haloce_mcc_tag_test.exe`:
// `weather_particle_system_update` 0x530F80, `weather_particle_update_physics`
// 0x5316F0, `point_physics_update` 0x826150, `weather_particle_system_wrap_point`
// 0x531280, `scenario_get_current_from_weather_palette` 0x873B80; `wind_update`
// 0x873E30 (disassembly, §D.1.6).
// ---------------------------------------------------------------------------

/// The physics constants' gravity per tick² (`physics_constants` +0, set to
/// 0.0035651794 by MCC 0x8222E0), × 30 × 30 as `point_physics_update` scales it.
pub const WEATHER_GRAVITY: f32 = 0.003_565_179_4 * 30.0 * 30.0;
/// What a density (g/mL) makes as a mass per radius cubed
/// (`point_physics_initialize_for_new_map` MCC 0x8260F0).
pub const MASS_OF_DENSITY: f32 = 0.001 * 4.188_790_3 * 28_316_846.0;
/// Air's density (MCC 0xC53764).
pub const AIR_DENSITY: f32 = 0.0011;
/// The game ticks a second (`wind_update` runs once a tick).
pub const WEATHER_TICKS_PER_SECOND: f32 = 30.0;

/// A `point_physics` tag as the weather's `point_physics_update` reads it
/// (the air branch: flags, mass, air buoyancy and friction).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WeatherPointPhysics {
    /// `uses simple wind` (bit 3).
    pub simple_wind: bool,
    /// `uses damped wind` (bit 4).
    pub damped_wind: bool,
    /// `no gravity` (bit 5): buoyancy 0.
    pub no_gravity: bool,
    /// `density × MASS_OF_DENSITY` (the postprocess).
    pub mass_over_radius_cubed: f32,
    /// `1 − 2ρ / (ρ + air density)` (the postprocess, as the object
    /// preview's `PointPhysics` reads it).
    pub air_buoyancy: f32,
    /// `air friction × 10000` (the postprocess).
    pub air_friction: f32,
}

impl WeatherPointPhysics {
    /// A `point_physics` tag's root.
    pub fn read(root: &TagStruct<'_>) -> Self {
        let flags: Vec<String> = root.read_flag_names("flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
        let has = |name: &str| flags.iter().any(|f| f.starts_with(&fold(name)));
        let density = root.read_real("density").unwrap_or(0.0);
        Self {
            simple_wind: has("uses simple wind"),
            damped_wind: has("uses damped wind"),
            no_gravity: has("no gravity"),
            mass_over_radius_cubed: density * MASS_OF_DENSITY,
            air_buoyancy: 1.0 - 2.0 * density / (density + AIR_DENSITY),
            air_friction: root.read_real("air friction").unwrap_or(0.0) * 10_000.0,
        }
    }

    /// The wind flags `point_physics_update` passes to the current: bit 0
    /// simple, bit 1 damped (bit 4 → bit 3's value | 2).
    pub fn wind_flags(&self) -> u8 {
        u8::from(self.simple_wind) | if self.damped_wind { 2 } else { 0 }
    }
}

/// A `wind` tag (64 bytes, no postprocess).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WeatherWindDefinition {
    pub velocity: (f32, f32),
    /// `variation area` (yaw, pitch), radians.
    pub variation_area: [f32; 2],
    pub local_variation_weight: f32,
    pub local_variation_rate: f32,
    pub damping: f32,
}

impl WeatherWindDefinition {
    /// A `wind` tag's root.
    pub fn read(root: &TagStruct<'_>) -> Self {
        let v = root.read_real_bounds("velocity");
        let a = root.read_euler2d("variation area");
        Self {
            velocity: (v.lower, v.upper),
            variation_area: [a.yaw, a.pitch],
            local_variation_weight: root.read_real("local variation weight").unwrap_or(0.0),
            local_variation_rate: root.read_real("local variation rate").unwrap_or(0.0),
            damping: root.read_real("damping").unwrap_or(0.0),
        }
    }
}

/// One palette entry's `wind_state` and the map's variance tables.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherWindState {
    pub velocity_variance: f32,
    pub yaw_variance: f32,
    pub pitch_variance: f32,
    pub velocity: f32,
    pub velocity3d: [f32; 3],
    /// `wind_globals.time`, in ticks.
    pub time: u32,
    /// 3 × 64 vectors: entries 0, 8, …, 56 random unit vectors, the seven
    /// between a uniform cubic spline through the four neighbouring control
    /// points, wrapping mod 8 (§D.1.6) `[inferred: Catmull-Rom; the game
    /// draws them from its global seed, which no preview reproduces]`.
    pub variance: Vec<[f32; 3]>,
    rng: WeatherRandom,
}

/// `euler_angles2d_from_vector3d`: yaw `atan2(y, x)`, pitch `atan2(z, |xy|)`.
fn euler_from_vector(v: [f32; 3]) -> (f32, f32) {
    (v[1].atan2(v[0]), v[2].atan2((v[0] * v[0] + v[1] * v[1]).sqrt()))
}

fn vector_from_euler(yaw: f32, pitch: f32) -> [f32; 3] {
    [yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin()]
}

impl WeatherWindState {
    /// The state at map load (`wind_initialize_for_new_map` MCC 0x873DE0:
    /// zeroed) and its variance tables from `seed`.
    pub fn new(seed: u32) -> Self {
        let mut rng = WeatherRandom(seed);
        let mut variance = vec![[0.0; 3]; 3 * 64];
        for axis in 0..3 {
            let controls: Vec<[f32; 3]> = (0..8).map(|_| rng.unit_vector()).collect();
            for segment in 0..8 {
                let p = |k: i32| controls[(segment as i32 + k).rem_euclid(8) as usize];
                let (p0, p1, p2, p3) = (p(-1), p(0), p(1), p(2));
                for step in 0..8 {
                    let t = step as f32 / 8.0;
                    let (t2, t3) = (t * t, t * t * t);
                    variance[axis * 64 + segment * 8 + step] = std::array::from_fn(|k| {
                        0.5 * (2.0 * p1[k] + (p2[k] - p0[k]) * t + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2 + (3.0 * p1[k] - p0[k] - 3.0 * p2[k] + p3[k]) * t3)
                    });
                }
            }
        }
        Self { velocity_variance: 0.0, yaw_variance: 0.0, pitch_variance: 0.0, velocity: 0.0, velocity3d: [0.0; 3], time: 0, variance, rng }
    }

    /// `wind_update`, one tick, for an entry with a wind tag (§D.1.6).
    pub fn tick(&mut self, wind: &WeatherWindDefinition, direction: [f32; 3], magnitude: f32) {
        self.time = self.time.wrapping_add(1);
        let mut walk = |v: f32, lo: f32| {
            let up = self.rng.range(0, 2) != 0;
            (v + if up { 0.01 } else { -0.01 }).clamp(lo, 1.0)
        };
        self.velocity_variance = walk(self.velocity_variance, 0.0);
        self.pitch_variance = walk(self.pitch_variance, -1.0);
        self.yaw_variance = walk(self.yaw_variance, -1.0);
        self.velocity = wind.velocity.0 + (wind.velocity.1 - wind.velocity.0) * self.velocity_variance;
        let (yaw, pitch) = euler_from_vector(direction);
        let yaw = yaw + wind.variation_area[0] * self.yaw_variance * 0.5;
        let pitch = pitch + wind.variation_area[1] * self.pitch_variance * 0.5;
        self.velocity3d = vector_from_euler(yaw, pitch).map(|c| c * magnitude * self.velocity);
    }

    /// `scenario_get_current_from_weather_palette` (MCC 0x873B80) at
    /// `position` with `wind_flags` (bit 0 simple, bit 1 damped).
    pub fn current(&self, wind: &WeatherWindDefinition, position: [f32; 3], wind_flags: u8) -> [f32; 3] {
        const K: [f32; 3] = [0.1, 0.2, 0.07];
        let w = if wind_flags & 1 != 0 { 0.0 } else { wind.local_variation_weight };
        let a = self.velocity * wind.local_variation_weight / 3.0;
        let mut v = [0.0f32; 3];
        for (axis, k) in K.iter().enumerate() {
            let x = position[axis] + k * wind.local_variation_rate * self.time as f32;
            let index = ((x * 8.0).abs().round() as i64 & 63) as usize;
            let entry = self.variance[axis * 64 + index];
            for c in 0..3 {
                v[c] += entry[c];
            }
        }
        let mut current: [f32; 3] = std::array::from_fn(|c| self.velocity3d[c] * (1.0 - w) + v[c] * a);
        if wind_flags & 2 != 0 {
            current = current.map(|c| c * (1.0 - wind.damping));
        }
        current
    }
}

/// The wind one weather system's particles move in: its palette entry's
/// wind tag, direction and magnitude, and its state.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherWind {
    pub definition: WeatherWindDefinition,
    pub direction: [f32; 3],
    pub magnitude: f32,
    pub state: WeatherWindState,
}

/// A particle's fixed drift: `seed_random_direction3d` seeded by its datum
/// index `[stand-in: the game looks the direction up in its geosphere
/// table (MCC 0x7B42A0, 0x7B4880), not transcribed; a unit vector from the
/// index]`.
pub fn weather_particle_drift(slot: u16) -> [f32; 3] {
    WeatherRandom(u32::from(slot)).unit_vector()
}

/// One frame of `t`'s particles (`weather_particle_system_update` MCC
/// 0x530F80, its particle loop): each particle's sprite and spin, its
/// acceleration's walk and the velocity it adds, `point_physics_update`
/// in air (no collision: the weather passes `no collision`), its drift
/// (`× 0.001` a frame) and the wrap into its box. `rng` stands for the
/// game's local seed (non-deterministic in the game). Under water the
/// game reads the medium's water values; this reads air's.
pub fn weather_population_frame(t: &WeatherParticleType, population: &mut WeatherTypePopulation, wind: Option<&WeatherWind>, rng: &mut WeatherRandom, dt: f32) {
    let w = population.box_width;
    for particle in &mut population.particles {
        // Sprite and spin.
        let sprites = t.sequences.get(particle.sequence).map_or(0, |s| s.0);
        if sprites > 0 {
            particle.sprite = (particle.sprite + particle.animation_rate * dt) % sprites as f32;
        }
        let sign = if particle.slot & 1 == 0 { 1.0 } else { -1.0 };
        particle.rotation += sign * particle.rotation_rate * dt;
        // The acceleration's walk (`weather_particle_update_physics` MCC 0x5316F0).
        let (lower, upper) = t.acceleration_magnitude;
        if lower != 0.0 || upper != 0.0 {
            let a = particle.acceleration;
            let mut m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if m.abs() < 0.000_1 {
                m = 0.0;
            } else {
                particle.acceleration = a.map(|c| c / m);
            }
            let change = t.acceleration_change_rate;
            let walked = rng.real(-change, change) + m;
            let magnitude = if lower <= walked { upper.min(walked) } else { lower };
            let turn = t.acceleration_turning_rate;
            let u = rng.unit_vector();
            particle.acceleration = std::array::from_fn(|k| (particle.acceleration[k] * (1.0 - turn) + u[k] * turn) * magnitude);
            for k in 0..3 {
                particle.velocity[k] += particle.acceleration[k] * dt;
            }
        }
        // `point_physics_update` (MCC 0x826150), the air branch, no collision.
        if let Some(physics) = &t.point_physics {
            let current = wind.map_or([0.0; 3], |wind| wind.state.current(&wind.definition, particle.position, physics.wind_flags()));
            let r = particle.radius;
            let bulk = (AIR_DENSITY * MASS_OF_DENSITY + physics.mass_over_radius_cubed) * r * r * r;
            let drag = physics.air_friction * r * r;
            let buoyancy = if physics.no_gravity { 0.0 } else { physics.air_buoyancy };
            let z = particle.velocity[2] + WEATHER_GRAVITY * buoyancy * dt;
            let pull = if bulk != 0.0 {
                let x = drag * (dt / bulk);
                if x >= 0.0 { x.min(1.0) } else { 0.0 }
            } else if drag == 0.0 {
                0.0
            } else {
                1.0
            };
            particle.velocity[0] += (current[0] - particle.velocity[0]) * pull;
            particle.velocity[1] += (current[1] - particle.velocity[1]) * pull;
            particle.velocity[2] = z + (current[2] - z) * pull;
            for k in 0..3 {
                particle.position[k] += particle.velocity[k] * dt;
            }
        }
        // The drift, then the wrap (`weather_particle_system_wrap_point`).
        let drift = weather_particle_drift(particle.slot);
        for k in 0..3 {
            let p = particle.position[k] + drift[k] * 0.001;
            particle.position[k] = if w > 0.0 { p % w + if p < 0.0 { w } else { 0.0 } } else { p };
        }
    }
}

/// A weather system run on a clock from its still population: frames of
/// `1 / frame_rate` seconds (the drift is a frame's, so the rate matters),
/// the wind ticking at 30 a second.
#[derive(Debug, Clone, PartialEq)]
pub struct WeatherSimulation {
    pub populations: Vec<WeatherTypePopulation>,
    pub wind: Option<WeatherWind>,
    still: (Vec<WeatherTypePopulation>, Option<WeatherWind>),
    rng: WeatherRandom,
    seed: u32,
    /// Seconds run.
    pub time: f32,
    frames: u64,
    ticks: u64,
    frame_rate: f32,
}

impl WeatherSimulation {
    /// `populations` (a still, at time 0) in `wind`; `seed` stands for the
    /// local random seed.
    pub fn new(populations: Vec<WeatherTypePopulation>, wind: Option<WeatherWind>, seed: u32, frame_rate: f32) -> Self {
        let still = (populations.clone(), wind.clone());
        Self { populations, wind, still, rng: WeatherRandom(seed), seed, time: 0.0, frames: 0, ticks: 0, frame_rate: frame_rate.max(1.0) }
    }

    /// Run `types`' particles to `time` (seconds from the still): whole
    /// frames, the wind's ticks first; a time before the last starts again
    /// from the still. A time already reached changes nothing.
    pub fn advance_to(&mut self, types: &[WeatherParticleType], time: f32) {
        if time < self.time {
            (self.populations, self.wind) = self.still.clone();
            self.rng = WeatherRandom(self.seed);
            self.time = 0.0;
            self.frames = 0;
            self.ticks = 0;
        }
        let dt = 1.0 / self.frame_rate;
        let frames = (time.max(0.0) * self.frame_rate).floor() as u64;
        while self.frames < frames {
            self.frames += 1;
            let now = self.frames as f32 * dt;
            let ticks = (now * WEATHER_TICKS_PER_SECOND).floor() as u64;
            if let Some(wind) = &mut self.wind {
                while self.ticks < ticks {
                    wind.state.tick(&wind.definition, wind.direction, wind.magnitude);
                    self.ticks += 1;
                }
            }
            self.ticks = ticks;
            for (t, population) in types.iter().zip(&mut self.populations) {
                weather_population_frame(t, population, self.wind.as_ref(), &mut self.rng, dt);
            }
        }
        self.time = time;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snow() -> WeatherSystemDefinition {
        let t = WeatherParticleType {
            name: "snow flakes".into(),
            fade_distance: [0.0, 1.0, 3.5, 4.5],
            fade_height: [-500.0, -499.0, 500.0, 600.0],
            particle_count: (4.0, 4.0),
            particle_radius: (0.2, 0.3),
            color_lower: [0.54, 1.0, 1.0, 1.0],
            color_upper: [0.35, 1.0, 1.0, 1.0],
            sequences: vec![(1, false)],
            ..WeatherParticleType::default()
        };
        WeatherSystemDefinition { tag: TagRef::default(), types: vec![t] }
    }

    #[test]
    fn b40_snow_fills_its_box() {
        let pop = weather_still_population(&snow(), 0.0, 1);
        // int(4 × 4.5³) = 364 (3-ce §D.1.10).
        assert_eq!(pop[0].particles.len(), 364);
        assert!(pop[0].particles.iter().all(|p| p.position.iter().all(|&c| (0.0..=4.5).contains(&c))));
        // Out of the height band nothing is made.
        assert!(weather_still_population(&snow(), 700.0, 1)[0].particles.is_empty());
    }

    #[test]
    fn the_pool_caps_the_population() {
        let mut s = snow();
        s.types[0].particle_count = (8.0, 8.0);
        // int(8 × 4.5³) = 729 → 512 (c40).
        assert_eq!(weather_still_population(&s, 0.0, 1)[0].particles.len(), 512);
    }

    #[test]
    fn particles_ahead_fade_and_polyhedra_shelter() {
        let s = snow();
        let pop = weather_still_population(&s, 0.0, 3);
        let sprites = weather_sprites_for_view(&s.types[0], &pop[0], [0.1, 0.1, 0.1], [1.0, 0.0, 0.0], &[], &[]);
        assert!(!sprites.is_empty());
        assert!(sprites.iter().all(|x| x.position[0] - 0.1 > 0.0 && x.position[0] - 0.1 < 4.5 && x.fade > 0.0));
        // A polyhedron around the whole neighbourhood hides everything.
        let shelter = WeatherPolyhedron {
            center: [0.0; 3],
            radius: 1.0,
            planes: vec![[1.0, 0.0, 0.0, -100.0], [-1.0, 0.0, 0.0, -100.0], [0.0, 1.0, 0.0, -100.0], [0.0, -1.0, 0.0, -100.0], [0.0, 0.0, 1.0, -100.0], [0.0, 0.0, -1.0, -100.0]],
        };
        assert!(weather_sprites_for_view(&s.types[0], &pop[0], [0.1, 0.1, 0.1], [1.0, 0.0, 0.0], &[], &[shelter]).is_empty());
    }

    #[test]
    fn a_fog_region_overrides_the_cluster_weather() {
        let regions = [WeatherFogRegion { weather_palette: Some(1), under_water: false }, WeatherFogRegion { weather_palette: None, under_water: true }];
        assert_eq!(weather_palette_index([0.0; 3], CameraFogRegion::None, &regions, Some(0)), (Some(0), false));
        assert_eq!(weather_palette_index([0.0; 3], CameraFogRegion::Region { region: 0 }, &regions, Some(0)), (Some(1), false));
        // No palette in the region: the cluster's, but still under water.
        assert_eq!(weather_palette_index([0.0; 3], CameraFogRegion::Region { region: 1 }, &regions, Some(0)), (Some(0), true));
        // Above the plane the region does not apply.
        let plane = CameraFogRegion::Plane { plane: [0.0, 0.0, 1.0, 0.0], region: Some(0), water_offset: 0.0 };
        assert_eq!(weather_palette_index([0.0, 0.0, 1.0], plane, &regions, Some(0)), (Some(0), false));
        assert_eq!(weather_palette_index([0.0, 0.0, -1.0], plane, &regions, Some(0)), (Some(1), false));
    }
    /// The weather moves on a clock: snow in air falls toward its steady
    /// speed and its particles wrap inside the box; a time already reached
    /// changes nothing, and going back starts again from the still.
    /// Control: no physics and no acceleration leaves only the drift
    /// (0.001 a frame).
    #[test]
    fn weather_falls_and_wraps_on_the_clock() {
        let mut s = snow();
        // Kit snow's physics: density 0.03, air friction 0.8 (§D.1.5).
        let density = 0.03;
        s.types[0].point_physics = Some(WeatherPointPhysics {
            mass_over_radius_cubed: density * MASS_OF_DENSITY,
            air_buoyancy: 1.0 - 2.0 * density / (density + AIR_DENSITY),
            air_friction: 0.8 * 10_000.0,
            ..WeatherPointPhysics::default()
        });
        let still = weather_still_population(&s, 0.0, 1);
        let mut sim = WeatherSimulation::new(still.clone(), None, 7, 60.0);
        sim.advance_to(&s.types, 2.0);
        let moved = &sim.populations[0].particles;
        assert!(moved.iter().all(|p| p.position.iter().all(|&c| (0.0..=4.5).contains(&c))), "wrapped into the box");
        // r = 0.2..0.3 snow falls; steady speed ≈ −2.98 / (2.169 / r) (§D.1.5).
        let falling = moved.iter().filter(|p| p.velocity[2] < -0.1).count();
        assert!(falling == moved.len(), "{falling} of {} falling", moved.len());
        let p = &moved[0];
        // The frame's fixed point: v = g·b·dt·(1 − t) / t, t = k·dt / M.
        let dt = 1.0 / 60.0;
        let b = 1.0 - 2.0 * density / (density + AIR_DENSITY);
        let t = 8000.0 * p.radius * p.radius * dt / ((AIR_DENSITY + density) * MASS_OF_DENSITY * p.radius.powi(3));
        let steady = WEATHER_GRAVITY * b * dt * (1.0 - t) / t;
        assert!((p.velocity[2] - steady).abs() < 0.02, "{} against {steady}", p.velocity[2]);
        assert_ne!(moved, &still[0].particles);
        let again = sim.populations.clone();
        sim.advance_to(&s.types, 2.0);
        assert_eq!(sim.populations, again, "the same time changes nothing");
        sim.advance_to(&s.types, 0.0);
        assert_eq!(sim.populations, still, "back to the start: the still");
        // Control: nothing but the drift.
        let bare = snow();
        let mut drift = WeatherSimulation::new(weather_still_population(&bare, 0.0, 1), None, 7, 60.0);
        drift.advance_to(&bare.types, 1.0);
        let a = &still[0].particles[0];
        let b = &drift.populations[0].particles[0];
        let d = weather_particle_drift(a.slot);
        for k in 0..3 {
            let want = (a.position[k] + 60.0 * 0.001 * d[k]).rem_euclid(4.5);
            assert!((b.position[k] - want).abs() < 1e-3, "axis {k}: {} against {want}", b.position[k]);
        }
        assert_eq!(b.velocity, [0.0; 3], "control: no physics, no velocity");
    }

    /// The wind starts at its lower bound along the palette direction and
    /// carries a particle with it; control: `uses damped wind` scales the
    /// current by `1 − damping`.
    #[test]
    fn the_wind_blows_along_the_palette_direction() {
        let wind = WeatherWindDefinition { velocity: (0.6, 1.0), variation_area: [0.0, 0.0], local_variation_weight: 0.0, local_variation_rate: 1.5, damping: 0.7 };
        let mut state = WeatherWindState::new(3);
        state.tick(&wind, [1.0, 0.0, 0.0], 2.0);
        assert!(state.velocity_variance <= 0.01 && (state.velocity - (0.6 + 0.4 * state.velocity_variance)).abs() < 1e-6);
        let current = state.current(&wind, [1.0, 2.0, 3.0], 0);
        assert!((current[0] - 2.0 * state.velocity).abs() < 1e-5 && current[1].abs() < 1e-5 && current[2].abs() < 1e-5, "{current:?}");
        let damped = state.current(&wind, [1.0, 2.0, 3.0], 2);
        assert!((damped[0] - current[0] * 0.3).abs() < 1e-5, "{damped:?}");
    }
}
