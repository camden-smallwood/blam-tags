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
    pub acceleration: [f32; 3],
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
            left -= n;
            let particles = (0..n)
                .map(|_| {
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
                        acceleration: dir.map(|c| c * magnitude),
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
}
