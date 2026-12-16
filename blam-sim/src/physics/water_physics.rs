//! Water as the simulation meets it: the structure designs' water volumes
//! (`physics/water instances`), what a point, a step or a sphere finds in
//! them (`water_physics_test_vector`, `water_physics_test_sphere`; Ares
//! `physics/water_physics.cpp`), the underwater settings, and the game tick
//! the water's ripples count in.

use blam_tags::TagStruct;

use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::BackendTags;

fn point(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let p = s.read_point3d(name);
    [p.x, p.y, p.z]
}

/// `k_default_underwater_murkiness`, `k_default_underwater_fog_color`.
pub const DEFAULT_UNDERWATER_MURKINESS: f32 = 0.8;
pub const DEFAULT_UNDERWATER_FOG_COLOR: [f32; 3] = [0.1, 0.2, 0.12];

/// One `structure_design` water instance: its group's name and its planes
/// (`physics/water instances block[]`), and its debug triangles' corners.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterVolume {
    pub bsp: BspIndex,
    /// `water groups block[group]/name`.
    pub group: Option<String>,
    /// `water planes block[]/plane`: `(i, j, k, d)`, outward.
    pub planes: Vec<[f32; 4]>,
    pub debug_points: Vec<[f32; 3]>,
    /// `water_velocity_from_instance` (Ares `water_physics.cpp:1223`):
    /// `direction · (angle · 2/π · 3 + 0.5)`
    /// (`water_physics_velocity_maximum`, `_minimum`).
    pub velocity: [f32; 3],
    /// Reach: the instance's own `fog color` and `fog murkiness`, which
    /// `scenario_position_underwater` (the 360's 0x82D195D8) returns for a
    /// point in it (REACH-FX-AUDIT); Halo 3 takes the skya's by group name.
    pub fog: Option<([f32; 3], f32)>,
}

/// `water_physics_velocity_minimum`, `water_physics_velocity_maximum`.
const WATER_VELOCITY_MINIMUM: f32 = 0.5;
const WATER_VELOCITY_MAXIMUM: f32 = 3.0;
/// `k_maximum_surface_distance`.
const MAXIMUM_SURFACE_DISTANCE: f32 = 2.0;

/// `water_velocity_from_instance` for an instance's `angle` and `direction`.
pub fn water_velocity(angle: f32, direction: [f32; 3]) -> [f32; 3] {
    let magnitude = angle * (2.0 / std::f32::consts::PI) * WATER_VELOCITY_MAXIMUM + WATER_VELOCITY_MINIMUM;
    direction.map(|d| magnitude * d)
}

/// What `water_physics_test_vector` found ([`WaterVolumes::test_vector`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterVectorHit {
    /// The [`WaterVolumes::instances`] index.
    pub volume: usize,
    /// How far along the vector the surface is.
    pub t: f32,
    /// The plane crossed (its outward normal).
    pub normal: [f32; 3],
    pub point: [f32; 3],
}

/// What `water_physics_test_sphere` found: how far up the surface is, and
/// the instance's flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaterSphereHit {
    /// The [`WaterVolumes::instances`] index.
    pub volume: usize,
    /// `surface_distance`: from the sphere's centre straight up to the
    /// surface, less the radius.
    pub surface_distance: f32,
    pub water_velocity: [f32; 3],
}

/// One skya `underwater settings` element.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UnderwaterSetting {
    pub name: String,
    pub murkiness: f32,
    pub fog_color: [f32; 3],
}

/// What `update_water_part_list` found for a camera under water.
#[derive(Debug, Clone, PartialEq)]
pub struct Underwater {
    /// The [`WaterVolumes::instances`] index.
    pub volume: usize,
    pub group: Option<String>,
    pub murkiness: f32,
    pub fog_color: [f32; 3],
}

/// The active BSPs' water volumes and the scenario skya's underwater
/// settings.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterVolumes {
    /// Every active BSP's instances, BSP by BSP.
    pub instances: Vec<WaterVolume>,
    pub settings: Vec<UnderwaterSetting>,
    pub warnings: Vec<String>,
    /// Reach: what `c_water_renderer::setup_for_frame` (the 360's 0x8277E4B8)
    /// multiplies the frame's murkiness by, under water or not (1.442695,
    /// log2 e); none for Halo 3 (REACH-FX-AUDIT).
    pub murkiness_scale: Option<f32>,
}

impl WaterVolumes {
    /// The instance `p` is in: `water_physics_test_sphere(true, p, 0)`
    /// (Ares `physics/water_physics.cpp:973-1074`). A point is in an
    /// instance when no plane has it in front (`distance > radius`) and the
    /// instance has an upward plane (`n.k > 0.001`); a point's `t` is 1, so
    /// the first instance found wins. The engine finds candidates through
    /// the water MOPP; this tests every instance, BSP by BSP, in block
    /// order, which differs only where instances overlap.
    pub fn test_point(&self, p: [f32; 3]) -> Option<usize> {
        self.instances.iter().position(|volume| {
            // `hit_this_instance`: set by an upward plane, cleared (and the
            // walk ended) by a plane with the point in front.
            let mut hit = false;
            for plane in &volume.planes {
                let distance = plane[0] * p[0] + plane[1] * p[1] + plane[2] * p[2] - plane[3];
                if distance > 0.0 {
                    hit = false;
                    break;
                }
                if plane[2] > 0.001 {
                    hit = true;
                }
            }
            hit
        })
    }

    /// `water_physics_test_sphere(true, origin, radius)` (Ares
    /// `physics/water_physics.cpp:973-1114`, halo3.dll 0x18016B038) with a
    /// radius, the test `event_generate_part`'s ripples make: an instance
    /// holds the sphere when no plane has its centre further in front than
    /// `radius` and one faces up; each upward plane's `t` (`0.5 · (1 +
    /// up-distance / radius)`, clamped, 1 under a radius of 0.001) and the
    /// nearest surface straight up within 2 units (`k_maximum_surface_distance`;
    /// none found: 0) decide, and the instance with the deepest `t` wins
    /// (the first on a tie). Candidates are every instance, BSP by BSP, in
    /// block order, where the engine walks the water MOPP's.
    pub fn test_sphere(&self, origin: [f32; 3], radius: f32) -> Option<WaterSphereHit> {
        let mut best: Option<(f32, WaterSphereHit)> = None;
        for (index, volume) in self.instances.iter().enumerate() {
            let mut hit = false;
            let mut best_t = 1.0f32;
            let mut found_plane = false;
            let mut surface = MAXIMUM_SURFACE_DISTANCE;
            let mut found_surface = false;
            for plane in &volume.planes {
                let distance = plane[0] * origin[0] + plane[1] * origin[1] + plane[2] * origin[2] - plane[3];
                if distance > radius {
                    hit = false;
                    break;
                }
                if plane[2] > 0.001 {
                    // `vector_intersect_plane3d(origin, up, plane)`.
                    let surface_t = -distance / plane[2];
                    let t = if radius <= 0.001 { 1.0 } else { (0.5 * (1.0 + surface_t / radius)).clamp(0.0, 1.0) };
                    if t <= best_t {
                        best_t = t;
                        found_plane = true;
                    }
                    hit = true;
                    if surface_t >= 0.0 && surface_t < surface {
                        surface = surface_t;
                        found_surface = true;
                    }
                }
            }
            if !found_surface {
                surface = 0.0;
            }
            if hit && found_plane && best.as_ref().is_none_or(|(t, _)| best_t > *t) {
                best = Some((best_t, WaterSphereHit { volume: index, surface_distance: surface - radius, water_velocity: volume.velocity }));
            }
        }
        best.map(|(_, hit)| hit)
    }

    /// `water_physics_test_vector` (Ares `physics/water_physics.cpp:407`,
    /// halo3.dll `sub_18016B608`): the first water surface the segment from
    /// `position` along `vector` (whole) crosses into an instance. Per
    /// instance, each plane the start is in front of (`distance > −0.001`)
    /// moves the entry to its crossing (`t`) when later, and one met only
    /// backwards (`t ≤ 0`) leaves the instance; each plane it is behind
    /// keeps the earliest crossing out. A start behind every plane is
    /// inside the water: the test stops with no hit. An entry within the
    /// segment (`t ≤ 1`), before the best so far, and before the first way
    /// out wins. Candidates are every instance, BSP by BSP, in block order,
    /// where the engine walks the water MOPP's hits along the ray.
    pub fn test_vector(&self, position: [f32; 3], vector: [f32; 3]) -> Option<WaterVectorHit> {
        let mut best: Option<WaterVectorHit> = None;
        for (index, volume) in self.instances.iter().enumerate() {
            let mut behind = 0;
            let mut hit_instance = false;
            let mut entry = 0.0f32;
            let mut leave = 1.0f32;
            let mut normal = [0.0; 3];
            for plane in &volume.planes {
                let n = [plane[0], plane[1], plane[2]];
                let distance = n[0] * position[0] + n[1] * position[1] + n[2] * position[2] - plane[3];
                let along = n[0] * vector[0] + n[1] * vector[1] + n[2] * vector[2];
                // `vector_intersect_plane3d`: 0 for a ray along the plane.
                let t = if along != 0.0 { -distance / along } else { 0.0 };
                if distance > -0.001 {
                    if t > entry {
                        entry = t;
                        normal = n;
                        hit_instance = true;
                    } else if t <= 0.0 {
                        hit_instance = false;
                        break;
                    }
                } else {
                    if t > 0.0 && t < leave {
                        leave = t;
                    }
                    behind += 1;
                }
            }
            if behind == volume.planes.len() {
                return None;
            }
            if hit_instance && entry <= 1.0 && best.is_none_or(|b| entry < b.t) && leave >= entry {
                let point = std::array::from_fn(|k| position[k] + vector[k] * entry);
                best = Some(WaterVectorHit { volume: index, t: entry, normal, point });
            }
        }
        best
    }

    /// `scenario_position_underwater(p)` and the settings
    /// `update_water_part_list` takes for it (Ares `render_water.cpp:615-639`):
    /// the skya element whose `Name` is the instance's group name, else the
    /// defaults.
    pub fn underwater(&self, p: [f32; 3]) -> Option<Underwater> {
        let volume = self.test_point(p)?;
        let group = self.instances[volume].group.clone();
        let setting = group.as_deref().and_then(|name| self.settings.iter().find(|s| s.name == name));
        let (fog_color, murkiness) = match self.instances[volume].fog {
            Some(fog) => fog,
            None => (setting.map_or(DEFAULT_UNDERWATER_FOG_COLOR, |s| s.fog_color), setting.map_or(DEFAULT_UNDERWATER_MURKINESS, |s| s.murkiness)),
        };
        Some(Underwater { volume, group, murkiness: murkiness * self.murkiness_scale.unwrap_or(1.0), fog_color })
    }
}

fn read_design(root: &TagStruct<'_>, bsp: BspIndex, out: &mut Vec<WaterVolume>) {
    let groups: Vec<Option<String>> = root
        .field_path("physics/water groups block")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|g| g.read_string_id("name")).collect())
        .unwrap_or_default();
    let Some(instances) = root.field_path("physics/water instances block").and_then(|f| f.as_block()) else { return };
    for instance in instances.iter() {
        let group = usize::try_from(instance.read_block_index("group")).ok().and_then(|g| groups.get(g).cloned().flatten());
        let planes = instance
            .field("water planes block")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|e| {
                        let p = e.read_plane3d("plane");
                        [p.i, p.j, p.k, p.d]
                    })
                    .collect()
            })
            .unwrap_or_default();
        let debug_points = instance
            .field("water debug triangles block")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().flat_map(|t| ["point0", "point1", "point2"].map(|n| point(&t, n))).collect())
            .unwrap_or_default();
        let direction = instance.read_vec3("direction");
        let velocity = water_velocity(instance.read_real("angle").unwrap_or(0.0), [direction.i, direction.j, direction.k]);
        out.push(WaterVolume { bsp, group, planes, debug_points, velocity, fog: None });
    }
}

fn read_underwater_settings(root: &TagStruct<'_>) -> Vec<UnderwaterSetting> {
    root.field("underwater settings")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .filter_map(|e| {
                    let name = e.read_string_id("Name")?;
                    let c = e.read_rgb("Fog Color");
                    Some(UnderwaterSetting {
                        name,
                        murkiness: e.read_real("Murkiness").unwrap_or(DEFAULT_UNDERWATER_MURKINESS),
                        fog_color: [c.red, c.green, c.blue],
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The water volumes of `scenario`'s BSPs (`bsps`, or every one): each
/// `structure bsps[]/structure design`'s `physics` water groups and
/// instances, and the `atmospheric` skya's `underwater settings`.
pub fn water_volumes_read(p: &BackendTags, scenario: &str, bsps: Option<&[BspIndex]>) -> WaterVolumes {
    let mut out = WaterVolumes::default();
    let tag = match p.read_tag("scenario", scenario) {
        Ok(tag) => tag,
        Err(error) => {
            out.warnings.push(format!("water volumes: {scenario} did not read: {error:?}"));
            return out;
        }
    };
    let root = tag.root();
    let designs: Vec<(BspIndex, String)> = root
        .field("structure bsps")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .enumerate()
                .filter_map(|(i, e)| {
                    let index = BspIndex::try_from(i).ok()?;
                    if bsps.is_some_and(|active| !active.contains(&index)) {
                        return None;
                    }
                    Some((index, e.read_tag_ref_path("structure design")?))
                })
                .collect()
        })
        .unwrap_or_default();
    let atmosphere = root.read_tag_ref_path("atmospheric");
    for (bsp, path) in designs {
        match p.read_tag("structure_design", &path) {
            Ok(design) => read_design(&design.root(), bsp, &mut out.instances),
            Err(error) => out.warnings.push(format!("water volumes: {path} did not read: {error:?}")),
        }
    }
    if let Some(path) = atmosphere {
        match p.read_tag("sky_atm_parameters", &path) {
            Ok(skya) => out.settings = read_underwater_settings(&skya.root()),
            Err(error) => out.warnings.push(format!("water volumes: {path} did not read: {error:?}")),
        }
    }
    out
}

/// [`water_volumes_read`] for `level`'s active BSPs.
pub fn water_volumes_load(p: &BackendTags, level: &Level) -> WaterVolumes {
    let active: Vec<BspIndex> = level.bsps.iter().map(|b| b.index).collect();
    water_volumes_read(p, &level.scenario.path, Some(active.as_slice()))
}

/// `game_tick_rate()` of MCC's Halo 3, ODST and Reach: game options take
/// `(int)(get_vblank_rate() + 0.5) / 1`, and `get_vblank_rate` returns
/// 60.0 (halo3_sapien `0x1404251F0` / `0x1403BEDB0` / `0x1407DE430`; ODST
/// sapien `0x14040BE40` / `0x140867630`; Reach Sapien `0x1404BFAA0` /
/// `0x14040BA70` / `0x140B042E0`); `game_time_initialize` makes
/// `tick_length = 1 / rate`.
pub const GAME_TICK_RATE: f32 = 60.0;

/// Game ticks ([`GAME_TICK_RATE`] a second) at scene time `seconds`: what
/// `game_time_get()` counts, which `is_active_ripple_exist` measures its
/// 300 ticks in (halo3.dll `0x1802818CC`: `ticks − last add < 300`;
/// Reach Sapien `0x140B559D0`: `≤ 300`), so the window is 5 s. It was
/// counted at 30 a second, which held the water interacting 10 s.
pub fn game_ticks(seconds: f32) -> i64 {
    (seconds * GAME_TICK_RATE).floor() as i64
}

#[cfg(any(test, feature = "test-support"))]
/// For tests: an axis-aligned box of half-side `half` about `center`, its top an
/// upward plane, as a water instance of group `group`.
pub fn test_box_volume(center: [f32; 3], half: f32, group: Option<&str>) -> WaterVolume {
    let [x, y, z] = center;
    WaterVolume {
        bsp: 0,
        group: group.map(str::to_owned),
        planes: vec![
            [1.0, 0.0, 0.0, x + half],
            [-1.0, 0.0, 0.0, -(x - half)],
            [0.0, 1.0, 0.0, y + half],
            [0.0, -1.0, 0.0, -(y - half)],
            [0.0, 0.0, 1.0, z + half],
            [0.0, 0.0, -1.0, -(z - half)],
        ],
        debug_points: Vec::new(),
        velocity: [0.0; 3],
        fog: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// FX-AUDIT G.2 (`collide with media`): `water_physics_test_vector`
    /// meets a box of water (top at z = 0) where a step from above crosses
    /// its top, half way, the top's normal up; a step from inside it finds
    /// nothing (the test stops inside water), nor one going up from above
    /// (control: the same step reversed), nor one stopping short.
    #[test]
    fn a_step_into_the_water_meets_its_surface() {
        let pool = WaterVolumes {
            instances: vec![WaterVolume {
                planes: vec![[1.0, 0.0, 0.0, 10.0], [-1.0, 0.0, 0.0, 10.0], [0.0, 1.0, 0.0, 10.0], [0.0, -1.0, 0.0, 10.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, -1.0, 5.0]],
                ..WaterVolume::default()
            }],
            ..WaterVolumes::default()
        };
        let hit = pool.test_vector([1.0, 2.0, 1.0], [0.0, 0.0, -2.0]).expect("the step crosses the top");
        assert_eq!((hit.t, hit.normal, hit.point), (0.5, [0.0, 0.0, 1.0], [1.0, 2.0, 0.0]));
        assert_eq!(pool.test_vector([1.0, 2.0, -1.0], [0.0, 0.0, -2.0]), None, "inside the water");
        assert_eq!(pool.test_vector([1.0, 2.0, 1.0], [0.0, 0.0, 2.0]), None, "control: going up");
        assert_eq!(pool.test_vector([1.0, 2.0, 1.0], [0.0, 0.0, -0.5]), None, "control: stopping short");
        assert_eq!(pool.test_vector([20.0, 2.0, 1.0], [0.0, 0.0, -2.0]), None, "control: beside the pool");
    }

    /// `water_physics_test_sphere` for a point: inside every plane of an
    /// instance with an upward plane; the first instance wins where two
    /// overlap; an instance without an upward plane never holds a point;
    /// the settings follow the group's name, else the defaults. The
    /// controls: points above, beside and below disagree.
    #[test]
    fn water_volumes_test_points_as_water_physics_does() {
        let mut sides_only = test_box_volume([0.0, 0.0, 0.0], 50.0, None);
        sides_only.planes.retain(|p| p[2] <= 0.001);
        let volumes = WaterVolumes {
            instances: vec![sides_only, test_box_volume([0.0, 0.0, 0.0], 5.0, Some("pool")), test_box_volume([2.0, 0.0, 0.0], 5.0, Some("other"))],
            settings: vec![UnderwaterSetting { name: "pool".to_owned(), murkiness: 1.0, fog_color: [0.5, 0.25, 0.125] }],
            warnings: Vec::new(),
            murkiness_scale: None,
        };
        assert_eq!(volumes.test_point([0.0, 0.0, 0.0]), Some(1), "the first holding instance wins; the open one holds nothing");
        assert_eq!(volumes.test_point([6.0, 0.0, 0.0]), Some(2));
        assert_eq!(volumes.test_point([0.0, 0.0, 5.5]), None, "above the surface");
        assert_eq!(volumes.test_point([0.0, 6.0, 0.0]), None, "beside");
        assert_eq!(volumes.test_point([0.0, 0.0, -5.5]), None, "below");
        assert_eq!(volumes.test_point([0.0, 0.0, 5.0]), Some(1), "on the surface (distance 0 is not in front)");
        let pool = volumes.underwater([0.0, 0.0, 0.0]).unwrap();
        assert_eq!((pool.group.as_deref(), pool.murkiness, pool.fog_color), (Some("pool"), 1.0, [0.5, 0.25, 0.125]));
        let other = volumes.underwater([6.0, 0.0, 0.0]).unwrap();
        assert_eq!((other.murkiness, other.fog_color), (DEFAULT_UNDERWATER_MURKINESS, DEFAULT_UNDERWATER_FOG_COLOR));
    }
}
