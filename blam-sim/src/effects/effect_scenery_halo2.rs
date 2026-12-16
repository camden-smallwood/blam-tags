//! What a running effect's particles meet in a level (Ares `effects/effect_scenery`, with Halo 2's media and
//! wind): the level's structure, instances, water, Halo 2's media planes and winds, and its placed objects.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use crate::physics::collisions::LeafLocator as _;
use blam_tags::math::RealPoint3d;
use crate::math::bounds::affine_inverse;
use {crate::camera::flying_camera::FlyingCamera, crate::render::render_view::View};
use crate::math::bounds::normalize;
use crate::math::bounds::transform_point;
use crate::math::bounds::transform_vector;

/// A level's structure and instanced geometry as a set's colliders meet it
/// (FX-AUDIT): `update_particles_collider` (halo3.dll 0x180270AF8) casts
/// each particle's step with `collision_test_vector` under the flags it
/// builds from `collide with structure` (`0x4809`: structure, instanced
/// geometry, front-facing surfaces, ignoring invisible ones), in the world;
/// the set's systems run in its placement's space, so the step is carried
/// out and the hit back.
#[derive(Debug)]
pub struct LevelSurface {
    collision: Arc<crate::physics::collisions::LevelCollision>,
    active: crate::scenario::scenario_constants::BspMask,
    to_world: [f32; 12],
    from_world: [f32; 12],
    /// The cast's surface flags: [`Self::flags`] for Halo 3, front faces
    /// only for Halo CE ([`Self::halo1`]).
    flags: crate::physics::collision_bsp::CollisionTestFlags,
    /// Halo 3's water, for colliders that `collide with media`.
    water: Option<Arc<crate::physics::water_physics::WaterVolumes>>,
    /// Halo 2's media planes, for colliders that `collide with media`.
    h2_media: Option<Arc<H2Media>>,
    /// Halo 2's winds and each cluster's weather palette entry.
    h2_wind: Option<Arc<H2LevelWind>>,
    /// The level's placed objects (`object_collision`), for colliders that
    /// meet objects.
    objects: Option<Arc<dyn crate::physics::collisions::ObjectColliders>>,
    /// Reach's and Halo 4's collision heap of the level view, and this
    /// set's key in it (REACH-FX-AUDIT, `particles::collision_heap`).
    budget: Option<(Arc<crate::effects::particles::collision_heap::CollisionHeap>, u64)>,
    /// Halo 4: the Havok ray layer of a particle step
    /// ([`crate::physics::havok_environment_halo4::LAYER_PARTICLE`]),
    /// so the cast meets the instances' Havok shapes through the level's
    /// group filter; the other games' levels have no filter and are cast
    /// as before.
    havok_layer: Option<u8>,
}

impl LevelSurface {
    /// The same surface scoring its budgeted colliders into `heap`, as set
    /// `field` (Reach, Halo 4).
    pub fn with_budget(self, heap: Arc<crate::effects::particles::collision_heap::CollisionHeap>, field: u64) -> Self {
        Self { budget: Some((heap, field)), ..self }
    }

    pub fn new(collision: Arc<crate::physics::collisions::LevelCollision>, active: crate::scenario::scenario_constants::BspMask, to_world: [f32; 12]) -> Self {
        let havok_layer = collision.havok_filter.is_some().then_some(crate::physics::havok_environment_halo4::LAYER_PARTICLE);
        Self { collision, active, to_world, from_world: affine_inverse(&to_world), flags: Self::flags(), water: None, h2_media: None, h2_wind: None, objects: None, budget: None, havok_layer }
    }

    /// The same surface with the level's water (Halo 3, ODST), which
    /// `first_hit_with` tests for media.
    pub fn with_water(self, water: Arc<crate::physics::water_physics::WaterVolumes>) -> Self {
        Self { water: Some(water), ..self }
    }

    /// Halo CE's `point_physics_update` (MCC tag_test `0x826150`): with
    /// `structure collisions`, `collision_test_vector` takes `0x21`, front
    /// facing surfaces (bit 0) and structure (bit 5) in the HCEX
    /// `_collision_test_*` bits; invisible surfaces are not skipped (bit 3
    /// clear). Water (`water collisions`, media bit 6) is not tested here.
    pub fn halo1(collision: Arc<crate::physics::collisions::LevelCollision>, active: crate::scenario::scenario_constants::BspMask, to_world: [f32; 12]) -> Self {
        use crate::physics::collision_bsp::CollisionTestFlags;
        Self { flags: CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING), ..Self::new(collision, active, to_world) }
    }

    /// The same surface with Halo 2's winds, which `wind` reads.
    pub fn with_h2_wind(self, wind: Arc<H2LevelWind>) -> Self {
        Self { h2_wind: Some(wind), ..self }
    }

    /// The same surface with the level's placed objects, which
    /// `first_hit_meeting` tests for the kinds a collider asks for.
    pub fn with_object_collision(self, objects: Arc<dyn crate::physics::collisions::ObjectColliders>) -> Self {
        Self { objects: Some(objects), ..self }
    }

    /// The same surface with Halo 2's media planes, which `first_hit_with`
    /// tests for media.
    pub fn with_h2_media(self, media: Arc<H2Media>) -> Self {
        Self { h2_media: Some(media), ..self }
    }

    /// Halo 2's particle collider (`sub_53DF20`, halo2_tag_test; H2-FX-AUDIT):
    /// `collision_test_vector` (0x503440) with `0x800000` and the structure
    /// bits, whose surface part `sub_4FEF60` turns into the BSP walk's front
    /// faces alone (bit 23 → 1; back faces, ignore two-sided and ignore
    /// invisible are bits 24 to 26, unset): invisible surfaces are met.
    pub fn halo2(collision: Arc<crate::physics::collisions::LevelCollision>, active: crate::scenario::scenario_constants::BspMask, to_world: [f32; 12]) -> Self {
        Self::halo1(collision, active, to_world)
    }

    /// `0x4809` (`collision_test_flags_build`'s first word) in the BSP
    /// walk's terms: front faces, invisible surfaces skipped. Structure and
    /// instanced geometry are what `LevelCollision::test_vector` tests.
    pub fn flags() -> crate::physics::collision_bsp::CollisionTestFlags {
        use crate::physics::collision_bsp::CollisionTestFlags;
        CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE)
    }
}

impl crate::effects::particles::ParticleSurface for LevelSurface {
    /// The heap's camera carried into the field (REACH-FX-AUDIT).
    fn collision_budget(&self) -> Option<crate::effects::particles::CollisionBudget<'_>> {
        let (heap, field) = self.budget.as_ref()?;
        let world = heap.camera()?;
        let camera = crate::effects::particles::collision_heap::HeapCamera {
            position: transform_point(&self.from_world, world.position),
            forward: normalize(transform_vector(&self.from_world, world.forward)),
            ..world
        };
        Some(crate::effects::particles::CollisionBudget { heap, camera, field: *field })
    }

    /// The structure and media hit ([`Self::first_hit_with`]) and the
    /// nearest placed object of `objects`, whichever comes first along the
    /// step (`collision_test_vector` keeps the smallest fraction).
    fn first_hit_meeting(&self, from: [f32; 3], step: [f32; 3], structure: bool, media: bool, objects: u32) -> Option<(crate::effects::particles::SurfaceHit, bool)> {
        let level = if structure || media { self.first_hit_with(from, step, structure, media) } else { None };
        let kinds = crate::objects::object_placement::ObjectKinds(objects);
        let Some(placed) = self.objects.as_ref().filter(|_| !kinds.is_empty()) else { return level };
        let start = transform_point(&self.to_world, from);
        let along = transform_vector(&self.to_world, step);
        let Some(hit) = placed.test_vector(start, along, kinds) else { return level };
        let object = crate::effects::particles::SurfaceHit {
            point: transform_point(&self.from_world, hit.point),
            normal: normalize(transform_vector(&self.from_world, hit.normal)),
            world_up: hit.normal[2],
        };
        let fraction = |point: [f32; 3]| {
            let d: [f32; 3] = std::array::from_fn(|k| point[k] - from[k]);
            crate::math::real_math::dot(d, d)
        };
        match level {
            Some((l, water)) if fraction(l.point) <= fraction(object.point) => Some((l, water)),
            _ => Some((object, false)),
        }
    }

    /// Halo 2: the wind of the point's cluster's weather palette entry
    /// (`wind_get_velocity` through cluster `+130`), carried into the field.
    fn wind(&self, at: [f32; 3], time: f32) -> [f32; 3] {
        let Some(wind) = &self.h2_wind else { return [0.0; 3] };
        let world = transform_point(&self.to_world, at);
        let Some(c) = self.collision.cluster_at(self.active, RealPoint3d { x: world[0], y: world[1], z: world[2] }) else { return [0.0; 3] };
        let Some(&palette) = wind.clusters.get(&(c.bsp, c.cluster)) else { return [0.0; 3] };
        transform_vector(&self.from_world, wind.wind.at(palette, world, time))
    }

    /// The structure first, then (where it meets none, and the collider
    /// collides with media) the water (`water_physics_test_vector`), all in
    /// the world: the hit and normal carried back.
    fn first_hit_with(&self, from: [f32; 3], step: [f32; 3], structure: bool, media: bool) -> Option<(crate::effects::particles::SurfaceHit, bool)> {
        // Halo 2: the structure and the media planes are one cast, the
        // nearest hit kept (`collision_test_vector` 0x503440 replaces the
        // result when a plane's fraction is smaller).
        if let Some(h2) = self.h2_media.as_ref().filter(|_| media) {
            let start = transform_point(&self.to_world, from);
            let along = transform_vector(&self.to_world, step);
            let solid = if structure { self.first_hit(from, step) } else { None };
            let water = h2.test_vector(&self.collision, self.active, start, along);
            let fraction = |point: [f32; 3]| {
                let d: [f32; 3] = std::array::from_fn(|k| point[k] - from[k]);
                crate::math::real_math::dot(d, d)
            };
            let water = water.map(|(point, normal)| crate::effects::particles::SurfaceHit {
                point: transform_point(&self.from_world, point),
                normal: normalize(transform_vector(&self.from_world, normal)),
                world_up: normal[2],
            });
            return match (solid, water) {
                (Some(s), Some(w)) => Some(if fraction(w.point) < fraction(s.point) { (w, true) } else { (s, false) }),
                (Some(s), None) => Some((s, false)),
                (None, Some(w)) => Some((w, true)),
                (None, None) => None,
            };
        }
        if structure && let Some(hit) = self.first_hit(from, step) {
            return Some((hit, false));
        }
        let water = self.water.as_ref().filter(|_| media)?;
        let hit = water.test_vector(transform_point(&self.to_world, from), transform_vector(&self.to_world, step))?;
        Some((
            crate::effects::particles::SurfaceHit {
                point: transform_point(&self.from_world, hit.point),
                normal: normalize(transform_vector(&self.from_world, hit.normal)),
                world_up: hit.normal[2],
            },
            true,
        ))
    }

    fn first_hit(&self, from: [f32; 3], step: [f32; 3]) -> Option<crate::effects::particles::SurfaceHit> {
        self.first_hit_layer(from, step, self.havok_layer)
    }

    /// H4-FX-2: a ray of its own layer (Halo 4's swarm avoidance, 27).
    fn first_hit_on_layer(&self, from: [f32; 3], step: [f32; 3], layer: u8) -> Option<crate::effects::particles::SurfaceHit> {
        self.first_hit_layer(from, step, Some(layer))
    }
}

impl LevelSurface {
    /// The cast of [`crate::effects::particles::ParticleSurface::first_hit`]
    /// on Havok layer `layer` (none: the structure and instances).
    fn first_hit_layer(&self, from: [f32; 3], step: [f32; 3], layer: Option<u8>) -> Option<crate::effects::particles::SurfaceHit> {
        use blam_tags::math::RealVector3d;
        let start = transform_point(&self.to_world, from);
        let along = transform_vector(&self.to_world, step);
        let hit = self.collision.test_vector_layer(
            self.active,
            RealPoint3d { x: start[0], y: start[1], z: start[2] },
            RealVector3d { i: along[0], j: along[1], k: along[2] },
            self.flags,
            layer,
        )?;
        let normal = [hit.normal.i, hit.normal.j, hit.normal.k];
        Some(crate::effects::particles::SurfaceHit {
            point: transform_point(&self.from_world, [hit.point.x, hit.point.y, hit.point.z]),
            normal: normalize(transform_vector(&self.from_world, normal)),
            world_up: normal[2],
        })
    }
}

/// Halo 2's media (H2-FX-AUDIT): `collision_test_vector` (halo2_tag_test
/// 0x503440, `collisions.cpp` l.865–874) with the media bit takes, for each
/// cluster the ray passes, the cluster's fog plane (its planar fog designator
/// with bit 7 set, `& 0x7F` into the BSP's `fog planes`) where the plane's
/// material is set (`sub_5054F0`: the planar fog's `global material name`
/// found among the globals' materials), and meets it where the ray crosses
/// it: `d = n·p − w` at the start, `s = n·v`, opposite signs and `|s| > |d|`
/// (and `|s| ≥ 1e-4`), at fraction `−d / s`, the normal turned to face the
/// start. The clusters are those of the ray's two ends (a particle's step).
#[derive(Debug, Default)]
pub struct H2Media {
    /// Each media plane, by cluster: `(n, w)` with `n·p = w`.
    pub planes: HashMap<(u8, u16), [f32; 4]>,
}

impl H2Media {
    /// The nearest crossing of the ray from `start` along `along` (the
    /// world), as its point and its normal facing the start.
    pub fn test_vector(&self, collision: &crate::physics::collisions::LevelCollision, active: crate::scenario::scenario_constants::BspMask, start: [f32; 3], along: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
        let point = |p: [f32; 3]| RealPoint3d { x: p[0], y: p[1], z: p[2] };
        let end: [f32; 3] = std::array::from_fn(|k| start[k] + along[k]);
        let mut best: Option<(f32, [f32; 3], [f32; 3])> = None;
        let mut seen = Vec::new();
        for p in [start, end] {
            let Some(c) = collision.cluster_at(active, point(p)) else { continue };
            if seen.contains(&(c.bsp, c.cluster)) {
                continue;
            }
            seen.push((c.bsp, c.cluster));
            let Some(&[a, b, c3, w]) = self.planes.get(&(c.bsp, c.cluster)) else { continue };
            if let Some((t, normal)) = plane_crossing([a, b, c3, w], start, along)
                && best.is_none_or(|(old, ..)| t < old)
            {
                best = Some((t, std::array::from_fn(|k| start[k] + along[k] * t), normal));
            }
        }
        best.map(|(_, point, normal)| (point, normal))
    }
}

/// `collision_test_vector`'s media plane test (module of [`H2Media`]): the
/// fraction along `along` where the ray from `start` crosses the plane
/// `n·p = w`, and the normal turned toward the start.
pub fn plane_crossing([a, b, c, w]: [f32; 4], start: [f32; 3], along: [f32; 3]) -> Option<(f32, [f32; 3])> {
    let d = a * start[0] + b * start[1] + c * start[2] - w;
    let s = a * along[0] + b * along[1] + c * along[2];
    if (d > 0.0) == (s > 0.0) || s.abs() <= d.abs() || s.abs() < 0.0001 {
        return None;
    }
    let normal = if d < 0.0 { [-a, -b, -c] } else { [a, b, c] };
    Some((-d / s, normal))
}

/// Halo 2's media planes of `fog` (the assembly's), those whose planar fog
/// names a global material in `materials` (`media_of(path)`: whether the
/// planar fog tag at `path` names one).
pub fn h2_media_planes(fog: &crate::scenario::scenario_fog_halo2::Halo2FogLevel, mut media_of: impl FnMut(&str) -> bool) -> H2Media {
    let mut planes = HashMap::new();
    let mut known: HashMap<String, bool> = HashMap::new();
    for bsp in &fog.bsps {
        for (cluster, c) in bsp.clusters.iter().enumerate() {
            let designator = c.planar_fog_designator as u8;
            if designator == 0xFF || designator & 0x80 == 0 {
                continue;
            }
            let Some(plane) = bsp.fog_planes.get(usize::from(designator & 0x7F)) else { continue };
            let Some(planar) = usize::try_from(plane.planar_fog).ok().and_then(|i| fog.planar_palette.get(i)).and_then(Option::as_ref) else { continue };
            let path = planar.tag.path.to_ascii_lowercase();
            let is_media = *known.entry(path.clone()).or_insert_with(|| media_of(&path));
            if is_media {
                let p = &plane.plane;
                planes.insert((bsp.index, cluster as u16), [p.i, p.j, p.k, p.d]);
            }
        }
    }
    H2Media { planes }
}

/// A Halo 2 level's winds (H2-FX-AUDIT, `h2::wind`): each weather palette
/// entry's, and the entry each cluster names (`halo2_cluster_weather`).
#[derive(Debug)]
pub struct H2LevelWind {
    pub wind: crate::scenario::wind_halo2::H2Wind,
    pub clusters: HashMap<(u8, u16), usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::game_time::STILL_TIME;
    use crate::math::bounds::translation;
    use crate::objects::object_placement::CreationOptions;
    use crate::scenario::scenario_zone_state::level_load;

    /// H2-FX-AUDIT: a Halo 2 media plane is met where the ray crosses it,
    /// at `−d / s`, its normal facing the start; a cluster's fog plane is
    /// media only when its planar fog names a global material. Controls: a
    /// ray that stays on one side, or ends short of the plane, meets nothing;
    /// a fog plane whose fog names no material is no media.
    #[test]
    fn halo2_media_planes_meet_rays_that_cross_them() {
        use crate::scenario::scenario_fog_halo2::{ClusterFog, FogPlane, Halo2FogBsp, Halo2FogLevel, PlanarFog};
        let water = [0.0, 0.0, 1.0, 2.0];
        let (t, normal) = plane_crossing(water, [0.0, 0.0, 3.0], [0.0, 0.0, -2.0]).expect("crosses from above");
        assert!((t - 0.5).abs() < 1e-6 && normal == [0.0, 0.0, 1.0]);
        let (_, below) = plane_crossing(water, [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]).expect("crosses from below");
        assert_eq!(below, [0.0, 0.0, -1.0], "the normal faces the start");
        assert!(plane_crossing(water, [0.0, 0.0, 3.0], [0.0, 0.0, -0.5]).is_none(), "control: ends short");
        assert!(plane_crossing(water, [0.0, 0.0, 3.0], [1.0, 0.0, 0.0]).is_none(), "control: stays above");
        let tag = |path: &str| PlanarFog { tag: crate::tag_files::TagRef { group: "planar_fog".to_owned(), path: path.to_owned() }, ..PlanarFog::default() };
        let level = Halo2FogLevel {
            planar_palette: vec![Some(tag("fog\\pool")), Some(tag("fog\\mist"))],
            bsps: vec![Halo2FogBsp {
                index: 0,
                clusters: vec![
                    ClusterFog { planar_fog_designator: 0x80u8 as i8, ..ClusterFog::default() },
                    ClusterFog { planar_fog_designator: 0x81u8 as i8, ..ClusterFog::default() },
                    ClusterFog { planar_fog_designator: 0, ..ClusterFog::default() },
                ],
                fog_planes: vec![
                    FogPlane { planar_fog: 0, plane: blam_tags::math::RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 2.0 } },
                    FogPlane { planar_fog: 1, plane: blam_tags::math::RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: 5.0 } },
                ],
                ..Halo2FogBsp::default()
            }],
            ..Halo2FogLevel::default()
        };
        let media = h2_media_planes(&level, |path| path == "fog\\pool");
        assert_eq!(media.planes.get(&(0, 0)), Some(&[0.0, 0.0, 1.0, 2.0]));
        assert!(!media.planes.contains_key(&(0, 1)), "control: a fog naming no material");
        assert!(!media.planes.contains_key(&(0, 2)), "control: a cluster's palette fog, not a plane");
    }
}
