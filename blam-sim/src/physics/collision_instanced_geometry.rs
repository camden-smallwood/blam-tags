//! Rays against instanced geometry: each instance's definition collision
//! through its transform (Ares `physics/collision_instanced_geometry.cpp`).
//! Halo 2, Halo 3, ODST and Reach (Halo 4's and Halo 2 Anniversary's
//! instances collide through the BSP's Havok data: [`InstancedGeometry::havok`],
//! read by [`crate::physics::havok_environment_halo4`]).
//!
//! The game finds the instances a ray may hit through each cluster's Havok
//! MOPP and then tests each one in its own space
//! (`collision_instanced_geometry_cluster_test_vector` →
//! `instanced_geometry_test_vector_internal`, Ares `0x1805384F0`,
//! `0x180538710`). The MOPP is only a broad phase, so here every instance
//! whose bounding sphere the segment reaches is tested, which finds the same
//! hits without Havok. Reach's broad phase is the BSP's super-node tree and
//! a per-(cluster, super node) instance list (Reach Sapien `0x14078E620`,
//! hash `0x140769EC0`); this one is a [`BoxBvh`] over the boxes of the
//! instances' spheres, which only narrows which instances are tried: the
//! candidates go through the same ordered loop as a scan of every instance,
//! so the hit is the same bit for bit
//! ([`InstancedGeometry::test_vector_scan`] is that scan, for the identity
//! tests).

use std::cell::RefCell;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::Aabb;
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};
use blam_tags::{Column, Reads, TagStruct, Want};

use crate::physics::box_bvh::BoxBvh;
use crate::physics::collision_bsp::{BspHit, CollisionBspModel, CollisionError, CollisionTestFlags, columns};
use crate::physics::havok_environment_halo4::{BVH_BYTES, HavokEnvironment, HavokEnvironmentError};

/// One placed instance, ready to test.
#[derive(Debug, Clone, Copy)]
pub struct InstanceCollision {
    /// The instance's index in the BSP's `instanced geometry instances`.
    pub instance: u16,
    /// Its definition's index in `instanced geometries definitions`.
    pub definition: u16,
    pub transform: RealMatrix4x3,
    /// A world sphere holding the instance's collision: its definition's
    /// collision vertices' bounding sphere through the transform (negative
    /// radius: no `collision info`).
    pub center: [f32; 3],
    pub radius: f32,
    /// The same for its definition's `render bsp` (negative radius: none).
    pub render_center: [f32; 3],
    pub render_radius: f32,
}

/// A BSP's instanced geometry: its definitions' collision and its
/// instances. Cheap to clone.
#[derive(Debug, Clone, Default)]
pub struct InstancedGeometry {
    /// Ascending by [`InstanceCollision::instance`].
    pub instances: Arc<[InstanceCollision]>,
    /// Per definition: its collision, or `None` when it has none (or it
    /// could not be read).
    pub definitions: Arc<[Option<CollisionBspModel>]>,
    /// Per definition: its `render bsp[0]`, which a test with
    /// [`CollisionTestFlags::RENDER_ONLY_BSPS`] takes instead when present.
    pub render_definitions: Arc<[Option<CollisionBspModel>]>,
    /// Instances left out because they are flagged `render only`.
    pub render_only: usize,
    /// Definitions whose collision could not be read, and why.
    pub unreadable: Vec<(u16, CollisionError)>,
    /// Halo 4 and Halo 2 Anniversary: the instances' Havok shapes (empty for
    /// the other games).
    pub havok: HavokEnvironment,
    /// Why some of the Havok shapes could not be read.
    pub havok_error: Option<HavokEnvironmentError>,
    /// The broad phase over `instances`, as [`instance_bvh`] builds it.
    /// Without one [`InstancedGeometry::test_vector`] scans them all.
    pub bvh: Option<Arc<BoxBvh>>,
}

/// What a ray reads of an instance.
struct InstanceFields;
impl Reads for InstanceFields {
    const FIELDS: &'static [Want] = &[
        Want::options("flags", &["render only"]),
        Want::new("instance definition"),
        Want::new("scale"),
        Want::new("forward"),
        Want::new("left"),
        Want::new("up"),
        Want::new("position"),
    ];
}

/// A hit on an instance, in world space.
#[derive(Debug, Clone, Copy)]
pub struct InstanceHit {
    pub instance: u16,
    /// The hit in the definition's space (`t` is the same in both).
    pub local: BspHit,
    pub point: RealPoint3d,
    pub normal: RealVector3d,
}

impl InstancedGeometry {
    /// The heap bytes, for the budget of the BSP's form.
    pub(super) fn heap_bytes(&self) -> usize {
        let definitions = self.definitions.iter().chain(self.render_definitions.iter());
        self.instances.len() * (std::mem::size_of::<InstanceCollision>() + BVH_BYTES)
            + definitions.map(|d| std::mem::size_of::<Option<CollisionBspModel>>() + d.as_ref().map_or(0, CollisionBspModel::heap_bytes)).sum::<usize>()
            + self.havok.heap_bytes()
    }

    /// A structure BSP's instances and their definitions' collision. Halo CE
    /// has none.
    pub fn from_structure_bsp(root: TagStruct<'_>, game: GameId) -> InstancedGeometry {
        let definitions = match game {
            GameId::Halo2 => root.field_path("instanced geometries definitions"),
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => {
                root.field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
            }
            // Halo 4 and Halo 2 Anniversary instance definitions hold no
            // collision BSP.
            GameId::Halo4 | GameId::Halo2Amp => {
                let (havok, havok_error) = HavokEnvironment::from_structure_bsp(root);
                return InstancedGeometry { havok, havok_error, ..InstancedGeometry::default() };
            }
            GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        }
        .and_then(|f| f.as_block());
        let Some(rows) = definitions else {
            return InstancedGeometry::default();
        };
        let mut unreadable = Vec::new();
        let mut definitions = Vec::with_capacity(rows.len());
        let mut render_definitions = Vec::with_capacity(rows.len());
        let mut spheres = Vec::with_capacity(rows.len());
        let mut render_spheres = Vec::with_capacity(rows.len());
        for (i, def) in rows.iter().enumerate() {
            match CollisionBspModel::from_instance_render_bsp(def, game) {
                Ok(Some(model)) if !model.surfaces.is_empty() => {
                    render_spheres.push(bounding_sphere(&model.vertices));
                    render_definitions.push(Some(model));
                }
                Ok(_) => {
                    render_spheres.push(([0.0; 3], -1.0));
                    render_definitions.push(None);
                }
                Err(e) => {
                    render_spheres.push(([0.0; 3], -1.0));
                    unreadable.push((i as u16, e));
                    render_definitions.push(None);
                }
            }
            match CollisionBspModel::from_instance_definition(def, game) {
                Ok(model) if !model.surfaces.is_empty() => {
                    spheres.push(bounding_sphere(&model.vertices));
                    definitions.push(Some(model));
                }
                Ok(_) => {
                    spheres.push(([0.0; 3], -1.0));
                    definitions.push(None);
                }
                Err(e) => {
                    spheres.push(([0.0; 3], -1.0));
                    unreadable.push((i as u16, e));
                    definitions.push(None);
                }
            }
        }
        let mut out = InstancedGeometry {
            definitions: definitions.into(),
            render_definitions: render_definitions.into(),
            unreadable,
            ..InstancedGeometry::default()
        };
        let Some(rows) = root.field_path("instanced geometry instances").and_then(|f| f.as_block()) else {
            return out;
        };
        let [flags, definition, scale, forward, left, up, position] = columns::<InstanceFields, 7>(&rows);
        let Some(definition) = definition else {
            return out;
        };
        let mut instances = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            if flags.is_some_and(|f| f.bits(i) & 1 != 0) {
                out.render_only += 1;
                continue;
            }
            let Ok(definition) = u16::try_from(definition.int(i)) else {
                continue;
            };
            let (Some(&(center, radius)), Some(&(render_center, render_radius))) = (spheres.get(definition as usize), render_spheres.get(definition as usize)) else {
                continue;
            };
            if radius < 0.0 && render_radius < 0.0 {
                continue;
            }
            let vector = |column: Option<Column<'_>>| {
                let v = column.map_or([0.0; 3], |c| c.reals::<3>(i));
                RealVector3d { i: v[0], j: v[1], k: v[2] }
            };
            let [x, y, z] = position.map_or([0.0; 3], |c| c.reals(i));
            let transform = RealMatrix4x3 {
                scale: scale.map_or(1.0, |c| c.real(i)),
                forward: vector(forward),
                left: vector(left),
                up: vector(up),
                position: RealPoint3d { x, y, z },
            };
            let world = |c: [f32; 3], r: f32| if r < 0.0 { (c, r) } else { (to_world(&transform, c), r * transform.scale.abs()) };
            let (center, radius) = world(center, radius);
            let (render_center, render_radius) = world(render_center, render_radius);
            instances.push(InstanceCollision { instance: i as u16, definition, transform, center, radius, render_center, render_radius });
        }
        out.bvh = Some(Arc::new(instance_bvh(&instances)));
        out.instances = instances.into();
        out
    }

    /// The nearest hit on any instance along `v` from `p`, nearer than
    /// `max_t`: the instances the [`BoxBvh`] says the segment may reach, in
    /// index order, through `Self::test_instances` (the same result as
    /// [`Self::test_vector_scan`]).
    pub fn test_vector(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<InstanceHit> {
        if self.instances.is_empty() {
            return None;
        }
        let Some(bvh) = &self.bvh else {
            return self.test_vector_scan(p, v, max_t, f);
        };
        thread_local! {
            static CANDIDATES: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
        }
        CANDIDATES.with_borrow_mut(|c| {
            // The loop's sphere test reaches at most `min(max_t, 1)` (its
            // limit only shrinks as hits are found).
            // `min`/`max` (not `clamp`): a NaN limit reads as 1, as `f32::min`
            // does in the loop.
            #[allow(clippy::manual_clamp)]
            let t1 = max_t.min(1.0).max(0.0);
            bvh.segment([p.x, p.y, p.z], [v.i * t1, v.j * t1, v.k * t1], 0.0, c);
            self.test_instances(c.iter().filter_map(|&i| self.instances.get(i as usize)), p, v, max_t, f)
        })
    }

    /// [`Self::test_vector`] over every instance, without the broad phase.
    pub fn test_vector_scan(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<InstanceHit> {
        self.test_instances(self.instances.iter(), p, v, max_t, f)
    }

    /// The nearest hit among `instances`, taken in the order given: each
    /// whose sphere the segment reaches up to the nearest hit so far is
    /// tested in its own space.
    fn test_instances<'a>(&self, instances: impl Iterator<Item = &'a InstanceCollision>, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<InstanceHit> {
        let mut best: Option<InstanceHit> = None;
        let mut best_t = max_t;
        let pw = [p.x, p.y, p.z];
        let vw = [v.i, v.j, v.k];
        for inst in instances {
            if f.skip_instances_without_collision() && self.definitions.get(inst.definition as usize).is_none_or(Option::is_none) {
                continue;
            }
            // A render-only test takes the definition's `render bsp[0]` when
            // it has one (`instanced_geometry_test_vector_internal`, Ares
            // `collisions.cpp:658`, halo3.dll `geometry_test_vector`
            // `0x1802289E4` sets the bit).
            let render = f.render_only_bsps()
                .then(|| self.render_definitions.get(inst.definition as usize).and_then(Option::as_ref))
                .flatten();
            let (model, center, radius) = match render {
                Some(m) => (Some(m), inst.render_center, inst.render_radius),
                None => (self.definitions.get(inst.definition as usize).and_then(Option::as_ref), inst.center, inst.radius),
            };
            let Some(model) = model else { continue };
            if radius < 0.0 || !segment_reaches_sphere(pw, vw, best_t.min(1.0), center, radius) {
                continue;
            }
            let (lp, lv) = to_local(&inst.transform, pw, vw);
            if let Some(hit) = model.test_vector(lp, lv, best_t, f) {
                let n = model.hit_normal(&hit);
                let t = &inst.transform;
                let normal = RealVector3d {
                    i: t.forward.i * n.i + t.left.i * n.j + t.up.i * n.k,
                    j: t.forward.j * n.i + t.left.j * n.j + t.up.j * n.k,
                    k: t.forward.k * n.i + t.left.k * n.j + t.up.k * n.k,
                };
                best_t = hit.t;
                best = Some(InstanceHit {
                    instance: inst.instance,
                    local: hit,
                    point: RealPoint3d { x: pw[0] + vw[0] * hit.t, y: pw[1] + vw[1] * hit.t, z: pw[2] + vw[2] * hit.t },
                    normal,
                });
            }
        }
        best
    }
}

// ---------------------------------------------------------------- broad phase

/// The broad phase over `instances`: each box holds both of an instance's
/// spheres (collision and render bsp), padded well past rounding, so it can
/// only return more instances than the exact sphere test in
/// [`InstancedGeometry::test_vector`] accepts, never fewer.
pub fn instance_bvh(instances: &[InstanceCollision]) -> BoxBvh {
    let boxes: Vec<Aabb> = instances.iter().map(instance_box).collect();
    BoxBvh::build(&boxes)
}

/// An instance's box: both of its spheres (those it has), padded by `0.01 +
/// 1e-5·(|centre| + r)` for rounding in the exact test.
fn instance_box(inst: &InstanceCollision) -> Aabb {
    let mut out = Aabb::EMPTY;
    for (c, r) in [(inst.center, inst.radius), (inst.render_center, inst.render_radius)] {
        if r < 0.0 {
            continue;
        }
        let reach = r + 0.01 + 1e-5 * (c[0].abs().max(c[1].abs()).max(c[2].abs()) + r);
        out = out.union(Aabb { min: c.map(|x| x - reach), max: c.map(|x| x + reach) });
    }
    // An instance without a sphere is not kept by the reader.
    if out.is_empty() { Aabb { min: [0.0; 3], max: [0.0; 3] } } else { out }
}

/// `m · p`: `position + scale · (x·forward + y·left + z·up)`.
pub fn to_world(m: &RealMatrix4x3, p: [f32; 3]) -> [f32; 3] {
    let s = m.scale;
    [
        m.position.x + s * (p[0] * m.forward.i + p[1] * m.left.i + p[2] * m.up.i),
        m.position.y + s * (p[0] * m.forward.j + p[1] * m.left.j + p[2] * m.up.j),
        m.position.z + s * (p[0] * m.forward.k + p[1] * m.left.k + p[2] * m.up.k),
    ]
}

/// A world point and vector in the instance's space: through the inverse of
/// its orthonormal basis and scale, so `t` along the vector is unchanged.
pub fn to_local(m: &RealMatrix4x3, p: [f32; 3], v: [f32; 3]) -> (RealPoint3d, RealVector3d) {
    let inv = if m.scale != 0.0 { 1.0 / m.scale } else { 1.0 };
    let d = [p[0] - m.position.x, p[1] - m.position.y, p[2] - m.position.z];
    let dot = |a: [f32; 3], b: RealVector3d| a[0] * b.i + a[1] * b.j + a[2] * b.k;
    (
        RealPoint3d { x: dot(d, m.forward) * inv, y: dot(d, m.left) * inv, z: dot(d, m.up) * inv },
        RealVector3d { i: dot(v, m.forward) * inv, j: dot(v, m.left) * inv, k: dot(v, m.up) * inv },
    )
}

/// The centre and radius of a sphere holding every point (the box's
/// centre, out to the farthest point); a negative radius for none.
fn bounding_sphere(points: &[RealPoint3d]) -> ([f32; 3], f32) {
    if points.is_empty() {
        return ([0.0; 3], -1.0);
    }
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for p in points {
        for (a, x) in [p.x, p.y, p.z].into_iter().enumerate() {
            lo[a] = lo[a].min(x);
            hi[a] = hi[a].max(x);
        }
    }
    let c = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    let r2 = points.iter().map(|p| (p.x - c[0]).powi(2) + (p.y - c[1]).powi(2) + (p.z - c[2]).powi(2)).fold(0.0f32, f32::max);
    // A little slack for rounding through the transform.
    (c, r2.sqrt() * 1.001 + 1e-3)
}

/// Whether `p + t·v`, `t` in `[0, t1]`, comes within `r` of `c`.
pub(crate) fn segment_reaches_sphere(p: [f32; 3], v: [f32; 3], t1: f32, c: [f32; 3], r: f32) -> bool {
    let pc = [c[0] - p[0], c[1] - p[1], c[2] - p[2]];
    let vv = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    let t = if vv > 0.0 { ((pc[0] * v[0] + pc[1] * v[1] + pc[2] * v[2]) / vv).clamp(0.0, t1.max(0.0)) } else { 0.0 };
    let d = [pc[0] - v[0] * t, pc[1] - v[1] * t, pc[2] - v[2] * t];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= r * r
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotated() -> RealMatrix4x3 {
        // Yaw 90°: forward = +y, left = −x, up = +z; scale 2; at (10, 0, 0).
        RealMatrix4x3 {
            scale: 2.0,
            forward: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            left: RealVector3d { i: -1.0, j: 0.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x: 10.0, y: 0.0, z: 0.0 },
        }
    }

    #[test]
    fn local_and_world_are_inverses_and_keep_t() {
        let m = rotated();
        let w = to_world(&m, [1.0, 2.0, 3.0]);
        assert_eq!(w, [6.0, 2.0, 6.0]);
        let (lp, lv) = to_local(&m, w, [0.0, 2.0, 0.0]);
        assert!((lp.x - 1.0).abs() < 1e-6 && (lp.y - 2.0).abs() < 1e-6 && (lp.z - 3.0).abs() < 1e-6);
        // A world step of 2 along +y is one local unit along forward.
        assert!((lv.i - 1.0).abs() < 1e-6 && lv.j.abs() < 1e-6);
    }

    /// The broad phase never drops an instance the exact sphere test takes:
    /// 3,000 spheres (some with only a render sphere) at level scale, 20,000
    /// segments of every length, against [`segment_reaches_sphere`].
    /// Control: the candidates are far fewer than the instances, so the
    /// filter does narrow.
    #[test]
    fn the_bvh_returns_every_instance_the_sphere_test_takes() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32
        };
        let m = rotated();
        let mut instances = Vec::new();
        for i in 0..3000u16 {
            let c = [rnd() * 2000.0 - 1000.0, rnd() * 2000.0 - 1000.0, rnd() * 200.0 - 100.0];
            let r = rnd() * 8.0;
            let only_render = i % 7 == 0;
            let rc = [c[0] + rnd(), c[1], c[2] - rnd()];
            instances.push(InstanceCollision {
                instance: i,
                definition: 0,
                transform: m,
                center: c,
                radius: if only_render { -1.0 } else { r },
                render_center: rc,
                render_radius: if i % 3 == 0 { -1.0 } else { r * 1.2 },
            });
        }
        let bvh = instance_bvh(&instances);
        let mut out = Vec::new();
        let (mut taken, mut candidates) = (0usize, 0usize);
        for k in 0..20_000 {
            let p = [rnd() * 2000.0 - 1000.0, rnd() * 2000.0 - 1000.0, rnd() * 200.0 - 100.0];
            let len = if k % 2 == 0 { 5.0 } else { 300.0 };
            let v = [(rnd() - 0.5) * len, (rnd() - 0.5) * len, if k % 5 == 0 { 0.0 } else { (rnd() - 0.5) * len }];
            let t1 = if k % 3 == 0 { rnd() } else { 1.0 };
            out.clear();
            bvh.segment(p, v.map(|x| x * t1), 0.0, &mut out);
            assert!(out.windows(2).all(|w| w[0] < w[1]), "the candidates come in index order");
            candidates += out.len();
            for (i, inst) in instances.iter().enumerate() {
                for (c, r) in [(inst.center, inst.radius), (inst.render_center, inst.render_radius)] {
                    if r >= 0.0 && segment_reaches_sphere(p, v, t1, c, r) {
                        taken += 1;
                        assert!(out.contains(&(i as u32)), "segment {k} reaches instance {i} but the BVH dropped it");
                    }
                }
            }
        }
        assert!(taken > 100, "the segments meet some spheres ({taken})");
        assert!(candidates < 20_000 * instances.len() / 50, "the BVH narrows: {candidates} candidates");
    }

    /// Reach's cull (`instanced_geometry_test_vector` X `0x82F84058`): a
    /// render-only test meets an instance through its definition's `render
    /// bsp`, but with [`CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION`]
    /// not when its `collision info` holds no surface. The control: the same
    /// instance with a collision shell is met.
    #[test]
    fn instances_without_collision_are_skipped_only_when_asked() {
        use crate::physics::collision_bsp::tests::floor;
        let identity = RealMatrix4x3 {
            scale: 1.0,
            forward: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
            left: RealVector3d { i: 0.0, j: 1.0, k: 0.0 },
            up: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
            position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
        };
        let instance = InstanceCollision { instance: 0, definition: 0, transform: identity, center: [0.5, 0.5, 0.0], radius: 1.0, render_center: [0.5, 0.5, 0.0], render_radius: 1.0 };
        let mut geometry = InstancedGeometry {
            instances: [instance].into(),
            definitions: [None].into(),
            render_definitions: [Some(floor())].into(),
            bvh: Some(Arc::new(instance_bvh(&[instance]))),
            ..InstancedGeometry::default()
        };
        let down = |g: &InstancedGeometry, bits: u32| g.test_vector(RealPoint3d { x: 0.5, y: 0.5, z: 2.0 }, RealVector3d { i: 0.0, j: 0.0, k: -4.0 }, 1.0, CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | bits));
        let render = CollisionTestFlags::RENDER_ONLY_BSPS;
        assert!(down(&geometry, render).is_some(), "the render bsp is met");
        assert!(down(&geometry, render | CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION).is_none(), "no collision surface: culled");
        geometry.definitions = [Some(floor())].into();
        assert!(down(&geometry, render | CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION).is_some(), "control: with a shell it is met");
    }

    #[test]
    fn the_segment_sphere_test_stops_at_the_segment_end() {
        assert!(segment_reaches_sphere([0.0; 3], [10.0, 0.0, 0.0], 1.0, [5.0, 0.5, 0.0], 1.0));
        assert!(!segment_reaches_sphere([0.0; 3], [10.0, 0.0, 0.0], 0.3, [5.0, 0.5, 0.0], 1.0));
        assert!(!segment_reaches_sphere([0.0; 3], [10.0, 0.0, 0.0], 1.0, [5.0, 3.0, 0.0], 1.0));
    }
}
