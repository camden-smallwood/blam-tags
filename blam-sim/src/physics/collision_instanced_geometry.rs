//! Rays against instanced geometry: each instance's definition collision
//! through its transform (Ares `physics/collision_instanced_geometry.cpp`).
//! Halo 2, Halo 3, ODST and Reach (Halo 4's instances collide through Havok
//! instances collide through the BSP's Havok data: [`InstancedGeometry::havok`],
//! read by [`crate::physics::havok_environment_halo4`]). Owned by package E-C.
//!
//! The game finds the instances a ray may hit through each cluster's Havok
//! MOPP and then tests each one in its own space
//! (`collision_instanced_geometry_cluster_test_vector` →
//! `instanced_geometry_test_vector_internal`, Ares `0x1805384F0`,
//! `0x180538710`). The MOPP is only a broad phase, so here every instance
//! whose bounding sphere the segment reaches is tested, which finds the same
//! hits without Havok.

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};

use crate::physics::collision_bsp::{BspHit, CollisionBspModel, CollisionError, CollisionTestFlags};
use crate::physics::havok_environment_halo4::{HavokEnvironment, HavokEnvironmentError};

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
/// instances.
#[derive(Debug, Clone, Default)]
pub struct InstancedGeometry {
    pub instances: Vec<InstanceCollision>,
    /// Per definition: its collision, or `None` when it has none (or it
    /// could not be read).
    pub definitions: Vec<Option<CollisionBspModel>>,
    /// Per definition: its `render bsp[0]`, which a test with
    /// [`CollisionTestFlags::RENDER_ONLY_BSPS`] takes instead when present.
    pub render_definitions: Vec<Option<CollisionBspModel>>,
    /// Instances left out because they are flagged `render only`.
    pub render_only: usize,
    /// Definitions whose collision could not be read, and why.
    pub unreadable: Vec<(u16, CollisionError)>,
    /// Halo 4: the instances' Havok shapes (empty for the other games).
    pub havok: HavokEnvironment,
    /// Halo 4: why the Havok shapes could not be read.
    pub havok_error: Option<HavokEnvironmentError>,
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
    /// A structure BSP's instances and their definitions' collision. Halo CE
    /// has none.
    pub fn from_structure_bsp(root: TagStruct<'_>, game: GameId) -> InstancedGeometry {
        let mut out = InstancedGeometry::default();
        if game == GameId::Halo4 {
            match HavokEnvironment::from_structure_bsp(root) {
                Ok(h) => out.havok = h,
                Err(e) => out.havok_error = Some(e),
            }
        }
        let definitions = match game {
            GameId::Halo2 => root.field_path("instanced geometries definitions"),
            // Halo 4 and Halo 2 Anniversary instance definitions hold no
            // collision BSP (their instances collide through the BSP's Havok
            // data: Halo 4's in `havok` above; Halo 2 Anniversary's not read).
            GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => {
                root.field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
            }
            _ => None,
        }
        .and_then(|f| f.as_block());
        let Some(definitions) = definitions else {
            return out;
        };
        let mut spheres = Vec::with_capacity(definitions.len());
        let mut render_spheres = Vec::with_capacity(definitions.len());
        for (i, def) in definitions.iter().enumerate() {
            match CollisionBspModel::from_instance_render_bsp(def, game) {
                Ok(Some(model)) if !model.surfaces.is_empty() => {
                    render_spheres.push(bounding_sphere(&model.vertices));
                    out.render_definitions.push(Some(model));
                }
                Ok(_) => {
                    render_spheres.push(([0.0; 3], -1.0));
                    out.render_definitions.push(None);
                }
                Err(e) => {
                    render_spheres.push(([0.0; 3], -1.0));
                    out.unreadable.push((i as u16, e));
                    out.render_definitions.push(None);
                }
            }
            match CollisionBspModel::from_instance_definition(def, game) {
                Ok(model) if !model.surfaces.is_empty() => {
                    spheres.push(bounding_sphere(&model.vertices));
                    out.definitions.push(Some(model));
                }
                Ok(_) => {
                    spheres.push(([0.0; 3], -1.0));
                    out.definitions.push(None);
                }
                Err(e) => {
                    spheres.push(([0.0; 3], -1.0));
                    out.unreadable.push((i as u16, e));
                    out.definitions.push(None);
                }
            }
        }
        let Some(instances) = root.field_path("instanced geometry instances").and_then(|f| f.as_block()) else {
            return out;
        };
        for (i, inst) in instances.iter().enumerate() {
            if inst.field("flags").is_some_and(|f| f.flag_names().any(|(_, name)| name == "render only")) {
                out.render_only += 1;
                continue;
            }
            let Some(definition) = inst.read_int_any("instance definition").and_then(|d| u16::try_from(d).ok()) else {
                continue;
            };
            let (Some(&(center, radius)), Some(&(render_center, render_radius))) = (spheres.get(definition as usize), render_spheres.get(definition as usize)) else {
                continue;
            };
            if radius < 0.0 && render_radius < 0.0 {
                continue;
            }
            let transform = RealMatrix4x3 {
                scale: inst.read_real("scale").unwrap_or(1.0),
                forward: inst.read_vec3("forward"),
                left: inst.read_vec3("left"),
                up: inst.read_vec3("up"),
                position: inst.read_point3d("position"),
            };
            let world = |c: [f32; 3], r: f32| if r < 0.0 { (c, r) } else { (to_world(&transform, c), r * transform.scale.abs()) };
            let (center, radius) = world(center, radius);
            let (render_center, render_radius) = world(render_center, render_radius);
            out.instances.push(InstanceCollision { instance: i as u16, definition, transform, center, radius, render_center, render_radius });
        }
        out
    }

    /// The nearest hit on any instance along `v` from `p`, nearer than
    /// `max_t`.
    pub fn test_vector(&self, p: RealPoint3d, v: RealVector3d, max_t: f32, f: CollisionTestFlags) -> Option<InstanceHit> {
        let mut best: Option<InstanceHit> = None;
        let mut best_t = max_t;
        let pw = [p.x, p.y, p.z];
        let vw = [v.i, v.j, v.k];
        for inst in &self.instances {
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
fn segment_reaches_sphere(p: [f32; 3], v: [f32; 3], t1: f32, c: [f32; 3], r: f32) -> bool {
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

    #[test]
    fn the_segment_sphere_test_stops_at_the_segment_end() {
        assert!(segment_reaches_sphere([0.0; 3], [10.0, 0.0, 0.0], 1.0, [5.0, 0.5, 0.0], 1.0));
        assert!(!segment_reaches_sphere([0.0; 3], [10.0, 0.0, 0.0], 0.3, [5.0, 0.5, 0.0], 1.0));
        assert!(!segment_reaches_sphere([0.0; 3], [10.0, 0.0, 0.0], 1.0, [5.0, 3.0, 0.0], 1.0));
    }
}
