//! Halo 2's scenario decals in a level: the runtime decal list the sbsp's
//! postprocess bakes, each decal's placement on the collision it hits, and
//! the clipped mesh (MCC `halo2_tag_test.exe`, `structures\structure_bsp_
//! definitions.cpp`, `structures\structure_runtime_decals.cpp`,
//! `effects\decals.cpp`). No Ares counterpart. Package H2-E.
//!
//! - The bake (`structure_bsp_postprocess` M `0x4C0210`, game only): every
//!   scenario decal with a palette tag gets the direction `(yaw × π/127,
//!   pitch × π/254)`, the cluster of its position, and a runtime decal 0.1 wu
//!   back along the direction; the list is sorted by cluster and each cluster
//!   records its range (2-h2 §5).
//! - The decal (`decal_new` M `0x573250`, 3-h2 §8.1–8.3): a ray from
//!   `position − 0.01·dir` along `dir`, 1 wu; on structure the decal is built
//!   on the structure collision BSP, on an instance on its definition's (in
//!   its space); the chain (`next decal in chain`) repeats the placement for
//!   each tag; the overlap test against the last 24 decals of the same tag;
//!   rotation random in [0, 2π) about the normal unless `no random rotation`
//!   (then the direction projected on the surface); radius `lerp(radius.lower,
//!   radius.upper, random)` (0 → 0.125); colour `lerp(lower, upper, random)`;
//!   the quad's half-size `r × (r·aspect)` with `preserve aspect`.
//! - The mesh: a flood over adjacent collision surfaces from the hit surface
//!   (at most 1,024), each clipped to the decal's rectangle; positions pushed
//!   1/256 wu along the normal when the patch is under 0.5 wu on every axis.
//!
//! Not the game's (`[inferred]`): the random generator (seeded as the game
//! seeds it, from the position's bits XOR `0xDEADC0DE`, but a different
//! sequence); the surface clip (M `0x571E70`, not reduced) is a convex clip
//! of each surface polygon against the rectangle's four side planes, and a
//! neighbour is joined when its normal lies within the type's first angle
//! (scratch, splatter, burn 40°; painted sign 10°) of the hit normal.

// Coordinates are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::{HashMap, VecDeque};

use blam_tags::TagFile;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::physics::collision_bsp::{CollisionBspModel, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::{to_local, to_world};
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

/// One baked runtime decal (16 bytes in the sbsp).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2RuntimeDecal {
    pub scenario_decal: u32,
    pub definition: TagRef,
    /// 0.1 wu back along the direction.
    pub position: RealPoint3d,
    pub direction: [f32; 3],
    pub yaw_pitch: (i8, i8),
    pub bsp: BspIndex,
    pub cluster: u16,
}

/// The direction of a stored yaw and pitch (`yaw × π/127`, `pitch × π/254`).
pub fn decal_direction(yaw: i8, pitch: i8) -> [f32; 3] {
    let y = f32::from(yaw) * std::f32::consts::PI / 127.0;
    let p = f32::from(pitch) * std::f32::consts::PI / 254.0;
    [y.cos() * p.cos(), y.sin() * p.cos(), p.sin()]
}

/// BSP `bsp`'s runtime decals (M `0x4C0210`), sorted by cluster (stable:
/// one cluster's decals keep their scenario order).
pub fn structure_bsp_build_runtime_decals_halo2(level: &Level, bsp: BspIndex) -> Vec<Halo2RuntimeDecal> {
    let mut out = Vec::new();
    for (i, d) in level.scenario.decals.iter().enumerate() {
        let (Some(definition), Some((yaw, pitch))) = (d.definition.clone(), d.yaw_pitch) else { continue };
        let Some(c) = level.collision.cluster_at(crate::scenario::scenario_constants::BspMask::single(bsp), d.position) else { continue };
        let dir = decal_direction(yaw, pitch);
        let position = RealPoint3d { x: d.position.x - 0.1 * dir[0], y: d.position.y - 0.1 * dir[1], z: d.position.z - 0.1 * dir[2] };
        out.push(Halo2RuntimeDecal { scenario_decal: i as u32, definition, position, direction: dir, yaw_pitch: (yaw, pitch), bsp, cluster: c.cluster });
    }
    out.sort_by_key(|d| d.cluster);
    out
}

/// A `decal` tag as the build reads it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2DecalDefinition {
    pub tag: TagRef,
    /// `type`: 0 scratch, 1 splatter, 2 burn, 3 painted sign.
    pub kind: u8,
    /// `layer` 0–6 (lit alpha-blend prelight … error).
    pub layer: u8,
    pub max_overlapping: i16,
    pub next: Option<TagRef>,
    /// `radius`, 0 → 0.125.
    pub radius: (f32, f32),
    pub radius_overlap_rejection: f32,
    pub color: ([f32; 3], [f32; 3]),
    pub no_random_rotation: bool,
    pub preserve_aspect: bool,
    pub bitmap: Option<TagRef>,
    /// The bitmap's first image's height over width (1 when unread).
    pub aspect: f32,
}

impl Halo2DecalDefinition {
    pub fn read(r: &TagRef, tag: &TagFile, bitmap: Option<&TagFile>) -> Self {
        let root = tag.root();
        let flags: Vec<String> = root.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
        let b = root.read_real_bounds("radius");
        let fix = |v: f32| if v == 0.0 { 0.125 } else { v };
        let lo = root.read_rgb("color lower bounds");
        let hi = root.read_rgb("color upper bounds");
        let aspect = bitmap
            .and_then(|t| {
                let img = t.root().field("bitmaps").and_then(|f| f.as_block()).and_then(|x| x.element(0))?;
                let (w, h) = (img.read_int_any("width")?, img.read_int_any("height")?);
                (w > 0).then(|| h as f32 / w as f32)
            })
            .unwrap_or(1.0);
        Halo2DecalDefinition {
            tag: r.clone(),
            kind: root.read_int_any("type").unwrap_or(0) as u8,
            layer: root.read_int_any("layer").unwrap_or(0) as u8,
            max_overlapping: root.read_int_any("max overlapping count").unwrap_or(0) as i16,
            next: tag_ref_field(&root, "next decal in chain"),
            radius: (fix(b.lower), fix(b.upper)),
            radius_overlap_rejection: root.read_real("radius overlap rejection").unwrap_or(0.0),
            color: ([lo.red, lo.green, lo.blue], [hi.red, hi.green, hi.blue]),
            no_random_rotation: flags.iter().any(|n| n == "no random rotation"),
            preserve_aspect: flags.iter().any(|n| n == "preserve aspect"),
            bitmap: tag_ref_field(&root, "bitmap"),
            aspect,
        }
    }

    /// The first clamp angle of the decal's type, radians (M `0xC64DF8`).
    pub fn merge_angle(&self) -> f32 {
        if self.kind == 3 { 10f32.to_radians() } else { 40f32.to_radians() }
    }
}

/// Every decal tag the scenario's decals (and their chains) use, read once.
pub fn halo2_decal_definitions_load(p: &mut dyn TagProvider, level: &Level, warnings: &mut Vec<String>) -> HashMap<String, Halo2DecalDefinition> {
    let mut out: HashMap<String, Halo2DecalDefinition> = HashMap::new();
    let mut todo: Vec<TagRef> = level.scenario.decals.iter().filter_map(|d| d.definition.clone()).collect();
    while let Some(r) = todo.pop() {
        let key = r.path.to_ascii_lowercase();
        if out.contains_key(&key) {
            continue;
        }
        let tag = match p.read_tag(&r.group, &r.path) {
            Ok(t) => t,
            Err(e) => {
                warnings.push(format!("decal {}: {e}", r.path));
                out.insert(key, Halo2DecalDefinition { tag: r.clone(), radius: (0.125, 0.125), aspect: 1.0, ..Halo2DecalDefinition::default() });
                continue;
            }
        };
        let bitmap = tag_ref_field(&tag.root(), "bitmap").and_then(|b| p.read_tag(&b.group, &b.path).ok());
        let def = Halo2DecalDefinition::read(&r, &tag, bitmap.as_ref());
        if let Some(n) = &def.next {
            todo.push(n.clone());
        }
        out.insert(key, def);
    }
    out
}

/// The deterministic generator, seeded from the position's bits XOR
/// `0xDEADC0DE` (the seed is the game's; the sequence is not).
#[derive(Debug, Clone, Copy)]
pub struct DecalRandom(u32);

impl DecalRandom {
    pub fn seeded(p: RealPoint3d) -> Self {
        DecalRandom(p.x.to_bits() ^ p.y.to_bits() ^ p.z.to_bits() ^ 0xDEAD_C0DE)
    }

    /// A real in [0, 1).
    pub fn real(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// A decal vertex: position (world) and decal UV.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo2DecalVertex {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
}

/// One decal's mesh: triangles (fans of the clipped polygons).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2DecalMesh {
    pub scenario_decal: u32,
    pub definition: TagRef,
    pub layer: u8,
    pub color: [f32; 3],
    pub bsp: BspIndex,
    pub cluster: u16,
    pub center: [f32; 3],
    pub radius: f32,
    pub vertices: Vec<Halo2DecalVertex>,
    pub triangles: Vec<[u16; 3]>,
    /// Collision surfaces the flood clipped.
    pub surfaces: usize,
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    if l > 1e-6 { v.map(|c| c / l) } else { v }
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// The convex clip of `poly` against `dot(p − c, axis) ≤ half` (one side of
/// the rectangle).
fn clip(poly: &[[f32; 3]], c: [f32; 3], axis: [f32; 3], half: f32) -> Vec<[f32; 3]> {
    let mut out = Vec::with_capacity(poly.len() + 2);
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (da, db) = (dot(sub(a, c), axis) - half, dot(sub(b, c), axis) - half);
        if da <= 0.0 {
            out.push(a);
        }
        if (da < 0.0) != (db < 0.0) && (da - db).abs() > 1e-12 {
            let t = da / (da - db);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]);
        }
    }
    out
}

/// The surfaces sharing an edge with surface `s`.
fn neighbours(bsp: &CollisionBspModel, s: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let Some(surface) = bsp.surfaces.get(s as usize) else { return out };
    let first = surface.first_edge;
    let mut e = first;
    for _ in 0..1024 {
        let Some(edge) = bsp.edges.get(e as usize) else { break };
        let right = edge.right_surface == s as i32;
        let other = if right { edge.left_surface } else { edge.right_surface };
        if let Ok(o) = u32::try_from(other) {
            out.push(o);
        }
        e = if right { edge.reverse_edge } else { edge.forward_edge };
        if e == first {
            break;
        }
    }
    out
}

fn surface_normal(bsp: &CollisionBspModel, s: u32) -> Option<[f32; 3]> {
    let surface = bsp.surfaces.get(s as usize)?;
    let p = bsp.planes.get(surface.plane_index() as usize)?;
    let n = [p.i, p.j, p.k];
    Some(if surface.faces_back() { n.map(|c| -c) } else { n })
}

/// A decal's rectangle on its surface, in its BSP's space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecalRectangle {
    pub center: [f32; 3],
    pub normal: [f32; 3],
    pub u: [f32; 3],
    pub v: [f32; 3],
    /// Half-sizes along `u` and `v`.
    pub half: (f32, f32),
}

/// The flood and clip (module doc) from the hit surface `surface`: each
/// surface's clipped polygon, and how many surfaces were visited.
pub fn decal_clip_to_surfaces(bsp: &CollisionBspModel, surface: u32, rect: &DecalRectangle, merge_angle: f32) -> (Vec<Vec<[f32; 3]>>, usize) {
    let DecalRectangle { center, normal, u, v, half } = *rect;
    let mut polygons = Vec::new();
    let mut seen = vec![false; bsp.surfaces.len()];
    let mut queue = VecDeque::new();
    let cos = merge_angle.cos();
    if (surface as usize) < seen.len() {
        seen[surface as usize] = true;
        queue.push_back(surface);
    }
    let mut visited = 0;
    while let Some(s) = queue.pop_front() {
        if visited >= 1024 {
            break;
        }
        visited += 1;
        let poly: Vec<[f32; 3]> = bsp.surface_polygon(s).into_iter().map(xyz).collect();
        if poly.len() < 3 {
            continue;
        }
        let mut p = poly;
        for (axis, h) in [(u, half.0), (u.map(|c| -c), half.0), (v, half.1), (v.map(|c| -c), half.1)] {
            p = clip(&p, center, axis, h);
            if p.is_empty() {
                break;
            }
        }
        if p.len() < 3 {
            continue;
        }
        polygons.push(p);
        for o in neighbours(bsp, s) {
            let Some(flag) = seen.get_mut(o as usize) else { continue };
            if *flag {
                continue;
            }
            *flag = true;
            if surface_normal(bsp, o).is_some_and(|n| dot(n, normal) >= cos) {
                queue.push_back(o);
            }
        }
    }
    (polygons, visited)
}

/// A recently built decal, for the overlap rejection.
#[derive(Debug, Clone)]
struct Recent {
    tag: String,
    center: [f32; 3],
    radius: f32,
}

/// Every runtime decal's mesh over the active BSPs (module doc).
pub fn halo2_runtime_decals(level: &Level, definitions: &HashMap<String, Halo2DecalDefinition>) -> Vec<Halo2DecalMesh> {
    let mut out = Vec::new();
    let mut recent: VecDeque<Recent> = VecDeque::new();
    for b in &level.bsps {
        for rd in structure_bsp_build_runtime_decals_halo2(level, b.index) {
            let Some(collision) = level.collision.bsp(b.index) else { continue };
            let dir = rd.direction;
            let start = RealPoint3d { x: rd.position.x - 0.01 * dir[0], y: rd.position.y - 0.01 * dir[1], z: rd.position.z - 0.01 * dir[2] };
            let v = RealVector3d { i: dir[0], j: dir[1], k: dir[2] };
            let flags = CollisionTestFlags::front_facing();
            // The nearer of the structure and instance hits, with the BSP
            // (and transform) its mesh is built on.
            let structure_hit = collision.structure.test_vector(start, v, 1.0, flags);
            let instance_hit = collision.instances.test_vector(start, v, structure_hit.map_or(1.0, |h| h.t), flags);
            let (model, hit, transform) = match (structure_hit, instance_hit) {
                (_, Some(ih)) => {
                    let Some(inst) = collision.instances.instances.iter().find(|x| x.instance == ih.instance) else { continue };
                    let Some(Some(m)) = collision.instances.definitions.get(usize::from(inst.definition)) else { continue };
                    (m, ih.local, Some(inst.transform))
                }
                (Some(h), None) => (&collision.structure, h, None),
                (None, None) => continue,
            };
            let Some(normal) = surface_normal(model, hit.surface) else { continue };
            // The direction in the model's space, for the aligned rotation.
            let local_dir = match &transform {
                Some(m) => {
                    let (_, d) = to_local(m, xyz(rd.position), dir);
                    [d.i, d.j, d.k]
                }
                None => dir,
            };
            let center = xyz(hit.point);
            let mut rng = DecalRandom::seeded(rd.position);
            let mut tag = Some(rd.definition.clone());
            let mut guard = 0;
            while let Some(r) = tag.take() {
                guard += 1;
                if guard > 16 {
                    break;
                }
                let key = r.path.to_ascii_lowercase();
                let Some(def) = definitions.get(&key) else { break };
                tag = def.next.clone();
                // Overlap rejection among the last 24.
                if def.max_overlapping != 0 {
                    let reject = if def.radius_overlap_rejection == 0.0 { 1.0 } else { def.radius_overlap_rejection };
                    let world_center = match &transform {
                        Some(m) => to_world(m, center),
                        None => center,
                    };
                    let count = recent
                        .iter()
                        .filter(|x| x.tag == key && dot(sub(x.center, world_center), sub(x.center, world_center)).sqrt() < def.radius.1 * reject + x.radius)
                        .count();
                    if count >= def.max_overlapping.max(0) as usize {
                        continue;
                    }
                }
                // Rotation about the normal.
                let projected = sub(local_dir, normal.map(|c| c * dot(local_dir, normal)));
                let aligned = def.no_random_rotation && dot(local_dir, normal) < 0.0 && dot(projected, projected) > 1e-8;
                let reference = if normal[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                let base_u = normalize(cross(reference, normal));
                let base_v = cross(normal, base_u);
                let (u, w) = if aligned {
                    let u = normalize(projected);
                    (u, cross(normal, u))
                } else {
                    let a = rng.real() * std::f32::consts::TAU;
                    let (s, c) = a.sin_cos();
                    let u = [0, 1, 2].map(|k| base_u[k] * c + base_v[k] * s);
                    (u, cross(normal, u))
                };
                let radius = def.radius.0 + (def.radius.1 - def.radius.0) * rng.real();
                let t = rng.real();
                let color = [0, 1, 2].map(|k| def.color.0[k] + (def.color.1[k] - def.color.0[k]) * t);
                let half = (radius, if def.preserve_aspect { radius * def.aspect } else { radius });
                let rect = DecalRectangle { center, normal, u, v: w, half };
                let (polygons, surfaces) = decal_clip_to_surfaces(model, hit.surface, &rect, def.merge_angle());
                if polygons.is_empty() {
                    continue;
                }
                // Push a small patch off the surface.
                let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
                for p in polygons.iter().flatten() {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                let push = if (0..3).all(|k| hi[k] - lo[k] < 0.5) { 1.0 / 256.0 } else { 0.0 };
                let mut mesh = Halo2DecalMesh {
                    scenario_decal: rd.scenario_decal,
                    definition: r.clone(),
                    layer: def.layer,
                    color,
                    bsp: b.index,
                    cluster: rd.cluster,
                    center: match &transform {
                        Some(m) => to_world(m, center),
                        None => center,
                    },
                    radius,
                    surfaces,
                    ..Halo2DecalMesh::default()
                };
                for poly in &polygons {
                    let base = mesh.vertices.len() as u16;
                    for p in poly {
                        let q = [p[0] + normal[0] * push, p[1] + normal[1] * push, p[2] + normal[2] * push];
                        let d = sub(q, center);
                        let texcoord = [0.5 + dot(d, u) / (2.0 * half.0), 0.5 + dot(d, w) / (2.0 * half.1)];
                        let position = match &transform {
                            Some(m) => to_world(m, q),
                            None => q,
                        };
                        mesh.vertices.push(Halo2DecalVertex { position, texcoord });
                    }
                    for k in 1..poly.len() as u16 - 1 {
                        mesh.triangles.push([base, base + k, base + k + 1]);
                    }
                }
                recent.push_back(Recent { tag: key, center: mesh.center, radius });
                if recent.len() > 24 {
                    recent.pop_front();
                }
                out.push(mesh);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_from_stored_angles() {
        let d = decal_direction(0, -127);
        // Pitch −127 × π/254 = −π/2: straight down.
        assert!(d[2] < -0.9999 && d[0].abs() < 1e-3);
        let e = decal_direction(127, 0);
        // Yaw 127 × π/127 = π: −x.
        assert!((e[0] + 1.0).abs() < 1e-5 && e[2] == 0.0);
    }

    #[test]
    fn clip_keeps_the_inside() {
        let square = vec![[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]];
        let mut p = square;
        for (axis, h) in [([1.0, 0.0, 0.0], 1.0), ([-1.0, 0.0, 0.0], 1.0), ([0.0, 1.0, 0.0], 0.5), ([0.0, -1.0, 0.0], 0.5)] {
            p = clip(&p, [0.0; 3], axis, h);
        }
        assert_eq!(p.len(), 4);
        for q in &p {
            assert!(q[0].abs() <= 1.0 + 1e-6 && q[1].abs() <= 0.5 + 1e-6);
        }
        // A polygon wholly outside clips to nothing.
        let far = vec![[5.0, 5.0, 0.0], [6.0, 5.0, 0.0], [6.0, 6.0, 0.0]];
        assert!(clip(&far, [0.0; 3], [1.0, 0.0, 0.0], 1.0).is_empty());
    }

    #[test]
    fn generator_is_deterministic_per_position() {
        let p = RealPoint3d { x: 1.0, y: 2.0, z: 3.0 };
        let (mut a, mut b) = (DecalRandom::seeded(p), DecalRandom::seeded(p));
        assert_eq!(a.real(), b.real());
        let mut c = DecalRandom::seeded(RealPoint3d { x: 1.5, y: 2.0, z: 3.0 });
        assert_ne!(DecalRandom::seeded(p).real(), c.real());
        let r = a.real();
        assert!((0.0..1.0).contains(&r));
    }
}
