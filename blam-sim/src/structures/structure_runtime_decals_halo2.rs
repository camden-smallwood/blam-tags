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
//! - Effect decals (H2-FX-AUDIT, [`halo2_effect_decal_new`]): an effect's
//!   `decal` part through the same `decal_new` (MCC halo2_mcc_tool
//!   `0x7D54C0`), not deterministic: cast along the part's velocity (its
//!   length the reach), the decal's radius scaled by the part's `radius
//!   modifier`, then the nearby instances and structure for a large decal.
//!   The overlap entries count for the decal's `lifetime` upper bound and
//!   take its `radius` upper bound × `radius overlap rejection`
//!   (`sub_7D7220`).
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
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};

use crate::physics::collision_bsp::{CollisionBspModel, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::{to_local, to_world};
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::minus as sub;
use blam_tags::math::real_math::unit_above_or_unchanged;

/// One baked runtime decal (16 bytes in the sbsp).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2RuntimeDecal {
    pub scenario_decal: u32,
    pub definition: TagReference,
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
    pub tag: TagReference,
    /// `type`: 0 scratch, 1 splatter, 2 burn, 3 painted sign.
    pub kind: u8,
    /// `layer` 0–6 (lit alpha-blend prelight … error).
    pub layer: u8,
    pub max_overlapping: i16,
    pub next: Option<TagReference>,
    /// `radius`, 0 → 0.125.
    pub radius: (f32, f32),
    pub radius_overlap_rejection: f32,
    pub color: ([f32; 3], [f32; 3]),
    pub no_random_rotation: bool,
    pub preserve_aspect: bool,
    pub bitmap: Option<TagReference>,
    /// The bitmap's first image's height over width (1 when unread).
    pub aspect: f32,
    /// `lifetime` (seconds): its upper bound is how long the decal counts
    /// against the overlap rejection (`sub_7D7220`, `+64`); 0 is for ever.
    /// MCC reads nothing else of it, nor `decay time`, after the decal is
    /// made (they are stored at `+40`, `+44` of the datum by `sub_7D8580`
    /// and no reader of the datum takes them): a decal does not fade.
    pub lifetime: (f32, f32),
}

impl Halo2DecalDefinition {
    pub fn read(r: &TagReference, tag: &TagFile, bitmap: Option<&TagFile>) -> Self {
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
            lifetime: {
                let l = root.read_real_bounds("lifetime");
                (l.lower, l.upper)
            },
        }
    }

    /// The first clamp angle of the decal's type, radians (M `0xC64DF8`).
    pub fn merge_angle(&self) -> f32 {
        if self.kind == 3 { 10f32.to_radians() } else { 40f32.to_radians() }
    }
}

/// Every decal tag the scenario's decals (and their chains) use, read once.
pub fn halo2_decal_definitions_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> HashMap<String, Halo2DecalDefinition> {
    let mut out: HashMap<String, Halo2DecalDefinition> = HashMap::new();
    let heads: Vec<TagReference> = level.scenario.decals.iter().filter_map(|d| d.definition.clone()).collect();
    halo2_decal_definitions_add(p, &mut out, heads, warnings);
    out
}

/// `heads` and their chains added to `out`, each tag read once (an
/// effect's `decal` parts name theirs).
pub fn halo2_decal_definitions_add(p: &BackendTags, out: &mut HashMap<String, Halo2DecalDefinition>, heads: impl IntoIterator<Item = TagReference>, warnings: &mut Vec<String>) {
    let mut todo: Vec<TagReference> = heads.into_iter().collect();
    while let Some(r) = todo.pop() {
        let key = r.path.to_ascii_lowercase();
        if out.contains_key(&key) {
            continue;
        }
        let tag = match p.read_reference_shared(&r) {
            Ok(t) => t,
            Err(e) => {
                warnings.push(format!("decal {}: {e}", r.path));
                out.insert(key, Halo2DecalDefinition { tag: r.clone(), radius: (0.125, 0.125), aspect: 1.0, ..Halo2DecalDefinition::default() });
                continue;
            }
        };
        let bitmap = tag_ref_field(&tag.root(), "bitmap").and_then(|b| p.read_reference_shared(&b).ok());
        let def = Halo2DecalDefinition::read(&r, &tag, bitmap.as_deref());
        if let Some(n) = &def.next {
            todo.push(n.clone());
        }
        out.insert(key, def);
    }
}

/// The deterministic generator, seeded from the position's bits XOR
/// `0xDEADC0DE` (the seed is the game's; the sequence is not).
#[derive(Debug, Clone, Copy)]
pub struct DecalRandom(u32);

impl DecalRandom {
    /// A stream from `seed` (an effect decal's stand-in for the game's
    /// global stream).
    pub fn from_seed(seed: u32) -> Self {
        DecalRandom(seed)
    }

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
    pub definition: TagReference,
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

/// A point's texture coordinate on a decal: `d` from the decal's centre,
/// `u` its first axis, `w` = normal × `u`, `half` its half-size. The
/// image's top (texture v = 0) lies toward `+w` (module docs: the clip's
/// negated second coordinate, `0x571E70`).
fn decal_texcoord(d: [f32; 3], u: [f32; 3], w: [f32; 3], half: (f32, f32)) -> [f32; 2] {
    [0.5 + dot(d, u) / (2.0 * half.0), 0.5 - dot(d, w) / (2.0 * half.1)]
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

/// A recently built decal, for the overlap rejection (`decal globals`' 24
/// entries, `sub_7D7220` MCC tool `0x7D7220`).
#[derive(Debug, Clone)]
struct Recent {
    tag: String,
    center: [f32; 3],
    radius: f32,
    /// When the entry stops counting: made + the decal's `lifetime` upper
    /// bound, or never for a lifetime of 0.
    expires: f32,
}

/// The decals built so far, as the overlap rejection reads them (module
/// doc): the last 24, each counting until its lifetime is over.
#[derive(Debug, Clone, Default)]
pub struct Halo2DecalRecent(VecDeque<Recent>);

/// Where a decal's chain is built: the model the cast met, the surface, the
/// hit in the model's space, and the instance's transform (none on
/// structure).
struct DecalSurface<'a> {
    model: &'a CollisionBspModel,
    surface: u32,
    point: [f32; 3],
    transform: Option<RealMatrix4x3>,
}

/// What one chain is built from beside its surface.
struct DecalChain<'a> {
    head: &'a TagReference,
    /// The cast's direction in the world, for the aligned rotation.
    direction: [f32; 3],
    /// The decal radius's factor (`decal_new`'s `a4`, 0 → 1).
    radius_scale: f32,
    /// When it is made, for the overlap entries' lifetimes.
    now: f32,
    scenario_decal: u32,
    bsp: BspIndex,
    cluster: u16,
}

/// `sub_7D6FA0` (MCC tool `0x7D6FA0`): each decal of the chain from
/// `chain.head` on `on`, rejected by overlap, rotated, sized and coloured
/// (module doc).
fn decal_chain_on(
    on: &DecalSurface<'_>,
    chain: &DecalChain<'_>,
    definitions: &HashMap<String, Halo2DecalDefinition>,
    rng: &mut DecalRandom,
    recent: &mut Halo2DecalRecent,
) -> Vec<Halo2DecalMesh> {
    let mut out = Vec::new();
    let Some(normal) = surface_normal(on.model, on.surface) else { return out };
    let dir = chain.direction;
    // The direction in the model's space, for the aligned rotation.
    let local_dir = match &on.transform {
        Some(m) => {
            let (_, d) = to_local(m, on.point, dir);
            [d.i, d.j, d.k]
        }
        None => dir,
    };
    let center = on.point;
    let world_center = match &on.transform {
        Some(m) => to_world(m, center),
        None => center,
    };
    let mut tag = Some(chain.head.clone());
    let mut guard = 0;
    while let Some(r) = tag.take() {
        guard += 1;
        if guard > 16 {
            break;
        }
        let key = r.path.to_ascii_lowercase();
        let Some(def) = definitions.get(&key) else { break };
        tag.clone_from(&def.next);
        // Overlap rejection among the last 24 still counting.
        if def.max_overlapping != 0 {
            let reject = if def.radius_overlap_rejection == 0.0 { 1.0 } else { def.radius_overlap_rejection };
            let count = recent
                .0
                .iter()
                .filter(|x| x.expires > chain.now && x.tag == key && dot(sub(x.center, world_center), sub(x.center, world_center)).sqrt() < def.radius.1 * reject + x.radius)
                .count();
            if count >= def.max_overlapping.max(0) as usize {
                continue;
            }
        }
        // Rotation about the normal.
        let projected = sub(local_dir, normal.map(|c| c * dot(local_dir, normal)));
        let aligned = def.no_random_rotation && dot(local_dir, normal) < 0.0 && dot(projected, projected) > 1e-8;
        let reference = if normal[2].abs() < 0.99 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
        let base_u = unit_above_or_unchanged(cross(reference, normal), 1e-6);
        let base_v = cross(normal, base_u);
        let (u, w) = if aligned {
            let u = unit_above_or_unchanged(projected, 1e-6);
            (u, cross(normal, u))
        } else {
            let a = rng.real() * std::f32::consts::TAU;
            let (s, c) = a.sin_cos();
            let u = [0, 1, 2].map(|k| base_u[k] * c + base_v[k] * s);
            (u, cross(normal, u))
        };
        let radius = (def.radius.0 + (def.radius.1 - def.radius.0) * rng.real()) * chain.radius_scale;
        let t = rng.real();
        let color = [0, 1, 2].map(|k| def.color.0[k] + (def.color.1[k] - def.color.0[k]) * t);
        let half = (radius, if def.preserve_aspect { radius * def.aspect } else { radius });
        let rect = DecalRectangle { center, normal, u, v: w, half };
        let (polygons, surfaces) = decal_clip_to_surfaces(on.model, on.surface, &rect, def.merge_angle());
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
            scenario_decal: chain.scenario_decal,
            definition: r,
            layer: def.layer,
            color,
            bsp: chain.bsp,
            cluster: chain.cluster,
            center: world_center,
            radius,
            surfaces,
            ..Halo2DecalMesh::default()
        };
        for poly in &polygons {
            let base = mesh.vertices.len() as u16;
            for p in poly {
                let q = [p[0] + normal[0] * push, p[1] + normal[1] * push, p[2] + normal[2] * push];
                let d = sub(q, center);
                // The second coordinate runs against `w` (normal × u): the
                // clip negates it (`0x571E70`: `s = (m132·x − m128·y)·k`,
                // `t = −(m124·x − m120·y)·k`), so a sign reads upright —
                // without it every decal was mirrored top to bottom.
                let texcoord = decal_texcoord(d, u, w, half);
                let position = match &on.transform {
                    Some(m) => to_world(m, q),
                    None => q,
                };
                mesh.vertices.push(Halo2DecalVertex { position, texcoord });
            }
            for k in 1..poly.len() as u16 - 1 {
                mesh.triangles.push([base, base + k, base + k + 1]);
            }
        }
        let expires = if def.lifetime.1 > 0.0 { chain.now + def.lifetime.1 } else { f32::INFINITY };
        recent.0.push_back(Recent { tag: key, center: mesh.center, radius: def.radius.1 * if def.radius_overlap_rejection == 0.0 { 1.0 } else { def.radius_overlap_rejection }, expires });
        if recent.0.len() > 24 {
            recent.0.pop_front();
        }
        out.push(mesh);
    }
    out
}

/// What a cast from `start` along `v` (its length the reach) meets in
/// `collision`: the nearer of the structure and an instance, as the surface
/// a chain is built on, the world hit point, and the instance met.
fn decal_cast(collision: &crate::physics::collisions::BspCollision, start: RealPoint3d, v: RealVector3d) -> Option<(DecalSurface<'_>, [f32; 3], Option<u16>)> {
    let flags = CollisionTestFlags::front_facing();
    let structure_hit = collision.structure.test_vector(start, v, 1.0, flags);
    let instance_hit = collision.instances.test_vector(start, v, structure_hit.map_or(1.0, |h| h.t), flags);
    match (structure_hit, instance_hit) {
        (_, Some(ih)) => {
            let inst = collision.instances.instances.iter().find(|x| x.instance == ih.instance)?;
            let Some(Some(model)) = collision.instances.definitions.get(usize::from(inst.definition)) else { return None };
            Some((DecalSurface { model, surface: ih.local.surface, point: xyz(ih.local.point), transform: Some(inst.transform) }, xyz(ih.point), Some(ih.instance)))
        }
        (Some(h), None) => Some((DecalSurface { model: &collision.structure, surface: h.surface, point: xyz(h.point), transform: None }, xyz(h.point), None)),
        (None, None) => None,
    }
}

/// Every runtime decal's mesh over the active BSPs (module doc).
pub fn halo2_runtime_decals(level: &Level, definitions: &HashMap<String, Halo2DecalDefinition>) -> Vec<Halo2DecalMesh> {
    let mut out = Vec::new();
    let mut recent = Halo2DecalRecent::default();
    for b in &level.bsps {
        for rd in structure_bsp_build_runtime_decals_halo2(level, b.index) {
            let Some(collision) = level.collision.bsp(b.index) else { continue };
            let dir = rd.direction;
            let start = RealPoint3d { x: rd.position.x - 0.01 * dir[0], y: rd.position.y - 0.01 * dir[1], z: rd.position.z - 0.01 * dir[2] };
            let v = RealVector3d { i: dir[0], j: dir[1], k: dir[2] };
            let Some((on, _, _)) = decal_cast(collision, start, v) else { continue };
            let mut rng = DecalRandom::seeded(rd.position);
            let chain = DecalChain { head: &rd.definition, direction: dir, radius_scale: 1.0, now: 0.0, scenario_decal: rd.scenario_decal, bsp: b.index, cluster: rd.cluster };
            out.extend(decal_chain_on(&on, &chain, definitions, &mut rng, &mut recent));
        }
    }
    out
}

/// One `decal_new` an effect's `decal` part asks for (`effect_generate_part`
/// MCC tool `0x7CEB90` → `decal_new` `0x7D54C0`, not deterministic).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo2EffectDecalRequest {
    pub definition: TagReference,
    /// The part's location in the world.
    pub origin: [f32; 3],
    /// The part's velocity (`sub_7D19E0`): the cast's direction and reach.
    pub velocity: [f32; 3],
    /// The part's `radius modifier` roll: the decal's radius factor (0 → 1,
    /// `sub_7D7220`) and, as it is, the nearby pass's reach.
    pub radius_modifier: f32,
    /// When it is made (the overlap entries' lifetimes).
    pub time: f32,
}

/// The six axes `decal_new` tries for nearby structure (`xmmword_DD2AC0`…).
pub const NEARBY_STRUCTURE_AXES: [[f32; 3]; 6] = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];

/// `decal_new` (MCC tool `0x7D54C0`) for an effect's part: a cast from
/// `origin − 0.01·unit(velocity)` along the velocity (its length the reach);
/// the chain on what it meets, structure or instance. Then, for a head
/// decal whose `radius` upper bound is above 0.1 (`2r > 0.2`) and a cast
/// that met something, with `reach = r_upper × radius_modifier × 0.25`: each
/// other instance whose sphere meets the hit's sphere of `reach`
/// (`sub_7DA800`, at most 1,024) gets the chain where a cast from the hit
/// towards its centre, `2·reach` long, meets it first; and when the first
/// cast met an instance, the first of the six axes whose cast of `2·reach`
/// meets structure gets one there.
///
/// `[deviation]` an instance's sphere is the one the engine's collision
/// computes from its vertices ([`InstanceCollision`]), not the BSP's stored
/// one; the nearby instances are found among all the BSP's, not walked by
/// cluster from the hit's (the sphere test decides either way); the
/// random is a stand-in stream (the game draws from its global one).
///
/// [`InstanceCollision`]: crate::physics::collision_instanced_geometry::InstanceCollision
pub fn halo2_effect_decal_new(
    level: &Level,
    definitions: &HashMap<String, Halo2DecalDefinition>,
    request: &Halo2EffectDecalRequest,
    rng: &mut DecalRandom,
    recent: &mut Halo2DecalRecent,
) -> Vec<Halo2DecalMesh> {
    let mut out = Vec::new();
    let Some(head) = definitions.get(&request.definition.path.to_ascii_lowercase()) else { return out };
    let velocity = request.velocity;
    let speed = dot(velocity, velocity).sqrt();
    let unit = if speed >= 0.0001 { velocity.map(|c| c / speed) } else { velocity };
    let origin = request.origin;
    let start = [0, 1, 2].map(|k| origin[k] - unit[k] * 0.01);
    let point = |p: [f32; 3]| RealPoint3d { x: p[0], y: p[1], z: p[2] };
    let vector = |v: [f32; 3]| RealVector3d { i: v[0], j: v[1], k: v[2] };
    let Some((bsp, _)) = level.collision.leaf_at(level.active, point(start)) else { return out };
    let Some(collision) = level.collision.bsp(bsp) else { return out };
    let cluster_of = |p: [f32; 3]| {
        level.collision.leaf_at(level.active, point(p)).and_then(|(b, leaf)| level.collision.bsp(b)?.cluster_of_leaf(leaf)).unwrap_or(u16::MAX)
    };
    let radius_scale = if request.radius_modifier == 0.0 { 1.0 } else { request.radius_modifier };
    let chain = |direction: [f32; 3], at: [f32; 3]| DecalChain { head: &request.definition, direction, radius_scale, now: request.time, scenario_decal: u32::MAX, bsp, cluster: cluster_of(at) };
    let Some((on, hit, met)) = decal_cast(collision, point(start), vector(velocity)) else { return out };
    out.extend(decal_chain_on(&on, &chain(unit, hit), definitions, rng, recent));
    if head.radius.1 * 2.0 <= 0.2 {
        return out;
    }
    let reach = head.radius.1 * request.radius_modifier * 0.25;
    let flags = CollisionTestFlags::front_facing();
    let near: Vec<_> = collision
        .instances
        .instances
        .iter()
        .filter(|inst| Some(inst.instance) != met && inst.radius >= 0.0)
        .filter(|inst| {
            let d = sub(inst.center, hit);
            let r = inst.radius + reach;
            dot(d, d) <= r * r
        })
        .take(1024)
        .collect();
    for inst in near {
        let d = sub(inst.center, hit);
        let length = dot(d, d).sqrt();
        if length < 0.0001 {
            continue;
        }
        let u = d.map(|c| c / length);
        let from = [0, 1, 2].map(|k| hit[k] + u[k] * 0.01);
        let toward = u.map(|c| c * 2.0 * reach);
        let blocked = collision.structure.test_vector(point(from), vector(toward), 1.0, flags);
        let Some(ih) = collision.instances.test_vector(point(from), vector(toward), blocked.map_or(1.0, |h| h.t), flags) else { continue };
        if ih.instance != inst.instance {
            continue;
        }
        let Some(Some(model)) = collision.instances.definitions.get(usize::from(inst.definition)) else { continue };
        let on = DecalSurface { model, surface: ih.local.surface, point: xyz(ih.local.point), transform: Some(inst.transform) };
        out.extend(decal_chain_on(&on, &chain(toward, xyz(ih.point)), definitions, rng, recent));
    }
    if met.is_some() {
        for axis in NEARBY_STRUCTURE_AXES {
            let from = [0, 1, 2].map(|k| hit[k] + axis[k] * 0.01);
            let toward = axis.map(|c| c * 2.0 * reach);
            let Some(h) = collision.structure.test_vector(point(from), vector(toward), 1.0, flags) else { continue };
            let on = DecalSurface { model: &collision.structure, surface: h.surface, point: xyz(h.point), transform: None };
            let made = decal_chain_on(&on, &chain(toward, xyz(h.point)), definitions, rng, recent);
            if !made.is_empty() {
                out.extend(made);
                break;
            }
        }
    }
    out
}

// Effects' decals in a level (from Baboon's next/games/halo2/effect_decals,
// H2-FX-AUDIT): the decals the started effects' `decal` parts make on the
// level clock (`effect_generate_part` MCC halo2_mcc_tool `0x7CEB90` →
// `decal_new` `0x7D54C0`), placed by [`halo2_effect_decal_new`]. MCC does not
// fade or age a decal (`sub_7D8580` stores the `lifetime` and `decay time`
// rolls and no reader takes them); `[deviation]` here a decal stands until
// [`MOST_DECALS`] newer ones have been made, and passes are made for the
// first [`EFFECT_DECAL_HORIZON`] seconds of the level clock.

/// The decal array's datums (`decals_initialize` `0x7DA090`: `0x400`).
pub const MOST_DECALS: usize = 0x400;

/// How far along the level clock passes are made (module doc).
pub const EFFECT_DECAL_HORIZON: f32 = 3600.0;

/// The seed of the decals' own stream (the game's global stream stand-in).
const DECAL_STREAM_SEED: u32 = 0x0DEC_A15E;

/// One effect decal: its mesh and when it stands.
#[derive(Debug, Clone)]
pub struct H2LevelEffectDecal {
    pub mesh: Halo2DecalMesh,
    /// Level clock seconds it is made at, and gives way at (infinite: never).
    pub born: f32,
    pub dies: f32,
}

/// One object's decal part as the level places it.
pub struct H2DecalPartAt<'a> {
    pub part: &'a crate::effects::decals_halo2::H2EffectDecal,
    /// The object's placement and rest-pose rows.
    pub transform: [f32; 12],
    pub rows: Option<&'a [[f32; 4]]>,
    /// The effect's A and B scales at rest.
    pub scale: [f32; 2],
}

/// When each of `borns` (sorted) gives way: when the [`MOST_DECALS`]th
/// newer one is made.
pub fn effect_decal_windows(borns: &[f32]) -> Vec<f32> {
    (0..borns.len()).map(|i| borns.get(i + MOST_DECALS).copied().unwrap_or(f32::INFINITY)).collect()
}

/// Every decal `parts` make over the horizon (module doc), with the decal
/// tags `definitions` holds.
pub fn place_effect_decals(level: &Level, definitions: &HashMap<String, Halo2DecalDefinition>, parts: &[H2DecalPartAt<'_>]) -> Vec<H2LevelEffectDecal> {
    // Every pass, in time order.
    let mut passes: Vec<(f32, usize, u32)> = Vec::new();
    for (at, part) in parts.iter().enumerate() {
        for (pass, born) in part.part.onsets(EFFECT_DECAL_HORIZON, MOST_DECALS).into_iter().enumerate() {
            passes.push((born, at, pass as u32));
        }
    }
    passes.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut random = DecalRandom::from_seed(DECAL_STREAM_SEED);
    let mut recent = Halo2DecalRecent::default();
    let mut made: Vec<(f32, Halo2DecalMesh)> = Vec::new();
    for (born, at, pass) in passes {
        let H2DecalPartAt { part, transform, rows, scale } = &parts[at];
        let (position, forward) = crate::render::render_view::posed_on(part.node, part.position, part.forward, *rows);
        let origin = blam_tags::math::matrix_math::transform_point(transform, position);
        let forward = blam_tags::math::real_math::unit_or_unchanged(blam_tags::math::matrix_math::transform_vector(transform, forward));
        let Some(roll) = part.roll(pass, *scale, forward) else { continue };
        let request = Halo2EffectDecalRequest {
            definition: TagReference { group: Some(u32::from_be_bytes(*b"deca")), path: part.decal.clone() },
            origin,
            velocity: roll.velocity,
            radius_modifier: roll.radius_modifier,
            time: born,
        };
        made.extend(halo2_effect_decal_new(level, definitions, &request, &mut random, &mut recent).into_iter().map(|mesh| (born, mesh)));
    }
    let borns: Vec<f32> = made.iter().map(|(born, _)| *born).collect();
    made.into_iter().zip(effect_decal_windows(&borns)).map(|((born, mesh), dies)| H2LevelEffectDecal { mesh, born, dies }).collect()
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
    fn a_decal_reads_upright_and_left_to_right() {
        // On a wall facing +y, u = +x (right) and w = normal × u = +z (up):
        // the image's top row (v = 0) is at the top, its left column (u = 0)
        // at the left.
        let (u, w) = ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(decal_texcoord([0.0, 0.0, 1.0], u, w, (1.0, 1.0)), [0.5, 0.0], "top edge → v 0");
        assert_eq!(decal_texcoord([0.0, 0.0, -1.0], u, w, (1.0, 1.0)), [0.5, 1.0], "bottom edge → v 1");
        assert_eq!(decal_texcoord([-1.0, 0.0, 0.0], u, w, (1.0, 1.0)), [0.0, 0.5], "left edge → u 0");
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

    /// A decal gives way when the 1,024th newer one is made; fewer than that
    /// leave every one standing (the control).
    #[test]
    fn halo2_effect_decals_give_way_to_the_newest_thousand() {
        let borns: Vec<f32> = (0..MOST_DECALS + 3).map(|i| i as f32).collect();
        let dies = effect_decal_windows(&borns);
        assert_eq!(dies[0], MOST_DECALS as f32);
        assert_eq!(dies[2], (MOST_DECALS + 2) as f32);
        assert!(dies[3].is_infinite());
        assert!(effect_decal_windows(&borns[..10]).iter().all(|d| d.is_infinite()));
    }
}
