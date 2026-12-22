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
//! - The decal (`decal_new`, MCC Sapien `0x5DFC10`): a ray from
//!   `position − 0.01·dir` along `dir`, 1 wu; on structure the decal is built
//!   on the structure collision BSP, on an instance on its definition's (in
//!   its space); then each tag of the chain (`next decal in chain`, Sapien
//!   `0x5E16F0`) is placed there (`decal_chain_on`): the overlap test among
//!   24 decals of the same tag; rotation random in [0, 2π) about the normal
//!   unless `no random rotation` (then the direction projected on the
//!   surface); a sequence of the bitmap, a radius and a colour at random; the
//!   quad the picked sprite's, or the whole bitmap's when it is no sprite
//!   sheet. The chain ends at the first tag the overlap test turns away or
//!   that lies on no surface.
//! - The mesh is Halo CE's (`decal_geometry`, Sapien `0x5E0910`): the flood
//!   over the collision surfaces from the one hit, then for every type but
//!   the painted sign the quad folded over their edges. Halo 2 also leaves a
//!   surface to the folding when it lies too far off the decal's plane.
//! - The clusters it is drawn with (Sapien `0x5E14B0`): those a sphere about
//!   the hit point, reaching the mesh's farthest vertex, touches from the
//!   cluster hit. An instance's decal is measured in the instance's own
//!   space, as the game does.
//! - Its life (`decals_update`, Sapien `0x5E5080`): see [`Halo2DecalLife`].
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
//! Not done, for want of a shipped tag that shows it: `SAPIEN- snap to axis`
//! and `SAPIEN- incremental counter`.

// Coordinates are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::{HashMap, VecDeque};
use std::f32::consts::TAU;

use blam_tags::{TagLoadError, TagStruct};
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo2};
use blam_tags::math::{RealMatrix4x3, RealPoint3d, RealVector3d};

use crate::physics::collision_bsp::{BspHit, CollisionBspModel, CollisionSurface, CollisionTestFlags};
use crate::physics::collision_instanced_geometry::{InstanceHit, to_local, to_world};
use crate::physics::collisions::{BspCollision, LeafLocator, NO_CLUSTER};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::cluster_partitions::{engine_point, structure_clusters_in_sphere};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::structures::structure_runtime_decals_halo1::{DecalBasis, DecalClip, DecalRandom, DecalSheet, decal_cluster, decal_geometry, halo1_decal_polygon_fan, postprocess_decal_bounds, surface_plane};
pub use crate::structures::structure_runtime_decals_halo1::decal_direction;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::visibility::visibility_collection::PortalGraph;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::minus as sub;
use blam_tags::math::real_math::{perpendicular, plus};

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

/// BSP `bsp`'s runtime decals (M `0x4C0210`), sorted by cluster (stable:
/// one cluster's decals keep their scenario order).
pub fn structure_bsp_build_runtime_decals_halo2(level: &Level, bsp: BspIndex) -> Vec<Halo2RuntimeDecal> {
    let Some(collision) = level.collision.bsp(bsp) else { return Vec::new() };
    let mut out = Vec::new();
    for (i, d) in level.scenario.decals.iter().enumerate() {
        let (Some(definition), Some((yaw, pitch))) = (d.definition.clone(), d.yaw_pitch) else { continue };
        let dir = decal_direction(yaw, pitch);
        let Some((position, cluster)) = decal_cluster(collision, d.position, dir) else { continue };
        out.push(Halo2RuntimeDecal { scenario_decal: i as u32, definition, position, direction: dir, yaw_pitch: (yaw, pitch), bsp, cluster });
    }
    out.sort_by_key(|d| d.cluster);
    out
}

/// A `decal` tag after its postprocess, with what the build reads of its
/// bitmap.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo2DecalDefinition {
    pub tag: TagReference,
    /// `geometry inherited by next decal in chain`: the next tag takes this
    /// one's random rolls for its own.
    pub geometry_inherited_by_next: bool,
    /// `type`: 0 scratch, 1 splatter, 2 burn, 3 painted sign.
    pub kind: u8,
    /// `layer` 0–6 (lit alpha-blend prelight … error).
    pub layer: u8,
    /// `max overlapping count`; 0 sets no limit.
    pub max_overlapping: u16,
    pub next: Option<TagReference>,
    pub radius: (f32, f32),
    pub radius_overlap_rejection: f32,
    pub color: ([f32; 3], [f32; 3]),
    /// `interpolate color in hsv`, `...more colors`.
    pub color_interpolation: RgbInterpolation,
    pub no_random_rotation: bool,
    pub preserve_aspect: bool,
    pub bitmap: Option<TagReference>,
    /// What the bitmap holds.
    pub sheet: DecalSheet,
    /// `lifetime` and `decay time`, seconds ([`Halo2DecalLife`]). The
    /// lifetime's upper bound is also how long the decal counts against the
    /// overlap rejection.
    pub lifetime: (f32, f32),
    pub decay_time: (f32, f32),
}

impl Halo2DecalDefinition {
    fn read(r: TagReference, root: &TagStruct<'_>, tags: &Tags) -> Self {
        let flags: Vec<String> = root.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
        let has = |name: &str| flags.iter().any(|n| n == name);
        let bounds = |name: &str| {
            let b = root.read_real_bounds(name);
            (b.lower, b.upper)
        };
        let rgb = |name: &str| {
            let c = root.read_rgb(name);
            [c.red, c.green, c.blue]
        };
        let bitmap = tag_ref_field(root, "bitmap");
        let sheet = bitmap.as_ref().and_then(|bitmap| tags.noted(DecalSheet::read(tags, bitmap))).unwrap_or_default();
        Halo2DecalDefinition {
            tag: r,
            geometry_inherited_by_next: has("geometry inherited by next decal in chain"),
            kind: root.read_int_any("type").unwrap_or(0) as u8,
            layer: root.read_int_any("layer").unwrap_or(0) as u8,
            max_overlapping: root.read_int_any("max overlapping count").unwrap_or(0) as u16,
            next: tag_ref_field(root, "next decal in chain"),
            radius: bounds("radius"),
            radius_overlap_rejection: root.read_real("radius overlap rejection").unwrap_or(0.0),
            color: (rgb("color lower bounds"), rgb("color upper bounds")),
            color_interpolation: RgbInterpolation { hsv: has("interpolate color in hsv"), long_way: has("...more colors") },
            no_random_rotation: has("no random rotation"),
            preserve_aspect: has("preserve aspect"),
            bitmap,
            sheet,
            lifetime: bounds("lifetime"),
            decay_time: bounds("decay time"),
        }
        .postprocessed()
    }

    /// The tag as its postprocess leaves it (MCC Sapien `0x6CC360`).
    fn postprocessed(mut self) -> Self {
        postprocess_decal_bounds(&mut self.lifetime, &mut self.radius, (&mut self.color.0, &mut self.color.1));
        self
    }

    /// The decal's radius for the overlap rejection.
    fn rejection_radius(&self) -> f32 {
        self.radius.1 * if self.radius_overlap_rejection == 0.0 { 1.0 } else { self.radius_overlap_rejection }
    }
}

impl RuntimeTag for Halo2DecalDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        Ok(Self::read(TagReference {
            group: Some(u32::from_be_bytes(*b"deca")),
            path: cx.key().name.to_string(),
        }, &tag.root(), cx))
    }

    fn heap_bytes(&self) -> usize {
        self.tag.path.capacity()
            + self.next.as_ref().map_or(0, |tag| tag.path.capacity())
            + self.bitmap.as_ref().map_or(0, |tag| tag.path.capacity())
            + self.sheet.heap_bytes()
    }
}

/// How long a decal an effect made stands and how long it fades, seconds
/// (`decals_update`, MCC Sapien `0x5E5080`, `0x5E4230`). A lifetime of 0
/// stands for good; a scenario's decal is permanent and never ages.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo2DecalLife {
    pub lifetime: f32,
    pub decay: f32,
}

impl Halo2DecalLife {
    /// The alpha byte of the decal's color at `age`: the decal fades over the
    /// last `decay` seconds of its lifetime.
    pub fn alpha(self, age: f32) -> u8 {
        let left = self.lifetime - age;
        if self.lifetime > 0.0 && self.decay > 0.0 && self.decay > left { (left / self.decay * 256.0).clamp(0.0, 255.0) as u8 } else { 255 }
    }
}

/// Every decal tag the scenario's decals (and their chains) use, read once.
pub fn halo2_decal_definitions_load(p: &Tags, level: &Level, warnings: &mut Vec<String>) -> HashMap<String, Halo2DecalDefinition> {
    let mut out: HashMap<String, Halo2DecalDefinition> = HashMap::new();
    let heads: Vec<TagReference> = level.scenario.decals.iter().filter_map(|d| d.definition.clone()).collect();
    halo2_decal_definitions_add(p, &mut out, heads, warnings);
    out
}

/// `heads` and their chains added to `out`, each tag read once (an
/// effect's `decal` parts name theirs).
pub fn halo2_decal_definitions_add(p: &Tags, out: &mut HashMap<String, Halo2DecalDefinition>, heads: impl IntoIterator<Item = TagReference>, warnings: &mut Vec<String>) {
    let mut todo: Vec<TagReference> = heads.into_iter().collect();
    while let Some(r) = todo.pop() {
        let key = r.path.to_ascii_lowercase();
        if out.contains_key(&key) {
            continue;
        }
        let def = match p.runtime::<Halo2DecalDefinition>(&r, &()) {
            Ok(def) => def,
            Err(e) => {
                warnings.push(format!("decal {}: {e}", r.path));
                out.insert(key, Halo2DecalDefinition { tag: r.clone(), ..Halo2DecalDefinition::default() }.postprocessed());
                continue;
            }
        };
        if let Some(n) = &def.next {
            todo.push(n.clone());
        }
        out.insert(key, Halo2DecalDefinition { tag: r, ..(*def).clone() });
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
    pub bitmap: Option<TagReference>,
    /// The image of the bitmap it draws.
    pub bitmap_index: usize,
    pub color: [f32; 3],
    /// How it ages, for one an effect made; a scenario's stands for good.
    pub life: Halo2DecalLife,
    pub bsp: BspIndex,
    /// The cluster it was cast into ([`NO_CLUSTER`] for none).
    pub cluster: u16,
    /// Every cluster it is drawn with, its own included.
    pub clusters: Vec<ClusterReference>,
    pub center: [f32; 3],
    pub radius: f32,
    pub vertices: Vec<Halo2DecalVertex>,
    pub triangles: Vec<[u16; 3]>,
}

fn xyz(p: RealPoint3d) -> [f32; 3] {
    [p.x, p.y, p.z]
}

/// Halo 2's clip to the collision surfaces (MCC Sapien `0x5DE830`,
/// `0x5E37B0`).
const CLIP: DecalClip = DecalClip {
    plane_reach: Some(0.05),
    refused: CollisionSurface::TWO_SIDED | CollisionSurface::INVISIBLE | CollisionSurface::BREAKABLE | CollisionSurface::CONVEYOR,
    least_side: Some(0.0001),
};

/// The most clusters a decal is filed under (Sapien `0x5E14B0`).
const MOST_DECAL_CLUSTERS: usize = 0x200;

/// A decal the overlap rejection counts (`decal globals`' 24 entries, MCC
/// Sapien `0x5E1970`).
#[derive(Debug, Clone)]
struct Recent {
    tag: String,
    center: [f32; 3],
    radius: f32,
    made: f32,
    /// When the entry stops counting: made + the decal's `lifetime` upper
    /// bound, or never for a lifetime of 0.
    expires: f32,
}

impl Recent {
    fn overlaps(&self, center: [f32; 3], radius: f32) -> bool {
        let d = sub(self.center, center);
        self.radius > 0.0 && dot(d, d).sqrt() < radius + self.radius
    }
}

/// The decals the overlap rejection counts (module doc): those of tags with
/// a `max overlapping count`, each until its lifetime is over.
#[derive(Debug, Clone, Default)]
pub struct Halo2DecalRecent(Vec<Recent>);

impl Halo2DecalRecent {
    const ENTRIES: usize = 24;

    /// Whether a decal of `definition` may be made about `center` at `now`,
    /// too few of its tag's overlapping it; one that may is counted, in the
    /// place of the oldest when every entry is taken (the last of several as
    /// old).
    fn admit(&mut self, definition: &Halo2DecalDefinition, center: [f32; 3], now: f32) -> bool {
        if definition.max_overlapping == 0 {
            return true;
        }
        let tag = definition.tag.path.to_ascii_lowercase();
        let radius = definition.rejection_radius();
        let near = self.0.iter().filter(|x| x.expires > now && x.tag == tag && x.overlaps(center, radius)).count();
        if near >= usize::from(definition.max_overlapping) {
            return false;
        }
        let expires = if definition.lifetime.1 > 0.0 { now + definition.lifetime.1 } else { f32::INFINITY };
        let entry = Recent { tag, center, radius, made: now, expires };
        let over = self.0.iter().position(|x| x.expires < now);
        let oldest = || self.0.iter().enumerate().rev().min_by(|a, b| a.1.made.total_cmp(&b.1.made)).map(|(at, _)| at);
        match over.or_else(|| if self.0.len() < Self::ENTRIES { None } else { oldest() }) {
            Some(at) => self.0[at] = entry,
            None => self.0.push(entry),
        }
        true
    }
}

/// Where a decal's chain is built: the model the cast met, the surface, the
/// hit in the model's space and in the world, the instance's transform (none
/// on structure), and the hit's cluster.
struct DecalSurface<'a> {
    model: &'a CollisionBspModel,
    surface: u32,
    point: [f32; 3],
    world: [f32; 3],
    transform: Option<RealMatrix4x3>,
    cluster: Option<u16>,
}

impl<'a> DecalSurface<'a> {
    fn on_structure(collision: &'a BspCollision, hit: &BspHit) -> Self {
        let point = xyz(hit.point);
        DecalSurface { model: &collision.structure, surface: hit.surface, point, world: point, transform: None, cluster: collision.cluster_of_leaf(hit.leaf) }
    }

    fn on_instance(collision: &'a BspCollision, hit: &InstanceHit) -> Option<Self> {
        let instance = collision.instances.instances.iter().find(|x| x.instance == hit.instance)?;
        let model = collision.instances.definitions.get(usize::from(instance.definition))?.as_ref()?;
        Some(DecalSurface {
            model,
            surface: hit.local.surface,
            point: xyz(hit.local.point),
            world: xyz(hit.point),
            transform: Some(instance.transform),
            cluster: collision.structure.bsp3d_test_point(hit.point).and_then(|leaf| collision.cluster_of_leaf(leaf)),
        })
    }
}

/// What one chain is built from beside its surface.
struct DecalChain<'a> {
    head: &'a TagReference,
    portals: &'a PortalGraph,
    /// The cast in the world, for the aligned rotation.
    direction: [f32; 3],
    /// The decal radius's factor (`decal_new`'s `a4`, 0 → 1).
    radius_scale: f32,
    /// When it is made, for the overlap entries' lifetimes.
    now: f32,
    scenario_decal: u32,
    bsp: BspIndex,
    /// The cluster of a decal whose hit is in none.
    cluster: u16,
}

/// The random draws a decal is made from, which `geometry inherited by next
/// decal in chain` hands to the next tag: the draws, not what this tag's
/// bounds made of them (MCC Sapien `0x5E1970`, `0x5E2CD0`).
#[derive(Debug, Clone, Copy, Default)]
struct DecalRolls {
    angle: f32,
    sequence: i32,
    radius: f32,
    lifetime: f32,
    decay: f32,
    color: f32,
}

/// `bounds` at `roll` of the way.
fn along(bounds: (f32, f32), roll: f32) -> f32 {
    (bounds.1 - bounds.0) * roll + bounds.0
}

/// MCC Sapien `0x5E16F0`: each decal of the chain from `chain.head` on `on`
/// (module doc), in the order the game draws its randoms.
fn decal_chain_on(
    on: &DecalSurface<'_>,
    chain: &DecalChain<'_>,
    definitions: &HashMap<String, Halo2DecalDefinition>,
    rng: &mut DecalRandom,
    recent: &mut Halo2DecalRecent,
) -> Vec<Halo2DecalMesh> {
    let mut out = Vec::new();
    let Some((normal, _)) = surface_plane(on.model, on.surface as usize) else { return out };
    // The cast in the model's space, for the aligned rotation.
    let direction = match &on.transform {
        Some(m) => {
            let (_, d) = to_local(m, on.world, chain.direction);
            [d.i, d.j, d.k]
        }
        None => chain.direction,
    };
    let cluster = on.cluster.unwrap_or(chain.cluster);
    let mut rolls = DecalRolls::default();
    let mut inherited = false;
    let mut next = Some(chain.head);
    for _ in 0..16 {
        let Some(tag) = next else { break };
        let Some(def) = definitions.get(&tag.path.to_ascii_lowercase()) else { break };
        if !recent.admit(def, on.world, chain.now) {
            break;
        }
        let basis = if def.no_random_rotation && dot(direction, normal) < -0.0001 {
            DecalBasis::turned(cross(normal, direction), 0.0, -1.0, normal, on.point)
        } else {
            if !inherited {
                rolls.angle = rng.real(0.0, TAU);
            }
            let angle = f64::from(rolls.angle);
            DecalBasis::turned(perpendicular(normal), angle.sin() as f32, angle.cos() as f32, normal, on.point)
        };
        // The game's range stops short of the last sequence.
        let last = def.sheet.sequences.len() as i16 - 1;
        if last >= 0 && !inherited {
            rolls.sequence = rng.range(last);
        }
        if !inherited {
            rolls.radius = rng.real(0.0, 1.0);
        }
        let radius = along(def.radius, rolls.radius) * chain.radius_scale;
        let ([u0, u1, v0, v1], extent, bitmap_index) = def.sheet.extent(def.preserve_aspect, rolls.sequence.min(i32::from(last)).max(0), radius);
        let geometry = decal_geometry(on.model, on.surface as usize, basis, extent, radius, def.kind, CLIP);
        if geometry.polygons.is_empty() {
            break;
        }
        if !inherited {
            rolls.lifetime = rng.real(0.0, 1.0);
            rolls.decay = rng.real(0.0, 1.0);
            rolls.color = rng.real(0.0, 1.0);
        }
        // Its farthest vertex from the hit, squared.
        let mut reach = 0.0f32;
        let vertices = geometry
            .vertices
            .iter()
            .map(|&(p, t)| {
                let p = plus(p, geometry.lift);
                let d = sub(p, on.point);
                reach = reach.max(dot(d, d));
                Halo2DecalVertex {
                    position: on.transform.as_ref().map_or(p, |m| to_world(m, p)),
                    texcoord: [((u1 - u0) * t[0] + u0).clamp(0.0, 1.0), ((v1 - v0) * t[1] + v0).clamp(0.0, 1.0)],
                }
            })
            .collect();
        let mut triangles: Vec<[u16; 3]> = Vec::new();
        for &(first, count, facing, _) in &geometry.polygons {
            let corners: Vec<[f32; 3]> = geometry.vertices[first..first + count].iter().map(|v| v.0).collect();
            let (fan, _) = halo1_decal_polygon_fan(&corners, facing);
            // Halo CE's fan of an even polygon ends on an empty triangle.
            triangles.extend(fan.as_chunks::<3>().0.iter().filter(|t| t[0] != t[1] && t[1] != t[2] && t[2] != t[0]).map(|t| t.map(|i| (first as u32 + i) as u16)));
        }
        let color = rgb_colors_interpolate_halo2(def.color_interpolation, def.color.0, def.color.1, rolls.color);
        let clusters = if cluster == NO_CLUSTER {
            Vec::new()
        } else {
            structure_clusters_in_sphere(chain.portals, ClusterReference { bsp: chain.bsp, cluster }, engine_point(on.point), reach.sqrt(), MOST_DECAL_CLUSTERS)
        };
        out.push(Halo2DecalMesh {
            scenario_decal: chain.scenario_decal,
            definition: tag.clone(),
            layer: def.layer,
            bitmap: def.bitmap.clone(),
            bitmap_index,
            // As the game's color bytes hold it (Sapien `0x5C7E40`).
            color: color.map(|c| (c * 255.0).trunc() / 255.0),
            life: Halo2DecalLife { lifetime: along(def.lifetime, rolls.lifetime), decay: along(def.decay_time, rolls.decay) },
            bsp: chain.bsp,
            cluster,
            clusters,
            center: on.world,
            radius,
            vertices,
            triangles,
        });
        inherited = def.geometry_inherited_by_next;
        next = def.next.as_ref();
    }
    out
}

/// What a cast from `start` along `v` (its length the reach) meets in
/// `collision`: the nearer of the structure and an instance, as the surface
/// a chain is built on, and the instance met.
fn decal_cast(collision: &BspCollision, start: RealPoint3d, v: RealVector3d) -> Option<(DecalSurface<'_>, Option<u16>)> {
    let flags = CollisionTestFlags::front_facing();
    let structure_hit = collision.structure.test_vector(start, v, 1.0, flags);
    let instance_hit = collision.instances.test_vector(start, v, structure_hit.map_or(1.0, |h| h.t), flags);
    match (structure_hit, instance_hit) {
        (_, Some(hit)) => Some((DecalSurface::on_instance(collision, &hit)?, Some(hit.instance))),
        (Some(hit), None) => Some((DecalSurface::on_structure(collision, &hit), None)),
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
            let Some((on, _)) = decal_cast(collision, start, v) else { continue };
            let mut rng = DecalRandom::seeded(xyz(rd.position));
            let chain = DecalChain { head: &rd.definition, portals: &level.portals, direction: dir, radius_scale: 1.0, now: 0.0, scenario_decal: rd.scenario_decal, bsp: b.index, cluster: rd.cluster };
            // A scenario's decal is permanent.
            out.extend(decal_chain_on(&on, &chain, definitions, &mut rng, &mut recent).into_iter().map(|mesh| Halo2DecalMesh { life: Halo2DecalLife::default(), ..mesh }));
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
    let Some((bsp, leaf)) = level.collision.leaf_at(level.active, point(start)) else { return out };
    let Some(collision) = level.collision.bsp(bsp) else { return out };
    let cluster = collision.cluster_of_leaf(leaf).unwrap_or(NO_CLUSTER);
    let radius_scale = if request.radius_modifier == 0.0 { 1.0 } else { request.radius_modifier };
    let chain = |direction: [f32; 3]| DecalChain { head: &request.definition, portals: &level.portals, direction, radius_scale, now: request.time, scenario_decal: u32::MAX, bsp, cluster };
    let Some((on, met)) = decal_cast(collision, point(start), vector(velocity)) else { return out };
    let hit = on.world;
    out.extend(decal_chain_on(&on, &chain(velocity), definitions, rng, recent));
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
        let Some(on) = DecalSurface::on_instance(collision, &ih) else { continue };
        out.extend(decal_chain_on(&on, &chain(toward), definitions, rng, recent));
    }
    if met.is_some() {
        for axis in NEARBY_STRUCTURE_AXES {
            let from = [0, 1, 2].map(|k| hit[k] + axis[k] * 0.01);
            let toward = axis.map(|c| c * 2.0 * reach);
            let Some(h) = collision.structure.test_vector(point(from), vector(toward), 1.0, flags) else { continue };
            let made = decal_chain_on(&DecalSurface::on_structure(collision, &h), &chain(toward), definitions, rng, recent);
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
// `decal_new` `0x7D54C0`), placed by [`halo2_effect_decal_new`]. Each stands
// for its lifetime ([`Halo2DecalLife`]); `[deviation]` when [`MOST_DECALS`]
// stand the oldest gives way to a new one, and passes are made for the first
// [`EFFECT_DECAL_HORIZON`] seconds of the level clock, a part's first
// [`MOST_DECALS`] at most.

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
    /// Level clock seconds it is made at, and is gone at (infinite: never).
    pub born: f32,
    pub dies: f32,
    /// Which of the parts given made it.
    pub part: usize,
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

/// When each of `made` (its birth and its lifetime, 0 for good; in the order
/// made) is gone: at the end of its lifetime, or before it when one more is
/// made with [`MOST_DECALS`] standing and it is the oldest of them.
pub fn effect_decal_windows(made: &[(f32, f32)]) -> Vec<f32> {
    let mut dies: Vec<f32> = made.iter().map(|&(born, lifetime)| if lifetime > 0.0 { born + lifetime } else { f32::INFINITY }).collect();
    let mut standing: VecDeque<usize> = VecDeque::new();
    for (at, &(born, _)) in made.iter().enumerate() {
        standing.retain(|&i| dies[i] > born);
        if standing.len() == MOST_DECALS
            && let Some(oldest) = standing.pop_front()
        {
            dies[oldest] = born;
        }
        standing.push_back(at);
    }
    dies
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
    let mut random = DecalRandom(DECAL_STREAM_SEED);
    let mut recent = Halo2DecalRecent::default();
    let mut made: Vec<(f32, usize, Halo2DecalMesh)> = Vec::new();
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
        made.extend(halo2_effect_decal_new(level, definitions, &request, &mut random, &mut recent).into_iter().map(|mesh| (born, at, mesh)));
    }
    let lives: Vec<(f32, f32)> = made.iter().map(|(born, _, mesh)| (*born, mesh.life.lifetime)).collect();
    made.into_iter().zip(effect_decal_windows(&lives)).map(|((born, part, mesh), dies)| H2LevelEffectDecal { mesh, born, dies, part }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_runtime_decal_uses_the_cluster_of_its_pulled_back_position() {
        let collision = BspCollision {
            structure: std::sync::Arc::new(crate::physics::collision_bsp::tests::floor()),
            leaf_clusters: [7].into(),
            ..BspCollision::default()
        };
        let position = RealPoint3d { x: 0.5, y: 0.5, z: -0.05 };
        assert_eq!(collision.structure.bsp3d_test_point(position), None);
        let (shifted, cluster) = decal_cluster(&collision, position, decal_direction(0, -127)).expect("pulled back above the floor");
        assert_eq!(cluster, 7);
        assert!((shifted.z - 0.05).abs() < 1e-6);
    }

    #[test]
    fn direction_from_stored_angles() {
        let d = decal_direction(0, -127);
        // Pitch −127 × π/254 = −π/2: straight down.
        assert!(d[2] < -0.9999 && d[0].abs() < 1e-3);
        let e = decal_direction(127, 0);
        // Yaw 127 × π/127 = π: −x.
        assert!((e[0] + 1.0).abs() < 1e-5 && e[2] == 0.0);
    }

    /// A postprocessed `decal` tag at `path`, a quarter of a unit in radius.
    fn definition(path: &str) -> Halo2DecalDefinition {
        Halo2DecalDefinition { tag: TagReference { group: None, path: path.to_owned() }, radius: (0.25, 0.25), ..Halo2DecalDefinition::default() }.postprocessed()
    }

    /// `definitions` chained in order.
    fn chained(definitions: &[Halo2DecalDefinition]) -> Vec<Halo2DecalDefinition> {
        let next = definitions.iter().skip(1).map(|d| Some(d.tag.clone())).chain([None]);
        definitions.iter().zip(next).map(|(d, next)| Halo2DecalDefinition { next, ..d.clone() }).collect()
    }

    /// The first of `definitions` cast along `direction` onto the middle of
    /// the unit floor, in cluster 0 of `portals`.
    fn place(definitions: &[Halo2DecalDefinition], direction: [f32; 3], portals: &PortalGraph, recent: &mut Halo2DecalRecent) -> Vec<Halo2DecalMesh> {
        let model = crate::physics::collision_bsp::tests::floor();
        let middle = [0.5, 0.5, 0.0];
        let on = DecalSurface { model: &model, surface: 0, point: middle, world: middle, transform: None, cluster: Some(0) };
        let chain = DecalChain { head: &definitions[0].tag, portals, direction, radius_scale: 1.0, now: 0.0, scenario_decal: 7, bsp: 0, cluster: NO_CLUSTER };
        let by_path: HashMap<String, Halo2DecalDefinition> = definitions.iter().map(|d| (d.tag.path.clone(), d.clone())).collect();
        decal_chain_on(&on, &chain, &by_path, &mut DecalRandom(1), recent)
    }

    fn place_alone(definitions: &[Halo2DecalDefinition], direction: [f32; 3]) -> Vec<Halo2DecalMesh> {
        place(definitions, direction, &PortalGraph::default(), &mut Halo2DecalRecent::default())
    }

    const DOWN: [f32; 3] = [0.0, 0.0, -1.0];

    /// A decal without a random rotation runs left to right along its cast
    /// over the surface and reads upright from in front of it; it faces off
    /// the surface and stands clear of it.
    #[test]
    fn a_decal_reads_upright_along_its_cast() {
        let sign = Halo2DecalDefinition { no_random_rotation: true, kind: 3, ..definition("sign") };
        let made = place_alone(&[sign], [0.6, 0.0, -0.8]);
        assert_eq!((made.len(), made[0].vertices.len(), made[0].triangles.len()), (1, 4, 2));
        for v in &made[0].vertices {
            let [x, y, z] = v.position;
            assert!((v.texcoord[0] - (x - 0.25) * 2.0).abs() < 1e-5, "left to right along the cast: {v:?}");
            assert!((v.texcoord[1] - (0.75 - y) * 2.0).abs() < 1e-5, "its top to the left of the cast: {v:?}");
            assert!((z - 2.0 / 256.0).abs() < 1e-6, "off its surface, and the whole decal again: {v:?}");
        }
        for t in &made[0].triangles {
            let [a, b, c] = t.map(|i| made[0].vertices[usize::from(i)].position);
            assert!(cross(sub(b, a), sub(c, a))[2] > 0.0, "facing up");
        }
        assert_eq!(made[0].color, [1.0; 3], "a tag with no color set is white");
    }

    /// The randoms are the game's, drawn in its order: the rotation, the
    /// sequence (never the last), the radius, and once the decal is clipped
    /// its lifetime, decay and color.
    #[test]
    fn a_decal_draws_its_randoms_in_the_games_order() {
        let sheet = DecalSheet { sequences: vec![Vec::new(); 3], ..DecalSheet::default() };
        let tag = Halo2DecalDefinition { radius: (0.1, 0.2), lifetime: (2.0, 4.0), decay_time: (1.0, 3.0), color: ([0.0; 3], [1.0, 0.5, 0.25]), sheet, ..definition("glow") };
        let made = place_alone(&[tag], DOWN);
        let mut random = DecalRandom(1);
        random.real(0.0, TAU);
        random.range(2);
        assert_eq!(made[0].radius, along((0.1, 0.2), random.real(0.0, 1.0)));
        assert_eq!(made[0].life.lifetime, along((2.0, 4.0), random.real(0.0, 1.0)));
        assert_eq!(made[0].life.decay, along((1.0, 3.0), random.real(0.0, 1.0)));
        assert!((made[0].color[0] - random.real(0.0, 1.0)).abs() <= 1.0 / 255.0);
        assert_eq!(random.range(1), 0, "of two sequences, always the first");
    }

    /// `geometry inherited by next decal in chain` hands the rolls on, so the
    /// next tag's bounds give its own radius at the same place along them; a
    /// chain without it rolls again (the control).
    #[test]
    fn a_chained_decal_takes_the_rolls_it_inherits() {
        let glow = Halo2DecalDefinition { radius: (0.1, 0.2), ..definition("glow") };
        let scorch = Halo2DecalDefinition { radius: (0.2, 0.4), ..definition("scorch") };
        let ratio = |inherited: bool| {
            let head = Halo2DecalDefinition { geometry_inherited_by_next: inherited, ..glow.clone() };
            let made = place_alone(&chained(&[head, scorch.clone()]), DOWN);
            assert_eq!(made.len(), 2);
            made[1].radius / made[0].radius
        };
        assert!((ratio(true) - 2.0).abs() < 1e-5);
        assert!((ratio(false) - 2.0).abs() > 1e-3);
    }

    /// The overlap rejection ends the chain at the tag it turns away: the
    /// tags after it are not made either.
    #[test]
    fn a_rejected_decal_ends_its_chain() {
        let crowded = Halo2DecalDefinition { max_overlapping: 1, ..definition("crowded") };
        let chain = chained(&[definition("first"), crowded, definition("last")]);
        let mut recent = Halo2DecalRecent::default();
        let portals = PortalGraph::default();
        assert_eq!(place(&chain, DOWN, &portals, &mut recent).len(), 3);
        let again = place(&chain, DOWN, &portals, &mut recent);
        assert_eq!(again.iter().map(|d| d.definition.path.as_str()).collect::<Vec<_>>(), ["first"]);
    }

    /// The rejection counts 24 decals: one whose lifetime is over leaves its
    /// place, else the oldest gives way, the last of those made together.
    #[test]
    fn the_overlap_rejection_counts_the_games_two_dozen() {
        let sign = Halo2DecalDefinition { max_overlapping: 1, ..definition("sign") };
        let at = |i: usize| [i as f32 * 10.0, 0.0, 0.0];
        let mut recent = Halo2DecalRecent::default();
        for i in 0..24 {
            assert!(recent.admit(&sign, at(i), 0.0));
        }
        assert!(!recent.admit(&sign, at(23), 0.0));
        assert!(recent.admit(&sign, at(24), 0.0));
        assert!(!recent.admit(&sign, at(0), 0.0), "the first still counts");
        assert!(recent.admit(&sign, at(23), 0.0), "the last gave way");
        let brief = Halo2DecalDefinition { lifetime: (1.0, 1.0), ..sign };
        let mut recent = Halo2DecalRecent::default();
        assert!(recent.admit(&brief, at(0), 0.0));
        assert!(!recent.admit(&brief, at(0), 0.5));
        assert!(recent.admit(&brief, at(0), 2.0));
        assert_eq!(recent.0.len(), 1, "in the place of the one that is over");
    }

    /// A decal is drawn with every cluster its mesh's farthest vertex reaches
    /// from the hit, a small one with its own only (the control).
    #[test]
    fn a_decal_is_drawn_with_the_clusters_it_reaches() {
        use crate::visibility::visibility_collection::{BspPortals, ClusterPortals, Portal, PortalFlags};
        let corner = |y: f32, z: f32| RealPoint3d { x: 0.8, y, z };
        let portal = Portal {
            back: 0,
            front: 1,
            plane: blam_tags::math::RealPlane3d { i: 1.0, j: 0.0, k: 0.0, d: 0.8 },
            vertices: vec![corner(0.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(0.0, 1.0)],
            flags: PortalFlags::default(),
            centroid: corner(0.5, 0.0),
            radius: 1.2,
        };
        let cluster = || ClusterPortals { portals: vec![0], ..ClusterPortals::default() };
        let portals = PortalGraph { bsps: vec![BspPortals { portals: vec![portal], clusters: vec![cluster(), cluster()], ..BspPortals::default() }], ..PortalGraph::default() };
        let clusters = |radius: f32| {
            let tag = Halo2DecalDefinition { radius: (radius, radius), ..definition("scorch") };
            let made = place(&[tag], DOWN, &portals, &mut Halo2DecalRecent::default());
            made[0].clusters.iter().map(|c| c.cluster).collect::<Vec<_>>()
        };
        // Its corner is a third of a unit away, past the portal.
        assert_eq!(clusters(0.25), [0, 1]);
        assert_eq!(clusters(0.1), [0]);
    }

    /// A surface that faces as the decal does but lies off its plane by more
    /// than a twentieth of its radius is neither decaled straight nor folded
    /// onto; Halo CE, which has no such test, decals it (the control). A
    /// conveyor takes no decal.
    #[test]
    fn halo_2_leaves_a_surface_off_the_decals_plane() {
        use crate::structures::structure_runtime_decals_halo1::tests::{decal_by_the_step, step};
        let mut bsp = step(0.1);
        let burn = decal_by_the_step(&bsp, 2, CLIP);
        assert_eq!((burn.polygons.len(), burn.primary), (2, 1), "the floor and the wall");
        let angle_only = decal_by_the_step(&bsp, 2, DecalClip { plane_reach: None, ..CLIP });
        assert_eq!((angle_only.polygons.len(), angle_only.primary), (3, 2));
        let level = step(0.01);
        assert_eq!(decal_by_the_step(&level, 2, CLIP).primary, 2, "a ledge near enough is decaled straight");
        bsp.surfaces[0].flags = CollisionSurface::CONVEYOR;
        assert_eq!(decal_by_the_step(&bsp, 2, CLIP).primary, 0);
    }

    /// `decals_update`: a decal keeps its color until the last `decay`
    /// seconds of its lifetime and fades to nothing at the end of it; one
    /// with no lifetime, or no decay, keeps it (the control).
    #[test]
    fn a_decal_fades_over_the_end_of_its_lifetime() {
        let life = Halo2DecalLife { lifetime: 10.0, decay: 4.0 };
        assert_eq!([5.0, 6.0, 8.0, 9.0, 10.0].map(|age| life.alpha(age)), [255, 255, 128, 64, 0]);
        assert_eq!(Halo2DecalLife { decay: 0.0, ..life }.alpha(9.9), 255);
        assert_eq!(Halo2DecalLife { lifetime: 0.0, ..life }.alpha(1000.0), 255);
    }

    /// A decal is gone at the end of its lifetime, and before it when one
    /// more is made with 1,024 standing; fewer than that leave every one
    /// standing (the control).
    #[test]
    fn halo2_effect_decals_go_with_their_lifetime_or_to_the_newest_thousand() {
        let lasting: Vec<(f32, f32)> = (0..MOST_DECALS + 3).map(|i| (i as f32, 0.0)).collect();
        let dies = effect_decal_windows(&lasting);
        assert_eq!(dies[0], MOST_DECALS as f32);
        assert_eq!(dies[2], (MOST_DECALS + 2) as f32);
        assert!(dies[3].is_infinite());
        assert!(effect_decal_windows(&lasting[..10]).iter().all(|d| d.is_infinite()));
        // One in the way for a second only makes room for another in its turn.
        let mut mixed = lasting;
        mixed[1].1 = 1.0;
        let dies = effect_decal_windows(&mixed);
        assert_eq!(dies[1], 2.0);
        assert_eq!((dies[0], dies[2]), ((MOST_DECALS + 1) as f32, (MOST_DECALS + 2) as f32));
        assert!(dies[3].is_infinite());
    }
}
