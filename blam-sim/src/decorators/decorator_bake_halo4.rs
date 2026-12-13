//! Halo 4's decorators: the scenario's `decorators[0]` placements rebuilt
//! into per-cluster blocks at every BSP connect
//! (`structure_bsp_build_decorators_from_scenario` M `0x1401572A0`,
//! `s_decorator_placement::adjust` M `0x140450690`, `compress_placement` M
//! `0x140155830`) and lit through the geometry sampler
//! (`structure_bsp_light_decorators_from_scenario` M `0x140885A70` →
//! `light_placement` M `0x140884890`). Package H4-A; 2-h4 §6.1–6.2. The
//! inputs are read over the scenario tree (children hold the placements).

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};

use crate::decorators::decorator_bake::{GROUND_RAYS, HANGING_RAYS};
use blam_tags::TagFile;
use blam_tags::geometry::read_compression_bounds_at_path;

use crate::decorators::decorator_bake_reach::{
    DecoratorLod, ReachDecoratorInputs, ReachDecoratorPlacement, ReachDecoratorSetDefinition, ReachDecoratorSetInput, pack_uhend3n, tint_byte,
};
use crate::geometry::geometry_sampling::read_tag;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};
use crate::geometry::geometry_sampling::LevelSampling;
use crate::geometry::geometry_sampling_halo4::{Halo4Sample, Halo4SampleOutcome, Halo4Sampling, halo4_sample, sh_evaluate};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap_halo4::{Halo4Vmf, Sh27};
use crate::scenario::scenario_zone_state::Level;

/// Per scenario BSP: the values the decorator light reads from its
/// `structure bsps[i]` entry.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4DecoratorBspEntry {
    /// `decorator sunlight minimum` (+140).
    pub sunlight_minimum: f32,
    /// Flag `do not desaturate decorators` (bit 14).
    pub do_not_desaturate: bool,
}

/// One runtime block (`decorator_runtime_cluster_block`, 60 bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4DecoratorBlock {
    pub count: u16,
    /// Index into [`Halo4BspDecorators::sets`].
    pub set: u8,
    pub byte_offset: u32,
    pub bounds_min: [f32; 3],
    pub bounds_size: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
}

/// One BSP's decorators.
#[derive(Debug, Clone, Default)]
pub struct Halo4BspDecorators {
    pub bsp: BspIndex,
    /// Per runtime set: the input set index.
    pub sets: Vec<usize>,
    /// Per runtime set: its 16-byte packed placements.
    pub buffers: Vec<Vec<u8>>,
    /// Per cluster.
    pub clusters: Vec<Vec<Halo4DecoratorBlock>>,
    pub placed: usize,
    /// Placements lit through the sampler (the rest from the no-lightmap
    /// rule).
    pub lit: usize,
    /// Of the lit, those no ray reached (the red-DC fallback).
    pub lit_without_samples: usize,
    pub dropped_no_leaf: usize,
    pub dropped_bad_type: usize,
}

#[derive(Debug, Clone, Default)]
pub struct Halo4Decorators {
    pub bsps: Vec<Halo4BspDecorators>,
    pub warnings: Vec<String>,
}

fn rotate(q: RealQuaternion, v: [f32; 3]) -> [f32; 3] {
    let (x, y, z, w) = (q.i, q.j, q.k, q.w);
    let u = [x, y, z];
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let t = cross(u, v).map(|c| 2.0 * c);
    let c = cross(u, t);
    [v[0] + w * t[0] + c[0], v[1] + w * t[1] + c[1], v[2] + w * t[2] + c[2]]
}

/// `s_decorator_placement::adjust` (M `0x140450690`) on a placement whose
/// flag bit 1 is clear (every kit placement): position += rotation · the
/// instance placement's position; then the global transform; scale ×= the
/// instance's, clamped to `[0.001, 5]` (Reach clamps to 2).
pub fn halo4_adjust_placement(p: &ReachDecoratorPlacement, instance_scale: f32, instance_position: [f32; 3], offset: [f32; 3], axes: [[f32; 3]; 3]) -> ([f32; 3], f32) {
    let r = rotate(p.rotation, instance_position);
    let local = [p.position.x + r[0], p.position.y + r[1], p.position.z + r[2]];
    let world = std::array::from_fn(|k| offset[k] + local[0] * axes[0][k] + local[1] * axes[1][k] + local[2] * axes[2][k]);
    (world, (p.scale * instance_scale).clamp(0.001, 5.0))
}

/// Bytes 8–11 of a packed placement (Sapien `0x140582170`): each of `i, j,
/// k, w` × `√clamp(scale, −5, 5)` as `floor(clamp(v·127/√5, ±127) + 0.5)`,
/// packed `((i << 8) + j << 8) + k << 8) + w` in wrapping 32-bit arithmetic
/// (a negative component borrows from the byte above, as the game's adds
/// do) and stored little-endian: `w, k, j, i`.
pub fn halo4_pack_quaternion(q: RealQuaternion, scale: f32) -> [u8; 4] {
    let f = scale.clamp(-5.0, 5.0).sqrt();
    let c = |v: f32| (((f * v) * 127.0 / 5f32.sqrt()).clamp(-127.0, 127.0) + 0.5).floor() as i32;
    let mut d: i32 = 0;
    for v in [q.i, q.j, q.k, q.w] {
        d = d.wrapping_shl(8).wrapping_add(c(v));
    }
    d.to_le_bytes()
}

/// The RGBk colour bytes: `K = floor(clamp(max, 0, 31.75)·8 + 1)/8`; RGB
/// `c·255/K`, the fourth `K·8`.
pub fn halo4_pack_rgbk(c: [f32; 3]) -> [u8; 4] {
    let m = c[0].max(c[1]).max(c[2]).clamp(0.0, 31.75);
    let k = (m * 8.0 + 1.0).floor() / 8.0;
    let b = |v: f32| (v * 255.0 / k).clamp(0.0, 255.0) as u8;
    [b(c[0]), b(c[1]), b(c[2]), (k * 8.0) as u8]
}

/// A lobe pair as linear SH (`s_lightmap_sample::ConvertLinearSHToQuadraticSH`,
/// X `0x83AE5458`, read: per lobe `(w, −y, z, −x)` × its colour, summed;
/// the quadratic terms zero), so `sh_evaluate` (`ravi_order_3`) gives
/// `colour·(fC1·d·n + fC0·w)` per lobe.
pub fn vmf_to_linear_sh(v: &Halo4Vmf) -> Sh27 {
    let mut sh = [[0.0; 9]; 3];
    for (dir, colour) in [(v[0], v[1]), (v[2], v[3])] {
        for ch in 0..3 {
            let c = colour[ch];
            sh[ch][0] += dir[3] * c;
            sh[ch][1] += -dir[1] * c;
            sh[ch][2] += dir[2] * c;
            sh[ch][3] += -dir[0] * c;
        }
    }
    sh
}

struct Built {
    position: [f32; 3],
    scale: f32,
    placement: usize,
    mesh: u8,
}

fn model_box(def: &ReachDecoratorSetDefinition) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
    let min = [def.bounds[0][0], def.bounds[1][0], def.bounds[2][0]];
    let max = [def.bounds[0][1], def.bounds[1][1], def.bounds[2][1]];
    let c = std::array::from_fn(|k| (min[k] + max[k]) * 0.5);
    let r = ((max[0] - min[0]).powi(2) + (max[1] - min[1]).powi(2) + (max[2] - min[2]).powi(2)).sqrt() * 0.5;
    (min, max, c, r)
}

fn cells(extent: f32, s: f32, max: i32) -> (i32, f32) {
    let n = ((extent / s).ceil() as i32).clamp(1, max);
    (n, (extent / n as f32).max(1e-4))
}

fn cell_index(v: f32, min: f32, cell: f32, n: i32) -> i32 {
    (((v - min) / cell).floor() as i32).clamp(0, n - 1)
}

/// The block grid of one (set, cluster) (2-h4 §6.1): x cells over the
/// placements, y cells per x slab, z cells per (x, y) cell; one block per
/// non-empty cell, ordered by first placement.
fn grid(members: &[usize], built: &[Built], block_size: f32, max_cells: i32) -> Vec<Vec<usize>> {
    let range = |items: &[usize], k: usize| {
        let lo = items.iter().map(|&i| built[i].position[k]).fold(f32::MAX, f32::min);
        let hi = items.iter().map(|&i| built[i].position[k]).fold(f32::MIN, f32::max);
        (lo, hi - lo)
    };
    let split = |items: &[usize], k: usize| -> Vec<Vec<usize>> {
        let (lo, extent) = range(items, k);
        let (n, cell) = cells(extent, block_size, max_cells);
        let mut out: Vec<(i32, Vec<usize>)> = Vec::new();
        for &i in items {
            let c = cell_index(built[i].position[k], lo, cell, n);
            match out.iter_mut().find(|(k, _)| *k == c) {
                Some((_, v)) => v.push(i),
                None => out.push((c, vec![i])),
            }
        }
        out.into_iter().map(|(_, v)| v).collect()
    };
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for xs in split(members, 0) {
        for ys in split(&xs, 1) {
            blocks.extend(split(&ys, 2));
        }
    }
    blocks.sort_by_key(|b| b.iter().copied().min().unwrap_or(usize::MAX));
    for b in &mut blocks {
        b.sort_unstable();
    }
    blocks
}

fn block_bounds(members: &[usize], built: &[Built], inputs: &[ReachDecoratorPlacement], def: &ReachDecoratorSetDefinition) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
    let (bmin, bmax, c, r) = model_box(def);
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for &i in members {
        let b = &built[i];
        let q = inputs[b.placement].rotation;
        for corner in 0..8 {
            let v = [
                if corner & 1 != 0 { bmax[0] } else { bmin[0] },
                if corner & 2 != 0 { bmax[1] } else { bmin[1] },
                if corner & 4 != 0 { bmax[2] } else { bmin[2] },
            ];
            let w = rotate(q, v.map(|x| x * b.scale));
            for k in 0..3 {
                lo[k] = lo[k].min(b.position[k] + w[k]);
                hi[k] = hi[k].max(b.position[k] + w[k]);
            }
        }
    }
    let size = std::array::from_fn(|k| (hi[k] - lo[k]).max(1e-4));
    // The sphere: the wider of the x and y extremes' spans, then grown.
    let by = |k: usize, max: bool| {
        let pick = members.iter().copied().reduce(|a, b| {
            let (pa, pb) = (built[a].position[k], built[b].position[k]);
            if (max && pb > pa) || (!max && pb < pa) { b } else { a }
        });
        pick.unwrap_or(members[0])
    };
    let span = |a: usize, b: usize| {
        let (pa, pb) = (built[a].position, built[b].position);
        let d = ((pb[0] - pa[0]).powi(2) + (pb[1] - pa[1]).powi(2) + (pb[2] - pa[2]).powi(2)).sqrt();
        (d + r * built[a].scale + r * built[b].scale, d)
    };
    let (ax, bx) = (by(0, false), by(0, true));
    let (ay, byy) = (by(1, false), by(1, true));
    let ((sx, dx), (sy, dy)) = (span(ax, bx), span(ay, byy));
    let (a, b, s, d) = if sx >= sy { (ax, bx, sx, dx) } else { (ay, byy, sy, dy) };
    let mut radius = s / 2.0;
    let (pa, pb) = (built[a].position, built[b].position);
    let (ra, rb) = (r * built[a].scale, r * built[b].scale);
    let f = if d > 0.0 { (rb - ra) / d + 0.5 } else { 0.5 };
    let mut centre: [f32; 3] = std::array::from_fn(|k| pa[k] + f * (pb[k] - pa[k]));
    for &i in members {
        let bi = &built[i];
        let q: [f32; 3] = std::array::from_fn(|k| bi.position[k] + bi.scale * c[k] - centre[k]);
        let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
        let e = bi.scale * r + len;
        if e > radius && len > 0.0 {
            let new = (radius + e) / 2.0;
            for k in 0..3 {
                centre[k] += q[k] * (e - new) / len;
            }
            radius = new;
        }
    }
    (lo, size, centre, radius)
}

fn read_set_definition(p: &mut dyn TagProvider, set: &TagRef, warnings: &mut Vec<String>) -> Option<ReachDecoratorSetDefinition> {
    let tag = read_tag(p, set, warnings)?;
    let root = tag.root();
    let real = |n: &str| root.read_real(n).unwrap_or(0.0);
    let mut def = ReachDecoratorSetDefinition {
        render_model: tag_ref_field(&root, "Base"),
        lod_models: [tag_ref_field(&root, "Lod2"), tag_ref_field(&root, "Lod3"), tag_ref_field(&root, "Lod4")],
        texture: tag_ref_field(&root, "texture"),
        render_flags: root.field("render flags").and_then(|f| f.flag_bits()).unwrap_or(0) as u8,
        render_shader: root.field("render shader").and_then(|f| f.enum_index()).unwrap_or(0) as u8,
        hanging: root.field("light sampling pattern").and_then(|f| f.enum_index()) == Some(1),
        cull_block_size: real("cull block size"),
        max_valid_lod: root.read_int_any("max valid lod").unwrap_or(-1) as i32,
        lods: std::array::from_fn(|k| DecoratorLod {
            start: real(&format!("start point{k}")),
            end: real(&format!("end point{k}")),
            scale: real(&format!("scale{k}")),
            offset: real(&format!("offset{k}")),
        }),
        type_meshes: root.field("decorator types").and_then(|f| f.as_block()).map(|b| b.iter().map(|t| t.read_int_any("mesh").unwrap_or(-1) as i32).collect()).unwrap_or_default(),
        ..ReachDecoratorSetDefinition::default()
    };
    drop(tag);
    let rm = def.render_model.as_ref().and_then(|r| read_tag(p, r, warnings))?;
    let root = rm.root();
    def.instance_placements = root
        .field("instance placements")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let q = e.read_point3d("position");
                    (e.read_real("scale").unwrap_or(1.0), [q.x, q.y, q.z])
                })
                .collect()
        })
        .unwrap_or_default();
    let c = read_compression_bounds_at_path(&root, "render geometry", 0);
    def.bounds = [[c.px_min, c.px_max], [c.py_min, c.py_max], [c.pz_min, c.pz_max]];
    Some(def)
}

/// Halo 4's decorator inputs over the scenario tree: Halo 4 keeps its
/// decorators in child scenarios (the kit's largest set is in a child,
/// 2-h4 §6.1), so every layer's `decorators[0].sets` is appended in merge
/// order `[inferred: the child merge appends the sets block of the one
/// element]`; the global transform is the first layer's that has a
/// `decorators` element. `layers` = the root then each merged child.
pub fn halo4_decorator_inputs_load(p: &mut dyn TagProvider, layers: &[std::sync::Arc<TagFile>]) -> ReachDecoratorInputs {
    let mut inputs = ReachDecoratorInputs { axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ..ReachDecoratorInputs::default() };
    let mut warnings = Vec::new();
    let mut first = true;
    for t in layers {
        let Some(d) = t.root().field("decorators").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { continue };
        if first {
            let v = |n: &str| {
                let x = d.read_vec3(n);
                [x.i, x.j, x.k]
            };
            inputs.offset = v("global offset");
            inputs.axes = [v("global x"), v("global y"), v("global z")];
            first = false;
        }
        let Some(sets) = d.field("sets").and_then(|f| f.as_block()) else { continue };
        for s in sets.iter() {
            let placements = s
                .field("placements")
                .and_then(|f| f.as_block())
                .map(|b| {
                    b.iter()
                        .map(|e| {
                            let byte = |name: &str| e.read_int_any(name).unwrap_or(0) as u8;
                            let tint = e.read_point3d("tint color");
                            ReachDecoratorPlacement {
                                position: e.read_point3d("position"),
                                type_index: byte("type index"),
                                motion_scale: byte("motion scale"),
                                ground_tint: byte("ground tint"),
                                flags: byte("flags"),
                                rotation: e.read_quat("rotation"),
                                scale: e.read_real("scale").unwrap_or(1.0),
                                tint: [tint.x, tint.y, tint.z],
                                original_point: e.read_point3d("original point"),
                                original_scale: e.read_point3d("original normal").x,
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();
            inputs.sets.push(ReachDecoratorSetInput { set: tag_ref_field(&s, "decorator set"), placements, definition: None });
        }
    }
    let mut cache: Vec<(String, Option<ReachDecoratorSetDefinition>)> = Vec::new();
    for s in &mut inputs.sets {
        let Some(r) = s.set.clone() else { continue };
        let key = r.path.to_ascii_lowercase();
        s.definition = match cache.iter().find(|(k, _)| *k == key) {
            Some((_, d)) => d.clone(),
            None => {
                let d = read_set_definition(p, &r, &mut warnings);
                cache.push((key, d.clone()));
                d
            }
        };
    }
    inputs.warnings = warnings;
    inputs
}

/// What lighting reads.
pub struct Halo4DecoratorLighting<'a> {
    pub mappings: &'a LevelSampling,
    pub sampling: &'a Halo4Sampling,
    /// Per scenario BSP.
    pub entries: &'a [Halo4DecoratorBspEntry],
}

/// `light_placement` (2-h4 §6.2): the colour and sun byte of one placement.
/// Without a lightmap: `lerp(tint, 0.3, g)`, sun = `sunlight minimum`.
/// With one: the ten rays of the set's pattern from the placement's model
/// box; each hit weighted `1/(|hit − position| + max(0.3·R, 1e-4))`,
/// dropped when its three DC terms are ≤ 0; light per channel the summed SH
/// along the mean normal over Σw (no hit: up, surface 0.5, red DC 0.5);
/// desaturated to the channels' mean unless the BSP or set says not; colour
/// = `lerp(tint, surface, g) × light`, the surface the hits' weighted
/// albedo. With the set's `check clear` flag (render flags bit 1) each
/// ray first samples from the model's centre to its start and takes that
/// sample when it hits; a ray is cast only while the last sample missed
/// (Sapien M `0x140BEAE60`, read in disassembly: the outcome register is
/// set once before the loop). Ray tables: M `0x141DE4EC0` (ground) and
/// `0x141DE4FE0` (hanging), equal to [`GROUND_RAYS`] / [`HANGING_RAYS`].
/// Returns `(colour, sun byte, sampled)`.
#[allow(clippy::too_many_arguments)]
fn light_placement(
    level: &Level,
    lighting: Option<&Halo4DecoratorLighting<'_>>,
    bsp: BspIndex,
    lit_bsp: bool,
    bytes: &[u8; 16],
    block_min: [f32; 3],
    block_size: [f32; 3],
    def: &ReachDecoratorSetDefinition,
) -> ([f32; 3], u8, Option<bool>) {
    // The packed placement read back (Sapien `0x140BEAE60`): the tint
    // `pow(byte/255, 2.2)` (`0x1404FBF60`), the ground byte, the UHenD3N
    // position × block size + block min (`0x1406A58D0`), the quaternion
    // `signed byte·√5/127` (bytes 11, 10, 9, 8 → i, j, k, w) with scale
    // `|q|²`.
    let tint_linear = |b: u8| {
        let x = (f32::from(b) / 255.0).max(0.0);
        (if x >= 1.0 { 1.0 } else { x }).powf(2.2)
    };
    let tint = [12, 13, 14].map(|i| tint_linear(bytes[i]));
    let g = f32::from(bytes[15]) / 255.0;
    let u = crate::decorators::decorator_bake_reach::unpack_uhend3n(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    let position: [f32; 3] = std::array::from_fn(|k| u[k] * block_size[k] + block_min[k]);
    let qc = [11, 10, 9, 8].map(|i| (f32::from(bytes[i] as i8) * 5f32.sqrt()) / 127.0);
    let scale = ((qc[1] * qc[1] + qc[0] * qc[0]) + qc[2] * qc[2]) + qc[3] * qc[3];
    let rotation = RealQuaternion { i: qc[0], j: qc[1], k: qc[2], w: qc[3] };
    let entry = lighting.and_then(|l| l.entries.get(usize::from(bsp))).copied().unwrap_or_default();
    let sun_min = entry.sunlight_minimum.clamp(0.0, 1.0);
    let lerp = |a: f32, b: f32| a + (b - a) * g;
    let (Some(l), true) = (lighting, lit_bsp) else {
        return (tint.map(|t| lerp(t, 0.3)), sun_byte(sun_min, 0.0), None);
    };
    let (bmin, bmax, c, r) = model_box(def);
    let rows = if def.hanging { &HANGING_RAYS } else { &GROUND_RAYS };
    let check_clear = def.render_flags & 2 != 0;
    let centre_world = {
        let w = rotate(rotation, c.map(|x| x * scale));
        RealPoint3d { x: position[0] + w[0], y: position[1] + w[1], z: position[2] + w[2] }
    };
    let mut sum_sh = [[0.0f32; 9]; 3];
    let mut sum_n = [0.0f32; 3];
    let mut sum_albedo = [0.0f32; 3];
    let mut sum_w = 0.0f32;
    let mut sum_sun = 0.0f32;
    // The last sample's outcome carries over from ray to ray (Sapien M
    // `0x140BEB299` sets it to 2 once, before the loop): without the clear
    // check, once a ray has hit, the later rays are not cast and the last
    // hit is taken again.
    let mut last: Option<Halo4Sample> = None;
    for (point, dir, length) in rows.iter() {
        let local: [f32; 3] = std::array::from_fn(|k| bmin[k] + point[k] * (bmax[k] - bmin[k]));
        let w = rotate(rotation, local.map(|x| x * scale));
        let start = RealPoint3d { x: position[0] + w[0], y: position[1] + w[1], z: position[2] + w[2] };
        let cast = |from: RealPoint3d, v: RealVector3d| {
            // Any outcome but 0 is a miss here (M `0x140BEB55D` tests the
            // code against zero; a BSP without a lightmap returns 4).
            let (outcome, s) = halo4_sample(level, l.mappings, l.sampling, from, v);
            s.filter(|_| outcome == Halo4SampleOutcome::Success)
        };
        if check_clear {
            // The clear check: from the model's centre to the ray's start; a
            // hit there is the ray's sample (M `0x140BEB4EC`–`0x140BEB560`).
            let v = RealVector3d { i: start.x - centre_world.x, j: start.y - centre_world.y, k: start.z - centre_world.z };
            last = cast(centre_world, v);
        }
        if last.is_none() {
            let d = rotate(rotation, *dir).map(|x| x * length * r * scale);
            last = cast(start, RealVector3d { i: d[0], j: d[1], k: d[2] });
        }
        let Some(s) = last.as_ref() else { continue };
        let sh = vmf_to_linear_sh(&s.vmf);
        if sh[0][0] <= 0.0 && sh[1][0] <= 0.0 && sh[2][0] <= 0.0 {
            continue;
        }
        let hit = [s.position.x, s.position.y, s.position.z];
        let dist = ((hit[0] - position[0]).powi(2) + (hit[1] - position[1]).powi(2) + (hit[2] - position[2]).powi(2)).sqrt();
        let wgt = 1.0 / (dist + (0.3 * r).max(1e-4));
        for ch in 0..3 {
            for k in 0..9 {
                sum_sh[ch][k] += wgt * sh[ch][k];
            }
        }
        let albedo = surface_albedo(l.sampling, s);
        for k in 0..3 {
            sum_n[k] += wgt * s.normal[k];
            sum_albedo[k] += wgt * albedo[k];
        }
        sum_sun += wgt * s.vmf[1][3];
        sum_w += wgt;
    }
    let sampled = sum_w > 0.0;
    let (light, sun) = if sampled {
        let len = (sum_n[0] * sum_n[0] + sum_n[1] * sum_n[1] + sum_n[2] * sum_n[2]).sqrt().max(1e-6);
        (sh_evaluate(&sum_sh, sum_n.map(|v| v / len)).map(|v| v / sum_w), sum_sun / sum_w)
    } else {
        let mut sh = [[0.0f32; 9]; 3];
        sh[0][0] = 0.5;
        (sh_evaluate(&sh, [0.0, 0.0, 1.0]), 0.0)
    };
    let desaturate = !entry.do_not_desaturate && def.render_flags & 16 == 0;
    let light = if desaturate {
        let m = ((light[0] + light[1] + light[2]) / 3.0).max(0.0);
        [m; 3]
    } else {
        light
    };
    // The surface: the hits' weighted albedo; 0.5 grey without a hit.
    let surface: [f32; 3] = if sampled { sum_albedo.map(|a| a / sum_w) } else { [0.5; 3] };
    let colour = std::array::from_fn(|k| lerp(tint[k], surface[k]) * light[k]);
    (colour, sun_byte(sun_min, sun), Some(sampled))
}

/// The sun byte (Sapien `0x140BEBAF5`): the sunlight minimum unless the
/// sun is above it, × 255, truncated with no clamp (`cvttss2si`, low byte;
/// out of range 0).
fn sun_byte(minimum: f32, sun: f32) -> u8 {
    let v = if minimum - sun >= 0.0 { minimum } else { sun } * 255.0;
    if v.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&v) { 0 } else { v as i32 as u8 }
}

/// A sample's surface albedo as `light_placement` weighs it (+228): the
/// sampler's `sample_diffuse_textures`
/// ([`crate::geometry::material_albedo_halo4`]). Without the materials
/// loaded ([`Halo4Sampling::albedo`] unset), the 0.5 grey of the no-hit
/// fallback.
fn surface_albedo(sampling: &Halo4Sampling, s: &Halo4Sample) -> [f32; 3] {
    if sampling.albedo.is_some() { s.albedo } else { [0.5; 3] }
}

/// Rebuild and light every active BSP's decorators. `inputs` from [`halo4_decorator_inputs_load`];
/// `lighting` `None` leaves every placement on the no-lightmap rule.
pub fn halo4_decorator_bake(level: &Level, inputs: &ReachDecoratorInputs, lighting: Option<&Halo4DecoratorLighting<'_>>) -> Halo4Decorators {
    halo4_decorator_bake_threads(level, inputs, lighting, 0)
}

/// [`halo4_decorator_bake`] lighting on `threads` threads (0: the machine's
/// parallelism; the result is the same for any count).
pub fn halo4_decorator_bake_threads(level: &Level, inputs: &ReachDecoratorInputs, lighting: Option<&Halo4DecoratorLighting<'_>>, threads: usize) -> Halo4Decorators {
    let mut out = Halo4Decorators::default();
    // A zero-length global axis resets all three (the block postprocess, M
    // `0x140450370`).
    let axes = if inputs.axes.iter().any(|a| a.iter().all(|c| *c == 0.0)) { [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] } else { inputs.axes };
    let mut owned: Vec<Vec<bool>> = inputs.sets.iter().map(|s| vec![false; s.placements.len()]).collect();
    for b in &level.bsps {
        let mut bsp_out = Halo4BspDecorators { bsp: b.index, clusters: vec![Vec::new(); b.structure.clusters.len()], ..Halo4BspDecorators::default() };
        let Some(collision) = level.collision.bsp(b.index) else {
            out.warnings.push(format!("bsp {}: no collision, decorators not placed", b.index));
            out.bsps.push(bsp_out);
            continue;
        };
        let lit_bsp = b.lightmap.is_some();
        for (si, set) in inputs.sets.iter().enumerate() {
            let Some(def) = set.definition.as_ref() else { continue };
            let block_size = def.cull_block_size.clamp(0.5, 100.0);
            let max_cells = if def.render_flags & 8 != 0 { 31 } else { 10 };
            let mut built: Vec<Built> = Vec::new();
            let mut by_cluster: Vec<(u16, Vec<usize>)> = Vec::new();
            for (pi, p) in set.placements.iter().enumerate() {
                if owned[si][pi] {
                    continue;
                }
                let Some(&mesh) = def.type_meshes.get(usize::from(p.type_index)) else {
                    bsp_out.dropped_bad_type += 1;
                    continue;
                };
                let Some(&(iscale, ipos)) = usize::try_from(mesh).ok().and_then(|m| def.instance_placements.get(m)) else {
                    bsp_out.dropped_bad_type += 1;
                    continue;
                };
                let (position, scale) = halo4_adjust_placement(p, iscale, ipos, inputs.offset, axes);
                let up = rotate(p.rotation, [0.0, 0.0, 1.0]);
                let leaf = (0..5).find_map(|n| {
                    let k = 0.05 * n as f32;
                    collision.structure.bsp3d_test_point(RealPoint3d { x: position[0] + up[0] * k, y: position[1] + up[1] * k, z: position[2] + up[2] * k })
                });
                let Some(cluster) = leaf.and_then(|l| collision.cluster_of_leaf(l)) else {
                    bsp_out.dropped_no_leaf += 1;
                    continue;
                };
                owned[si][pi] = true;
                built.push(Built { position, scale, placement: pi, mesh: mesh as u8 });
                let i = built.len() - 1;
                match by_cluster.iter_mut().find(|(c, _)| *c == cluster) {
                    Some((_, v)) => v.push(i),
                    None => by_cluster.push((cluster, vec![i])),
                }
            }
            if built.is_empty() {
                continue;
            }
            let runtime_set = bsp_out.sets.len();
            bsp_out.sets.push(si);
            by_cluster.sort_by_key(|(c, _)| *c);
            // The build clears every cluster's `decorators are lit` bit
            // (Sapien `0x140583BB0`, `&= ~0x10` at cluster +36), so every
            // placement is lit. Packed first; the light reads the packed
            // bytes, placements in parallel.
            let mut jobs: Vec<([u8; 16], [f32; 3], [f32; 3])> = Vec::with_capacity(built.len());
            for (cluster, members) in &by_cluster {
                for block in grid(members, &built, block_size, max_cells) {
                    let (lo, size, centre, radius) = block_bounds(&block, &built, &set.placements, def);
                    let byte_offset = (jobs.len() * 16) as u32;
                    for &i in &block {
                        let bi = &built[i];
                        let p = &set.placements[bi.placement];
                        let rel: [f32; 3] = std::array::from_fn(|k| (bi.position[k] - lo[k]) / size[k]);
                        let mut bytes = [0u8; 16];
                        bytes[0..4].copy_from_slice(&pack_uhend3n(rel).to_le_bytes());
                        bytes[6] = p.motion_scale;
                        bytes[7] = bi.mesh;
                        bytes[8..12].copy_from_slice(&halo4_pack_quaternion(p.rotation, bi.scale));
                        for k in 0..3 {
                            bytes[12 + k] = tint_byte(p.tint[k]);
                        }
                        bytes[15] = p.ground_tint;
                        jobs.push((bytes, lo, size));
                    }
                    if let Some(list) = bsp_out.clusters.get_mut(usize::from(*cluster)) {
                        list.push(Halo4DecoratorBlock { count: block.len() as u16, set: runtime_set as u8, byte_offset, bounds_min: lo, bounds_size: size, center: centre, radius });
                    }
                }
            }
            let lights = crate::decorators::par_map(&jobs, threads, |(bytes, lo, size)| light_placement(level, lighting, b.index, lit_bsp, bytes, *lo, *size, def));
            let mut buffer: Vec<u8> = Vec::with_capacity(jobs.len() * 16);
            for ((bytes, _, _), (colour, sun, sampled)) in jobs.iter().zip(lights) {
                match sampled {
                    Some(true) => bsp_out.lit += 1,
                    Some(false) => {
                        bsp_out.lit += 1;
                        bsp_out.lit_without_samples += 1;
                    }
                    None => {}
                }
                let mut bytes = *bytes;
                bytes[4] = sun;
                bytes[5] = 0;
                bytes[12..16].copy_from_slice(&halo4_pack_rgbk(colour));
                buffer.extend_from_slice(&bytes);
            }
            bsp_out.placed += built.len();
            bsp_out.buffers.push(buffer);
        }
        out.bsps.push(bsp_out);
    }
    out.warnings.push(
        "decorators: model start indices (mesh sort) are not built"
            .into(),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgbk_and_quaternion_packing() {
        // max 1 → K = floor(9)/8 = 1.125.
        assert_eq!(halo4_pack_rgbk([1.0, 0.5, 0.0]), [226, 113, 0, 9]);
        // A bright colour keeps its ratio through K.
        let b = halo4_pack_rgbk([20.0, 10.0, 0.0]);
        assert_eq!(b[3], 161);
        // Identity rotation at scale 1: w = round(127/√5) = 57.
        let q = halo4_pack_quaternion(RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }, 1.0);
        assert_eq!(q, [57, 0, 0, 0]);
        // Reach's √2 normalisation would give 90: must disagree.
        assert_ne!(q[0], 90);
    }

    /// The rows as Sapien M `0x141DE4EC0` / `0x141DE4FE0` hold them (read
    /// as f32 from the MCC binary). Control: Halo 3's tables are the same
    /// constants, so a row swapped between the two patterns must differ.
    #[test]
    fn ray_tables_match_the_mcc_binary() {
        let ground: [f32; 70] = [
            0.5, 0.5, 0.9, 0.0, 0.0, -1.0, 2.8, 0.5, 0.5, 0.1, 0.0, 0.0, 1.0, 2.0, 0.5, 0.1, 0.5, 0.0, 1.0, 0.0, 2.0, 0.5, 0.9, 0.5, 0.0, -1.0, 0.0, 2.0, 0.1,
            0.5, 0.5, 1.0, 0.0, 0.0, 2.0, 0.9, 0.5, 0.5, -1.0, 0.0, 0.0, 2.0, 0.9, 0.5, 0.9, 0.0, 0.0, -1.0, 2.8, 0.1, 0.5, 0.9, 0.0, 0.0, -1.0, 2.8, 0.5, 0.9,
            0.9, 0.0, 0.0, -1.0, 2.8, 0.5, 0.1, 0.9, 0.0, 0.0, -1.0, 2.8,
        ];
        let hanging: [f32; 70] = [
            0.1, 0.5, 0.9, 1.0, 0.0, -0.1, 1.5, 0.9, 0.5, 0.9, -1.0, 0.0, -0.1, 1.5, 0.5, 0.1, 0.9, 0.0, 1.0, -0.1, 1.5, 0.5, 0.9, 0.9, 0.0, -1.0, -0.1, 1.5,
            0.1, 0.1, 0.8, 0.7, 0.7, 0.3, 1.5, 0.9, 0.9, 0.8, -0.7, -0.7, 0.3, 1.5, 0.1, 0.9, 0.8, 0.7, -0.7, 0.3, 1.5, 0.9, 0.1, 0.8, -0.7, 0.7, 0.1, 1.5, 0.5,
            0.5, 0.7, 0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.9, 0.0, 0.0, -1.0, 2.0,
        ];
        let flat = |t: &[([f32; 3], [f32; 3], f32); 10]| t.iter().flat_map(|(p, d, l)| p.iter().chain(d.iter()).copied().chain([*l])).collect::<Vec<f32>>();
        assert_eq!(flat(&GROUND_RAYS), ground.to_vec());
        assert_eq!(flat(&HANGING_RAYS), hanging.to_vec());
        assert_ne!(flat(&GROUND_RAYS), hanging.to_vec());
    }

    #[test]
    fn adjust_clamps_scale_at_five() {
        let p = ReachDecoratorPlacement { scale: 4.0, rotation: RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }, ..ReachDecoratorPlacement::default() };
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (pos, s) = halo4_adjust_placement(&p, 2.0, [1.0, 0.0, 0.0], [0.0, 0.0, 10.0], identity);
        assert_eq!(s, 5.0);
        assert_eq!(pos, [1.0, 0.0, 10.0]);
    }

    #[test]
    fn linear_sh_evaluates_as_the_lobe() {
        let v: Halo4Vmf = [[0.0, 0.0, 1.0, 0.5], [2.0, 2.0, 2.0, 1.0], [0.0; 4], [0.0, 0.0, 0.0, 1.0]];
        let sh = vmf_to_linear_sh(&v);
        let up = sh_evaluate(&sh, [0.0, 0.0, 1.0])[0];
        let fc0 = crate::geometry::geometry_sampling_halo4::fc0();
        let fc1 = crate::geometry::geometry_sampling_halo4::fc1();
        assert!((up - 2.0 * (fc1 + fc0 * 0.5)).abs() < 1e-5);
    }
}
