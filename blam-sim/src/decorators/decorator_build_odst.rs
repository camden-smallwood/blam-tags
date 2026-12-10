//! ODST's decorator runtime build: scenario placements → per BSP the
//! decorator sets, one 16-byte instance buffer per set and per cluster the
//! decorator groups, built at BSP load and never lit. Package O-E.
//!
//! Ported from `structure_bsp_build_decorators_from_scenario_mcc` (ODST
//! `atlas_tag_test.exe` `0x140504580`, run on BSP activation when not in the
//! editor from `0x140506920`), the placement transform `0x140726DD0` and the
//! instance packer `0x140502CA0`. Ares is a cache build and has no
//! counterpart (the cache already holds the runtime blocks; 2-odst §6
//! "tag-vs-cache"); its `render_structure.cpp:672` is the reader of the same
//! blocks. Halo 3's tool bake (E-G's [`crate::decorators::decorator_bake`])
//! is the nearest relative; the differences, all read:
//!
//! - only `decorators[0]` is read, with its `global offset` and `global
//!   x/y/z` as stored (no identity fallback);
//! - the transform restores `original point` and the scale (kept in
//!   `original normal.i`) when placement flag bit 1 is set, else saves them,
//!   then adds the rotated instance offset, applies the global axes and
//!   clamps `scale × instance scale` to `[0.001, 2]`;
//! - a placement whose point is in no leaf is nudged along its rotated up
//!   by `2ⁿ × 0.05 × R`, n = 1..4 (R the render model's compression-box
//!   radius); Halo 3's bake nudges by `0.05 × step`;
//! - ownership: a placement whose stored `runtime bsp index` names a lower
//!   BSP is skipped unless this BSP's `cloned bsp flags` name it; otherwise
//!   this BSP takes it (the stored index is the kit's, -1 in every kit tag
//!   read);
//! - the group sphere takes the extreme-x pair or the extreme-y pair by
//!   their whole diameter (`len + R·sa + R·sb`), the y pair on a tie, with
//!   the centre at `a + (b − a)·((R·sb − R·sa)/max(len, 1e-4) + 0.5)`; the
//!   extremes are the first placement to reach each bound;
//! - no light rays, no instance is removed, no sort by mesh and no
//!   per-mesh start indices: the group's `+48` block is left empty, so
//!   ODST's `render_decorators` (`0x14093F690`) draws each group as one
//!   instanced draw of mesh 0's part;
//! - instance bytes: positions clamp to 65,535 (Halo 3 65,534); the
//!   quaternion is `floor(clamp(c·√clamp(s, −2, 2)·127/√2, ±127) + 0.5)` as
//!   signed integers packed `i + 256j + 65536k + 2²⁴w` in 32-bit arithmetic
//!   (a negative component borrows from the next byte); colour
//!   `trunc(srgb(tint)·255)` (`0x14062E4B0`: linear below 0.0031308, else
//!   `1.055·x^0.41666666 − 0.055`, clamped to [0, 1]); byte 15 the ground
//!   tint.

// Instance bytes are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::TagStruct;
use blam_tags::geometry::read_compression_bounds_at_path;
use blam_tags::math::{RealPoint3d, RealQuaternion};

use crate::decorators::decorator_bake::{BspDecorators, DecoratorGlobalTransform, DecoratorGroup, DecoratorGroups, InstancePlacement};
use crate::geometry::geometry_sampling::{quaternion_basis, read_tag};
use crate::scenario::scenario_zone_state::{Level, LoadedBsp};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

// ---------------------------------------------------------------- inputs

/// A scenario decorator placement as ODST's build reads it (80 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OdstDecoratorPlacement {
    pub position: RealPoint3d,
    /// `+12`, read unsigned.
    pub type_index: u8,
    pub motion_scale: u8,
    pub ground_tint: u8,
    /// `+15`; bit 1 marks a placement already transformed.
    pub flags: u8,
    pub rotation: RealQuaternion,
    pub scale: f32,
    /// Linear RGB.
    pub tint: [f32; 3],
    pub original_point: RealPoint3d,
    /// `original normal.i`, where the transform keeps the scale.
    pub original_scale: f32,
    /// `runtime bsp index` as stored (-1: none).
    pub runtime_bsp: i8,
}

/// What the build reads of a `decorator_set` and its render model.
#[derive(Debug, Clone, Default)]
pub struct OdstDecoratorSetDefinition {
    pub render_model: Option<TagRef>,
    /// `cull block size`, clamped to [3, 100] by the build.
    pub cull_block_size: f32,
    /// `decorator types[t].mesh`.
    pub type_meshes: Vec<i32>,
    pub instance_placements: Vec<InstancePlacement>,
    /// `√(max(|x0|,|x1|)² + …)` over the render model's `compression
    /// info[0]` box.
    pub model_radius: f32,
}

/// One `decorators[0]/sets` element after the merge.
#[derive(Debug, Clone, Default)]
pub struct OdstDecoratorSetInput {
    pub set: Option<TagRef>,
    pub placements: Vec<OdstDecoratorPlacement>,
    /// `None` when the set or its render model will not read (the build logs
    /// and ignores its placements).
    pub definition: Option<OdstDecoratorSetDefinition>,
}

/// What the build reads beyond the [`Level`].
#[derive(Debug, Clone, Default)]
pub struct OdstDecoratorInputs {
    pub sets: Vec<OdstDecoratorSetInput>,
    /// `decorators[0]`'s global offset and axes.
    pub transform: DecoratorGlobalTransform,
    /// Per scenario BSP, its `cloned bsp flags`.
    pub cloned_bsp_flags: Vec<u32>,
    pub warnings: Vec<String>,
}

fn same_ref(a: &Option<TagRef>, b: &Option<TagRef>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.group == b.group && a.path.eq_ignore_ascii_case(&b.path),
        _ => false,
    }
}

fn byte(e: &TagStruct<'_>, name: &str) -> u8 {
    e.read_int_any(name).unwrap_or(0) as u8
}

/// `decorators[0]` of one layer into `inputs`: its sets merged with the ones
/// read so far by tag, placements appended (the merge `scenario_load_resources`
/// `0x1404EEB70` does for the primary and per-BSP decorator resources:
/// 2-odst §2.1, h100's set 0 is the sum of its layers). The transform is the
/// first layer's.
fn read_layer(root: &TagStruct<'_>, inputs: &mut OdstDecoratorInputs, first: bool) {
    let Some(d) = root.field("decorators").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { return };
    if first {
        let v = |n: &str| {
            let x = d.read_vec3(n);
            [x.i, x.j, x.k]
        };
        inputs.transform = DecoratorGlobalTransform { offset: v("global offset"), axes: [v("global x"), v("global y"), v("global z")] };
    }
    let Some(sets) = d.field("sets").and_then(|f| f.as_block()) else { return };
    for s in sets.iter() {
        let set = tag_ref_field(&s, "decorator set");
        let placements: Vec<OdstDecoratorPlacement> = s
            .field("placements")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|e| {
                        let tint = e.read_point3d("tint color");
                        OdstDecoratorPlacement {
                            position: e.read_point3d("position"),
                            type_index: byte(&e, "type index"),
                            motion_scale: byte(&e, "motion scale"),
                            ground_tint: byte(&e, "ground tint"),
                            flags: byte(&e, "flags"),
                            rotation: e.read_quat("rotation"),
                            scale: e.read_real("scale").unwrap_or(0.0),
                            tint: [tint.x, tint.y, tint.z],
                            original_point: e.read_point3d("original point"),
                            original_scale: e.read_point3d("original normal").x,
                            runtime_bsp: e.read_int_any("runtime bsp index").unwrap_or(-1) as i8,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        match inputs.sets.iter_mut().find(|x| same_ref(&x.set, &set)) {
            Some(x) => x.placements.extend(placements),
            None => inputs.sets.push(OdstDecoratorSetInput { set, placements, definition: None }),
        }
    }
}

/// A set's definition: cull block size, types, and its render model's
/// instance placements and box radius.
fn set_definition(p: &mut dyn TagProvider, set: &TagRef, warnings: &mut Vec<String>) -> Option<OdstDecoratorSetDefinition> {
    let tag = read_tag(p, set, warnings)?;
    let root = tag.root();
    let mut def = OdstDecoratorSetDefinition {
        render_model: tag_ref_field(&root, "render model"),
        cull_block_size: root.read_real("cull block size").unwrap_or(0.0),
        type_meshes: root
            .field("decorator types")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|t| t.read_int_any("mesh").unwrap_or(-1) as i32).collect())
            .unwrap_or_default(),
        ..OdstDecoratorSetDefinition::default()
    };
    drop(tag);
    let Some(rm) = def.render_model.as_ref().and_then(|r| read_tag(p, r, warnings)) else {
        warnings.push(format!("decorators: no render model for decorator set {} - ignoring placements", set.path));
        return None;
    };
    let root = rm.root();
    def.instance_placements = root
        .field("instance placements")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let q = e.read_point3d("position");
                    InstancePlacement { position: [q.x, q.y, q.z], scale: e.read_real("scale").unwrap_or(1.0) }
                })
                .collect()
        })
        .unwrap_or_default();
    let c = read_compression_bounds_at_path(&root, "render geometry", 0);
    let x = c.px_min.abs().max(c.px_max.abs());
    let y = c.py_min.abs().max(c.py_max.abs());
    let z = c.pz_min.abs().max(c.pz_max.abs());
    def.model_radius = ((y * y + x * x) + z * z).sqrt();
    Some(def)
}

/// The scenario's `decorators[0]`, from its `scenario_decorators_resource`
/// tags in merge order where it merged any (the resource wins), else its
/// own; each set's definition; each BSP's `cloned bsp flags`.
pub fn odst_decorator_inputs_load(p: &mut dyn TagProvider, level: &Level) -> OdstDecoratorInputs {
    let m = &level.scenario;
    let mut inputs = OdstDecoratorInputs::default();
    let scenario = read_tag(p, &TagRef { group: "scenario".into(), path: m.path.clone() }, &mut inputs.warnings);
    if let Some(s) = &scenario {
        inputs.cloned_bsp_flags = s
            .root()
            .field("structure bsps")
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|e| e.read_int_any("cloned bsp flags").unwrap_or(0) as u32).collect())
            .unwrap_or_default();
    }
    let resources: Vec<TagRef> = m
        .merges
        .sources
        .iter()
        .filter(|s| s.group == "scenario_decorators_resource")
        .map(|s| TagRef { group: s.group.clone(), path: s.path.clone() })
        .collect();
    if resources.is_empty() {
        if let Some(s) = &scenario {
            read_layer(&s.root(), &mut inputs, true);
        }
    } else {
        drop(scenario);
        let mut first = true;
        for r in &resources {
            if let Some(t) = read_tag(p, r, &mut inputs.warnings) {
                read_layer(&t.root(), &mut inputs, first);
                first = false;
            }
        }
    }
    let mut warnings = std::mem::take(&mut inputs.warnings);
    for set in &mut inputs.sets {
        set.definition = set.set.as_ref().and_then(|r| set_definition(p, r, &mut warnings));
    }
    inputs.warnings = warnings;
    inputs
}

// ---------------------------------------------------------------- encoding

/// `0x14062E4B0`: linear → sRGB, clamped to [0, 1].
pub fn odst_linear_to_srgb(a: f32) -> f32 {
    let x = a.max(0.0);
    if x >= 1.0 {
        // pow(1, k) = 1.
        return 1.055 - 0.055;
    }
    if x < 0.003_130_8 {
        return x * 12.92;
    }
    x.powf(0.416_666_66) * 1.055 - 0.055
}

fn rotate(q: RealQuaternion, v: [f32; 3]) -> [f32; 3] {
    let [f, l, u] = quaternion_basis(q);
    [0, 1, 2].map(|k| v[0] * f[k] + v[1] * l[k] + v[2] * u[k])
}

/// A placement's world position and scale after `0x140726DD0`: from
/// `original point` / `original normal.i` when flag bit 1 is set, else as
/// stored; plus the rotated instance offset; through the global axes; scale
/// × the instance placement's, clamped to [0.001, 2].
pub fn odst_placement_transform(pl: &OdstDecoratorPlacement, instance: &InstancePlacement, g: &DecoratorGlobalTransform) -> ([f32; 3], f32) {
    let (p, s) = if pl.flags & 2 != 0 { (pl.original_point, pl.original_scale) } else { (pl.position, pl.scale) };
    let o = rotate(pl.rotation, instance.position);
    let v = [o[0] + p.x, o[1] + p.y, o[2] + p.z];
    let position = [0, 1, 2].map(|k| g.offset[k] + v[0] * g.axes[0][k] + v[1] * g.axes[1][k] + v[2] * g.axes[2][k]);
    let scale = (s * instance.scale).max(0.001);
    (position, if scale >= 2.0 { 2.0 } else { scale })
}

/// The 16 bytes of an instance (`0x140502CA0`) against its group's minimum
/// and scale (module doc).
#[allow(clippy::too_many_arguments)]
pub fn odst_encode_instance(
    position: [f32; 3],
    bounds_min: [f32; 3],
    bounds_scale: [f32; 3],
    motion: u8,
    mesh: u8,
    rotation: RealQuaternion,
    scale: f32,
    tint: [f32; 3],
    ground_tint: u8,
) -> [u8; 16] {
    let mut out = [0u8; 16];
    for k in 0..3 {
        let v = ((position[k] - bounds_min[k]) / bounds_scale[k]).max(0.0);
        let v = if v >= 65535.0 { 65535.0 } else { v };
        out[2 * k..2 * k + 2].copy_from_slice(&(v as u16).to_le_bytes());
    }
    out[7] = mesh;
    out[6] = motion;
    let x = scale.max(-2.0);
    let x = if x >= 2.0 { 2.0 } else { x };
    let f = x.sqrt();
    let sqrt2 = 2.0f32.sqrt();
    let c = [rotation.i, rotation.j, rotation.k, rotation.w].map(|c| {
        let v = (f * c * 127.0 / sqrt2).max(-127.0);
        let v = if v >= 127.0 { 127.0 } else { v };
        (v + 0.5).floor() as i32
    });
    let packed = c[0].wrapping_add(c[1].wrapping_add(c[2].wrapping_add(c[3] << 8) << 8) << 8);
    out[8..12].copy_from_slice(&packed.to_le_bytes());
    for k in 0..3 {
        out[12 + k] = (odst_linear_to_srgb(tint[k]) * 255.0) as i32 as u8;
    }
    out[15] = ground_tint;
    out
}

/// The quaternion an instance carries, as signed bytes: what the bytes
/// hold without the packing's borrows.
pub fn odst_decode_quaternion(b: &[u8; 16]) -> [f32; 4] {
    let v = i32::from_le_bytes([b[8], b[9], b[10], b[11]]);
    // Undo the borrows: take each component as the signed value of its
    // byte plus the carry the next byte lent.
    let mut rest = v;
    let mut out = [0.0f32; 4];
    for o in &mut out {
        let low = (rest & 0xFF) as u8 as i8 as i32;
        *o = low as f32 / 127.0;
        rest = (rest - low) >> 8;
    }
    out
}

/// An instance's position as the shader decodes it: `min + u16 · scale`.
pub fn odst_decode_position(bytes: &[u8; 16], group: &DecoratorGroup) -> [f32; 3] {
    [0, 1, 2].map(|k| group.bounds_min[k] + f32::from(u16::from_le_bytes([bytes[2 * k], bytes[2 * k + 1]])) * group.bounds_scale[k])
}

// ---------------------------------------------------------------- the build

/// `clamp(ceil(extent/S), 1, 10)` cells of `max(extent/n, 1e-4)`.
fn cells(lo: f32, hi: f32, s: f32) -> (i32, f32) {
    let extent = hi - lo;
    let n = ((extent / s).ceil() as i32).clamp(1, 10);
    (n, (extent / n as f32).max(0.0001))
}

fn cell_index(v: f32, lo: f32, cell: f32, n: i32) -> usize {
    ((((v - lo) / cell).floor()) as i32).clamp(0, n - 1) as usize
}

/// A range over a set of values: the first sets both ends.
#[derive(Debug, Clone, Copy, Default)]
struct Range {
    lo: f32,
    hi: f32,
    count: u32,
}

impl Range {
    fn add(&mut self, v: f32) {
        if self.count == 0 {
            self.lo = v;
            self.hi = v;
        } else {
            self.lo = self.lo.min(v);
            self.hi = self.hi.max(v);
        }
        self.count += 1;
    }
}

/// A group of one set under construction.
#[derive(Debug, Clone)]
struct GroupBuild {
    cluster: usize,
    /// Index in its cluster's group list.
    slot: usize,
    min: [f32; 3],
    max: [f32; 3],
    /// Placement indices of the extremes: min x, max x, min y, max y.
    extremes: [usize; 4],
}

/// One set's members (placement index, cluster) into groups: per cluster
/// (ascending) columns over x, rows over y within each column's range,
/// layers over z within each (column, row)'s range; a group per cell, in
/// the order its first placement is met. Returns the groups and each
/// member's group.
fn group_set(members: &[(usize, u16)], pos: &[[f32; 3]], s: f32, cluster_slots: &mut [usize]) -> (Vec<GroupBuild>, Vec<usize>) {
    let mut groups: Vec<GroupBuild> = Vec::new();
    let mut member_group = vec![usize::MAX; members.len()];
    let mut clusters: Vec<u16> = members.iter().map(|m| m.1).collect();
    clusters.sort_unstable();
    clusters.dedup();
    for c in clusters {
        let in_c: Vec<usize> = (0..members.len()).filter(|&i| members[i].1 == c).collect();
        let mut xr = Range::default();
        for &i in &in_c {
            xr.add(pos[members[i].0][0]);
        }
        let (nx, cx) = cells(xr.lo, xr.hi, s);
        let col: Vec<usize> = in_c.iter().map(|&i| cell_index(pos[members[i].0][0], xr.lo, cx, nx)).collect();
        let mut yr = [Range::default(); 10];
        for (k, &i) in in_c.iter().enumerate() {
            yr[col[k]].add(pos[members[i].0][1]);
        }
        let ycells: Vec<(i32, f32)> = (0..nx as usize).map(|c| cells(yr[c].lo, yr[c].hi, s)).collect();
        let row: Vec<usize> = in_c
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let (n, cell) = ycells[col[k]];
                cell_index(pos[members[i].0][1], yr[col[k]].lo, cell, n)
            })
            .collect();
        let mut zr = [Range::default(); 100];
        for (k, &i) in in_c.iter().enumerate() {
            zr[row[k] + 10 * col[k]].add(pos[members[i].0][2]);
        }
        let mut by_key: Vec<Option<usize>> = vec![None; 1000];
        for (k, &i) in in_c.iter().enumerate() {
            let rc = row[k] + 10 * col[k];
            let (n, cell) = cells(zr[rc].lo, zr[rc].hi, s);
            let layer = cell_index(pos[members[i].0][2], zr[rc].lo, cell, n);
            let key = layer + 10 * rc;
            let pi = members[i].0;
            let p = pos[pi];
            let g = match by_key[key] {
                Some(g) => g,
                None => {
                    let slot = cluster_slots[usize::from(c)];
                    cluster_slots[usize::from(c)] += 1;
                    groups.push(GroupBuild { cluster: usize::from(c), slot, min: [f32::MAX; 3], max: [-f32::MAX; 3], extremes: [pi; 4] });
                    by_key[key] = Some(groups.len() - 1);
                    groups.len() - 1
                }
            };
            let gb = &mut groups[g];
            // Strict comparisons: the first placement to reach a bound keeps it.
            if gb.min[0] > p[0] {
                gb.min[0] = p[0];
                gb.extremes[0] = pi;
            }
            if p[0] > gb.max[0] {
                gb.max[0] = p[0];
                gb.extremes[1] = pi;
            }
            if gb.min[1] > p[1] {
                gb.min[1] = p[1];
                gb.extremes[2] = pi;
            }
            if p[1] > gb.max[1] {
                gb.max[1] = p[1];
                gb.extremes[3] = pi;
            }
            gb.min[2] = gb.min[2].min(p[2]);
            gb.max[2] = gb.max[2].max(p[2]);
            member_group[i] = g;
        }
    }
    (groups, member_group)
}

/// The group's starting sphere from its extreme pairs (module doc).
fn group_sphere(g: &GroupBuild, pos: &[[f32; 3]], scale: &[f32], r: f32) -> ([f32; 3], f32) {
    let pair = |a: usize, b: usize| {
        let (pa, pb) = (pos[a], pos[b]);
        let d = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let len = ((d[1] * d[1] + d[0] * d[0]) + d[2] * d[2]).sqrt();
        let (ra, rb) = (r * scale[a], r * scale[b]);
        (len + ra + rb, d, len, ra, rb, pa)
    };
    let x = pair(g.extremes[0], g.extremes[1]);
    let y = pair(g.extremes[2], g.extremes[3]);
    let (diameter, d, len, ra, rb, pa) = if x.0 <= y.0 { y } else { x };
    let f = (rb - ra) / len.max(0.0001) + 0.5;
    ([0, 1, 2].map(|k| f * d[k] + pa[k]), diameter * 0.5)
}

/// One set's transformed positions and scales.
type TransformedSet = (Vec<[f32; 3]>, Vec<f32>);

/// ODST's decorators for every active BSP in index order, as
/// [`DecoratorGroups`] (no instance is lit or removed; `lit` and
/// `unlit_removed` stay 0, `model_start_index` empty).
pub fn odst_decorator_build(level: &Level, inputs: &OdstDecoratorInputs) -> DecoratorGroups {
    let mut out = DecoratorGroups::default();
    // The stored owner of every placement, updated as BSPs load.
    let mut owner: Vec<Vec<i8>> = inputs.sets.iter().map(|s| s.placements.iter().map(|p| p.runtime_bsp).collect()).collect();
    // Each set's transformed positions and scales (idempotent: flag bit 1
    // restores the original before each application).
    let transformed: Vec<Option<TransformedSet>> = inputs
        .sets
        .iter()
        .map(|s| {
            let def = s.definition.as_ref()?;
            let (mut pos, mut scale) = (Vec::with_capacity(s.placements.len()), Vec::with_capacity(s.placements.len()));
            for pl in &s.placements {
                let mesh = def.type_meshes.get(usize::from(pl.type_index)).copied().unwrap_or(-1);
                let ip = usize::try_from(mesh).ok().and_then(|m| def.instance_placements.get(m)).copied().unwrap_or_default();
                let (p, sc) = odst_placement_transform(pl, &ip, &inputs.transform);
                pos.push(p);
                scale.push(sc);
            }
            Some((pos, scale))
        })
        .collect();
    let mut order: Vec<&LoadedBsp> = level.bsps.iter().collect();
    order.sort_by_key(|b| b.index);
    for loaded in order {
        let bsp = loaded.index;
        let Some(collision) = level.collision.bsp(bsp) else { continue };
        let cloned = inputs.cloned_bsp_flags.get(usize::from(bsp)).copied().unwrap_or(0);
        let n_clusters = loaded.structure.clusters.len();
        let mut result = BspDecorators { bsp, clusters: vec![Vec::new(); n_clusters], ..BspDecorators::default() };
        let mut cluster_slots = vec![0usize; n_clusters];
        for (si, set) in inputs.sets.iter().enumerate() {
            let (Some(def), Some((pos, scale))) = (&set.definition, &transformed[si]) else { continue };
            let s = def.cull_block_size.max(3.0);
            let s = if s >= 100.0 { 100.0 } else { s };
            let mut members: Vec<(usize, u16)> = Vec::new();
            for (pi, pl) in set.placements.iter().enumerate() {
                let Some(mesh) = def.type_meshes.get(usize::from(pl.type_index)).copied() else {
                    result.dropped_bad_type += 1;
                    continue;
                };
                if mesh < 0 || mesh as usize >= def.instance_placements.len() {
                    result.dropped_bad_type += 1;
                    continue;
                }
                let p = pos[pi];
                let at = |q: [f32; 3]| collision.structure.bsp3d_test_point(RealPoint3d { x: q[0], y: q[1], z: q[2] });
                let mut leaf = at(p);
                if leaf.is_none() {
                    let up = rotate(pl.rotation, [0.0, 0.0, 1.0]);
                    for n in [2.0f32, 4.0, 8.0, 16.0] {
                        let d = n * 0.05 * def.model_radius;
                        leaf = at([up[0] * d + p[0], up[1] * d + p[1], up[2] * d + p[2]]);
                        if leaf.is_some() {
                            break;
                        }
                    }
                }
                let Some(cluster) = leaf.and_then(|l| collision.cluster_of_leaf(l)).filter(|&c| usize::from(c) < n_clusters) else {
                    result.dropped_no_leaf += 1;
                    continue;
                };
                let o = owner[si][pi];
                if o != -1 && i32::from(o) < i32::from(bsp) && (!(0..32).contains(&o) || cloned & (1u32 << o) == 0) {
                    result.dropped_owned += 1;
                    continue;
                }
                owner[si][pi] = bsp as i8;
                members.push((pi, cluster));
            }
            if members.is_empty() {
                continue;
            }
            let set_index = result.sets.len() as u8;
            result.sets.push(si);
            let (groups, member_group) = group_set(&members, pos, s, &mut cluster_slots);
            // Finalise: scale, sphere, byte offsets in cluster, then group order.
            let mut finals: Vec<DecoratorGroup> = groups
                .iter()
                .map(|g| {
                    let (center, radius) = group_sphere(g, pos, scale, def.model_radius);
                    DecoratorGroup {
                        count: 0,
                        set: set_index,
                        buffer: set_index,
                        byte_offset: 0,
                        bounds_min: g.min,
                        radius,
                        bounds_scale: [0, 1, 2].map(|k| (g.max[k] - g.min[k]).max(0.0001) / 65535.0),
                        center,
                        model_start_index: Vec::new(),
                    }
                })
                .collect();
            let mut by_cluster: Vec<usize> = (0..groups.len()).collect();
            by_cluster.sort_by_key(|&g| (groups[g].cluster, groups[g].slot));
            let mut offset = 0i32;
            let mut sizes = vec![0usize; groups.len()];
            for &g in &member_group {
                sizes[g] += 1;
            }
            for &g in &by_cluster {
                finals[g].byte_offset = offset;
                offset += 16 * sizes[g] as i32;
            }
            // Pack in placement order, growing each group's sphere.
            let mut buffer = vec![0u8; offset as usize];
            for (k, &(pi, _)) in members.iter().enumerate() {
                let g = &mut finals[member_group[k]];
                let p = pos[pi];
                let e = [p[0] - g.center[0], p[1] - g.center[1], p[2] - g.center[2]];
                let dist = ((e[1] * e[1] + e[0] * e[0]) + e[2] * e[2]).sqrt();
                let reach = def.model_radius * scale[pi] + dist;
                if reach > g.radius {
                    let r = (g.radius + reach) * 0.5;
                    g.radius = r;
                    let t = (reach - r) / dist.max(0.0001);
                    g.center = [0, 1, 2].map(|j| t * e[j] + g.center[j]);
                }
                let pl = &set.placements[pi];
                let mesh = def.type_meshes[usize::from(pl.type_index)] as u8;
                let bytes = odst_encode_instance(p, g.bounds_min, g.bounds_scale, pl.motion_scale, mesh, pl.rotation, scale[pi], pl.tint, pl.ground_tint);
                let at = g.byte_offset as usize + 16 * usize::from(g.count);
                buffer[at..at + 16].copy_from_slice(&bytes);
                g.count += 1;
            }
            for (g, f) in groups.iter().zip(finals) {
                if let Some(list) = result.clusters.get_mut(g.cluster) {
                    // Slots are handed out in order, so pushing in group
                    // order per cluster keeps each group at its slot.
                    debug_assert_eq!(list.len(), g.slot);
                    list.push(f);
                }
            }
            result.buffers.push(buffer);
        }
        out.bsps.push(result);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instances_pack_as_odst_packs_them() {
        let q = RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 };
        let b = odst_encode_instance([1.0, 2.0, 3.0], [0.0; 3], [1.0 / 65535.0; 3], 36, 5, q, 0.5, [0.5, 0.25, 0.0], 101);
        // Positions clamp to 65,535 (Halo 3's bake stops at 65,534).
        assert_eq!(u16::from_le_bytes([b[0], b[1]]), 65535);
        assert_eq!((b[6], b[7], b[15]), (36, 5, 101));
        // w = √0.5 × 127 / √2 = 63.5 → floor(64.0) = 64, signed, no +127.
        assert_eq!(&b[8..12], &[0, 0, 0, 64]);
        assert_eq!(b[12], (odst_linear_to_srgb(0.5) * 255.0) as u8);
        // A negative component borrows from the next byte.
        let n = RealQuaternion { i: -1.0, j: 0.0, k: 0.0, w: 1.0 };
        let nb = odst_encode_instance([0.0; 3], [0.0; 3], [1.0; 3], 0, 0, n, 2.0, [0.0; 3], 0);
        assert_eq!(&nb[8..12], &[0x81, 0xFF, 0xFF, 0x7E]);
        let d = odst_decode_quaternion(&nb);
        assert_eq!(d, [-1.0, 0.0, 0.0, 1.0]);
        // The disagreeing case: plain signed bytes would put 0 in byte 9.
        assert_ne!(nb[9], 0);
    }

    #[test]
    fn the_transform_restores_the_original_when_flagged() {
        let pl = OdstDecoratorPlacement {
            position: RealPoint3d { x: 5.0, y: 0.0, z: 0.0 },
            original_point: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 },
            original_scale: 0.5,
            rotation: RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 },
            scale: 3.0,
            ..OdstDecoratorPlacement::default()
        };
        let ip = InstancePlacement { position: [0.0, 0.0, 1.0], scale: 2.0 };
        let g = DecoratorGlobalTransform::default();
        assert_eq!(odst_placement_transform(&pl, &ip, &g), ([5.0, 0.0, 1.0], 2.0));
        let flagged = OdstDecoratorPlacement { flags: 2, ..pl };
        assert_eq!(odst_placement_transform(&flagged, &ip, &g), ([1.0, 2.0, 4.0], 1.0));
        // Stored axes are used as they are: zero axes put everything at the offset.
        let zero = DecoratorGlobalTransform { offset: [7.0, 0.0, 0.0], axes: [[0.0; 3]; 3] };
        assert_eq!(odst_placement_transform(&pl, &ip, &zero).0, [7.0, 0.0, 0.0]);
    }

    #[test]
    fn srgb_matches_the_engine_curve() {
        assert_eq!(odst_linear_to_srgb(-1.0), 0.0);
        assert!((odst_linear_to_srgb(2.0) - 1.0).abs() < 1e-6);
        assert!((odst_linear_to_srgb(0.002) - 0.02584).abs() < 1e-6);
        assert!((odst_linear_to_srgb(0.5) - 0.735_356_6).abs() < 1e-4);
    }
}
