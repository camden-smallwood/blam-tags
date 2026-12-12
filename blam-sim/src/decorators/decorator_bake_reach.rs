//! Reach's decorator build at BSP connect: the scenario's placements into
//! per-cluster blocks (the level-of-detail and cull unit), one 16-byte
//! instance buffer per set, and the light baked into each instance. Package
//! R-E.
//!
//! - Build: `structure_bsp_build_decorators_from_scenario` M `0x140125FD0`
//!   (read this round, decompiled; T `0x140B106C0`, X `0x82FECD90`; 2-reach
//!   §5.1). MCC calls it unconditionally from
//!   `structure_bsp_connect_to_scenario_resources_locked` (M `0x140128A20`).
//! - Placement adjust: `s_decorator_placement::adjust` M `0x1403542F0`.
//! - Instance bytes: the UHenD3N position M `0x140410840`, quaternion bytes M
//!   `0x140124B00`, tint M `0x140410340`.
//! - Light: `structure_bsp_light_decorators_from_scenario` →
//!   `light_placement` (M `0x1407FC790` not decompiled; X `0x82797D00`;
//!   2-reach §5.2), through Reach's dual-vMF sampler.
//!
//! Halo 3's bake ([`super::decorator_bake`], from Ares `decorators/` and
//! tool) groups and packs differently: Reach builds an x/y/z grid of blocks
//! per cluster with a block size clamped to [0.5, 100] (Halo 3: [3, 100]), 10
//! or 31 cells an axis, packs the position as 11/11/10 unit-normalised bits
//! against the block's bounds, the quaternion as four signed bytes scaled by
//! `√scale / √2`, the tint through `pow(c, 1/2.2)`, and reads only the
//! scenario's `decorators[0]`.

// Instance bytes and terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::TagStruct;
use blam_tags::geometry::read_compression_bounds_at_path;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};

use crate::decorators::decorator_bake::{GROUND_RAYS, HANGING_RAYS};
use crate::geometry::geometry_sampling::{LevelSampling, normalize3, quaternion_basis, read_tag};
use crate::geometry::geometry_sampling_reach::{ReachSampleOutcome, ReachSampling, reach_sample, reach_sky_sample};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap_reach::{SKY_ANALYTICAL_LIGHT, VmfTerms, dual_vmf_diffuse};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

/// One scenario decorator placement (80 bytes; M `0x140125FD0` offsets: type
/// +12, motion +13, ground tint +14, flags +15, rotation +16, scale +32,
/// tint +36, original point +48, original scale +60).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReachDecoratorPlacement {
    pub position: RealPoint3d,
    pub type_index: u8,
    pub motion_scale: u8,
    pub ground_tint: u8,
    /// Bit 1: already adjusted (`adjust` restores from the originals).
    pub flags: u8,
    pub rotation: RealQuaternion,
    pub scale: f32,
    pub tint: [f32; 3],
    pub original_point: RealPoint3d,
    /// `original normal`'s x: the scale `adjust` saved.
    pub original_scale: f32,
}

/// One LOD transition of a set: `start point`, `end point`, `scale`,
/// `offset` (2-reach §5.3: LOD k draws while `D·scale + offset > 0`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorLod {
    pub start: f32,
    pub end: f32,
    pub scale: f32,
    pub offset: f32,
}

/// What the build and the draw read of a Reach `decorator_set`.
#[derive(Debug, Clone, Default)]
pub struct ReachDecoratorSetDefinition {
    /// `Base` (the render model; `Lod2..4` are other models).
    pub render_model: Option<TagRef>,
    pub lod_models: [Option<TagRef>; 3],
    pub texture: Option<TagRef>,
    /// `render flags` bits: 0 two sided, 1 don't sample light through
    /// geometry, 2 decimation, 3 more strictly respect block size.
    pub render_flags: u8,
    pub render_shader: u8,
    /// `light sampling pattern` 1 = hanging.
    pub hanging: bool,
    pub cull_block_size: f32,
    pub max_valid_lod: i32,
    pub lods: [DecoratorLod; 4],
    /// `decorator types[t].mesh`: an `instance placements` index.
    pub type_meshes: Vec<i32>,
    /// The render model's `instance placements`: scale and position.
    pub instance_placements: Vec<(f32, [f32; 3])>,
    /// `render geometry/compression info[0]` position bounds: x, y, z (min,
    /// max).
    pub bounds: [[f32; 2]; 3],
    /// `translucency` (the tag's own field, +112), which the load's
    /// postprocess turns into A, B, C ([`Self::translucency_constant`]).
    pub translucency: f32,
    /// `wavelength X`, `wavelength Y`, `wave speed`, `wave frequency` (+116):
    /// the draw's `wave_flow`, as the tag holds them.
    pub wave_flow: [f32; 4],
    /// `shaded dark`, `shaded bright`, `unused1` (+132): the draw's
    /// `contrast` (pixel c13), as the tag holds them.
    pub contrast: [f32; 3],
}

/// One level of a set after the load's postprocess
/// (`s_decorator_set::postprocess`, X `0x827959B8`): the model slot it came
/// from (0 `Base`, 1–3 `Lod2..4`) and its transition with `scale` and
/// `offset` filled.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachDecoratorLevel {
    pub model: usize,
    pub lod: DecoratorLod,
}

impl ReachDecoratorSetDefinition {
    /// The set's levels as `s_decorator_set::postprocess` (X `0x827959B8`)
    /// leaves them, for the model slots `resolved` (0 `Base`, 1–3
    /// `Lod2..4`; a slot whose reference resolves): each resolved slot in
    /// order takes the next level with its own transition (`max valid lod`
    /// counts them); then, level by level, an `end` at or before the
    /// previous level's end becomes that end + 8, a `start` before the
    /// previous end or past its own end becomes `(previous end + 3·end)/4`,
    /// and `scale = −1/max(end − start, 1e-4)`, `offset = 1 − start·scale`
    /// (so `D·scale + offset` is 1 at the start and 0 at the end); a last
    /// end below 0 is clamped to 0. Empty when `Base` does not resolve (the
    /// set does not render).
    pub fn postprocessed_levels(&self, resolved: [bool; 4]) -> Vec<ReachDecoratorLevel> {
        if !resolved[0] {
            return Vec::new();
        }
        let mut levels: Vec<ReachDecoratorLevel> = (0..4).filter(|&i| resolved[i]).map(|i| ReachDecoratorLevel { model: i, lod: self.lods[i] }).collect();
        let mut previous_end = 0.0f32;
        for level in &mut levels {
            if level.lod.end <= previous_end {
                level.lod.end = previous_end + 8.0;
            }
            previous_end = level.lod.end;
        }
        let mut previous_end = 0.0f32;
        for level in &mut levels {
            if level.lod.start < previous_end || level.lod.start > level.lod.end {
                level.lod.start = (previous_end + 3.0 * level.lod.end) * 0.25;
            }
            previous_end = level.lod.end;
        }
        for level in &mut levels {
            let scale = -1.0 / (level.lod.end - level.lod.start).max(1e-4);
            level.lod.scale = scale;
            level.lod.offset = 1.0 - level.lod.start * scale;
        }
        if let Some(last) = levels.last_mut()
            && last.lod.end < 0.0
        {
            last.lod.end = 0.0;
        }
        levels
    }

    /// The draw's `translucency` (+100..+112) as the postprocess fills A, B,
    /// C from the tag's `translucency` t: with `u = 1 − t`, `v = u²/4`,
    /// `A = (1 + u)/2 / (1 + u + v)`, `B = u·A`, `C = v·A + t/2`.
    pub fn translucency_constant(&self) -> [f32; 4] {
        let t = self.translucency;
        let u = 1.0 - t;
        let v = u * u * 0.25;
        let a = (1.0 + u) * 0.5 * (1.0 / ((1.0 + u) + v));
        [a, u * a, v * a + t * 0.5, t]
    }

    /// The model radius the block spheres use: the length of the per-axis
    /// largest bound magnitude (M `0x140125FD0`).
    pub fn model_radius(&self) -> f32 {
        let m = self.bounds.map(|[a, b]| a.abs().max(b.abs()));
        (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt()
    }
}

/// One scenario set and its placements.
#[derive(Debug, Clone, Default)]
pub struct ReachDecoratorSetInput {
    pub set: Option<TagRef>,
    pub placements: Vec<ReachDecoratorPlacement>,
    pub definition: Option<ReachDecoratorSetDefinition>,
}

/// What the build reads beyond the level.
#[derive(Debug, Clone, Default)]
pub struct ReachDecoratorInputs {
    pub sets: Vec<ReachDecoratorSetInput>,
    /// `decorators[0]`'s `global offset` and `global x/y/z`.
    pub offset: [f32; 3],
    pub axes: [[f32; 3]; 3],
    /// Per scenario BSP: `cloned bsp flags`.
    pub cloned_bsp_flags: Vec<u32>,
    pub warnings: Vec<String>,
}

fn read_placements(d: &TagStruct<'_>, inputs: &mut ReachDecoratorInputs) {
    let Some(sets) = d.field("sets").and_then(|f| f.as_block()) else { return };
    for s in sets.iter() {
        let set = tag_ref_field(&s, "decorator set");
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
        inputs.sets.push(ReachDecoratorSetInput { set, placements, definition: None });
    }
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
        translucency: real("translucency"),
        wave_flow: [real("wavelength X"), real("wavelength Y"), real("wave speed"), real("wave frequency")],
        contrast: [real("shaded dark"), real("shaded bright"), real("unused1")],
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

/// The scenario's `decorators[0]` (from its `scenario_decorators_resource`
/// tags where it merged any, else its own block), each set's definition and
/// each BSP's `cloned bsp flags`.
pub fn reach_decorator_inputs_load(p: &mut dyn TagProvider, level: &Level) -> ReachDecoratorInputs {
    let m = &level.scenario;
    let mut inputs = ReachDecoratorInputs { axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ..ReachDecoratorInputs::default() };
    let mut warnings = Vec::new();
    let scenario = read_tag(p, &TagRef { group: "scenario".into(), path: m.path.clone() }, &mut warnings);
    let resources: Vec<TagRef> =
        m.merges.sources.iter().filter(|s| s.group == "scenario_decorators_resource").map(|s| TagRef { group: s.group.clone(), path: s.path.clone() }).collect();
    let mut layers = Vec::new();
    if let Some(s) = &scenario {
        inputs.cloned_bsp_flags =
            s.root().field("structure bsps").and_then(|f| f.as_block()).map(|b| b.iter().map(|e| e.read_int_any("cloned bsp flags").unwrap_or(0) as u32).collect()).unwrap_or_default();
    }
    if resources.is_empty() {
        layers.extend(scenario);
    } else {
        drop(scenario);
        for r in &resources {
            layers.extend(read_tag(p, r, &mut warnings));
        }
    }
    let mut first = true;
    for t in &layers {
        let Some(d) = t.root().field("decorators").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { continue };
        if first {
            let o = d.read_vec3("global offset");
            inputs.offset = [o.i, o.j, o.k];
            let v = |n: &str| {
                let x = d.read_vec3(n);
                [x.i, x.j, x.k]
            };
            let axes = [v("global x"), v("global y"), v("global z")];
            // An all-zero transform is taken as the identity, as Halo 3's
            // bake does `[inferred]`; the Reach adjust applies it as stored.
            if axes.iter().flatten().any(|c| *c != 0.0) {
                inputs.axes = axes;
            }
            first = false;
        }
        read_placements(&d, &mut inputs);
    }
    drop(layers);
    for s in &mut inputs.sets {
        s.definition = s.set.as_ref().and_then(|r| read_set_definition(p, r, &mut warnings));
    }
    inputs.warnings = warnings;
    inputs
}

// ---------------------------------------------------------------- packing

fn rotate(q: RealQuaternion, v: [f32; 3]) -> [f32; 3] {
    let [f, l, u] = quaternion_basis(q);
    [0, 1, 2].map(|k| v[0] * f[k] + v[1] * l[k] + v[2] * u[k])
}

/// `s_decorator_placement::adjust` (M `0x1403542F0`): from the originals
/// when already adjusted; the type's instance placement position rotated by
/// the placement and added; then through the global offset and axes; scale ×
/// the instance placement's, clamped to `[0.001, 2]`. Returns position and
/// scale.
pub fn adjust_placement(p: &ReachDecoratorPlacement, instance_scale: f32, instance_position: [f32; 3], offset: [f32; 3], axes: [[f32; 3]; 3]) -> ([f32; 3], f32) {
    let (pos, scale) = if p.flags & 2 != 0 { (p.original_point, p.original_scale) } else { (p.position, p.scale) };
    let r = rotate(p.rotation, instance_position);
    let q = [pos.x + r[0], pos.y + r[1], pos.z + r[2]];
    let world = [0, 1, 2].map(|k| offset[k] + q[0] * axes[0][k] + q[1] * axes[1][k] + q[2] * axes[2][k]);
    let s = (scale * instance_scale).max(0.001);
    (world, if s >= 2.0 { 2.0 } else { s })
}

/// UHenD3N (M `0x140410840`): each of x, y, z clamped to [0, 1]; x and y
/// × 2047, z × 1023, truncated; `x | y << 11 | z << 22`.
pub fn pack_uhend3n(v: [f32; 3]) -> u32 {
    let c = |x: f32| x.clamp(0.0, 1.0);
    let x = (c(v[0]) * 2047.0) as i32 as u32 & 0x7FF;
    let y = (c(v[1]) * 2047.0) as i32 as u32 & 0x7FF;
    let z = (c(v[2]) * 1023.0) as i32 as u32;
    x | ((z << 11 | y) << 11)
}

/// What the shader decodes from UHenD3N.
pub fn unpack_uhend3n(d: u32) -> [f32; 3] {
    [(d & 0x7FF) as f32 / 2047.0, ((d >> 11) & 0x7FF) as f32 / 2047.0, ((d >> 22) & 0x3FF) as f32 / 1023.0]
}

/// One quaternion component's byte (M `0x140124B00`): `floor(clamp(c·127 /
/// √2, −127, 127) + 0.5)`.
pub fn quaternion_component(c: f32) -> i32 {
    ((c * 127.0 / 2f32.sqrt()).clamp(-127.0, 127.0) + 0.5).floor() as i32
}

/// The quaternion dword as M `0x140125FD0` forms it: each component ×
/// `√clamp(scale, −2, 2)`, then `((i << 8) + j << 8) + k << 8) + w` in
/// wrapping 32-bit arithmetic (signed bytes borrow from the byte above, as
/// the game's adds do), stored little-endian at bytes 8–11.
pub fn pack_quaternion(q: RealQuaternion, scale: f32) -> u32 {
    let f = scale.clamp(-2.0, 2.0).sqrt();
    let mut d: i32 = 0;
    for c in [q.i, q.j, q.k, q.w] {
        d = d.wrapping_shl(8).wrapping_add(quaternion_component(c * f));
    }
    d as u32
}

/// A tint channel's byte (M `0x140410340`): `trunc(pow(clamp(c, 0, 1),
/// 1/2.2) · 255)`.
pub fn tint_byte(c: f32) -> u8 {
    (c.clamp(0.0, 1.0).powf(0.454_545_44) * 255.0) as i32 as u8
}

// ---------------------------------------------------------------- output

/// One `decorator_runtime_cluster_block` (60 bytes).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ReachDecoratorBlock {
    pub count: u16,
    /// The sbsp `runtime decorator sets` index.
    pub set: u8,
    /// The instance buffer index.
    pub buffer: u8,
    pub byte_offset: u32,
    pub bounds_min: [f32; 3],
    /// Each at least 1e-4.
    pub bounds_size: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
}

/// One BSP's decorators.
#[derive(Debug, Clone, Default)]
pub struct ReachBspDecorators {
    pub bsp: BspIndex,
    /// The sbsp `runtime decorator sets`: scenario set indices with a
    /// placement here, in scenario order; the instance buffers follow it.
    pub sets: Vec<usize>,
    pub buffers: Vec<Vec<u8>>,
    /// Per cluster.
    pub clusters: Vec<Vec<ReachDecoratorBlock>>,
    pub placed: usize,
    pub lit: usize,
    /// Lit from the sky because no ray found a surface.
    pub lit_from_sky: usize,
    pub dropped_no_leaf: usize,
    pub dropped_bad_type: usize,
    pub dropped_owned: usize,
}

/// Every active BSP's decorators, and each scenario set's definition for the
/// draw (LODs, texture).
#[derive(Debug, Clone, Default)]
pub struct ReachDecorators {
    pub bsps: Vec<ReachBspDecorators>,
    pub definitions: Vec<Option<ReachDecoratorSetDefinition>>,
}

/// `n = clamp(ceil(extent/s), 1, max)` cells, cell `max(extent/n, 1e-4)`.
fn cells(extent: f32, s: f32, max: i32) -> (i32, f32) {
    let n = ((extent / s).ceil() as i32).max(1).min(max);
    (n, (extent / n as f32).max(1e-4))
}

fn cell_index(v: f32, min: f32, cell: f32, n: i32) -> usize {
    ((((v - min) / cell).floor() as i32).max(0)).min(n - 1) as usize
}

/// One placement as the build holds it.
#[derive(Debug, Clone, Copy)]
struct Built {
    placement: usize,
    position: [f32; 3],
    scale: f32,
    cluster: usize,
    block: usize,
}

/// The block's sphere from its extreme-x and extreme-y placement pairs
/// (each a sphere of radius `R·scale`), the larger kept, then grown over
/// every placement (M `0x140125FD0`). The centre is `a + (b − a)·((r_b −
/// r_a)/|b − a| + 0.5)`: Reach has no ½ on the first term (Halo 3's port
/// carries one, `[inferred]` there).
fn block_sphere(members: &[&Built], model_r: f32) -> ([f32; 3], f32) {
    let pick = |axis: usize, max: bool| {
        let it = members.iter();
        if max { it.max_by(|a, b| a.position[axis].total_cmp(&b.position[axis])) } else { it.min_by(|a, b| a.position[axis].total_cmp(&b.position[axis])) }
    };
    let pair = |a: &Built, b: &Built| {
        let (ra, rb) = (model_r * a.scale, model_r * b.scale);
        let e = [0, 1, 2].map(|k| b.position[k] - a.position[k]);
        let len = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        let f = (rb - ra) / len.max(1e-4) + 0.5;
        (ra + len + rb, [0, 1, 2].map(|k| a.position[k] + f * e[k]))
    };
    let (Some(x0), Some(x1), Some(y0), Some(y1)) = (pick(0, false), pick(0, true), pick(1, false), pick(1, true)) else { return ([0.0; 3], 0.0) };
    // The game keeps the extreme placements' indices as it goes: the first
    // strictly smaller / larger wins (min_by / max_by keep the first / last;
    // ties are rare and only move the starting sphere).
    let (sx, cx) = pair(x0, x1);
    let (sy, cy) = pair(y0, y1);
    let (mut center, mut radius) = if sx <= sy { (cy, sy * 0.5) } else { (cx, sx * 0.5) };
    for m in members {
        let e = [0, 1, 2].map(|k| m.position[k] - center[k]);
        let d = (e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt();
        let reach = model_r * m.scale + d;
        if reach > radius {
            let new_radius = (radius + reach) * 0.5;
            let k = (reach - new_radius) / d.max(1e-4);
            center = [0, 1, 2].map(|i| center[i] + e[i] * k);
            radius = new_radius;
        }
    }
    (center, radius)
}

/// What [`reach_decorator_bake`] lights with; `None` leaves the unlit tint.
pub struct ReachDecoratorLighting<'a> {
    pub mappings: &'a LevelSampling,
    pub sampling: &'a ReachSampling,
}

/// The decorators of every active BSP in index order: a placement claimed by
/// an earlier BSP joins a later one only when that BSP's `cloned bsp flags`
/// name the first (M `0x140125FD0`, "duplicated in [BSP, cluster]").
pub fn reach_decorator_bake(level: &Level, inputs: &ReachDecoratorInputs, lighting: Option<&ReachDecoratorLighting<'_>>) -> ReachDecorators {
    let mut out = ReachDecorators { definitions: inputs.sets.iter().map(|s| s.definition.clone()).collect(), ..ReachDecorators::default() };
    let mut claimed: Vec<Vec<Option<BspIndex>>> = inputs.sets.iter().map(|s| vec![None; s.placements.len()]).collect();
    for loaded in &level.bsps {
        let bsp = loaded.index;
        let cluster_count = loaded.structure.clusters.len();
        let mut result = ReachBspDecorators { bsp, clusters: vec![Vec::new(); cluster_count], ..ReachBspDecorators::default() };
        let collision = level.collision.bsp(bsp);
        let cluster_at = |q: [f32; 3]| {
            collision.and_then(|c| c.structure.bsp3d_test_point(RealPoint3d { x: q[0], y: q[1], z: q[2] }).and_then(|leaf| c.cluster_of_leaf(leaf)))
        };
        let cloned = inputs.cloned_bsp_flags.get(usize::from(bsp)).copied().unwrap_or(0);
        for (si, set) in inputs.sets.iter().enumerate() {
            let Some(def) = set.definition.as_ref() else { continue };
            // `max` first keeps a NaN size reading as 0.5, as `max(..).min(..)` did.
            let s = def.cull_block_size.max(0.5).clamp(0.5, 100.0);
            let max_cells = if def.render_flags & 8 != 0 { 31 } else { 10 };
            let model_r = def.model_radius();
            // Place: type, adjust, leaf (four nudges along the rotated up),
            // ownership.
            let mut built: Vec<Built> = Vec::new();
            for (pi, p) in set.placements.iter().enumerate() {
                let Some(&(iscale, ipos)) = def.type_meshes.get(usize::from(p.type_index)).and_then(|&m| def.instance_placements.get(usize::try_from(m).ok()?)) else {
                    result.dropped_bad_type += 1;
                    continue;
                };
                let (position, scale) = adjust_placement(p, iscale, ipos, inputs.offset, inputs.axes);
                let up = rotate(p.rotation, [0.0, 0.0, 1.0]);
                let cluster = cluster_at(position).or_else(|| {
                    (1..5).find_map(|j| {
                        let k = j as f32 * 0.05;
                        cluster_at([position[0] + up[0] * k, position[1] + up[1] * k, position[2] + up[2] * k])
                    })
                });
                let Some(cluster) = cluster.map(usize::from).filter(|&c| c < cluster_count) else {
                    result.dropped_no_leaf += 1;
                    continue;
                };
                match claimed[si][pi] {
                    Some(owner) if owner != bsp && cloned & (1 << owner) == 0 => {
                        result.dropped_owned += 1;
                        continue;
                    }
                    _ => claimed[si][pi] = Some(bsp),
                }
                built.push(Built { placement: pi, position, scale, cluster, block: 0 });
            }
            if built.is_empty() {
                continue;
            }
            let palette = result.sets.len();
            result.sets.push(si);
            // Grid per cluster: x over the cluster's range, y over each
            // column's, z over each (x, y) cell's; blocks in first-placement
            // order.
            let first_block: Vec<usize> = result.clusters.iter().map(Vec::len).collect();
            for c in 0..cluster_count {
                let members: Vec<usize> = (0..built.len()).filter(|&i| built[i].cluster == c).collect();
                if members.is_empty() {
                    continue;
                }
                let range = |idx: &[usize], axis: usize| idx.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &i| (lo.min(built[i].position[axis]), hi.max(built[i].position[axis])));
                let (x0, x1) = range(&members, 0);
                let (nx, cx) = cells(x1 - x0, s, max_cells);
                let xi: Vec<usize> = members.iter().map(|&i| cell_index(built[i].position[0], x0, cx, nx)).collect();
                let mut keys = vec![(0usize, 0usize, 0usize); members.len()];
                for col in 0..nx as usize {
                    let in_col: Vec<usize> = (0..members.len()).filter(|&k| xi[k] == col).collect();
                    if in_col.is_empty() {
                        continue;
                    }
                    let idx: Vec<usize> = in_col.iter().map(|&k| members[k]).collect();
                    let (y0, y1) = range(&idx, 1);
                    let (ny, cy) = cells(y1 - y0, s, max_cells);
                    let yi: Vec<usize> = idx.iter().map(|&i| cell_index(built[i].position[1], y0, cy, ny)).collect();
                    for row in 0..ny as usize {
                        let in_row: Vec<usize> = (0..in_col.len()).filter(|&k| yi[k] == row).collect();
                        if in_row.is_empty() {
                            continue;
                        }
                        let idz: Vec<usize> = in_row.iter().map(|&k| idx[k]).collect();
                        let (z0, z1) = range(&idz, 2);
                        let (nz, cz) = cells(z1 - z0, s, max_cells);
                        for &k in &in_row {
                            let i = idx[k];
                            keys[in_col[k]] = (col, row, cell_index(built[i].position[2], z0, cz, nz));
                        }
                    }
                }
                let mut seen: Vec<(usize, usize, usize)> = Vec::new();
                for (k, &i) in members.iter().enumerate() {
                    let b = match seen.iter().position(|x| *x == keys[k]) {
                        Some(b) => b,
                        None => {
                            seen.push(keys[k]);
                            seen.len() - 1
                        }
                    };
                    built[i].block = first_block[c] + b;
                }
                for _ in 0..seen.len() {
                    result.clusters[c].push(ReachDecoratorBlock { set: palette as u8, buffer: palette as u8, ..ReachDecoratorBlock::default() });
                }
            }
            // Bounds, sphere, offsets (clusters in order, blocks in order).
            let mut byte_offset = 0u32;
            for c in 0..cluster_count {
                for b in first_block[c]..result.clusters[c].len() {
                    let members: Vec<&Built> = built.iter().filter(|x| x.cluster == c && x.block == b).collect();
                    let mut lo = [f32::MAX; 3];
                    let mut hi = [f32::MIN; 3];
                    for m in &members {
                        for k in 0..3 {
                            lo[k] = lo[k].min(m.position[k]);
                            hi[k] = hi[k].max(m.position[k]);
                        }
                    }
                    let (center, radius) = block_sphere(&members, model_r);
                    let block = &mut result.clusters[c][b];
                    block.bounds_min = lo;
                    block.bounds_size = [0, 1, 2].map(|k| (hi[k] - lo[k]).max(1e-4));
                    block.center = center;
                    block.radius = radius;
                    block.byte_offset = byte_offset;
                    byte_offset += 16 * members.len() as u32;
                }
            }
            // Instances, in placement order into their blocks.
            let mut buffer = vec![0u8; 16 * built.len()];
            for x in &built {
                let p = &set.placements[x.placement];
                let block = &mut result.clusters[x.cluster][x.block];
                let at = (block.byte_offset + 16 * u32::from(block.count)) as usize;
                block.count += 1;
                let t = [0, 1, 2].map(|k| (x.position[k] - block.bounds_min[k]) / block.bounds_size[k]);
                let bytes = &mut buffer[at..at + 16];
                bytes[0..4].copy_from_slice(&pack_uhend3n(t).to_le_bytes());
                bytes[6] = p.motion_scale;
                bytes[7] = def.type_meshes.get(usize::from(p.type_index)).copied().unwrap_or(0) as u8;
                bytes[8..12].copy_from_slice(&pack_quaternion(p.rotation, x.scale).to_le_bytes());
                for k in 0..3 {
                    bytes[12 + k] = tint_byte(p.tint[k]);
                }
                bytes[15] = p.ground_tint;
                if let Some(l) = lighting {
                    let (rgbe, sun, from_sky) = light_placement(level, l, def, x.position, p.rotation, x.scale, [bytes[12], bytes[13], bytes[14], bytes[15]], bsp);
                    bytes[12..16].copy_from_slice(&rgbe);
                    bytes[4] = sun;
                    result.lit += 1;
                    result.lit_from_sky += usize::from(from_sky);
                }
            }
            result.placed += built.len();
            result.buffers.push(buffer);
        }
        out.bsps.push(result);
    }
    out
}

/// The quarter-stop encoding of a lit colour against its tint (2-reach §5.2
/// step 7): `k = floor(4·log2(max(final) / max(max(tint'), 0.01))) + 1`
/// `[inferred: Halo 3's floor + 1, the 360 body was summarised]`; rgb =
/// `clamp(final·255 / 2^(k/4))`, a = `clamp(k + 127)`. The shader reads
/// `rgb/255 · 2^(a/4 − 31.75)`.
pub fn encode_decorator_light(final_colour: [f32; 3], tint: [f32; 3]) -> [u8; 4] {
    let m = final_colour[0].max(final_colour[1]).max(final_colour[2]);
    let t = tint[0].max(tint[1]).max(tint[2]).max(0.01);
    if m <= 1e-32 {
        return [0, 0, 0, 127];
    }
    let k = (4.0 * (m / t).log2()).floor() + 1.0;
    let scale = 255.0 / 2f32.powf(k / 4.0);
    let ch = |v: f32| (v * scale).clamp(0.0, 255.0) as u8;
    [ch(final_colour[0]), ch(final_colour[1]), ch(final_colour[2]), (k + 127.0).clamp(0.0, 255.0) as u8]
}

/// `light_placement` (X `0x82797D00`; 2-reach §5.2): ten rays from the set's
/// pattern (Halo 3's two tables `[inferred: the Reach tables were not
/// compared]`), each hit weighted `1 / (distance + max(0.3·r, 1e-4))`; the
/// light is the hits' dual-vMF diffuse at the weighted mean normal
/// (`[inferred]`: the game converts each sample to SH and evaluates the sum;
/// the evaluation is linear, so the sum of the evaluations is the same up to
/// the conversion), the sun mask the weighted mean of the hits whose light is
/// the sky's; no hit takes the BSP's default sky with normal up. The ground
/// colour is the hits' weighted albedo (each sample's diffuse colour, as
/// `ReachSample::albedo` reads it), the sky's stand-in adding none
/// `[inferred: the game adds the failed sample's colour, which it clears]`.
/// Returns RGBE, the sun byte, and whether the sky stood in.
#[allow(clippy::too_many_arguments)]
fn light_placement(
    level: &Level,
    l: &ReachDecoratorLighting<'_>,
    def: &ReachDecoratorSetDefinition,
    p: [f32; 3],
    q: RealQuaternion,
    s: f32,
    unlit: [u8; 4],
    bsp: BspIndex,
) -> ([u8; 4], u8, bool) {
    let tint = [0, 1, 2].map(|k| (f32::from(unlit[k]) / 255.0).powf(2.2));
    let g = f32::from(unlit[3]) / 255.0;
    let bmin = def.bounds.map(|b| b[0]);
    let d = [0, 1, 2].map(|k| def.bounds[k][1] - def.bounds[k][0]);
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / 2.0;
    let rays = if def.hanging { &HANGING_RAYS } else { &GROUND_RAYS };
    let mut hits: Vec<(f32, VmfTerms, [f32; 3], f32, [f32; 3])> = Vec::new();
    let point = |v: [f32; 3]| RealPoint3d { x: v[0], y: v[1], z: v[2] };
    let vector = |v: [f32; 3]| RealVector3d { i: v[0], j: v[1], k: v[2] };
    for (start, dir, length) in rays {
        let local = [0, 1, 2].map(|k| bmin[k] + d[k] * start[k]);
        let rl = rotate(q, local);
        let origin = [0, 1, 2].map(|k| p[k] + rl[k] * s);
        let v = rotate(q, *dir).map(|c| c * r * length * s);
        let mut found = None;
        if def.render_flags & 2 != 0 {
            let to = [origin[0] - p[0], origin[1] - p[1], origin[2] - p[2]];
            if let (ReachSampleOutcome::Success, Some(h)) = reach_sample(level, l.mappings, l.sampling, point(p), vector(to)) {
                found = Some(h);
            }
        }
        if found.is_none()
            && let (ReachSampleOutcome::Success, Some(h)) = reach_sample(level, l.mappings, l.sampling, point(origin), vector(v))
        {
            found = Some(h);
        }
        let Some(h) = found else { continue };
        let e = [h.point.x - p[0], h.point.y - p[1], h.point.z - p[2]];
        let w = 1.0 / ((e[0] * e[0] + e[1] * e[1] + e[2] * e[2]).sqrt() + (0.3 * r).max(1e-4));
        let sun = if h.analytical_light_index & SKY_ANALYTICAL_LIGHT == SKY_ANALYTICAL_LIGHT { h.terms[0][3] } else { 0.0 };
        hits.push((w, h.terms, h.normal, sun, h.albedo));
    }
    let from_sky = hits.is_empty();
    if from_sky {
        let sky = level.scenario.bsps.get(usize::from(bsp)).and_then(|b| b.default_sky).map_or(0, usize::from);
        if let Some((terms, _)) = reach_sky_sample(l.sampling, sky) {
            hits.push((1.0, terms, [0.0, 0.0, 1.0], terms[0][3], [0.0; 3]));
        }
    }
    let total: f32 = hits.iter().map(|h| h.0).sum();
    if total <= 0.0 {
        return (unlit, 0, from_sky);
    }
    let n = normalize3([0, 1, 2].map(|k| hits.iter().map(|h| h.0 * h.2[k]).sum::<f32>()));
    let mut light = [0.0f32; 3];
    for (w, terms, _, _, _) in &hits {
        let c = dual_vmf_diffuse(terms, n, l.sampling.diffuse_table.as_ref());
        for k in 0..3 {
            light[k] += w * c[k];
        }
    }
    let light = light.map(|c| (c / total).max(0.0));
    let sun = hits.iter().map(|h| h.0 * h.3).sum::<f32>() / total;
    // The ground colour is the hits' weighted albedo (X `0x82797D00`: each
    // sample's diffuse colour accumulated with its weight, over the total);
    // the 0.3 grey is the unlit path's (`light_placement` without lighting).
    let ground = [0, 1, 2].map(|k| hits.iter().map(|h| h.0 * h.4[k]).sum::<f32>() / total);
    let tinted = [0, 1, 2].map(|k| tint[k] * (1.0 - g) + ground[k] * g);
    let colour = [0, 1, 2].map(|k| tinted[k] * light[k]);
    (encode_decorator_light(colour, tinted), (sun.clamp(0.0, 1.0) * 255.0) as u8, from_sky)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_pack_as_eleven_eleven_ten() {
        let d = pack_uhend3n([1.0, 0.0, 1.0]);
        assert_eq!(d, 0x7FF | (0x3FF << 22));
        let back = unpack_uhend3n(pack_uhend3n([0.25, 0.5, 0.75]));
        assert!((back[0] - 0.25).abs() < 1.0 / 2047.0 && (back[1] - 0.5).abs() < 1.0 / 2047.0 && (back[2] - 0.75).abs() < 1.0 / 1023.0);
        // Out of range clamps.
        assert_eq!(pack_uhend3n([-1.0, 2.0, 0.0]), 0x7FF << 11);
    }

    #[test]
    fn the_quaternion_bytes_carry_the_scale() {
        // Identity at scale 2: w = 1·√2 → 127; dword low byte 127.
        let d = pack_quaternion(RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }, 2.0);
        assert_eq!(d, 127);
        // At scale 0.5, w 0.8 → floor(0.8·√0.5·127/√2 + 0.5) = floor(51.3) = 51.
        assert_eq!(pack_quaternion(RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 0.8 }, 0.5), 51);
        // A negative component borrows from the byte above, as the game's
        // adds do: w −0.4 at scale 2 → floor(−50.8 + 0.5) = −51, and
        // (0 << 8) + (−51) = 0xFFFFFFCD.
        assert_eq!(pack_quaternion(RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: -0.4 }, 2.0), 0xFFFF_FFCD);
        // i lands in the top byte (stored at byte 11).
        let d = pack_quaternion(RealQuaternion { i: 1.0, j: 0.0, k: 0.0, w: 0.0 }, 2.0);
        assert_eq!(d >> 24, 127);
    }

    #[test]
    fn tint_bytes_go_through_the_gamma_curve() {
        assert_eq!(tint_byte(1.0), 255);
        assert_eq!(tint_byte(0.0), 0);
        // 0.5^(1/2.2)·255 = 186.1, not the sRGB curve's 187.5 and not 127.
        assert_eq!(tint_byte(0.5), 186);
    }

    #[test]
    fn adjust_adds_the_instance_offset_and_clamps_scale() {
        let p = ReachDecoratorPlacement { position: RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }, rotation: RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }, scale: 1.5, ..Default::default() };
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (pos, s) = adjust_placement(&p, 2.0, [0.0, 0.0, 1.0], [10.0, 0.0, 0.0], id);
        assert_eq!(pos, [11.0, 2.0, 4.0]);
        assert_eq!(s, 2.0);
        // Already adjusted: from the originals.
        let done = ReachDecoratorPlacement { flags: 2, original_point: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, original_scale: 0.0001, ..p };
        let (pos, s) = adjust_placement(&done, 1.0, [0.0; 3], [0.0; 3], id);
        assert_eq!(pos, [0.0, 0.0, 0.0]);
        assert_eq!(s, 0.001);
    }

    #[test]
    fn blocks_follow_the_cell_count_rule() {
        // 25 wu over 10-wu blocks: 3 cells of 8.33.
        assert_eq!(cells(25.0, 10.0, 10).0, 3);
        assert_eq!(cells(0.0, 10.0, 10), (1, 1e-4));
        assert_eq!(cells(1000.0, 0.5, 10).0, 10);
        assert_eq!(cells(1000.0, 0.5, 31).0, 31);
        assert_eq!(cell_index(25.0, 0.0, 25.0 / 3.0, 3), 2);
    }

    #[test]
    fn the_light_byte_reads_back_through_the_shader() {
        let tint = [0.5, 0.4, 0.3];
        let fin = [1.2, 0.9, 0.6];
        let b = encode_decorator_light(fin, tint);
        let k = 2f32.powf(f32::from(b[3]) / 4.0 - 31.75);
        let back = [0, 1, 2].map(|i| f32::from(b[i]) / 255.0 * k);
        for i in 0..3 {
            assert!((back[i] - fin[i]).abs() / fin[i] < 0.02, "{back:?}");
        }
    }

    #[test]
    fn the_block_sphere_holds_every_member() {
        let mk = |x: f32, y: f32| Built { placement: 0, position: [x, y, 0.0], scale: 1.0, cluster: 0, block: 0 };
        let all = [mk(0.0, 0.0), mk(10.0, 0.0), mk(5.0, 3.0), mk(2.0, -4.0)];
        let refs: Vec<&Built> = all.iter().collect();
        let (c, r) = block_sphere(&refs, 0.5);
        for m in &all {
            let d = ((m.position[0] - c[0]).powi(2) + (m.position[1] - c[1]).powi(2)).sqrt();
            assert!(d + 0.5 <= r + 1e-4);
        }
    }

    /// forge_halo's ground cover (Base, Lod2; transitions 2–3 and 28–30):
    /// two levels, Base faded over 2–3 and Lod2 out over 28–30, `D·scale +
    /// offset` 1 at each start and 0 at each end. Controls: a missing Lod2
    /// leaves Base alone (its own 2–3), a missing Base renders nothing, and a
    /// gap (Base, Lod3) moves Lod3's own transition up.
    #[test]
    fn levels_follow_the_load_postprocess() {
        let lod = |start: f32, end: f32| DecoratorLod { start, end, scale: 0.0, offset: 0.0 };
        let def = ReachDecoratorSetDefinition { lods: [lod(2.0, 3.0), lod(28.0, 30.0), lod(30.0, 36.0), lod(0.0, 0.0)], ..Default::default() };
        let at = |l: &ReachDecoratorLevel, d: f32| d * l.lod.scale + l.lod.offset;
        let levels = def.postprocessed_levels([true, true, false, false]);
        assert_eq!(levels.iter().map(|l| l.model).collect::<Vec<_>>(), vec![0, 1]);
        assert!((at(&levels[0], 2.0) - 1.0).abs() < 1e-5 && at(&levels[0], 3.0).abs() < 1e-5);
        assert!((at(&levels[1], 28.0) - 1.0).abs() < 1e-5 && at(&levels[1], 30.0).abs() < 1e-5);
        let alone = def.postprocessed_levels([true, false, false, false]);
        assert_eq!(alone.len(), 1);
        assert!(at(&alone[0], 3.0).abs() < 1e-5);
        assert!(def.postprocessed_levels([false, true, true, false]).is_empty());
        let gap = def.postprocessed_levels([true, false, true, false]);
        assert_eq!((gap[1].model, gap[1].lod.start, gap[1].lod.end), (2, 30.0, 36.0));
        // An end at or before the previous end moves 8 past it; a start
        // before the previous end moves to (previous end + 3·end)/4.
        let bad = ReachDecoratorSetDefinition { lods: [lod(2.0, 10.0), lod(4.0, 6.0), lod(0.0, 0.0), lod(0.0, 0.0)], ..Default::default() };
        let fixed = bad.postprocessed_levels([true, true, false, false]);
        assert_eq!((fixed[1].lod.start, fixed[1].lod.end), ((10.0 + 3.0 * 18.0) / 4.0, 18.0));
    }

    /// The postprocess's translucency constants: t 1 gives u 0, so A = 1/2,
    /// B = 0, C = 1/2; t 0 gives u 1, v 1/4, A = 1/2.25, B = A, C = A/4.
    #[test]
    fn translucency_follows_the_postprocess() {
        let of = |t: f32| ReachDecoratorSetDefinition { translucency: t, ..Default::default() }.translucency_constant();
        assert_eq!(of(1.0), [0.5, 0.0, 0.5, 1.0]);
        let [a, b, c, t] = of(0.0);
        assert!((a - 1.0 / 2.25).abs() < 1e-6 && (b - a).abs() < 1e-6 && (c - 0.25 * a).abs() < 1e-6 && t == 0.0);
    }
}
