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
//! - Light: `structure_bsp_light_decorators_from_scenario` (`reach_tag_test`
//!   `0x1407FC790`, Sapien `0x140B1C6F0`) → `light_placement`
//!   (`reach_tag_test` `0x1407FA960`, Sapien `0x140B1A8C0`, the same 713
//!   instructions; read from the disassembly, neither decompiles; X
//!   `0x82797D00`), through Reach's dual-vMF sampler and its SH9 conversion
//!   (Sapien `0x140B79B20`).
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

use blam_tags::{TagFile, TagStruct};
use blam_tags::math::unit_vector_quantization::{pack_uhend3n, unpack_uhend3n};
use blam_tags::geometry::read_compression_bounds_at_path;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};

use crate::decorators::decorator_bake::{GROUND_RAYS, HANGING_RAYS};
use crate::geometry::geometry_sampling::{LevelSampling, read_tag};
use blam_tags::math::matrix_math::quaternion_basis;
use crate::geometry::geometry_sampling_reach::{ReachSampleOutcome, ReachSampling, reach_sample};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_lightmap_reach::{SKY_ANALYTICAL_LIGHT, VmfTerms};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::basis_apply;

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
    pub render_model: Option<TagReference>,
    pub lod_models: [Option<TagReference>; 3],
    pub texture: Option<TagReference>,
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
    /// end below 0 is clamped to 0. `Base` need not resolve: valid slots
    /// compact down, so a set with only `Lod2` draws it as level 0 (MCC Reach
    /// Sapien `0x140B196B0`, H4 Sapien `0x140BE9CA0`, the same code). Empty
    /// only when no slot resolves (the set does not render).
    pub fn postprocessed_levels(&self, resolved: [bool; 4]) -> Vec<ReachDecoratorLevel> {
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
    pub set: Option<TagReference>,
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

/// A `decorator_set` tag's own fields (the part of [`read_set_definition`]
/// that needs no other tag; the render model's placements and bounds are
/// left default).
pub fn set_definition_from_tag(tag: &TagFile) -> ReachDecoratorSetDefinition {
    let root = tag.root();
    let real = |n: &str| root.read_real(n).unwrap_or(0.0);
    ReachDecoratorSetDefinition {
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
    }
}

fn read_set_definition(p: &BackendTags, set: &TagReference, warnings: &mut Vec<String>) -> Option<ReachDecoratorSetDefinition> {
    let tag = read_tag(p, set, warnings)?;
    let mut def = set_definition_from_tag(&tag);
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
pub fn reach_decorator_inputs_load(p: &BackendTags, level: &Level) -> ReachDecoratorInputs {
    let m = &level.scenario;
    let mut inputs = ReachDecoratorInputs { axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ..ReachDecoratorInputs::default() };
    let mut warnings = Vec::new();
    let scenario = read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"scnr")), path: m.path.clone() }, &mut warnings);
    let resources: Vec<TagReference> =
        m.merges.sources.iter().filter(|s| s.group == "scenario_decorators_resource").map(|s| TagReference { group: Some(u32::from_be_bytes(*b"dc*s")), path: s.path.clone() }).collect();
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

/// `s_decorator_placement::adjust` (M `0x1403542F0`): from the originals
/// when already adjusted; the type's instance placement position rotated by
/// the placement and added; then through the global offset and axes; scale ×
/// the instance placement's, clamped to `[0.001, 2]`. Returns position and
/// scale.
pub fn adjust_placement(p: &ReachDecoratorPlacement, instance_scale: f32, instance_position: [f32; 3], offset: [f32; 3], axes: [[f32; 3]; 3]) -> ([f32; 3], f32) {
    let (pos, scale) = if p.flags & 2 != 0 { (p.original_point, p.original_scale) } else { (p.position, p.scale) };
    let r = basis_apply(&quaternion_basis(p.rotation), instance_position);
    let q = [pos.x + r[0], pos.y + r[1], pos.z + r[2]];
    let world = [0, 1, 2].map(|k| offset[k] + q[0] * axes[0][k] + q[1] * axes[1][k] + q[2] * axes[2][k]);
    let s = (scale * instance_scale).max(0.001);
    (world, if s >= 2.0 { 2.0 } else { s })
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

/// Where one scenario placement's instance landed in a BSP's build.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ReachPlacementSlot {
    /// The scenario set and the placement in it.
    pub set: usize,
    pub placement: usize,
    /// The cluster and the block in it (`clusters[cluster][block]`).
    pub cluster: usize,
    pub block: usize,
    /// The instance buffer (`buffers[buffer]`) and the instance's first byte.
    pub buffer: usize,
    pub byte: usize,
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
    /// Every placement this BSP built, in set then placement order.
    pub slots: Vec<ReachPlacementSlot>,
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

/// What [`reach_decorator_bake`] lights with.
pub struct ReachDecoratorLighting<'a> {
    pub mappings: &'a LevelSampling,
    pub sampling: &'a ReachSampling,
    /// `light_decorators` (on by default): off, every placement takes the
    /// unlit path, as a BSP without a lightmap does.
    pub light: bool,
}

/// The decorators of every active BSP in index order: a placement claimed by
/// an earlier BSP joins a later one only when that BSP's `cloned bsp flags`
/// name the first (M `0x140125FD0`, "duplicated in [BSP, cluster]").
/// `lighting` `None` lights every placement on the unlit path against the
/// game's built-in sky ("render: skies are missing", Sapien `0x140B7BD50`).
pub fn reach_decorator_bake(level: &Level, inputs: &ReachDecoratorInputs, lighting: Option<&ReachDecoratorLighting<'_>>) -> ReachDecorators {
    reach_decorator_bake_threads(level, inputs, lighting, 0)
}

/// [`reach_decorator_bake`] lighting on `threads` threads (0: the
/// machine's parallelism; the result is the same for any count).
pub fn reach_decorator_bake_threads(level: &Level, inputs: &ReachDecoratorInputs, lighting: Option<&ReachDecoratorLighting<'_>>, threads: usize) -> ReachDecorators {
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
        // Lit with rays only with `light_decorators` and a lightmap loaded
        // for this BSP (Sapien `qword_14557A9F8[bsp]`); otherwise the unlit
        // path.
        let lit = lighting.is_some_and(|l| l.light) && loaded.lightmap.is_some();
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
                let up = basis_apply(&quaternion_basis(p.rotation), [0.0, 0.0, 1.0]);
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
            let mut slots: Vec<(usize, usize, usize)> = Vec::with_capacity(built.len());
            for x in &built {
                let p = &set.placements[x.placement];
                let block = &mut result.clusters[x.cluster][x.block];
                let at = (block.byte_offset + 16 * u32::from(block.count)) as usize;
                slots.push((at, x.cluster, x.block));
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
            }
            // The light, from each instance's packed bytes (the game lights
            // the built blocks), placements in parallel.
            let blocks = &result.clusters;
            let packed = &buffer;
            let lights = crate::decorators::par_map(&slots, threads, |&(at, c, b)| {
                let bytes: &[u8; 16] = packed[at..at + 16].try_into().expect("16 bytes");
                let block = &blocks[c][b];
                light_placement(level, lighting, lit, def, bytes, block.bounds_min, block.bounds_size)
            });
            for (&(at, _, _), (rgbe, sun, from_sky)) in slots.iter().zip(lights) {
                buffer[at + 12..at + 16].copy_from_slice(&rgbe);
                buffer[at + 4] = sun;
                if lit {
                    result.lit += 1;
                    result.lit_from_sky += usize::from(from_sky);
                }
            }
            for (x, &(at, cluster, block)) in built.iter().zip(&slots) {
                result.slots.push(ReachPlacementSlot { set: si, placement: x.placement, cluster, block, buffer: palette, byte: at });
            }
            result.placed += built.len();
            result.buffers.push(buffer);
        }
        out.bsps.push(result);
    }
    out
}

// ---------------------------------------------------------------- light

/// The game's float-to-int store of a byte (`cvttss2si`, low byte kept): no
/// clamp; out of the int range (and NaN) the conversion's 0x80000000, so 0.
fn truncated_byte(x: f32) -> u8 {
    if x.is_nan() || !(-2_147_483_648.0..2_147_483_648.0).contains(&x) { 0 } else { x as i32 as u8 }
}

/// `maxss a, b`: `a` when it is greater, else `b` (so a NaN `a` gives `b`).
fn maxss(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// The largest of three as the light's code takes it: `max(g, b)`, then `r`
/// when greater.
fn max3(c: [f32; 3]) -> f32 {
    let m = maxss(c[1], c[2]);
    if c[0] > m { c[0] } else { m }
}

/// The exponent `frexp` gives a positive normal double (`x = m·2^e`, `m` in
/// `[0.5, 1)`).
fn frexp_exponent(x: f64) -> i32 {
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7FF) as i32;
    if e == 0 {
        // Subnormal: scale into the normal range first.
        return frexp_exponent(x * 2f64.powi(54)) - 54;
    }
    e - 1022
}

/// The quarter-stop encoding of a lit colour against its tinted colour
/// (Reach Sapien `0x140B1A8C0` tail, from the disassembly): `ratio =
/// max(final) / max(max(tinted), 0.01)`; at or below 1e-32 all four bytes
/// are 0. Otherwise `e` = `frexp(ratio)`'s exponent, `v = 2^e·2^−¼` and `k =
/// 4e`, then while `v > ratio`, `v ·= 2^−¼` and `k −= 1` (so `k =
/// floor(4·log2 ratio) + 1`); rgb = `trunc(clamp(final·255 / 2^(k/4), 0,
/// 255))`, a = `trunc(clamp(k + 127, 0, 255))`. The shader reads `rgb/255 ·
/// 2^(a/4 − 31.75)`.
pub fn encode_decorator_light(final_colour: [f32; 3], tinted: [f32; 3]) -> [u8; 4] {
    let ratio = max3(final_colour) / maxss(max3(tinted), 0.01);
    if f64::from(ratio).partial_cmp(&1e-32) != Some(std::cmp::Ordering::Greater) {
        return [0; 4];
    }
    let e = frexp_exponent(f64::from(ratio));
    let mut v = if e == 2 { 4.0 } else { 2f32.powf(e as f32) };
    let step = 0.5f32.powf(0.25);
    let mut k = 4 * e;
    v *= step;
    while v > ratio {
        v *= step;
        k -= 1;
    }
    let scale = 255.0 / 2f32.powf(k as f32 * 0.25);
    let ch = |x: f32| {
        let y = (x * scale).max(0.0);
        (if 255.0 > y { y } else { 255.0 }) as i32 as u8
    };
    let a = ((k + 127) as f32).max(0.0);
    [ch(final_colour[0]), ch(final_colour[1]), ch(final_colour[2]), (if 255.0 > a { a } else { 255.0 }) as i32 as u8]
}

/// A tint byte back to linear (Sapien `0x14050D860`): `pow(clamp(b/255, 0,
/// 1), 2.2)`.
fn tint_linear(b: u8) -> f32 {
    let x = (f32::from(b) / 255.0).max(0.0);
    (if x >= 1.0 { 1.0 } else { x }).powf(2.2)
}

/// A vMF lobe's bandwidth as its sharpness (Sapien `0x140B7A0F0`):
/// `pow(56.976875 − 56·clamp(b, 0, 1), −0.93375814)·55.384312 − 0.81427675`.
fn vmf_sharpness(bandwidth: f32) -> f32 {
    let b = if bandwidth.max(0.0) >= 1.0 {
        1.0
    } else if bandwidth > 0.0 {
        bandwidth
    } else {
        0.0
    };
    (56.976_875 - b * 56.0).powf(-0.933_758_14) * 55.384_31 - 0.814_276_75
}

/// The three zonal-harmonic normalisations (Sapien `0x14002D770`,
/// `0x14002D7C0`): `0.5/√π·√(4π)`, `√(3/π)·√(4π/3)·0.5`, `√(5/π)·√(4π/5)·0.5`
/// (each 1 up to rounding), computed as the game does in floats.
fn vmf_czh() -> [f32; 3] {
    let s = [12.566_371f32.sqrt(), 4.188_790_3f32.sqrt(), 2.513_274_2f32.sqrt()];
    [(0.5 / std::f32::consts::PI.sqrt()) * s[0], (0.954_929_65f32.sqrt() * s[1]) * 0.5, (1.591_549_4f32.sqrt() * s[2]) * 0.5]
}

/// A vMF lobe of sharpness `k` as order-3 zonal harmonics (Sapien
/// `0x140B7A170`): `[C0, (coth(k)·k − 1)·C1/k, ((k² + 3) − 3k·coth(k))·C2/k²]`,
/// the last two zero when `e^{2k} − 1` is within 1e-15 of 0, `coth` 1 when
/// it overflows; bands 1 and 2 are then capped at band 0.
fn vmf_zonal(k: f32) -> [f32; 3] {
    let c = vmf_czh();
    let e = (k + k).exp();
    let x = e - 1.0;
    let coth = if x.is_finite() {
        if f64::from(x).abs() <= 1e-15 { f32::MAX } else { (e + 1.0) / x }
    } else {
        1.0
    };
    let (c1, c2) = if coth == f32::MAX {
        (0.0, 0.0)
    } else {
        let v12 = (k * 3.0) * coth;
        ((((coth * k) - 1.0) * c[1]) / k, ((((k * k) + 3.0) - v12) * c[2]) / (k * k))
    };
    [c[0], if c1 <= c[0] { c1 } else { c[0] }, if c2 <= c[0] { c2 } else { c[0] }]
}

/// The order-3 basis at a direction (Sapien `0x1408BEE50`).
fn sh9_basis(d: [f32; 3]) -> [f32; 9] {
    let (x, y, z) = (d[0], d[1], d[2]);
    let v8 = 1.0 / std::f32::consts::PI.sqrt();
    let v9 = 3f32.sqrt() * v8;
    let v10 = 15f32.sqrt();
    [
        v8 * 0.5,
        (v9 * y) * -0.5,
        (v9 * z) * 0.5,
        (v9 * x) * -0.5,
        ((y * x) * (v10 * v8)) * 0.5,
        (((v10 * v8) * y) * z) * -0.5,
        ((5f32.sqrt() * (((z * z) * 3.0) - 1.0)) * v8) * 0.25,
        ((z * x) * (v10 * v8)) * -0.5,
        ((((x * x) - (y * y)) * v10) * v8) * 0.25,
    ]
}

/// A sample's dual vMF as nine SH terms a channel (Sapien `0x140B79B20`, from
/// the disassembly; the decorator light passes the third, analytical lobe
/// off): lobe 0 (direction `t[0]`, colour `t[1]`, bandwidth `t[1][3]`) and
/// lobe 1 (isotropic: only the constant basis term; colour `t[3]`,
/// bandwidth `t[3][3]`), each band scaled by its lobe's zonal harmonics.
pub fn dual_vmf_to_sh9(t: &VmfTerms) -> [[f32; 9]; 3] {
    let z0 = vmf_zonal(vmf_sharpness(t[1][3]));
    let z1 = vmf_zonal(vmf_sharpness(t[3][3]));
    let y0 = sh9_basis([t[0][0], t[0][1], t[0][2]]);
    let mut out = [[0.0f32; 9]; 3];
    for idx in 0..9 {
        let band = if idx == 0 { 0 } else if idx < 4 { 1 } else { 2 };
        let a = z0[band] * y0[idx];
        let b = z1[band] * if idx == 0 { y0[0] } else { 0.0 };
        for c in 0..3 {
            out[c][idx] = a * t[1][c] + b * t[3][c];
        }
    }
    out
}

/// Nine SH terms evaluated with the clamped-cosine convolution (Sapien
/// `0x1408BE4C0`).
fn sh9_evaluate(n: [f32; 3], sh: &[f32; 9]) -> f32 {
    let (x, y, z) = (n[0], n[1], n[2]);
    let quadratic = ((y * x) * sh[4] - (z * y) * sh[5]) - (z * x) * sh[7];
    let linear = (z * sh[2]) - ((y * sh[1]) + (x * sh[3]));
    ((quadratic * 0.273_136_9 + (linear * 0.325_735_23 + sh[0] * 0.282_095)) + ((((z * 3.0) * z) - 1.0) * sh[6]) * 0.078_847_97)
        + (((x * x) - (y * y)) * sh[8]) * 0.136_568_46
}

/// The game's built-in sky when the scenario has none (Sapien
/// `0x140B7BD50`, `xmmword_1421BC69C`..`6EC`): its default dual vMF, then the
/// sun's direction and intensity.
const MISSING_SKY: [f32; 22] = [
    -0.045_971_25,
    -0.256_160_5,
    0.965_541_5,
    1.0,
    1.754_306,
    1.543_852,
    2.033_247,
    0.294_311_2,
    -0.174_406_5,
    -0.984_354_4,
    0.025_110_66,
    1.0,
    0.289_907,
    0.122_186_8,
    0.0,
    0.996_935_4,
    -0.122_787_8,
    -0.696_364_3,
    // 0x3F3504F4: one ulp above `FRAC_1_SQRT_2`, as the binary holds it.
    f32::from_bits(0x3F35_04F4),
    4.659_558,
    3.947_189,
    3.600_812,
];

/// The unlit light (Sapien `0x140B7A350` over the sky's 22 reals, the
/// default dual vMF then the sun): `((a7·a[4..6] + a[12..14]) +
/// a11²·a[19..21]) / π`, and the sun byte's value `a[11]`. The sky is the
/// level's sky object's render model (`0x140B7C060`), else scenario sky 0's
/// (`0x140B7BD50`): sky 0's render model either way.
fn unlit_sky(lighting: Option<&ReachDecoratorLighting<'_>>) -> ([f32; 3], f32) {
    let a: [f32; 22] = match lighting.and_then(|l| l.sampling.skies.first()) {
        None => MISSING_SKY,
        Some(sky) => match sky.dual_vmf {
            None => MISSING_SKY,
            Some(t) => {
                let mut a = [0.0f32; 22];
                for k in 0..16 {
                    a[k] = t[k / 4][k % 4];
                }
                if let Some((dir, intensity)) = sky.sun {
                    a[16..19].copy_from_slice(&dir);
                    a[19..22].copy_from_slice(&intensity);
                }
                a
            }
        },
    };
    let inv_pi = 0.318_309_87f32;
    let s = a[11] * a[11];
    ([0, 1, 2].map(|c| (((a[7] * a[4 + c]) + a[12 + c]) + (s * a[19 + c])) * inv_pi), a[11])
}

/// What the game's sample buffer holds after one sampler call (Sapien
/// `0x14052A320`): a success's light and surface; after a miss the cleared
/// buffer (zero normal and albedo); after a hit on a BSP without a lightmap
/// (outcome 4) normal (0, 0, 1) and albedo (1, 1, 1).
#[derive(Debug, Clone, Copy, Default)]
struct SampleBuffer {
    ok: bool,
    terms: VmfTerms,
    point: [f32; 3],
    normal: [f32; 3],
    albedo: [f32; 3],
    sun: f32,
    analytical: i32,
}

fn sample_buffer(level: &Level, l: &ReachDecoratorLighting<'_>, start: [f32; 3], v: [f32; 3]) -> SampleBuffer {
    let (outcome, s) =
        reach_sample(level, l.mappings, l.sampling, RealPoint3d { x: start[0], y: start[1], z: start[2] }, RealVector3d { i: v[0], j: v[1], k: v[2] });
    match (outcome, s) {
        (ReachSampleOutcome::Success, Some(h)) => SampleBuffer {
            ok: true,
            terms: h.terms,
            point: [h.point.x, h.point.y, h.point.z],
            normal: h.normal,
            albedo: h.albedo,
            sun: h.sun,
            analytical: h.analytical_light_index,
        },
        (ReachSampleOutcome::NoLightmapForBsp, _) => SampleBuffer { normal: [0.0, 0.0, 1.0], albedo: [1.0; 3], ..SampleBuffer::default() },
        _ => SampleBuffer::default(),
    }
}

/// The frame `light_placement` casts from, read back from a packed instance
/// (X `0x82797D00` through `transform_point` X `0x82797798`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachPlacementRays {
    /// The packed position: UHenD3N × block size + block min.
    pub position: [f32; 3],
    /// The model box's centre placed (`C`), where the no-weight sky is
    /// looked up and the "don't sample light through geometry" rays start.
    pub centre: [f32; 3],
    /// The weight floor `max(0.3r, 1e-4)`.
    pub floor: f32,
    /// Per ray of the set's table, in order: origin and vector.
    pub rays: [([f32; 3], [f32; 3]); 10],
}

/// [`ReachPlacementRays`] for a packed instance: the quaternion `signed
/// byte·√2/127` (bytes 11, 10, 9, 8 → i, j, k, w) with scale `s = |q|²`,
/// the model box `bmin`, `d` of the set's render model; a local point `l`
/// places at `p + R(bmin + d·l)·s`; `r = |d|/2`; each ray's vector is
/// `R(dir)·r·length·s`.
pub fn placement_rays(def: &ReachDecoratorSetDefinition, bytes: &[u8; 16], block_min: [f32; 3], block_size: [f32; 3]) -> ReachPlacementRays {
    let u = unpack_uhend3n(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    let p = [0, 1, 2].map(|k| u[k] * block_size[k] + block_min[k]);
    let sqrt2 = 2f32.sqrt();
    let qc = [11, 10, 9, 8].map(|i| (f32::from(bytes[i] as i8) * sqrt2) / 127.0);
    let s = ((qc[1] * qc[1] + qc[0] * qc[0]) + qc[2] * qc[2]) + qc[3] * qc[3];
    let basis = quaternion_basis(RealQuaternion { i: qc[0], j: qc[1], k: qc[2], w: qc[3] });
    let bmin = def.bounds.map(|b| b[0]);
    let d = [0, 1, 2].map(|k| def.bounds[k][1] - def.bounds[k][0]);
    let place = |local: [f32; 3]| {
        let w = basis_apply(&basis, [0, 1, 2].map(|k| d[k] * local[k] + bmin[k]));
        [0, 1, 2].map(|k| w[k] * s + p[k])
    };
    let r = ((d[1] * d[1] + d[0] * d[0]) + d[2] * d[2]).sqrt() * 0.5;
    let table = if def.hanging { &HANGING_RAYS } else { &GROUND_RAYS };
    let rays = std::array::from_fn(|i| {
        let (start, dir, length) = &table[i];
        let reach = (r * length) * s;
        (place(*start), basis_apply(&basis, *dir).map(|c| c * reach))
    });
    ReachPlacementRays { position: p, centre: place([0.5; 3]), floor: (r * 0.3).max(1e-4), rays }
}

/// `light_placement` (Reach Sapien `0x140B1A8C0` = `reach_tag_test`
/// `0x1407FA960`; neither decompiles, read from the disassembly) on a packed
/// placement: returns the colour bytes 12–15, the sun byte 4, and whether the
/// sky stood in.
///
/// - Tint `pow(byte/255, 2.2)` (bytes 12–14), ground `g = byte 15/255`.
/// - Unlit (`lit` false: `light_decorators` off or no lightmap for the BSP):
///   tinted `tint·(1−g) + 0.3·g`, light [`unlit_sky`], sun its `a[11]`.
/// - Lit: the *packed* position (UHenD3N × block size + block min), the
///   quaternion `signed byte·√2/127` (bytes 11, 10, 9, 8 → i, j, k, w) with
///   scale `s = |q|²`; model box `bmin`, `d`; centre `C = p + R(bmin +
///   d/2)·s`; `r = |d|/2`; floor `max(0.3r, 1e-4)`. Per ray of the set's
///   table: origin `p + R(bmin + d·start)·s`, vector `R(dir)·r·len·s`. With
///   render flag bit 1 the ray first samples from `C` to its origin. The
///   sampler's result carries from ray to ray (the outcome register is set
///   to 2 once, before the loop): without the flag, once a ray has hit, the
///   later rays are not cast and that sample is taken again. A sample whose
///   SH DC is ≤ 0 in all three channels is skipped; otherwise `w = 1/(|hit
///   − p| + floor)` weighs its SH9 ([`dual_vmf_to_sh9`]), albedo, normal
///   and, when its analytical light is a sky's (`& 0xFFBEEF00`), its sun.
/// - No weight: the sky of the BSP holding `C` (its `default sky`, −1 → 0)
///   with weight 1, normal `(0, 0, 1)` + the last sample buffer's normal,
///   albedo the buffer's, no sun.
/// - `light = max(SH9(n)/Σw, 0)` at the normalised mean normal (once, from
///   the summed SH); tinted `(albedo/Σw)·g + tint·(1−g)`; final = tinted ·
///   light, encoded by [`encode_decorator_light`]; sun byte `trunc(sun/Σw ·
///   255)`, unclamped.
fn light_placement(
    level: &Level,
    lighting: Option<&ReachDecoratorLighting<'_>>,
    lit: bool,
    def: &ReachDecoratorSetDefinition,
    bytes: &[u8; 16],
    block_min: [f32; 3],
    block_size: [f32; 3],
) -> ([u8; 4], u8, bool) {
    let tint = [12, 13, 14].map(|i| tint_linear(bytes[i]));
    let g = f32::from(bytes[15]) / 255.0;
    let (Some(l), true) = (lighting, lit) else {
        let (light, sun) = unlit_sky(lighting);
        let tinted = [0, 1, 2].map(|c| tint[c] * (1.0 - g) + g * 0.3);
        let colour = [0, 1, 2].map(|c| tinted[c] * light[c]);
        return (encode_decorator_light(colour, tinted), truncated_byte(sun * 255.0), false);
    };
    let frame = placement_rays(def, bytes, block_min, block_size);
    let (p, centre, floor) = (frame.position, frame.centre, frame.floor);
    let mut sh = [[0.0f32; 9]; 3];
    let (mut albedo, mut normal, mut sun, mut total) = ([0.0f32; 3], [0.0f32; 3], 0.0f32, 0.0f32);
    let mut last = SampleBuffer::default();
    for &(origin, v) in &frame.rays {
        if def.render_flags & 2 != 0 {
            last = sample_buffer(level, l, centre, [0, 1, 2].map(|k| origin[k] - centre[k]));
        }
        if !last.ok {
            last = sample_buffer(level, l, origin, v);
            if !last.ok {
                continue;
            }
        }
        let h = dual_vmf_to_sh9(&last.terms);
        if !(h[0][0] > 0.0 || h[1][0] > 0.0 || h[2][0] > 0.0) {
            continue;
        }
        let e = [p[0] - last.point[0], p[1] - last.point[1], p[2] - last.point[2]];
        let w = 1.0 / (((e[1] * e[1] + e[0] * e[0]) + e[2] * e[2]).sqrt() + floor);
        for c in 0..3 {
            for t in 0..9 {
                sh[c][t] += h[c][t] * w;
            }
            albedo[c] += last.albedo[c] * w;
            normal[c] += last.normal[c] * w;
        }
        if last.analytical & SKY_ANALYTICAL_LIGHT == SKY_ANALYTICAL_LIGHT {
            sun += last.sun * w;
        }
        total += w;
    }
    let from_sky = total.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater);
    if from_sky {
        total = 1.0;
        let bsp = level.collision.leaf_at(level.active, RealPoint3d { x: centre[0], y: centre[1], z: centre[2] }).map(|(b, _)| b);
        let sky = bsp.and_then(|b| level.scenario.bsps.get(usize::from(b))).and_then(|b| b.default_sky).map_or(0, usize::from);
        if let Some(terms) = l.sampling.skies.get(sky).and_then(|s| s.dual_vmf) {
            let h = dual_vmf_to_sh9(&terms);
            if h[0][0] > 0.0 || h[1][0] > 0.0 || h[2][0] > 0.0 {
                for c in 0..3 {
                    for t in 0..9 {
                        sh[c][t] += h[c][t];
                    }
                    albedo[c] += last.albedo[c];
                }
                normal = [last.normal[0], last.normal[1], 1.0 + last.normal[2]];
            }
        }
    }
    let n = blam_tags::math::real_math::unit_unless_under_1e_4(normal);
    let light = [0, 1, 2].map(|c| {
        let v = sh9_evaluate(n, &sh[c]) / total;
        if v > 0.0 { v } else { 0.0 }
    });
    let inv = 1.0 / total;
    let tinted = [0, 1, 2].map(|c| ((albedo[c] * inv) * g) + tint[c] * (1.0 - g));
    let colour = [0, 1, 2].map(|c| tinted[c] * light[c]);
    (encode_decorator_light(colour, tinted), truncated_byte((sun / total) * 255.0), from_sky)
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
    /// leaves Base alone (its own 2–3), a missing Base compacts the valid
    /// slots down (the set still renders), and a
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
        let no_base = def.postprocessed_levels([false, true, true, false]);
        assert_eq!(no_base.iter().map(|level| level.model).collect::<Vec<_>>(), vec![1, 2], "valid slots compact down without Base");
        assert!(def.postprocessed_levels([false, false, false, false]).is_empty());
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

    /// The game's zero test is on the ratio and writes four zeros (Sapien
    /// `0x140B1A8C0`); the old port wrote `[0, 0, 0, 127]`. A ratio just
    /// above 1e-32 still encodes.
    #[test]
    fn zero_light_encodes_as_four_zeros() {
        assert_eq!(encode_decorator_light([0.0; 3], [0.5; 3]), [0; 4]);
        assert_ne!(encode_decorator_light([0.0; 3], [0.5; 3]), [0, 0, 0, 127]);
        assert_ne!(encode_decorator_light([1e-20, 0.0, 0.0], [0.5; 3]), [0; 4]);
        // k = floor(4·log2(ratio)) + 1 against the tint: ratio 1.1 → k 1.
        assert_eq!(encode_decorator_light([0.55; 3], [0.5; 3])[3], 128);
    }

    /// The sun byte is truncated with no clamp (`cvttss2si`, low byte): 300
    /// → 44, out of the int range → 0. Control: a clamp would give 255.
    #[test]
    fn the_sun_byte_is_not_clamped() {
        assert_eq!(truncated_byte(300.0), 44);
        assert_ne!(truncated_byte(300.0), 255);
        assert_eq!(truncated_byte(3e10), 0);
        assert_eq!(truncated_byte(f32::NAN), 0);
        assert_eq!(truncated_byte(127.9), 127);
    }

    /// The SH9 projection of a dual vMF (Sapien `0x140B79B20`): the zonal
    /// factors are 1 for band 0 and fall with the lobe's spread; a sharp lobe
    /// pointing up lights up more than down; and the result is not the
    /// per-sample `dual_vmf_diffuse` the old port summed (the two are not
    /// equivalent under SH9 truncation).
    #[test]
    fn the_dual_vmf_projects_to_sh9_as_the_game_does() {
        let z = vmf_zonal(vmf_sharpness(1.0));
        assert!((z[0] - 1.0).abs() < 1e-5 && z[1] < z[0] && z[2] < z[1] && z[2] > 0.0, "{z:?}");
        // Bandwidth 0 still has a little sharpness (0.456), not none.
        assert!((vmf_sharpness(0.0) - 0.4563).abs() < 1e-3);
        // `e^{2k} − 1` at 0 is 0: bands 1 and 2 vanish.
        assert_eq!(vmf_zonal(0.0)[1..], [0.0, 0.0]);
        let t: VmfTerms = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0], [0.2, 0.2, 0.2, 0.0]];
        let sh = dual_vmf_to_sh9(&t);
        let up = sh9_evaluate([0.0, 0.0, 1.0], &sh[0]);
        let down = sh9_evaluate([0.0, 0.0, -1.0], &sh[0]);
        assert!(up > down && down > 0.0, "{up} {down}");
        let old = crate::scenario::scenario_lightmap_reach::dual_vmf_diffuse(&t, [0.0, 0.0, 1.0], None)[0];
        assert!((up - old).abs() > 1e-3, "SH9 {up} vs dual-vMF diffuse {old}");
    }

    /// The unlit light over the game's built-in sky (`0x140B7A350`):
    /// `(a7·a4 + a12 + a11²·a19)/π` per channel.
    #[test]
    fn the_unlit_light_is_the_sky_ambient() {
        let (light, sun) = unlit_sky(None);
        let a = MISSING_SKY;
        let r = ((a[7] * a[4] + a[12]) + a[11] * a[11] * a[19]) * 0.318_309_87;
        assert!((light[0] - r).abs() < 1e-6);
        assert_eq!(sun, 1.0);
        // Control: without the sun term it is far dimmer.
        assert!(light[0] > (a[7] * a[4] + a[12]) * 0.318_309_87 * 2.0);
    }

}
