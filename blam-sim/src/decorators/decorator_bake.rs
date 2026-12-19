//! The tools' decorator bake: scenario placements → per BSP the decorator
//! sets, one 16-byte instance buffer per set, per cluster the decorator
//! groups, each instance lit by ten rays (2-h3 §5.2–5.3). Package E-G.
//!
//! - Placement, cluster, grouping and encoding: T `0x140935DF0` (instance
//!   bytes `0x140934AD0`, the transform `0x140AB7CB0`, the leaf test
//!   `0x140805720`).
//! - Light: the `s_decorator_lightmap_sampler` game system, T `0x140C4AE70`
//!   → per BSP `0x140C4BE80`, per instance `0x140C4AF00`; the rays sample
//!   through [`crate::geometry::geometry_sampling::sample`] (T `0x140989F30`).
//! - Sort by mesh and the per-mesh ranges: T `0x140C4C150`.
//!
//! The eight corrections to what Baboon packs today (2-h3 §5.5) are in
//! [`encode_instance`]: byte 7 is `types[type].mesh`; positions truncate and
//! clamp to 65534 against a scale floored at 1e-4; the quaternion is
//! `round(c·127) + 127` carrying `√(scale/2)`; the scale is × the instance
//! placement's and clamped to `[0.001, 2]`; the motion byte is raw (sun
//! visibility for shader 3); the light is irradiance along the mean hit
//! normal × the hit albedo; RGBE is `floor + 1`, truncated. (The eighth,
//! the fade × resolution, is the draw's.)
//!
//! ODST packs differently (clamp 65,535, signed bytes, tint × 255, no light
//! rays; 5-odst C.1, 2-odst §6); this file is Halo 3's bake.

// Instance bytes and SH terms are indexed as the tool's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::{TagBlock, TagStruct};
use blam_tags::math::floating_point_tools::encode_rgbe_halo3;
use blam_tags::math::color_math::{linear_to_srgb, srgb_to_linear};
use blam_tags::geometry::read_compression_bounds_at_path;
use blam_tags::math::{RealPoint3d, RealQuaternion, RealVector3d};

use crate::geometry::geometry_sampling::{LevelSampling, SampleOutcome, ravi_order_3, read_tag, sample};
use blam_tags::math::real_math::{dot, unit_or_unchanged};
use blam_tags::math::matrix_math::quaternion_basis;
use blam_tags::math::real_math::basis_apply;
use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::scenario::scenario::{PlacementSource, ScenarioModel};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_resources::{decorator_set_reference, same_reference};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

// ---------------------------------------------------------------- inputs

/// A scenario decorator placement (80 bytes; 2-h3 §5.1).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorPlacement {
    pub position: RealPoint3d,
    pub type_index: u8,
    pub motion_scale: u8,
    pub ground_tint: u8,
    pub rotation: RealQuaternion,
    pub scale: f32,
    /// Linear RGB.
    pub tint: [f32; 3],
    /// The `decorators` element it came from, for its global transform.
    pub layer: u16,
}

/// A `decorators` element's `global offset` and `global x/y/z`, applied to
/// every placement of that element (T `0x140AB7CB0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoratorGlobalTransform {
    pub offset: [f32; 3],
    pub axes: [[f32; 3]; 3],
}

impl Default for DecoratorGlobalTransform {
    fn default() -> Self {
        DecoratorGlobalTransform { offset: [0.0; 3], axes: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] }
    }
}

/// A decorator set's ray pattern (`light sampling pattern`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LightSamplingPattern {
    #[default]
    Ground,
    Hanging,
}

/// A render model instance placement: where a decorator mesh sits in the
/// model, and its scale.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InstancePlacement {
    pub position: [f32; 3],
    pub scale: f32,
}

/// What the bake reads of a `decorator_set` and its render model.
#[derive(Debug, Clone, Default)]
pub struct DecoratorSetDefinition {
    pub render_model: Option<TagReference>,
    /// `render flags` bit 0.
    pub two_sided: bool,
    /// `render flags` bit 1.
    pub dont_sample_light_through_geometry: bool,
    /// `render shader` 0..5 (3 = `still + sun light only`).
    pub render_shader: u8,
    pub pattern: LightSamplingPattern,
    pub cull_block_size: f32,
    /// `decorator types[t].mesh`: an instance placement of the render model.
    pub type_meshes: Vec<i32>,
    /// `render model instance name valid count`.
    pub valid_count: usize,
    pub instance_placements: Vec<InstancePlacement>,
    /// The render model's compression box (`compression info[0]` position
    /// bounds), min and max.
    pub bounds: [[f32; 3]; 2],
    pub start_fade: f32,
    pub end_fade: f32,
    pub early_cull: f32,
}

/// One scenario decorator set: its tag and its placements, merged across the
/// scenario's layers by tag (as the scenario model merges them).
#[derive(Debug, Clone, Default)]
pub struct DecoratorSetInput {
    pub set: Option<TagReference>,
    pub placements: Vec<DecoratorPlacement>,
    pub definition: Option<DecoratorSetDefinition>,
}

/// What the bake reads beyond the [`Level`].
#[derive(Debug, Clone, Default)]
pub struct DecoratorBakeInputs {
    pub sets: Vec<DecoratorSetInput>,
    pub layers: Vec<DecoratorGlobalTransform>,
    /// Per scenario BSP, its `cloned bsp flags`.
    pub cloned_bsp_flags: Vec<u32>,
    pub warnings: Vec<String>,
}

/// What the bake does beyond placing.
#[derive(Debug, Clone, Copy)]
pub struct DecoratorBakeOptions {
    /// `light_decorators` (default on): light each instance by its rays where
    /// the BSP has lightmap data.
    pub light: bool,
}

impl Default for DecoratorBakeOptions {
    fn default() -> Self {
        DecoratorBakeOptions { light: true }
    }
}

fn axes_or_identity(x: RealVector3d, y: RealVector3d, z: RealVector3d) -> [[f32; 3]; 3] {
    let a = [[x.i, x.j, x.k], [y.i, y.j, y.k], [z.i, z.j, z.k]];
    // An unset transform (all zero) is the identity `[inferred]`.
    if a.iter().flatten().all(|v| *v == 0.0) { DecoratorGlobalTransform::default().axes } else { a }
}

/// Replay the scenario merge's set mapping for both builds and the draw
/// inputs. The base supplies the transform even when layers append to it.
/// An unreadable layer must not shift the slots of the remaining sets.
pub(super) fn read_decorator_layers(
    p: &BackendTags,
    m: &ScenarioModel,
    warnings: &mut Vec<String>,
    mut base: impl FnMut(TagStruct<'_>),
    mut append: impl FnMut(usize, TagBlock<'_>),
) -> Vec<u32> {
    let scenario = read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"scnr")), path: m.path.clone() }, warnings);
    let cloned = scenario.as_ref()
        .and_then(|s| s.root().field("structure bsps"))
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|e| e.read_int_any("cloned bsp flags").unwrap_or(0) as u32).collect())
        .unwrap_or_default();
    for (i, layer) in m.merges.decorator_layers.iter().enumerate() {
        let (path, tag) = match layer.source {
            PlacementSource::Scenario => (&m.path, scenario.clone()),
            PlacementSource::Merged(index) => {
                let Some(source) = m.merges.sources.get(usize::from(index)) else {
                    warnings.push(format!("{}: invalid decorator source {index}", m.path));
                    if i == 0 { break }
                    continue;
                };
                let tag = read_tag(p, &TagReference { group: Some(u32::from_be_bytes(*b"dc*s")), path: source.path.clone() }, warnings);
                (&source.path, tag)
            }
        };
        // A layer is meaningful only with its original destination block.
        // A provider without a pinned instance table can change between the
        // scenario load and this read. Never pair a different set's rows
        // with a slot chosen before the edit.
        let container = tag.as_ref().and_then(|t| t.root().descend("decorators[0]"));
        let sets = container.and_then(|d| d.field("sets")).and_then(|f| f.as_block());
        let Some((d, sets)) = container.zip(sets) else {
            if tag.is_some() && !layer.set_indices.is_empty() {
                warnings.push(format!("{path}: decorator sets changed after merge"));
            }
            if i == 0 { break }
            continue;
        };
        if sets.len() != layer.set_indices.len() || sets.iter().zip(&layer.set_indices).any(|(set, &index)| {
            index.is_some_and(|j| !m.decorators.get(j).is_some_and(|s| same_reference(s.set.as_ref(), decorator_set_reference(set).as_ref())))
        }) {
            warnings.push(format!("{path}: decorator sets changed after merge"));
            if i == 0 { break }
            continue;
        }
        if i == 0 {
            base(d);
        }
        for (set, &index) in sets.iter().zip(&layer.set_indices) {
            if let Some(index) = index
                && let Some(rows) = set.field("placements").and_then(|f| f.as_block())
            {
                append(index, rows);
            }
        }
    }
    cloned
}

/// A decorator set's definition and its render model's instance placements
/// and compression box.
fn set_definition(p: &BackendTags, set: &TagReference, warnings: &mut Vec<String>) -> Option<DecoratorSetDefinition> {
    let tag = read_tag(p, set, warnings)?;
    let root = tag.root();
    let flags: Vec<u32> = root.read_flag_names("render flags").unwrap_or_default().into_iter().map(|(b, _)| b).collect();
    let pattern = match root.read_enum_name("light sampling pattern").as_deref() {
        Some("hanging") => LightSamplingPattern::Hanging,
        _ => LightSamplingPattern::Ground,
    };
    let type_meshes = root
        .field("decorator types")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|t| t.read_int_any("mesh").unwrap_or(-1) as i32).collect())
        .unwrap_or_default();
    let mut def = DecoratorSetDefinition {
        render_model: tag_ref_field(&root, "render model"),
        two_sided: flags.contains(&0),
        dont_sample_light_through_geometry: flags.contains(&1),
        render_shader: root.field("render shader").and_then(|f| f.enum_index()).unwrap_or(0) as u8,
        pattern,
        cull_block_size: root.read_real("cull block size").unwrap_or(0.0),
        type_meshes,
        valid_count: root.read_int_any("render model instance name valid count").unwrap_or(0).max(0) as usize,
        start_fade: root.read_real("start fade").unwrap_or(0.0),
        end_fade: root.read_real("end fade").unwrap_or(0.0),
        early_cull: root.read_real("early cull").unwrap_or(0.0),
        ..DecoratorSetDefinition::default()
    };
    drop(tag);
    if let Some(rm) = def.render_model.as_ref().and_then(|r| read_tag(p, r, warnings)) {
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
        def.bounds = [[c.px_min, c.py_min, c.pz_min], [c.px_max, c.py_max, c.pz_max]];
    }
    Some(def)
}

/// Only the definitions, in the merged set order used by the baked buffers.
/// A draw has no need to reopen the scenario or its placement resources.
pub fn decorator_draw_inputs_load(p: &BackendTags, level: &Level) -> DecoratorBakeInputs {
    let mut warnings = Vec::new();
    let sets = level.scenario.decorators.iter().map(|s| DecoratorSetInput {
        set: s.set.clone(),
        definition: s.set.as_ref().and_then(|r| set_definition(p, r, &mut warnings)),
        placements: Vec::new(),
    }).collect();
    DecoratorBakeInputs { sets, warnings, ..Default::default() }
}

/// The scenario's merged decorators, their definitions and `cloned bsp flags`.
pub fn decorator_bake_inputs_load(p: &BackendTags, level: &Level) -> DecoratorBakeInputs {
    let m = &level.scenario;
    let mut inputs = decorator_draw_inputs_load(p, level);
    inputs.cloned_bsp_flags = read_decorator_layers(
        p, m, &mut inputs.warnings,
        |d| {
            let o = d.read_vec3("global offset");
            inputs.layers.push(DecoratorGlobalTransform {
                offset: [o.i, o.j, o.k],
                axes: axes_or_identity(d.read_vec3("global x"), d.read_vec3("global y"), d.read_vec3("global z")),
            });
        },
        |index, rows| {
            inputs.sets[index].placements.extend(rows.iter().map(|e| {
                let byte = |name: &str| e.read_int_any(name).unwrap_or(0) as u8;
                let tint = e.read_point3d("tint color");
                DecoratorPlacement {
                    position: e.read_point3d("position"),
                    type_index: byte("type index"),
                    motion_scale: byte("motion scale"),
                    ground_tint: byte("ground tint"),
                    rotation: e.read_quat("rotation"),
                    scale: e.read_real("scale").unwrap_or(1.0),
                    tint: [tint.x, tint.y, tint.z],
                    layer: 0,
                }
            }));
        },
    );
    inputs
}

// ---------------------------------------------------------------- output

/// A cluster's decorator group (60 bytes; 2-h3 §5.2).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DecoratorGroup {
    pub count: u16,
    /// The sbsp `decorator sets` index.
    pub set: u8,
    /// The instance buffer index (one buffer per set).
    pub buffer: u8,
    pub byte_offset: i32,
    pub bounds_min: [f32; 3],
    pub radius: f32,
    /// `max(extent, 1e-4) / 65535` per axis.
    pub bounds_scale: [f32; 3],
    pub center: [f32; 3],
    /// Per mesh past the first: the first instance whose mesh index is
    /// greater (`valid count − 1` entries when the set has more than one).
    pub model_start_index: Vec<u16>,
}

/// One BSP's decorators.
#[derive(Debug, Clone, Default)]
pub struct BspDecorators {
    pub bsp: BspIndex,
    /// The sbsp `decorator sets`: scenario set indices with at least one
    /// placement in this BSP, in scenario order.
    pub sets: Vec<usize>,
    /// One instance buffer per sbsp set, 16 bytes an instance.
    pub buffers: Vec<Vec<u8>>,
    /// Per cluster, its groups.
    pub clusters: Vec<Vec<DecoratorGroup>>,
    /// Instances lit, and removed because no ray found light.
    pub lit: usize,
    pub unlit_removed: usize,
    /// Placements dropped: no leaf (after the nudges), a bad type or mesh,
    /// owned by another BSP, or past the 1000-group limit.
    pub dropped_no_leaf: usize,
    pub dropped_bad_type: usize,
    pub dropped_owned: usize,
    pub dropped_group_limit: usize,
}

/// Every active BSP's decorators.
#[derive(Debug, Clone, Default)]
pub struct DecoratorGroups {
    pub bsps: Vec<BspDecorators>,
}

// ---------------------------------------------------------------- encoding

/// An instance before it is packed.
#[derive(Debug, Clone, Copy)]
struct Instance {
    position: [f32; 3],
    rotation: RealQuaternion,
    scale: f32,
    mesh: u8,
    motion: u8,
    ground_tint: u8,
    tint: [f32; 3],
}

/// The 16 bytes of an instance (T `0x140934AD0`, 2-h3 §5.2) against its
/// group's bounds: position `trunc(clamp((p − min)/scale, 0, 65534))`;
/// motion raw; mesh; quaternion `floor(q·√(clamp(s, −2, 2)/2)·127 + 0.5)`
/// clamped ±127, + 127 (PC, T `dword_1416904CC = 1`); colour
/// `trunc(linear_to_srgb(tint)·255)` and the ground tint (unlit; the light
/// replaces them).
#[allow(clippy::too_many_arguments)]
pub fn encode_instance(position: [f32; 3], bounds_min: [f32; 3], bounds_scale: [f32; 3], motion: u8, mesh: u8, rotation: RealQuaternion, scale: f32, tint: [f32; 3], ground_tint: u8) -> [u8; 16] {
    let mut out = [0u8; 16];
    for k in 0..3 {
        let q = ((position[k] - bounds_min[k]) / bounds_scale[k]).clamp(0.0, 65534.0) as u16;
        out[2 * k..2 * k + 2].copy_from_slice(&q.to_le_bytes());
    }
    out[6] = motion;
    out[7] = mesh;
    let f = (scale.clamp(-2.0, 2.0) / 2.0).sqrt();
    for (k, c) in [rotation.i, rotation.j, rotation.k, rotation.w].into_iter().enumerate() {
        let v = (c * f * 127.0 + 0.5).floor().clamp(-127.0, 127.0) as i32;
        out[8 + k] = (v + 127) as u8;
    }
    for k in 0..3 {
        out[12 + k] = (linear_to_srgb(tint[k]) * 255.0) as u8;
    }
    out[15] = ground_tint;
    out
}

/// A packed instance's quaternion as the shader decodes it, `b/255·2 − 1`.
pub fn decode_quaternion(b: [u8; 4]) -> [f32; 4] {
    b.map(|v| f32::from(v) / 255.0 * 2.0 - 1.0)
}

// ---------------------------------------------------------------- the bake

/// The ten rays: start as a fraction of the model box, direction, length
/// (ground T `0x141348120`, hanging T `0x141348240`).
pub const GROUND_RAYS: [([f32; 3], [f32; 3], f32); 10] = [
    ([0.5, 0.5, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.5, 0.5, 0.1], [0.0, 0.0, 1.0], 2.0),
    ([0.5, 0.1, 0.5], [0.0, 1.0, 0.0], 2.0),
    ([0.5, 0.9, 0.5], [0.0, -1.0, 0.0], 2.0),
    ([0.1, 0.5, 0.5], [1.0, 0.0, 0.0], 2.0),
    ([0.9, 0.5, 0.5], [-1.0, 0.0, 0.0], 2.0),
    ([0.9, 0.5, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.1, 0.5, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.5, 0.9, 0.9], [0.0, 0.0, -1.0], 2.8),
    ([0.5, 0.1, 0.9], [0.0, 0.0, -1.0], 2.8),
];

pub const HANGING_RAYS: [([f32; 3], [f32; 3], f32); 10] = [
    ([0.1, 0.5, 0.9], [1.0, 0.0, -0.1], 1.5),
    ([0.9, 0.5, 0.9], [-1.0, 0.0, -0.1], 1.5),
    ([0.5, 0.1, 0.9], [0.0, 1.0, -0.1], 1.5),
    ([0.5, 0.9, 0.9], [0.0, -1.0, -0.1], 1.5),
    ([0.1, 0.1, 0.8], [0.7, 0.7, 0.3], 1.5),
    ([0.9, 0.9, 0.8], [-0.7, -0.7, 0.3], 1.5),
    ([0.1, 0.9, 0.8], [0.7, -0.7, 0.3], 1.5),
    ([0.9, 0.1, 0.8], [-0.7, 0.7, 0.1], 1.5),
    ([0.5, 0.5, 0.7], [0.0, 0.0, 1.0], 1.0),
    ([0.5, 0.5, 0.9], [0.0, 0.0, -1.0], 2.0),
];

fn point(p: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x: p[0], y: p[1], z: p[2] }
}

/// The light of one instance (T `0x140C4AF00`, 2-h3 §5.3 steps 1–7): the
/// colour bytes and, for shader 3, the motion byte; `None` when no ray found
/// light (the tool removes the instance).
fn light_instance(level: &Level, sampling: &LevelSampling, def: &DecoratorSetDefinition, bytes: &[u8; 16], decoded: &Instance, sun: ([f32; 3], [f32; 3])) -> Option<([u8; 4], Option<u8>)> {
    let p = decoded.position;
    // The quaternion as the tool reads it back: `(byte − 127)·√2/127` (PC
    // bytes carry +127), its scale `s = |q|²` (T `0x14083A500`).
    let qd = [8, 9, 10, 11].map(|i| (f32::from(bytes[i].wrapping_sub(127) as i8) * 2f32.sqrt()) / 127.0);
    let s = ((qd[1] * qd[1] + qd[0] * qd[0]) + qd[2] * qd[2]) + qd[3] * qd[3];
    let q = RealQuaternion { i: qd[0], j: qd[1], k: qd[2], w: qd[3] };
    let tint = [0, 1, 2].map(|k| srgb_to_linear(f32::from(bytes[12 + k]) / 255.0));
    let g = f32::from(bytes[15]) / 255.0;
    let [bmin, bmax] = def.bounds;
    let d = [bmax[0] - bmin[0], bmax[1] - bmin[1], bmax[2] - bmin[2]];
    let r = dot(d, d).sqrt() / 2.0;
    // The model box's centre, where the `dont sample light through
    // geometry` test starts (T `0x140C4AF00`: `p + R(bmin + d/2)·s`).
    let centre = {
        let c = basis_apply(&quaternion_basis(q), [0, 1, 2].map(|k| d[k] * 0.5 + bmin[k]));
        [0, 1, 2].map(|k| c[k] * s + p[k])
    };
    let rays = match def.pattern {
        LightSamplingPattern::Ground => &GROUND_RAYS,
        LightSamplingPattern::Hanging => &HANGING_RAYS,
    };
    let mut sh = Sh9Rgb::default();
    let mut albedo = [0.0f32; 3];
    let mut normal = [0.0f32; 3];
    let mut total = 0.0f32;
    for (start, dir, length) in rays {
        let local = [0, 1, 2].map(|k| bmin[k] + d[k] * start[k]);
        let rl = basis_apply(&quaternion_basis(q), local);
        let origin = [0, 1, 2].map(|k| p[k] + rl[k] * s);
        let rv = basis_apply(&quaternion_basis(q), *dir);
        let v = rv.map(|c| c * r * length * s);
        // `dont sample light through geometry`: a hit between the centre
        // and the ray's origin is taken first.
        let mut hit = None;
        if def.dont_sample_light_through_geometry {
            let to = [origin[0] - centre[0], origin[1] - centre[1], origin[2] - centre[2]];
            let (outcome, s0) = sample(level, sampling, point(centre), RealVector3d { i: to[0], j: to[1], k: to[2] }, true, true);
            if outcome == SampleOutcome::Success {
                hit = Some(s0);
            }
        }
        if hit.is_none() {
            let (outcome, s1) = sample(level, sampling, point(origin), RealVector3d { i: v[0], j: v[1], k: v[2] }, true, true);
            if outcome == SampleOutcome::Success {
                hit = Some(s1);
            }
        }
        let Some(h) = hit else { continue };
        // A hit whose constant term is ≤ 0 in all three channels adds
        // nothing (T `0x140C4AF00`).
        if !(0..3).any(|c| h.light.sh.0[c][0] > 0.0) {
            continue;
        }
        let e = [h.point.x - p[0], h.point.y - p[1], h.point.z - p[2]];
        let w = 1.0 / (dot(e, e).sqrt() + (0.3 * r).max(1e-4));
        for c in 0..3 {
            for t in 0..9 {
                sh.0[c][t] += h.light.sh.0[c][t] * w;
            }
            albedo[c] += h.diffuse[c] * w;
            normal[c] += h.normal[c] * w;
        }
        total += w;
    }
    if total <= 0.0 {
        return None;
    }
    let n = unit_or_unchanged(normal);
    let mut k = 1.0;
    let mut motion = None;
    if def.render_shader == 3 {
        let (sun_dir, sun_color) = sun;
        let v = (0..3).map(|c| (ravi_order_3(sun_dir, &sh.0[c]) / total).max(0.0) / sun_color[c].max(1e-4)).fold(f32::INFINITY, f32::min);
        let v = (5.0 * v).clamp(0.0, 1.0);
        k = 1.0 - 0.75 * v;
        motion = Some((255.0 * v) as u8);
    }
    let light = [0, 1, 2].map(|c| (ravi_order_3(n, &sh.0[c]) * k / total).max(0.0));
    let colour = [0, 1, 2].map(|c| ((albedo[c] / total) * g + tint[c] * (1.0 - g)) * light[c]);
    Some((encode_rgbe_halo3(colour), motion))
}

/// The tool's unlit path (T `0x140C4AF00` with lighting off, the BSP
/// without a lightmap or `light_decorators` 0; Halo 3 Sapien `0x1407F1290`
/// the same): the tint read back from its bytes, × 1, RGBE-encoded; no
/// ground mix; a sun-only set's motion byte 0.
fn unlit_instance(def: &DecoratorSetDefinition, bytes: &[u8; 16]) -> ([u8; 4], Option<u8>) {
    let tint = [0, 1, 2].map(|k| srgb_to_linear(f32::from(bytes[12 + k]) / 255.0));
    (encode_rgbe_halo3(tint), (def.render_shader == 3).then_some(0))
}

/// A group under construction.
#[derive(Debug, Clone, Default)]
struct GroupBuild {
    key: (usize, usize, usize),
    instances: Vec<Instance>,
}

/// `n = clamp(ceil(extent/S), 1, 10)`, the cell `max(extent/n, 1e-4)`, and the
/// cell index `clamp(floor((v − min)/cell), 0, n − 1)`.
fn cell_of(v: f32, min: f32, max: f32, s: f32) -> usize {
    let extent = max - min;
    let n = ((extent / s).ceil() as i64).clamp(1, 10);
    let cell = (extent / n as f32).max(1e-4);
    (((v - min) / cell).floor() as i64).clamp(0, n - 1) as usize
}

fn extent_of<'a>(values: impl Iterator<Item = &'a f32>) -> (f32, f32) {
    values.fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)))
}

/// One set's instances of one cluster into groups (2-h3 §5.3 "Grouping"):
/// columns over x, rows over y inside each column's own range, layers over z
/// inside each (column, row)'s range; groups in the order their first
/// placement is met; at most 1000.
fn group_cluster(instances: &[Instance], cull_block_size: f32, dropped: &mut usize) -> Vec<GroupBuild> {
    let s = cull_block_size.clamp(3.0, 100.0);
    let (x0, x1) = extent_of(instances.iter().map(|i| &i.position[0]));
    let column: Vec<usize> = instances.iter().map(|i| cell_of(i.position[0], x0, x1, s)).collect();
    let mut row = vec![0usize; instances.len()];
    let mut layer = vec![0usize; instances.len()];
    let columns = column.iter().copied().max().map_or(0, |c| c + 1);
    for c in 0..columns {
        let members: Vec<usize> = (0..instances.len()).filter(|&i| column[i] == c).collect();
        let (y0, y1) = extent_of(members.iter().map(|&i| &instances[i].position[1]));
        for &i in &members {
            row[i] = cell_of(instances[i].position[1], y0, y1, s);
        }
        let rows = members.iter().map(|&i| row[i]).max().map_or(0, |r| r + 1);
        for r in 0..rows {
            let cell: Vec<usize> = members.iter().copied().filter(|&i| row[i] == r).collect();
            let (z0, z1) = extent_of(cell.iter().map(|&i| &instances[i].position[2]));
            for &i in &cell {
                layer[i] = cell_of(instances[i].position[2], z0, z1, s);
            }
        }
    }
    let mut groups: Vec<GroupBuild> = Vec::new();
    for (i, inst) in instances.iter().enumerate() {
        let key = (column[i], row[i], layer[i]);
        match groups.iter().position(|g| g.key == key) {
            Some(j) => groups[j].instances.push(*inst),
            None if groups.len() < 1000 => groups.push(GroupBuild { key, instances: vec![*inst] }),
            None => *dropped += 1,
        }
    }
    groups
}

/// A group's bounds, scale and sphere (2-h3 §5.3): the box of its positions;
/// the sphere from the larger of the extreme-x and extreme-y pairs (each a
/// sphere of radius `R·scale`, `R` the length of the model box's per-axis
/// largest magnitude), grown over every instance.
fn group_bounds(instances: &[Instance], model_r: f32) -> ([f32; 3], [f32; 3], [f32; 3], f32) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for i in instances {
        for k in 0..3 {
            lo[k] = lo[k].min(i.position[k]);
            hi[k] = hi[k].max(i.position[k]);
        }
    }
    let scale = [0, 1, 2].map(|k| (hi[k] - lo[k]).max(1e-4) / 65535.0);
    let extreme = |axis: usize| {
        let a = instances.iter().min_by(|x, y| x.position[axis].total_cmp(&y.position[axis]));
        let b = instances.iter().max_by(|x, y| x.position[axis].total_cmp(&y.position[axis]));
        a.zip(b)
    };
    let sphere_of = |a: &Instance, b: &Instance| {
        let (ra, rb) = (model_r * a.scale, model_r * b.scale);
        let ab = [b.position[0] - a.position[0], b.position[1] - a.position[1], b.position[2] - a.position[2]];
        let len = dot(ab, ab).sqrt();
        let radius = (len + ra + rb) / 2.0;
        // The centre on a→b where the two spheres' far sides are equidistant
        // `[inferred: 2-h3 §5.3 prints the fraction without its ½]`.
        let f = (rb - ra) / len.max(1e-4) * 0.5 + 0.5;
        ([0, 1, 2].map(|k| a.position[k] + ab[k] * f), radius, len)
    };
    let (mut center, mut radius) = match (extreme(0), extreme(1)) {
        (Some((a, b)), Some((c, d))) => {
            let x = sphere_of(a, b);
            let y = sphere_of(c, d);
            if y.2 > x.2 { (y.0, y.1) } else { (x.0, x.1) }
        }
        _ => ([0.0; 3], 0.0),
    };
    for i in instances {
        let e = [i.position[0] - center[0], i.position[1] - center[1], i.position[2] - center[2]];
        let dist = dot(e, e).sqrt();
        let reach = model_r * i.scale + dist;
        if reach > radius {
            let new_radius = (radius + reach) / 2.0;
            if dist > 0.0 {
                let shift = (new_radius - radius) / dist;
                center = [0, 1, 2].map(|k| center[k] + e[k] * shift);
            }
            radius = new_radius;
        }
    }
    (lo, scale, center, radius)
}

/// The decorators of every active BSP, in BSP index order (the tools bake at
/// each BSP's load; a placement already owned by an earlier BSP joins this
/// one only when this BSP's `cloned bsp flags` name that BSP).
pub fn decorator_bake(level: &Level, sampling: &LevelSampling, inputs: &DecoratorBakeInputs, options: DecoratorBakeOptions) -> DecoratorGroups {
    decorator_bake_threads(level, sampling, inputs, options, 0)
}

/// [`decorator_bake`] lighting on `threads` threads (0: the machine's
/// parallelism; the result is the same for any count).
pub fn decorator_bake_threads(level: &Level, sampling: &LevelSampling, inputs: &DecoratorBakeInputs, options: DecoratorBakeOptions, threads: usize) -> DecoratorGroups {
    let mut out = DecoratorGroups::default();
    let mut owner: Vec<Vec<Option<BspIndex>>> = inputs.sets.iter().map(|s| vec![None; s.placements.len()]).collect();
    for loaded in &level.bsps {
        let bsp = loaded.index;
        let Some(collision) = level.collision.bsp(bsp) else { continue };
        let cloned = inputs.cloned_bsp_flags.get(bsp as usize).copied().unwrap_or(0);
        let lit = options.light && loaded.lightmap.is_some();
        let mut result = BspDecorators { bsp, clusters: vec![Vec::new(); loaded.structure.clusters.len()], ..BspDecorators::default() };
        for (si, set) in inputs.sets.iter().enumerate() {
            let Some(def) = &set.definition else { continue };
            // 1–4: per placement, its instance, cluster and owner.
            let mut by_cluster: Vec<(u16, Vec<Instance>)> = Vec::new();
            for (pi, pl) in set.placements.iter().enumerate() {
                let Some(mesh) = def.type_meshes.get(pl.type_index as usize).copied().filter(|&m| m >= 0 && (m as usize) < def.instance_placements.len()) else {
                    result.dropped_bad_type += 1;
                    continue;
                };
                let ip = def.instance_placements[mesh as usize];
                let g = inputs.layers.get(pl.layer as usize).copied().unwrap_or_default();
                let local = basis_apply(&quaternion_basis(pl.rotation), ip.position);
                let v = [pl.position.x + local[0], pl.position.y + local[1], pl.position.z + local[2]];
                let position = [0, 1, 2].map(|k| g.offset[k] + g.axes[0][k] * v[0] + g.axes[1][k] * v[1] + g.axes[2][k] * v[2]);
                let scale = (pl.scale * ip.scale).clamp(0.001, 2.0);
                let up = basis_apply(&quaternion_basis(pl.rotation), [0.0, 0.0, 1.0]);
                let leaf = (0..5).find_map(|step| {
                    let nudge = 0.05 * step as f32;
                    collision.structure.bsp3d_test_point(point([0, 1, 2].map(|k| position[k] + up[k] * nudge)))
                });
                let Some(cluster) = leaf.and_then(|l| collision.cluster_of_leaf(l)) else {
                    result.dropped_no_leaf += 1;
                    continue;
                };
                match owner[si][pi] {
                    Some(b) if b != bsp && cloned & (1u32 << b) == 0 => {
                        result.dropped_owned += 1;
                        continue;
                    }
                    Some(_) => {}
                    None => owner[si][pi] = Some(bsp),
                }
                let inst = Instance {
                    position,
                    rotation: pl.rotation,
                    scale,
                    mesh: mesh as u8,
                    motion: pl.motion_scale,
                    ground_tint: pl.ground_tint,
                    tint: pl.tint,
                };
                match by_cluster.iter_mut().find(|(c, _)| *c == cluster) {
                    Some((_, v)) => v.push(inst),
                    None => by_cluster.push((cluster, vec![inst])),
                }
            }
            if by_cluster.is_empty() {
                continue;
            }
            by_cluster.sort_by_key(|(c, _)| *c);
            let set_index = result.sets.len() as u8;
            result.sets.push(si);
            let [bmin, bmax] = def.bounds;
            let model_r = (0..3).map(|k| bmin[k].abs().max(bmax[k].abs()).powi(2)).sum::<f32>().sqrt();
            // The groups and their packed instances, then the light of every
            // instance (in parallel; each reads only the level and its own
            // bytes), then the groups closed up as the tool leaves them.
            struct Pending {
                cluster: u16,
                bounds_min: [f32; 3],
                bounds_scale: [f32; 3],
                center: [f32; 3],
                radius: f32,
                first: usize,
                count: usize,
            }
            let mut pending: Vec<Pending> = Vec::new();
            // Per instance: its packed bytes, its decoded placement, its cluster's sun.
            type Job = ([u8; 16], Instance, ([f32; 3], [f32; 3]));
            let mut jobs: Vec<Job> = Vec::new();
            for (cluster, instances) in &by_cluster {
                let sun = loaded
                    .structure
                    .clusters
                    .get(*cluster as usize)
                    .and_then(|c| c.sky)
                    .and_then(|s| usize::try_from(s).ok())
                    .and_then(|s| sampling.skies.get(s))
                    .map_or(([0.0, 0.0, -1.0], [1.0; 3]), |s| s.sun_or_default());
                for group in group_cluster(instances, def.cull_block_size, &mut result.dropped_group_limit) {
                    let (bounds_min, bounds_scale, center, radius) = group_bounds(&group.instances, model_r);
                    pending.push(Pending { cluster: *cluster, bounds_min, bounds_scale, center, radius, first: jobs.len(), count: group.instances.len() });
                    for i in &group.instances {
                        let bytes = encode_instance(i.position, bounds_min, bounds_scale, i.motion, i.mesh, i.rotation, i.scale, i.tint, i.ground_tint);
                        let decoded = Instance {
                            position: [0, 1, 2].map(|k| bounds_min[k] + f32::from(u16::from_le_bytes([bytes[2 * k], bytes[2 * k + 1]])) * bounds_scale[k]),
                            ..*i
                        };
                        jobs.push((bytes, decoded, sun));
                    }
                }
            }
            let lights = crate::decorators::par_map(&jobs, threads, |(bytes, decoded, sun)| {
                if lit { light_instance(level, sampling, def, bytes, decoded, *sun) } else { Some(unlit_instance(def, bytes)) }
            });
            let mut buffer: Vec<u8> = Vec::new();
            for g in &pending {
                let mut packed: Vec<[u8; 16]> = Vec::with_capacity(g.count);
                for k in g.first..g.first + g.count {
                    let mut bytes = jobs[k].0;
                    match lights[k] {
                        Some((colour, motion)) => {
                            bytes[12..16].copy_from_slice(&colour);
                            if let Some(m) = motion {
                                bytes[6] = m;
                            }
                            result.lit += usize::from(lit);
                        }
                        None => {
                            result.unlit_removed += 1;
                            continue;
                        }
                    }
                    packed.push(bytes);
                }
                if packed.is_empty() {
                    continue;
                }
                // Sorted by mesh when the set has more than one, with the
                // per-mesh starts (T `0x140C4C150`; the tool's introsort is
                // unstable, this sort is stable).
                let mut model_start_index = Vec::new();
                if def.valid_count > 1 {
                    packed.sort_by_key(|b| b[7]);
                    for j in 0..def.valid_count - 1 {
                        let first = packed.iter().position(|b| usize::from(b[7]) > j).unwrap_or(packed.len());
                        model_start_index.push(first as u16);
                    }
                }
                let Some(slot) = result.clusters.get_mut(g.cluster as usize) else { continue };
                let byte_offset = buffer.len() as i32;
                for b in &packed {
                    buffer.extend_from_slice(b);
                }
                slot.push(DecoratorGroup {
                    count: packed.len() as u16,
                    set: set_index,
                    buffer: set_index,
                    byte_offset,
                    bounds_min: g.bounds_min,
                    radius: g.radius,
                    bounds_scale: g.bounds_scale,
                    center: g.center,
                    model_start_index,
                });
            }
            result.buffers.push(buffer);
        }
        out.bsps.push(result);
    }
    out
}

/// A packed instance's position as the shader decodes it: `min + u16 ·
/// scale`.
pub fn decode_position(bytes: &[u8; 16], group: &DecoratorGroup) -> [f32; 3] {
    [0, 1, 2].map(|k| group.bounds_min[k] + f32::from(u16::from_le_bytes([bytes[2 * k], bytes[2 * k + 1]])) * group.bounds_scale[k])
}

/// The scale a packed quaternion carries: `2|q|²`.
pub fn decode_scale(bytes: &[u8; 16]) -> f32 {
    let q = decode_quaternion([bytes[8], bytes[9], bytes[10], bytes[11]]);
    2.0 * q.iter().map(|c| c * c).sum::<f32>()
}

use crate::render::render_objects_static_lighting::DEFAULT_PROBE;
use crate::render::render_objects_static_lighting::dominant_light;
use crate::geometry::geometry_sampling::sh_eval_direction;
use crate::decorators::decorator_placement::Placement;

/// The ground a placement's colour leans toward by its ground tint: the
/// level's, which a set on its own has none of.
const GROUND: [f32; 3] = [0.5; 3];

/// The light a level's lightmap would bake into a decorator, which the
/// preview's own probe stands in for: the game's bake reads the lightmap's
/// probe toward its dominant light.
pub fn baked_light() -> [f32; 3] {
    let (direction, _, _) = dominant_light(&DEFAULT_PROBE);
    let basis = sh_eval_direction([direction[0], direction[1], direction[2]]);
    DEFAULT_PROBE.map(|channel| {
        channel
            .iter()
            .zip(basis)
            .map(|(a, b)| a * b)
            .sum::<f32>()
            .max(0.0)
    })
}

/// A placement's baked colour: its tint leaning toward the ground by its
/// ground tint, lit.
pub fn placement_light(placement: &Placement, light: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|channel| {
        let tint = placement.tint[channel]
            + (GROUND[channel] - placement.tint[channel]) * placement.ground_tint;
        tint * light[channel]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::floating_point_tools::decode_rgbe;

    #[test]
    fn an_instance_packs_as_the_tool_packs_it() {
        let q = RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 };
        let b = encode_instance([1.0, 2.0, 3.0], [0.0; 3], [1.0 / 65535.0; 3], 36, 5, q, 0.5, [0.5, 0.25, 0.0], 101);
        // Positions truncate and stop at 65534.
        assert_eq!(u16::from_le_bytes([b[0], b[1]]), 65534);
        assert_eq!(b[6], 36);
        assert_eq!(b[7], 5);
        // w = 1 × √(0.5/2) × 127 = 63.5 → floor(64.0) = 64, + 127.
        assert_eq!(b[11], 191);
        assert_eq!(b[8], 127);
        assert_eq!(b[15], 101);
        assert_eq!(b[12], (linear_to_srgb(0.5) * 255.0) as u8);
        // The scale comes back from the quaternion within a byte's rounding.
        assert!((decode_scale(&b) - 0.5).abs() < 0.03, "{}", decode_scale(&b));
        // The disagreeing case: Baboon's old `round((c + 1)·127.5)` carries no
        // scale, so it decodes to a unit quaternion (scale 2).
        let old = [q.i, q.j, q.k, q.w].map(|c| ((c + 1.0) * 127.5).round() as u8);
        let mut ob = b;
        ob[8..12].copy_from_slice(&old);
        assert!((decode_scale(&ob) - 0.5).abs() > 1.0);
    }

    #[test]
    fn rgbe_floors_and_truncates() {
        assert_eq!(encode_rgbe_halo3([0.0; 3]), [0; 4]);
        // m = 1: E = floor(0) + 1 = 1; 255 / 2^(1/4) = 214.4 → 214.
        let b = encode_rgbe_halo3([1.0, 0.5, 0.0]);
        assert_eq!(b, [214, 107, 0, 128]);
        let back = decode_rgbe(b);
        // The shader's exponent bias is 31.75 + 127/4, so a = 128 reads 2^(−31.75 + 32).
        assert!((back[0] / back[1] - 2.0).abs() < 0.02);
        // The disagreeing case: Baboon's `ceil` exponent with rounding gives
        // other bytes for the same colour.
        let e = (4.0f32 * 1.0f32.log2()).ceil();
        assert_ne!((255.0 / 2f32.powf(e / 4.0)).round() as u8, b[0]);
    }

    #[test]
    fn cells_split_at_the_block_size() {
        // 10 wu at S = 4: three cells of 3.33.
        assert_eq!(cell_of(0.0, 0.0, 10.0, 4.0), 0);
        assert_eq!(cell_of(5.0, 0.0, 10.0, 4.0), 1);
        assert_eq!(cell_of(10.0, 0.0, 10.0, 4.0), 2);
        // One point: one cell.
        assert_eq!(cell_of(3.0, 3.0, 3.0, 4.0), 0);
    }
}
