//! The bake of a level's decorators. The scenario keeps plants as loose
//! placements; at every load the games stand them in their BSPs, cut each
//! cluster's into blocks, pack them to 16 bytes and light them. One loop
//! does it for Halo 3, ODST, Reach and Halo 4; what differs is
//! [`DecoratorRules`] and the light ([`super::decorator_light`]).
//!
//! - Halo 3: T `0x140935DF0` (packing `0x140934AD0`, transform
//!   `0x140AB7CB0`, sort by mesh `0x140C4C150`).
//! - ODST: `structure_bsp_build_decorators_from_scenario_mcc` `0x140504580`
//!   (transform `0x140726DD0`, packing `0x140502CA0`, light and sort
//!   `0x14092AF80`).
//! - Reach: `structure_bsp_build_decorators_from_scenario` M `0x140125FD0`
//!   (`s_decorator_placement::adjust` M `0x1403542F0`).
//! - Halo 4: the same M `0x1401572A0` (adjust M `0x140450690`,
//!   `compress_placement` M `0x140155830`).
//!
//! The games light one plant after another on one thread. A plant's place,
//! owner and light depend on the level and its own bytes alone, so spreading
//! them over threads changes no result.

// Axes and bytes are indexed as the games' loops index them.
#![allow(clippy::needless_range_loop)]

use std::ops::Range;
use std::sync::Arc;

use blam_tags::math::color_math::{linear_to_srgb, linear_to_srgb_odst, srgb_to_linear};
use blam_tags::math::floating_point_tools::{encode_rgbe_halo3, encode_rgbe_odst, encode_rgbk_halo4};
use blam_tags::math::matrix_math::{frame, quaternion_basis};
use blam_tags::math::real_math::{BoundingSphere, IDENTITY3, basis_apply, dot};
use blam_tags::math::unit_vector_quantization::{pack_uhend3n, unpack_uhend3n};
use blam_tags::math::{RealPoint3d, RealQuaternion};
use blam_tags::{Column, Reads, TagBlock, Want};
use blam_tags_definitions::runtime::TagReference;

use crate::decorators::decorator_light::{DecoratorLightSampler, PackedPlant, PlantLight, UnlitDecorators};
use crate::decorators::decorator_placement::Placement;
use crate::decorators::decorator_rules::{DecoratorLightRule, DecoratorRules, InstanceEncoding, OwnerBspRule};
use crate::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use crate::geometry::geometry_sampling::sh_eval_direction;
use crate::render::render_objects_static_lighting::{DEFAULT_PROBE, dominant_light};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario::ScenarioLayer;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_layers::{Category, LayerKind, reference, same_reference};
use crate::scenario::scenario_zone_state::{Level, LevelError, LoadedBsp};
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::{LoadedTag, Tags};

/// Where a decorator mesh sits in its render model, and its scale.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct InstancePlacement {
    pub position: [f32; 3],
    pub scale: f32,
}

// ---------------------------------------------------------------- output

/// A level's decorators as they are drawn: one buffer for each set in each
/// BSP, with its blocks as ranges.
#[derive(Debug, Clone, Default)]
pub struct PlacedDecorators {
    /// The scenario's merged sets, in the order of `ScenarioModel::decorators`.
    pub sets: Vec<PlacedSet>,
    /// By active BSP, in index order.
    pub bsps: Vec<BspDecorators>,
}

#[derive(Debug, Clone)]
pub struct PlacedSet {
    pub tag: Option<TagReference>,
    /// `None`: the element names no set, or the set does not read.
    pub definition: Option<Arc<DecoratorSetDefinition>>,
}

#[derive(Debug, Clone, Default)]
pub struct BspDecorators {
    pub bsp: BspIndex,
    /// The sets with a plant in this BSP, in set order.
    pub sets: Vec<BspDecoratorSet>,
}

/// One set's plants in one BSP.
#[derive(Debug, Clone)]
pub struct BspDecoratorSet {
    /// Index into [`PlacedDecorators::sets`].
    pub set: u16,
    /// 16 bytes a plant, packed against its block's bounds
    /// ([`InstanceEncoding`]).
    pub instances: Arc<[u8]>,
    /// By cluster, then by the first placement in each.
    pub blocks: Vec<DecoratorBlock>,
    /// Plants lit by rays.
    pub lit: u32,
    /// Plants removed because no ray found light (Halo 3, ODST).
    pub dropped: u32,
}

impl BspDecoratorSet {
    fn empty(set: u16) -> Self {
        Self { set, instances: Arc::from(Vec::new()), blocks: Vec::new(), lit: 0, dropped: 0 }
    }
}

/// The most plants of a block: its counts and mesh starts are drawn as
/// 16-bit numbers, and a longer block of the game's becomes several with the
/// same bounds and sphere, which fade and draw as one.
const BLOCK_PLANTS: usize = 4096;

/// The unit of culling and of detail.
#[derive(Debug, Clone)]
pub struct DecoratorBlock {
    /// The first plant, counted in plants from the start of the buffer.
    pub first: u32,
    /// At most 4,096.
    pub count: u16,
    pub bounds_min: [f32; 3],
    /// Each at least 0.0001. Halo 3 and ODST store a position in 65,535ths
    /// of it.
    pub bounds_size: [f32; 3],
    pub sphere: BoundingSphere,
    /// Halo 3 and ODST, whose blocks are sorted by mesh: the first plant of
    /// each mesh of the render model, counted from the block's first. A mesh
    /// ends where the next starts. Empty in Reach and Halo 4, where the
    /// meshes of a block are mixed.
    pub mesh_starts: Vec<u16>,
    pub clusters: Vec<ClusterReference>,
}

// ---------------------------------------------------------------- input

/// What the bake reads of an 80-byte placement.
struct PlacementFields;

impl Reads for PlacementFields {
    const FIELDS: &'static [Want] = &[
        Want::new("position"),
        Want::new("type index"),
        Want::new("motion scale"),
        Want::new("ground tint"),
        Want::new("flags"),
        Want::new("rotation"),
        Want::new("scale"),
        Want::new("tint color"),
        Want::new("original point"),
        Want::new("original normal"),
        Want::new("runtime bsp index"),
    ];
}

/// Places in [`PlacementFields::FIELDS`].
const POSITION: usize = 0;
const TYPE_INDEX: usize = 1;
const MOTION_SCALE: usize = 2;
const GROUND_TINT: usize = 3;
const FLAGS: usize = 4;
const ROTATION: usize = 5;
const SCALE: usize = 6;
const TINT_COLOR: usize = 7;
const ORIGINAL_POINT: usize = 8;
const ORIGINAL_NORMAL: usize = 9;
const RUNTIME_BSP_INDEX: usize = 10;

/// A `placements` block as columns: a level has a quarter of a million rows,
/// read where they are stood up and not kept.
struct PlacementRows<'a> {
    len: usize,
    columns: [Option<Column<'a>>; PlacementFields::FIELDS.len()],
}

impl<'a> PlacementRows<'a> {
    fn of(block: &TagBlock<'a>) -> Self {
        let plan = block.plan::<PlacementFields>();
        Self { len: block.len(), columns: std::array::from_fn(|field| block.column(&plan, field)) }
    }

    fn vector(&self, field: usize, row: usize) -> [f32; 3] {
        self.columns[field].map_or([0.0; 3], |column| column.reals::<3>(row))
    }

    fn byte(&self, field: usize, row: usize) -> u8 {
        self.columns[field].map_or(0, |column| column.int(row) as u8)
    }

    fn read(&self, row: usize, owner: OwnerBspRule) -> StoredPlacement {
        // An older layout without the field: ODST's build takes 0, the
        // others an unscaled plant.
        let missing_scale = match owner {
            OwnerBspRule::First => 1.0,
            OwnerBspRule::LowestRuntimeIndex => 0.0,
        };
        let [i, j, k, w] = self.columns[ROTATION].map_or([0.0; 4], |column| column.reals::<4>(row));
        let mut stored = StoredPlacement {
            position: self.vector(POSITION, row),
            rotation: RealQuaternion { i, j, k, w },
            scale: self.columns[SCALE].map_or(missing_scale, |column| column.real(row)),
            type_index: usize::from(self.byte(TYPE_INDEX, row)),
            motion: self.byte(MOTION_SCALE, row),
            ground_tint: self.byte(GROUND_TINT, row),
            tint: self.vector(TINT_COLOR, row),
            runtime_bsp_index: self.columns[RUNTIME_BSP_INDEX].map_or(-1, |column| column.int(row) as i8),
        };
        // Flag bit 1: the position and scale are those of an earlier build,
        // whose sources lie in `original point` and `original normal`'s x.
        if self.columns[FLAGS].is_some_and(|column| column.bits(row) & 2 != 0) {
            stored.position = self.vector(ORIGINAL_POINT, row);
            stored.scale = self.vector(ORIGINAL_NORMAL, row)[0];
        }
        stored
    }
}

/// A placement before it is stood up.
#[derive(Debug, Clone, Copy, PartialEq)]
struct StoredPlacement {
    position: [f32; 3],
    rotation: RealQuaternion,
    scale: f32,
    type_index: usize,
    motion: u8,
    ground_tint: u8,
    /// Linear.
    tint: [f32; 3],
    runtime_bsp_index: i8,
}

/// `global offset` and `global x`, `y`, `z` of the scenario's first
/// `decorators` element, applied to every placement.
#[derive(Debug, Clone, Copy, PartialEq)]
struct GlobalTransform {
    offset: [f32; 3],
    axes: [[f32; 3]; 3],
}

impl GlobalTransform {
    const NONE: Self = Self { offset: [0.0; 3], axes: IDENTITY3 };
}

/// One merged set of the scenario and where its placements lie.
struct SetSource<'a> {
    tag: Option<TagReference>,
    /// By layer, in merge order.
    rows: Vec<PlacementRows<'a>>,
}

/// `decorators[0]` of the scenario's layers.
struct DecoratorSources<'a> {
    transform: GlobalTransform,
    sets: Vec<SetSource<'a>>,
}

impl<'a> DecoratorSources<'a> {
    /// The placements under the sets the scenario model lists. An element
    /// the model has no entry of its own for adds to the first set of its
    /// name: the per-BSP layers of Halo 3 (`0x140418E40`) and ODST
    /// (`0x1404EC650`) name sets of the scenario or its resource, and one
    /// that names no such set is left out. The transform is the first
    /// layer's that has a `decorators` element.
    fn read(level: &Level, layers: &'a [(&ScenarioLayer, LoadedTag)], rules: &DecoratorRules) -> Self {
        let entries = &level.scenario.decorators;
        let mut sets: Vec<SetSource<'a>> =
            entries.iter().map(|entry| SetSource { tag: entry.set.clone(), rows: Vec::new() }).collect();
        let mut transform = None;
        for (layer, tag) in layers {
            let Some(decorators) = tag.root().descend("decorators[0]") else { continue };
            transform.get_or_insert_with(|| {
                let vector = |name: &str| {
                    let vector = decorators.read_vec3(name);
                    [vector.i, vector.j, vector.k]
                };
                GlobalTransform {
                    offset: vector("global offset"),
                    axes: rules.zero_axes.axes([vector("global x"), vector("global y"), vector("global z")]),
                }
            });
            let Some(elements) = decorators.field("sets").and_then(|field| field.as_block()) else { continue };
            for (index, element) in elements.iter().enumerate() {
                let Some(placements) = element.field("placements").and_then(|field| field.as_block()) else { continue };
                let entry = match layer.kind {
                    LayerKind::BspLayer(_) => {
                        let tag = reference(element, "decorator set");
                        entries.iter().position(|entry| same_reference(entry.set.as_ref(), tag.as_ref()))
                    }
                    LayerKind::Scenario | LayerKind::Resource | LayerKind::Child => {
                        entries.iter().position(|entry| entry.source == layer.source && usize::from(entry.block_index) == index)
                    }
                };
                if let Some(entry) = entry {
                    sets[entry].rows.push(PlacementRows::of(&placements));
                }
            }
        }
        Self { transform: transform.unwrap_or(GlobalTransform::NONE), sets }
    }
}

// ---------------------------------------------------------------- a plant

/// A placement stood up in the level.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Plant {
    pub position: [f32; 3],
    pub rotation: RealQuaternion,
    pub scale: f32,
    pub mesh: u8,
    pub motion: u8,
    pub ground_tint: u8,
    /// Linear.
    pub tint: [f32; 3],
}

/// The games' `adjust`: the mesh's place in the model, turned by the
/// placement, is added to its position; the global transform moves the
/// result; the scales are multiplied.
fn stand_up(stored: &StoredPlacement, mesh: u8, instance: &InstancePlacement, rules: &DecoratorRules, transform: &GlobalTransform) -> Plant {
    let turned = basis_apply(&quaternion_basis(stored.rotation), instance.position);
    let local: [f32; 3] = std::array::from_fn(|axis| stored.position[axis] + turned[axis]);
    let [x, y, z] = transform.axes;
    Plant {
        position: std::array::from_fn(|axis| transform.offset[axis] + local[0] * x[axis] + local[1] * y[axis] + local[2] * z[axis]),
        rotation: stored.rotation,
        scale: rules.scale(stored.scale, instance.scale),
        mesh,
        motion: stored.motion,
        ground_tint: stored.ground_tint,
        tint: stored.tint,
    }
}

/// [`stand_up`] with the mesh of the placement's type. `None`: the type is
/// not the set's, or its render model has no such mesh.
fn stand_up_type(stored: &StoredPlacement, set: &DecoratorSetDefinition, rules: &DecoratorRules, transform: &GlobalTransform) -> Option<Plant> {
    let mesh = u8::try_from(*set.type_meshes.get(stored.type_index)?).ok()?;
    Some(stand_up(stored, mesh, set.instance_placements.get(usize::from(mesh))?, rules, transform))
}

/// The cluster of `bsp` a plant stands in. One whose foot is in no leaf is
/// looked for along its up: 0.05 at a time, four times; in ODST at 2, 4, 8
/// and 16 twentieths of its model's radius.
fn cluster_of(level: &Level, bsp: &LoadedBsp, plant: &Plant, rule: DecoratorLightRule, model_reach: f32) -> Option<u16> {
    let collision = level.collision.bsp(bsp.index)?;
    let leaf_at = |[x, y, z]: [f32; 3]| collision.structure.bsp3d_test_point(RealPoint3d { x, y, z });
    let leaf = leaf_at(plant.position).or_else(|| {
        let up = quaternion_basis(plant.rotation)[2];
        let lifts = match rule {
            DecoratorLightRule::Halo3 | DecoratorLightRule::Reach | DecoratorLightRule::Halo4 => [1.0f32, 2.0, 3.0, 4.0].map(|step| step * 0.05),
            DecoratorLightRule::Odst => [2.0f32, 4.0, 8.0, 16.0].map(|step| step * 0.05 * model_reach),
        };
        lifts.into_iter().find_map(|lift| leaf_at(std::array::from_fn(|axis| plant.position[axis] + up[axis] * lift)))
    })?;
    collision.cluster_of_leaf(leaf).filter(|cluster| usize::from(*cluster) < bsp.structure.clusters.len())
}

// ---------------------------------------------------------------- packing

/// What the largest scale a quaternion carries is divided by its root for.
fn largest_packed_scale(encoding: InstanceEncoding) -> f32 {
    match encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst | InstanceEncoding::Reach => 2.0,
        InstanceEncoding::Halo4 => 5.0,
    }
}

/// The components `i, j, k, w` times the root of the scale, as signed
/// 127ths of the root of the largest: `floor(clamp(c·√s·127/√largest, ±127) +
/// 0.5)`.
fn signed_components(plant: &Plant, encoding: InstanceEncoding) -> [i32; 4] {
    let largest = largest_packed_scale(encoding);
    let root = plant.scale.clamp(-largest, largest).sqrt();
    plant.rotation.to_array().map(|part| (((part * root) * 127.0 / largest.sqrt()).clamp(-127.0, 127.0) + 0.5).floor() as i32)
}

/// Four signed components in one 32-bit number, the first in the lowest
/// byte. They are added as the games add them: a negative one takes one from
/// the byte above.
fn packed_components([a, b, c, d]: [i32; 4]) -> [u8; 4] {
    let above = |low: i32, high: i32| low.wrapping_add(high.wrapping_shl(8));
    above(a, above(b, above(c, d))).to_le_bytes()
}

/// A plant's 16 bytes against its block's bounds, not yet lit.
///
/// | Bytes | Halo 3 | ODST | Reach, Halo 4 |
/// |---|---|---|---|
/// | 0 to 5 | position, three 16-bit numbers up to 65,534 | up to 65,535 | position in 11, 11 and 10 bits; the light's sun byte; 0 |
/// | 6, 7 | motion, mesh | the same | the same |
/// | 8 to 11 | `i, j, k, w`, 127 added | signed | signed, `w, k, j, i` |
/// | 12 to 14 | tint, sRGB | tint, ODST's sRGB | tint to the power 1 / 2.2 |
/// | 15 | ground tint | the same | the same |
///
/// Halo 3 T `0x140934AD0`; ODST `0x140502CA0`; Reach M `0x140410840`,
/// `0x140124B00`, `0x140410340`; Halo 4 Sapien `0x140582170`.
pub(crate) fn pack_instance(encoding: InstanceEncoding, plant: &Plant, bounds_min: [f32; 3], bounds_size: [f32; 3]) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    bytes[6] = plant.motion;
    bytes[7] = plant.mesh;
    bytes[15] = plant.ground_tint;
    let words = |bytes: &mut [u8; 16], last: f32| {
        for axis in 0..3 {
            let steps = (plant.position[axis] - bounds_min[axis]) / (bounds_size[axis] / 65535.0);
            bytes[2 * axis..2 * axis + 2].copy_from_slice(&(steps.clamp(0.0, last) as u16).to_le_bytes());
        }
    };
    let shares = || std::array::from_fn(|axis| (plant.position[axis] - bounds_min[axis]) / bounds_size[axis]);
    match encoding {
        InstanceEncoding::Halo3 => {
            words(&mut bytes, 65534.0);
            let root = (plant.scale.clamp(-2.0, 2.0) / 2.0).sqrt();
            for (byte, part) in bytes[8..12].iter_mut().zip(plant.rotation.to_array()) {
                *byte = ((part * root * 127.0 + 0.5).floor().clamp(-127.0, 127.0) as i32 + 127) as u8;
            }
            for channel in 0..3 {
                bytes[12 + channel] = (linear_to_srgb(plant.tint[channel]) * 255.0) as u8;
            }
        }
        InstanceEncoding::Odst => {
            words(&mut bytes, 65535.0);
            bytes[8..12].copy_from_slice(&packed_components(signed_components(plant, encoding)));
            for channel in 0..3 {
                bytes[12 + channel] = (linear_to_srgb_odst(plant.tint[channel]) * 255.0) as i32 as u8;
            }
        }
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => {
            bytes[0..4].copy_from_slice(&pack_uhend3n(shares()).to_le_bytes());
            let [i, j, k, w] = signed_components(plant, encoding);
            bytes[8..12].copy_from_slice(&packed_components([w, k, j, i]));
            for channel in 0..3 {
                bytes[12 + channel] = (plant.tint[channel].clamp(0.0, 1.0).powf(0.454_545_44) * 255.0) as i32 as u8;
            }
        }
    }
    bytes
}

/// A packed plant read back, as the light reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Unpacked {
    pub position: [f32; 3],
    /// Its squared length is the scale.
    pub rotation: RealQuaternion,
    pub scale: f32,
    /// Linear.
    pub tint: [f32; 3],
    /// 0 to 1.
    pub ground_tint: f32,
}

pub(crate) fn unpack_instance(encoding: InstanceEncoding, bytes: &[u8; 16], bounds_min: [f32; 3], bounds_size: [f32; 3]) -> Unpacked {
    let (position, rotation, scale) = unpack_pose(encoding, bytes, bounds_min, bounds_size);
    let tint = match encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst => [12, 13, 14].map(|at| srgb_to_linear(f32::from(bytes[at]) / 255.0)),
        // Reach Sapien `0x14050D860`, Halo 4 `0x1404FBF60`.
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => [12, 13, 14].map(|at| (f32::from(bytes[at]) / 255.0).powf(2.2)),
    };
    Unpacked { position, rotation, scale, tint, ground_tint: f32::from(bytes[15]) / 255.0 }
}

/// The rest transform of one packed placement, using the bounds it was baked
/// against. Used for picking the current instance stream.
pub fn instance_transform(
    encoding: InstanceEncoding,
    bytes: &[u8; 16],
    bounds_min: [f32; 3],
    bounds_size: [f32; 3],
) -> Option<[f32; 12]> {
    let (position, rotation, scale) = unpack_pose(encoding, bytes, bounds_min, bounds_size);
    (scale > 0.0 && position.iter().all(|axis| axis.is_finite())).then(|| frame(quaternion_basis(rotation), position, scale))
}

fn unpack_pose(
    encoding: InstanceEncoding,
    bytes: &[u8; 16],
    bounds_min: [f32; 3],
    bounds_size: [f32; 3],
) -> ([f32; 3], RealQuaternion, f32) {
    let word = |axis: usize| f32::from(u16::from_le_bytes([bytes[2 * axis], bytes[2 * axis + 1]]));
    let position = match encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst => {
            std::array::from_fn(|axis| word(axis) * (bounds_size[axis] / 65535.0) + bounds_min[axis])
        }
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => {
            let shares = unpack_uhend3n(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
            std::array::from_fn(|axis| shares[axis] * bounds_size[axis] + bounds_min[axis])
        }
    };
    let [a, b, c, d] = [bytes[8], bytes[9], bytes[10], bytes[11]];
    let signed = match encoding {
        InstanceEncoding::Halo3 => [a, b, c, d].map(|byte| byte.wrapping_sub(127) as i8),
        InstanceEncoding::Odst => [a, b, c, d].map(|byte| byte as i8),
        InstanceEncoding::Reach | InstanceEncoding::Halo4 => [d, c, b, a].map(|byte| byte as i8),
    };
    let root = largest_packed_scale(encoding).sqrt();
    let [i, j, k, w] = signed.map(|part| (f32::from(part) * root) / 127.0);
    (position, RealQuaternion { i, j, k, w }, ((j * j + i * i) + k * k) + w * w)
}

/// The light in its place: the color over the tint, the sun byte in the
/// motion's (Halo 3, ODST) or in its own.
fn write_light(bytes: &mut [u8; 16], light: PlantLight, encoding: InstanceEncoding) {
    bytes[12..16].copy_from_slice(&light.color);
    if let Some(sun) = light.sun {
        let at = match encoding {
            InstanceEncoding::Halo3 | InstanceEncoding::Odst => 6,
            InstanceEncoding::Reach | InstanceEncoding::Halo4 => 4,
        };
        bytes[at] = sun;
    }
}

// ---------------------------------------------------------------- blocks

/// What the blocks read of a set's model box.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ModelShape {
    low: [f32; 3],
    high: [f32; 3],
    /// The length of the farthest bound on each axis: how far the model
    /// reaches from its origin.
    reach: f32,
    center: [f32; 3],
    half_diagonal: f32,
}

impl ModelShape {
    fn of([low, high]: [[f32; 3]; 2]) -> Self {
        let farthest: [f32; 3] = std::array::from_fn(|axis| low[axis].abs().max(high[axis].abs()));
        let size: [f32; 3] = std::array::from_fn(|axis| high[axis] - low[axis]);
        Self {
            low,
            high,
            reach: dot(farthest, farthest).sqrt(),
            center: std::array::from_fn(|axis| (low[axis] + high[axis]) * 0.5),
            half_diagonal: dot(size, size).sqrt() * 0.5,
        }
    }
}

/// A block's plants, by place in their cluster's list, and its bounds.
#[derive(Debug, Clone, PartialEq)]
struct BlockShape {
    members: Vec<u32>,
    bounds_min: [f32; 3],
    bounds_size: [f32; 3],
    sphere: BoundingSphere,
}

/// `members` in cells along `axis`: `n = clamp(ceil(extent / size), 1,
/// most)` cells of `max(extent / n, 0.0001)`, the empty ones left out.
fn cells(plants: &[Plant], members: &[u32], axis: usize, size: f32, most: u8) -> Vec<Vec<u32>> {
    let at = |member: u32| plants[member as usize].position[axis];
    let (low, high) = members.iter().fold((f32::MAX, f32::MIN), |(low, high), &member| (low.min(at(member)), high.max(at(member))));
    let extent = high - low;
    let count = ((extent / size).ceil() as i32).clamp(1, i32::from(most));
    let width = (extent / count as f32).max(1e-4);
    let mut cells = vec![Vec::new(); count as usize];
    for &member in members {
        cells[(((at(member) - low) / width).floor() as i32).clamp(0, count - 1) as usize].push(member);
    }
    cells.retain(|cell| !cell.is_empty());
    cells
}

/// One cluster's plants in blocks: columns along x, rows along y in each
/// column's own range, layers along z in each of those, in the order their
/// first plants were placed.
fn shape_blocks(plants: &[Plant], members: &[u32], shape: &ModelShape, encoding: InstanceEncoding, size: f32, most: u8) -> Vec<BlockShape> {
    let mut blocks: Vec<Vec<u32>> = Vec::new();
    for column in cells(plants, members, 0, size, most) {
        for row in cells(plants, &column, 1, size, most) {
            blocks.extend(cells(plants, &row, 2, size, most));
        }
    }
    blocks.sort_by_key(|block| block.first().copied());
    blocks
        .into_iter()
        .map(|members| {
            let held: Vec<&Plant> = members.iter().map(|&member| &plants[member as usize]).collect();
            let (low, high) = block_bounds(&held, shape, encoding);
            BlockShape {
                bounds_min: low,
                bounds_size: std::array::from_fn(|axis| (high[axis] - low[axis]).max(1e-4)),
                sphere: block_sphere(&held, shape, encoding),
                members,
            }
        })
        .collect()
}

/// The box a block's positions are packed in: of the positions, in Halo 4 of
/// the plants' turned model boxes.
fn block_bounds(plants: &[&Plant], shape: &ModelShape, encoding: InstanceEncoding) -> ([f32; 3], [f32; 3]) {
    let mut low = [f32::MAX; 3];
    let mut high = [f32::MIN; 3];
    let mut hold = |point: [f32; 3]| {
        for axis in 0..3 {
            low[axis] = low[axis].min(point[axis]);
            high[axis] = high[axis].max(point[axis]);
        }
    };
    for plant in plants {
        match encoding {
            InstanceEncoding::Halo3 | InstanceEncoding::Odst | InstanceEncoding::Reach => hold(plant.position),
            InstanceEncoding::Halo4 => {
                let basis = quaternion_basis(plant.rotation);
                for corner in 0..8 {
                    let corner = std::array::from_fn(|axis| {
                        (if corner >> axis & 1 != 0 { shape.high[axis] } else { shape.low[axis] }) * plant.scale
                    });
                    let turned = basis_apply(&basis, corner);
                    hold(std::array::from_fn(|axis| plant.position[axis] + turned[axis]));
                }
            }
        }
    }
    (low, high)
}

/// The plants lowest and highest along `axis`; the first to reach an end
/// keeps it.
fn extremes<'a>(plants: &[&'a Plant], axis: usize) -> Option<(&'a Plant, &'a Plant)> {
    let first = *plants.first()?;
    let (mut lowest, mut highest) = (first, first);
    for &plant in plants {
        if plant.position[axis] < lowest.position[axis] {
            lowest = plant;
        }
        if plant.position[axis] > highest.position[axis] {
            highest = plant;
        }
    }
    Some((lowest, highest))
}

/// A block's sphere: around its extreme pair along x or along y, each plant
/// a sphere of the model's radius times its scale, whichever pair spans
/// more; then grown over every plant in turn. Halo 3, ODST (`0x140504580`)
/// and Reach (M `0x140125FD0`) take the model's reach about each plant's
/// foot and, of equal spans, y; Halo 4 half the box's diagonal, x, and grows
/// toward the box's center.
fn block_sphere(plants: &[&Plant], shape: &ModelShape, encoding: InstanceEncoding) -> BoundingSphere {
    let halo4 = match encoding {
        InstanceEncoding::Halo3 | InstanceEncoding::Odst | InstanceEncoding::Reach => false,
        InstanceEncoding::Halo4 => true,
    };
    let (model_radius, model_center, least) = if halo4 { (shape.half_diagonal, shape.center, 0.0) } else { (shape.reach, [0.0; 3], 1e-4) };
    let (Some(along_x), Some(along_y)) = (extremes(plants, 0), extremes(plants, 1)) else { return BoundingSphere::default() };
    let span = |(a, b): (&Plant, &Plant)| {
        let step: [f32; 3] = std::array::from_fn(|axis| b.position[axis] - a.position[axis]);
        let length = dot(step, step).sqrt();
        let (from, to) = (model_radius * a.scale, model_radius * b.scale);
        let share = if length > 0.0 { (to - from) / length.max(least) + 0.5 } else { 0.5 };
        let center: [f32; 3] = std::array::from_fn(|axis| a.position[axis] + step[axis] * share);
        (length + from + to, center)
    };
    let (x, y) = (span(along_x), span(along_y));
    let takes_y = if halo4 { y.0 > x.0 } else { y.0 >= x.0 };
    let (diameter, center) = if takes_y { y } else { x };
    let mut sphere = BoundingSphere { center, radius: diameter / 2.0 };
    for plant in plants {
        let away: [f32; 3] =
            std::array::from_fn(|axis| plant.position[axis] + plant.scale * model_center[axis] - sphere.center[axis]);
        let distance = dot(away, away).sqrt();
        let reach = model_radius * plant.scale + distance;
        if reach > sphere.radius && (distance > 0.0 || !halo4) {
            let radius = (sphere.radius + reach) / 2.0;
            let share = (reach - radius) / distance.max(least);
            sphere = BoundingSphere { center: std::array::from_fn(|axis| sphere.center[axis] + away[axis] * share), radius };
        }
    }
    sphere
}

/// One set's buffer in one BSP as its blocks are closed.
#[derive(Default)]
struct SetBuffer {
    instances: Vec<u8>,
    blocks: Vec<DecoratorBlock>,
}

impl SetBuffer {
    /// Adds a block's lit plants. `meshes`: how many the set's model has, for
    /// the games that sort by them (Halo 3 T `0x140C4C150`, ODST
    /// `0x14092CD70`; their sort is not stable, this one is).
    fn close(&mut self, cluster: ClusterReference, shape: &BlockShape, mut plants: Vec<[u8; 16]>, meshes: Option<usize>) {
        if meshes.is_some() {
            plants.sort_by_key(|plant| plant[7]);
        }
        for piece in plants.chunks(BLOCK_PLANTS) {
            self.blocks.push(DecoratorBlock {
                first: (self.instances.len() / 16) as u32,
                count: piece.len() as u16,
                bounds_min: shape.bounds_min,
                bounds_size: shape.bounds_size,
                sphere: shape.sphere,
                mesh_starts: (0..meshes.unwrap_or(0))
                    .map(|mesh| piece.partition_point(|plant| usize::from(plant[7]) < mesh) as u16)
                    .collect(),
                clusters: vec![cluster],
            });
            self.instances.extend(piece.iter().flatten());
        }
    }

    fn finish(self, set: u16, lit: u32, dropped: u32) -> BspDecoratorSet {
        BspDecoratorSet { set, instances: Arc::from(self.instances), blocks: self.blocks, lit, dropped }
    }
}

/// How many meshes a block's starts are kept for.
fn sorted_meshes(set: &DecoratorSetDefinition, rules: &DecoratorRules) -> Option<usize> {
    rules.sort_by_mesh.then_some(set.instance_placements.len())
}

// ---------------------------------------------------------------- the bake

/// Placements stood up by one thread at a time.
const STANDING_ROWS: usize = 4096;
/// Plants lit by one thread at a time: each casts ten rays and more.
const LIGHTING_PLANTS: usize = 64;

/// A set with the placements to bake.
struct SetJob<'a> {
    /// Index into [`PlacedDecorators::sets`].
    set: u16,
    definition: &'a DecoratorSetDefinition,
    do_not_desaturate: bool,
    shape: ModelShape,
    rows: &'a [PlacementRows<'a>],
}

enum Light<'a> {
    Rays(&'a dyn DecoratorLightSampler),
    /// No active BSP has a lightmap, or no light was asked for.
    Unlit(UnlitDecorators),
}

impl Light<'_> {
    fn plant_light(&self, plant: &PackedPlant<'_>) -> Option<PlantLight> {
        match self {
            Light::Rays(sampler) => sampler.plant_light(plant),
            Light::Unlit(unlit) => Some(unlit.plant_light(plant)),
        }
    }
}

struct Bake<'a> {
    level: &'a Level,
    rules: &'a DecoratorRules,
    transform: GlobalTransform,
    light: Light<'a>,
    tags: &'a Tags,
    threads: usize,
    /// Bake only what stands in this BSP.
    only: Option<BspIndex>,
}

/// One set's plants in one BSP, in the order of their placements.
#[derive(Default)]
struct Standing {
    clusters: Vec<u16>,
    plants: Vec<Plant>,
}

/// A block whose plants wait for their light.
struct OpenBlock {
    cluster: u16,
    shape: BlockShape,
    packed: Vec<[u8; 16]>,
}

fn continue_unless_cancelled(tags: &Tags) -> Result<(), LevelError> {
    if tags.is_cancelled() { Err(LevelError::Cancelled) } else { Ok(()) }
}

impl Bake<'_> {
    /// The sets of `jobs` by active BSP, each with plants left in it.
    fn run(&self, jobs: &[SetJob<'_>]) -> Result<Vec<Vec<BspDecoratorSet>>, LevelError> {
        let standing = self.stand(jobs)?;
        let filled: Vec<(usize, &Standing)> = standing.iter().enumerate().filter(|(_, standing)| !standing.plants.is_empty()).collect();
        let open = par_map(&filled, self.threads, |&(at, standing)| {
            if self.tags.is_cancelled() { Vec::new() } else { self.open_blocks(&jobs[at % jobs.len()], standing) }
        });
        continue_unless_cancelled(self.tags)?;
        self.close_blocks(jobs, &filled, &open)
    }

    /// Every placement stood up in the BSPs that hold it, by BSP and then by
    /// job.
    fn stand(&self, jobs: &[SetJob<'_>]) -> Result<Vec<Standing>, LevelError> {
        let mut parts: Vec<(usize, &PlacementRows<'_>, Range<usize>)> = Vec::new();
        for (at, job) in jobs.iter().enumerate() {
            for rows in job.rows {
                parts.extend((0..rows.len).step_by(STANDING_ROWS).map(|first| (at, rows, first..(first + STANDING_ROWS).min(rows.len))));
            }
        }
        let stood = par_map(&parts, self.threads, |(at, rows, range)| {
            let mut out: Vec<(usize, u16, Plant)> = Vec::new();
            if !self.tags.is_cancelled() {
                for row in range.clone() {
                    self.stand_placement(&jobs[*at], &rows.read(row, self.rules.owner), &mut out);
                }
            }
            out
        });
        continue_unless_cancelled(self.tags)?;
        let mut standing: Vec<Standing> = std::iter::repeat_with(Standing::default).take(self.level.bsps.len() * jobs.len()).collect();
        for ((at, ..), stood) in parts.iter().zip(stood) {
            for (slot, cluster, plant) in stood {
                let held = &mut standing[slot * jobs.len() + at];
                held.clusters.push(cluster);
                held.plants.push(plant);
            }
        }
        Ok(standing)
    }

    /// A placement in each active BSP that holds it: the BSP's place in
    /// `Level::bsps`, the cluster, the plant.
    fn stand_placement(&self, job: &SetJob<'_>, stored: &StoredPlacement, out: &mut Vec<(usize, u16, Plant)>) {
        let Some(plant) = stand_up_type(stored, job.definition, self.rules, &self.transform) else { return };
        let mut owner = self.rules.owner.at_first(stored.runtime_bsp_index);
        for (slot, bsp) in self.level.bsps.iter().enumerate() {
            let cloned = self.level.scenario.bsps.get(usize::from(bsp.index)).map_or(BspMask::EMPTY, |bsp| bsp.cloned);
            if owner.admits(bsp.index, cloned)
                && let Some(cluster) = cluster_of(self.level, bsp, &plant, self.rules.light, job.shape.reach)
            {
                owner = owner.once_held_by(bsp.index);
                if self.only.is_none_or(|only| only == bsp.index) {
                    out.push((slot, cluster, plant));
                }
            }
            if self.only == Some(bsp.index) {
                return;
            }
        }
    }

    /// The blocks of one set in one BSP, clusters ascending, packed.
    fn open_blocks(&self, job: &SetJob<'_>, standing: &Standing) -> Vec<OpenBlock> {
        let size = self.rules.block_size(job.definition.cull_block_size);
        let most = self.rules.most_cells(job.definition.cells_31);
        let cluster_of = |member: u32| standing.clusters[member as usize];
        let mut order: Vec<u32> = (0..standing.plants.len() as u32).collect();
        order.sort_by_key(|&member| cluster_of(member));
        let mut open = Vec::new();
        for members in order.chunk_by(|&a, &b| cluster_of(a) == cluster_of(b)) {
            for shape in shape_blocks(&standing.plants, members, &job.shape, self.rules.encoding, size, most) {
                let packed = shape
                    .members
                    .iter()
                    .map(|&member| pack_instance(self.rules.encoding, &standing.plants[member as usize], shape.bounds_min, shape.bounds_size))
                    .collect();
                open.push(OpenBlock { cluster: cluster_of(members[0]), shape, packed });
            }
        }
        open
    }

    /// Lights every plant, takes out the ones the game removes and joins the
    /// blocks into a buffer for each set. The bounds stay those of all the
    /// plants, which the games work out first.
    fn close_blocks(&self, jobs: &[SetJob<'_>], filled: &[(usize, &Standing)], open: &[Vec<OpenBlock>]) -> Result<Vec<Vec<BspDecoratorSet>>, LevelError> {
        let mut parts: Vec<(usize, &OpenBlock, &[[u8; 16]])> = Vec::new();
        for (&(at, _), blocks) in filled.iter().zip(open) {
            for block in blocks {
                parts.extend(block.packed.chunks(LIGHTING_PLANTS).map(|plants| (at, block, plants)));
            }
        }
        let lights = par_map(&parts, self.threads, |&(at, block, plants)| {
            if self.tags.is_cancelled() { Vec::new() } else { self.light(at, jobs, block, plants) }
        });
        continue_unless_cancelled(self.tags)?;
        let mut lights = lights.into_iter();
        let mut out: Vec<Vec<BspDecoratorSet>> = self.level.bsps.iter().map(|_| Vec::new()).collect();
        for (&(at, _), blocks) in filled.iter().zip(open) {
            let (slot, job) = (at / jobs.len(), &jobs[at % jobs.len()]);
            let bsp = &self.level.bsps[slot];
            let meshes = sorted_meshes(job.definition, self.rules);
            let mut buffer = SetBuffer::default();
            let (mut placed, mut dropped) = (0, 0);
            for block in blocks {
                let pieces = block.packed.len().div_ceil(LIGHTING_PLANTS);
                let plants: Vec<[u8; 16]> = lights.by_ref().take(pieces).flatten().collect();
                placed += plants.len() as u32;
                dropped += (block.packed.len() - plants.len()) as u32;
                buffer.close(ClusterReference { bsp: bsp.index, cluster: block.cluster }, &block.shape, plants, meshes);
            }
            let by_rays = matches!(self.light, Light::Rays(_)) && bsp.lightmap.is_some();
            out[slot].push(buffer.finish(job.set, if by_rays { placed } else { 0 }, dropped));
        }
        Ok(out)
    }

    /// Some of a block's plants with their light, without those it removes.
    fn light(&self, at: usize, jobs: &[SetJob<'_>], block: &OpenBlock, plants: &[[u8; 16]]) -> Vec<[u8; 16]> {
        let job = &jobs[at % jobs.len()];
        let bsp = self.level.bsps[at / jobs.len()].index;
        plants
            .iter()
            .filter_map(|bytes| {
                let light = self.light.plant_light(&PackedPlant {
                    bytes,
                    encoding: self.rules.encoding,
                    bounds_min: block.shape.bounds_min,
                    bounds_size: block.shape.bounds_size,
                    set: job.definition,
                    do_not_desaturate: job.do_not_desaturate,
                    bsp,
                    cluster: block.cluster,
                })?;
                let mut lit = *bytes;
                write_light(&mut lit, light, self.rules.encoding);
                Some(lit)
            })
            .collect()
    }
}

/// A set's `do not desaturate` (render flags bit 4), which only Halo 4 has.
fn do_not_desaturate(tag: Option<&TagReference>, rules: &DecoratorRules, tags: &Tags) -> bool {
    match rules.light {
        DecoratorLightRule::Halo3 | DecoratorLightRule::Odst | DecoratorLightRule::Reach => false,
        DecoratorLightRule::Halo4 => tag
            .and_then(|tag| tags.noted(tags.tag(tag)))
            .is_some_and(|set| set.root().has_flag("render flags", "do not desaturate")),
    }
}

fn set_definition(tag: Option<&TagReference>, tags: &Tags) -> Option<Arc<DecoratorSetDefinition>> {
    tag.and_then(|tag| tags.noted(tags.runtime::<DecoratorSetDefinition>(tag, &())))
}

fn open_layers<'a>(level: &'a Level, tags: &Tags) -> Result<Vec<(&'a ScenarioLayer, LoadedTag)>, LevelError> {
    level.scenario.layers.iter().filter(|layer| layer.categories.contains(&Category::Decorators)).map(|layer| {
        continue_unless_cancelled(tags)?;
        let tag = tags.tag(&layer.key).map_err(|error| {
            if tags.is_cancelled() { LevelError::Cancelled } else { LevelError::Scenario(error.into()) }
        })?;
        Ok((layer, tag))
    }).collect()
}

fn light_of<'a>(level: &Level, rules: &DecoratorRules, light: Option<&'a dyn DecoratorLightSampler>, tags: &Tags) -> Light<'a> {
    match light {
        Some(sampler) => Light::Rays(sampler),
        None => Light::Unlit(UnlitDecorators::load(level, rules.light, tags)),
    }
}

/// All sets of the level in all its active BSPs. The placements are read
/// from the scenario's layers and not kept. `light` `None`: every plant as in
/// a BSP without a lightmap. The result is the same for any number of
/// threads.
pub fn decorators_bake(
    level: &Level,
    rules: &DecoratorRules,
    light: Option<&dyn DecoratorLightSampler>,
    tags: &Tags,
    threads: usize,
) -> Result<PlacedDecorators, LevelError> {
    if !rules.placed {
        return Ok(PlacedDecorators::default());
    }
    let layers = open_layers(level, tags)?;
    let sources = DecoratorSources::read(level, &layers, rules);
    let read = par_map(&sources.sets, threads, |source| {
        let set = PlacedSet { tag: source.tag.clone(), definition: set_definition(source.tag.as_ref(), tags) };
        (set, do_not_desaturate(source.tag.as_ref(), rules, tags))
    });
    continue_unless_cancelled(tags)?;
    let jobs: Vec<SetJob<'_>> = sources
        .sets
        .iter()
        .zip(&read)
        .enumerate()
        .filter_map(|(index, (source, (set, do_not_desaturate)))| {
            let definition = set.definition.as_deref()?;
            (!source.rows.is_empty()).then(|| SetJob {
                set: index as u16,
                definition,
                do_not_desaturate: *do_not_desaturate,
                shape: ModelShape::of(definition.bounds),
                rows: &source.rows,
            })
        })
        .collect();
    let baked: Vec<Vec<BspDecoratorSet>> = if jobs.is_empty() {
        level.bsps.iter().map(|_| Vec::new()).collect()
    } else {
        let light = light_of(level, rules, light, tags);
        Bake { level, rules, transform: sources.transform, light, tags, threads, only: None }.run(&jobs)?
    };
    let bsps = level
        .bsps
        .iter()
        .zip(baked)
        .map(|(bsp, mut sets)| {
            // Every plant of a set can have been removed.
            sets.retain(|set| !set.blocks.is_empty());
            BspDecorators { bsp: bsp.index, sets }
        })
        .collect();
    Ok(PlacedDecorators { sets: read.into_iter().map(|(set, _)| set).collect(), bsps })
}

/// One merged set in one BSP again, after an edit of its placements or of
/// the set itself; without blocks when nothing stands there any more. The
/// lower active BSPs are asked too, as one of them may own a placement.
pub fn decorator_set_rebake(
    level: &Level,
    placed: &PlacedDecorators,
    bsp: BspIndex,
    set: u16,
    light: Option<&dyn DecoratorLightSampler>,
    tags: &Tags,
) -> Result<BspDecoratorSet, LevelError> {
    let rules = tags.rules().decorators;
    if !rules.placed {
        return Ok(BspDecoratorSet::empty(set));
    }
    let layers = open_layers(level, tags)?;
    let sources = DecoratorSources::read(level, &layers, rules);
    let (Some(source), Some(_)) = (sources.sets.get(usize::from(set)), level.bsp(bsp)) else {
        tags.note(format!("decorators: the level has no set {set} in BSP {bsp}"));
        return Ok(BspDecoratorSet::empty(set));
    };
    // A set that does not read after the edit is shown as it was.
    let definition = set_definition(source.tag.as_ref(), tags).or_else(|| {
        let before = placed.sets.get(usize::from(set))?;
        before.definition.clone().filter(|_| same_reference(before.tag.as_ref(), source.tag.as_ref()))
    });
    continue_unless_cancelled(tags)?;
    let Some(definition) = definition else { return Ok(BspDecoratorSet::empty(set)) };
    let job = SetJob {
        set,
        definition: &definition,
        do_not_desaturate: do_not_desaturate(source.tag.as_ref(), rules, tags),
        shape: ModelShape::of(definition.bounds),
        rows: &source.rows,
    };
    let bake = Bake {
        level,
        rules,
        transform: sources.transform,
        light: light_of(level, rules, light, tags),
        tags,
        threads: std::thread::available_parallelism().map_or(1, |threads| threads.get()),
        only: Some(bsp),
    };
    let baked = bake.run(&[job])?.into_iter().flatten().next();
    Ok(baked.unwrap_or_else(|| BspDecoratorSet::empty(set)))
}

// ---------------------------------------------------------------- a set on its own

/// A set that stands in no level: `placements` through the level's bake as
/// one BSP with one cluster, so its blocks, spheres and bytes are those the
/// set would have in a level. No ray is cast: each plant takes `light` on
/// its own color ([`placement_light`]) and stands in full sun.
pub fn decorator_patch_bake(set: PlacedSet, placements: &[Placement], rules: &DecoratorRules, light: [f32; 3]) -> PlacedDecorators {
    let mut buffer = SetBuffer::default();
    if let Some(definition) = set.definition.as_deref() {
        let share = |share: f32| (share.clamp(0.0, 1.0) * 255.0).round() as u8;
        let (plants, colors): (Vec<Plant>, Vec<[f32; 3]>) = placements
            .iter()
            .filter_map(|placement| {
                let [i, j, k, w] = placement.rotation;
                let stored = StoredPlacement {
                    position: placement.position,
                    rotation: RealQuaternion { i, j, k, w },
                    scale: placement.scale,
                    type_index: placement.type_index,
                    motion: share(placement.motion),
                    ground_tint: share(placement.ground_tint),
                    tint: placement.tint,
                    runtime_bsp_index: -1,
                };
                let plant = stand_up_type(&stored, definition, rules, &GlobalTransform::NONE)?;
                Some((plant, placement_light(placement, light)))
            })
            .unzip();
        let members: Vec<u32> = (0..plants.len() as u32).collect();
        let (size, most) = (rules.block_size(definition.cull_block_size), rules.most_cells(definition.cells_31));
        for shape in shape_blocks(&plants, &members, &ModelShape::of(definition.bounds), rules.encoding, size, most) {
            let packed = shape
                .members
                .iter()
                .map(|&member| {
                    let mut bytes = pack_instance(rules.encoding, &plants[member as usize], shape.bounds_min, shape.bounds_size);
                    write_light(&mut bytes, patch_light(rules.encoding, colors[member as usize]), rules.encoding);
                    bytes
                })
                .collect();
            buffer.close(ClusterReference { bsp: 0, cluster: 0 }, &shape, packed, sorted_meshes(definition, rules));
        }
    }
    let sets = if buffer.blocks.is_empty() { Vec::new() } else { vec![buffer.finish(0, 0, 0)] };
    PlacedDecorators { sets: vec![set], bsps: vec![BspDecorators { bsp: 0, sets }] }
}

/// A color as the game's shader reads it. Reach's own encoding asks for the
/// tint beside it; the shader reads Halo 3's the same way.
fn patch_light(encoding: InstanceEncoding, color: [f32; 3]) -> PlantLight {
    match encoding {
        InstanceEncoding::Halo3 => PlantLight { color: encode_rgbe_halo3(color), sun: None },
        InstanceEncoding::Odst => PlantLight { color: encode_rgbe_odst(color), sun: None },
        InstanceEncoding::Reach => PlantLight { color: encode_rgbe_halo3(color), sun: Some(255) },
        InstanceEncoding::Halo4 => PlantLight { color: encode_rgbk_halo4(color), sun: Some(255) },
    }
}

/// The ground a placement's color leans toward by its ground tint: the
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

/// A placement's baked color: its tint leaning toward the ground by its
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

    const ENCODINGS: [InstanceEncoding; 4] =
        [InstanceEncoding::Halo3, InstanceEncoding::Odst, InstanceEncoding::Reach, InstanceEncoding::Halo4];

    fn plant(position: [f32; 3], [i, j, k, w]: [f32; 4], scale: f32) -> Plant {
        Plant { position, rotation: RealQuaternion { i, j, k, w }, scale, mesh: 5, motion: 36, ground_tint: 101, tint: [0.5, 0.25, 0.0] }
    }

    fn turn_bytes(encoding: InstanceEncoding, rotation: [f32; 4], scale: f32) -> [u8; 4] {
        let bytes = pack_instance(encoding, &plant([0.0; 3], rotation, scale), [0.0; 3], [1.0; 3]);
        [bytes[8], bytes[9], bytes[10], bytes[11]]
    }

    #[test]
    fn halo_3_packs_as_the_tool_does() {
        let bytes = pack_instance(InstanceEncoding::Halo3, &plant([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], 0.5), [0.0; 3], [1.0; 3]);
        // Positions truncate and stop at 65,534.
        assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 65534);
        assert_eq!((bytes[6], bytes[7], bytes[15]), (36, 5, 101));
        // w = 1 × √(0.5 / 2) × 127 = 63.5 → floor(64.0) = 64, + 127.
        assert_eq!(bytes[8..12], [127, 127, 127, 191]);
        assert_eq!(bytes[12], (linear_to_srgb(0.5) * 255.0) as u8);
    }

    #[test]
    fn odst_packs_signed_components_that_borrow() {
        let bytes = pack_instance(InstanceEncoding::Odst, &plant([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0], 0.5), [0.0; 3], [1.0; 3]);
        assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), 65535);
        assert_eq!((bytes[6], bytes[7], bytes[15]), (36, 5, 101));
        assert_eq!(bytes[8..12], [0, 0, 0, 64]);
        assert_eq!(bytes[12], (linear_to_srgb_odst(0.5) * 255.0) as u8);
        assert_eq!(turn_bytes(InstanceEncoding::Odst, [-1.0, 0.0, 0.0, 1.0], 2.0), [0x81, 0xFF, 0xFF, 0x7E]);
    }

    #[test]
    fn reach_and_halo_4_pack_w_first() {
        assert_eq!(turn_bytes(InstanceEncoding::Reach, [0.0, 0.0, 0.0, 1.0], 2.0), [127, 0, 0, 0]);
        // 0.8·√0.5·127/√2 + 0.5 = 51.3.
        assert_eq!(turn_bytes(InstanceEncoding::Reach, [0.0, 0.0, 0.0, 0.8], 0.5), [51, 0, 0, 0]);
        assert_eq!(turn_bytes(InstanceEncoding::Reach, [0.0, 0.0, 0.0, -0.4], 2.0), [0xCD, 0xFF, 0xFF, 0xFF]);
        assert_eq!(turn_bytes(InstanceEncoding::Reach, [1.0, 0.0, 0.0, 0.0], 2.0), [0, 0, 0, 127]);
        // Halo 4 holds scales up to 5: 127/√5 = 56.8.
        assert_eq!(turn_bytes(InstanceEncoding::Halo4, [0.0, 0.0, 0.0, 1.0], 1.0), [57, 0, 0, 0]);
        // 0.5^(1/2.2)·255 = 186.1, not the sRGB curve's 187.5.
        let bytes = pack_instance(InstanceEncoding::Reach, &plant([0.0; 3], [0.0, 0.0, 0.0, 1.0], 1.0), [0.0; 3], [1.0; 3]);
        assert_eq!(bytes[12], 186);
        assert_eq!(bytes[4..6], [0, 0]);
    }

    #[test]
    fn every_encoding_reads_back() {
        for encoding in ENCODINGS {
            let half = std::f32::consts::FRAC_1_SQRT_2;
            let bytes = pack_instance(encoding, &plant([12.0, -3.0, 5.0], [half, 0.0, 0.0, half], 1.5), [10.0, -4.0, 5.0], [4.0, 2.0, 1.0]);
            let read = unpack_instance(encoding, &bytes, [10.0, -4.0, 5.0], [4.0, 2.0, 1.0]);
            for (axis, expected) in [12.0, -3.0, 5.0].into_iter().enumerate() {
                assert!((read.position[axis] - expected).abs() < 0.005, "{encoding:?}: {read:?}");
            }
            assert!((read.scale - 1.5).abs() < 0.05, "{encoding:?}: {read:?}");
            assert!((read.rotation.i - read.rotation.w).abs() < 0.03 && read.rotation.j == 0.0, "{encoding:?}: {read:?}");
            assert!((read.tint[0] - 0.5).abs() < 0.01 && read.tint[2] < 0.001, "{encoding:?}: {read:?}");
            assert_eq!(read.ground_tint, 101.0 / 255.0);
        }
    }

    #[test]
    fn a_placement_stands_where_its_mesh_and_the_global_axes_put_it() {
        let stored = StoredPlacement {
            position: [1.0, 2.0, 3.0],
            rotation: RealQuaternion::IDENTITY,
            scale: 4.0,
            type_index: 0,
            motion: 0,
            ground_tint: 0,
            tint: [1.0; 3],
            runtime_bsp_index: -1,
        };
        let instance = InstancePlacement { position: [0.0, 0.0, 1.0], scale: 2.0 };
        let moved = GlobalTransform { offset: [10.0, 0.0, 0.0], axes: IDENTITY3 };
        let halo3 = stand_up(&stored, 3, &instance, &DecoratorRules::HALO3, &moved);
        assert_eq!((halo3.position, halo3.scale, halo3.mesh), ([11.0, 2.0, 4.0], 2.0, 3));
        assert_eq!(stand_up(&stored, 3, &instance, &DecoratorRules::HALO4, &moved).scale, 5.0);
        // A quarter turn about z by the global axes.
        let turned = GlobalTransform { offset: [0.0; 3], axes: [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] };
        assert_eq!(stand_up(&stored, 3, &instance, &DecoratorRules::REACH, &turned).position, [-2.0, 1.0, 4.0]);
    }

    fn standing_at(xs: &[f32]) -> Vec<Plant> {
        xs.iter().map(|&x| plant([x, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], 1.0)).collect()
    }

    #[test]
    fn cells_follow_the_block_size_and_the_most_cells() {
        let split = |xs: &[f32], size: f32, most: u8| {
            let members: Vec<u32> = (0..xs.len() as u32).collect();
            cells(&standing_at(xs), &members, 0, size, most)
        };
        // 10 at a size of 4: three cells of 3.33.
        assert_eq!(split(&[0.0, 5.0, 10.0], 4.0, 10), [[0], [1], [2]]);
        // Empty cells are no blocks; one place is one cell.
        assert_eq!(split(&[0.0, 0.1, 10.0], 4.0, 10), [vec![0, 1], vec![2]]);
        assert_eq!(split(&[3.0, 3.0], 4.0, 10), [[0, 1]]);
        // 100 in ten cells of 10, or in 31.
        assert_eq!(split(&[0.0, 5.0, 100.0], 0.5, 10), [vec![0, 1], vec![2]]);
        assert_eq!(split(&[0.0, 5.0, 100.0], 0.5, 31), [[0], [1], [2]]);
    }

    /// The blocks come in the order of their first plants, whatever cell
    /// each is.
    #[test]
    fn blocks_keep_the_order_of_the_placements() {
        let plants = standing_at(&[20.0, 0.0, 20.5, 10.0]);
        let shape = ModelShape::of([[-1.0; 3], [1.0; 3]]);
        let blocks = shape_blocks(&plants, &[0, 1, 2, 3], &shape, InstanceEncoding::Halo3, 5.0, 10);
        let members: Vec<&[u32]> = blocks.iter().map(|block| block.members.as_slice()).collect();
        assert_eq!(members, [&[0, 2][..], &[1], &[3]]);
        assert_eq!((blocks[0].bounds_min[0], blocks[0].bounds_size), (20.0, [0.5, 1e-4, 1e-4]));
        // Halo 4 packs against the model boxes.
        let blocks = shape_blocks(&plants, &[0, 1, 2, 3], &shape, InstanceEncoding::Halo4, 5.0, 10);
        assert_eq!((blocks[0].bounds_min, blocks[0].bounds_size), ([19.0, -1.0, -1.0], [2.5, 2.0, 2.0]));
    }

    #[test]
    fn a_blocks_sphere_holds_every_plant() {
        let shape = ModelShape::of([[-0.5, -0.5, 0.0], [0.5, 0.5, 2.0]]);
        let plants: Vec<Plant> = [([0.0, 0.0, 0.0], 0.5), ([10.0, 0.0, 0.0], 2.0), ([5.0, 3.0, 4.0], 1.0), ([2.0, -4.0, -1.0], 2.0)]
            .map(|(position, scale)| plant(position, [0.0, 0.0, 0.0, 1.0], scale))
            .to_vec();
        let held: Vec<&Plant> = plants.iter().collect();
        for encoding in ENCODINGS {
            let sphere = block_sphere(&held, &shape, encoding);
            let (radius, center) = match encoding {
                InstanceEncoding::Halo3 | InstanceEncoding::Odst | InstanceEncoding::Reach => (shape.reach, [0.0; 3]),
                InstanceEncoding::Halo4 => (shape.half_diagonal, shape.center),
            };
            for plant in &plants {
                let away: [f32; 3] =
                    std::array::from_fn(|axis| plant.position[axis] + plant.scale * center[axis] - sphere.center[axis]);
                assert!(dot(away, away).sqrt() + radius * plant.scale <= sphere.radius + 1e-3, "{encoding:?}: {sphere:?}");
            }
        }
    }

    #[test]
    fn a_long_block_becomes_several_with_their_own_mesh_starts() {
        let shape = BlockShape { members: Vec::new(), bounds_min: [1.0; 3], bounds_size: [2.0; 3], sphere: BoundingSphere::default() };
        let of_mesh = |mesh: u8, motion: u8| {
            let mut bytes = [0u8; 16];
            (bytes[6], bytes[7]) = (motion, mesh);
            bytes
        };
        let cluster = ClusterReference { bsp: 0, cluster: 7 };
        let mut buffer = SetBuffer::default();
        buffer.close(cluster, &shape, vec![of_mesh(2, 0), of_mesh(0, 1), of_mesh(2, 2), of_mesh(1, 3)], Some(4));
        assert_eq!(buffer.blocks[0].mesh_starts, [0, 1, 2, 4]);
        // Plants of one mesh keep their order.
        let order: Vec<u8> = buffer.instances.chunks(16).map(|plant| plant[6]).collect();
        assert_eq!(order, [1, 3, 0, 2]);
        buffer.close(cluster, &shape, vec![of_mesh(1, 0); BLOCK_PLANTS + 1], None);
        let set = buffer.finish(3, 0, 0);
        let ranges: Vec<(u32, u16)> = set.blocks.iter().map(|block| (block.first, block.count)).collect();
        assert_eq!(ranges, [(0, 4), (4, 4096), (4100, 1)]);
        assert!(set.blocks[1].mesh_starts.is_empty() && set.blocks[2].clusters == [cluster]);
        assert_eq!(set.instances.len(), 4101 * 16);
    }

    #[test]
    fn the_sun_takes_its_games_byte() {
        let light = PlantLight { color: [1, 2, 3, 4], sun: Some(9) };
        let mut bytes = [0u8; 16];
        write_light(&mut bytes, light, InstanceEncoding::Halo3);
        assert_eq!((bytes[4], bytes[6], &bytes[12..]), (0, 9, &[1, 2, 3, 4][..]));
        let mut bytes = [0u8; 16];
        write_light(&mut bytes, light, InstanceEncoding::Reach);
        assert_eq!((bytes[4], bytes[6]), (9, 0));
    }

    /// Flag bit 1 of a placement: Halo 3 Sapien's placement adjust
    /// (`0x14041F240`) tests `[placement+0Fh] & 2` and, when set, copies
    /// `original point` (+30h) over the position and `original normal`'s x
    /// (+3Ch) over the scale; when clear it keeps the stored ones. ODST
    /// Sapien's copy (`0x140484920`, called from the decorator build
    /// `0x1404B2C10`) is the same instruction for instruction, with the same
    /// offsets and the same 0.001 to 2 scale clamp. Read through each game's
    /// own layout.
    #[test]
    fn a_flagged_placement_reads_its_original_point_and_scale() {
        use blam_tags::{TagFieldData, TagFile};
        for game in ["halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc"] {
            let mut tag = TagFile::new(blam_tags::test_kits::definition(&format!("{game}/scenario.json"))).expect("a definition");
            for path in ["decorators", "decorators[0]/sets", "decorators[0]/sets[0]/placements", "decorators[0]/sets[0]/placements"] {
                tag.root_mut().field_path_mut(path).expect("a block").as_block_mut().expect("a block").add_element();
            }
            let mut set = |row: usize, name: &str, value: TagFieldData| {
                let path = format!("decorators[0]/sets[0]/placements[{row}]/{name}");
                tag.root_mut().field_path_mut(&path).expect("a field of the placement").set(value).expect("a value");
            };
            for row in 0..2 {
                set(row, "position", TagFieldData::RealPoint3d(RealPoint3d { x: 5.0, y: 0.0, z: 0.0 }));
                set(row, "scale", TagFieldData::Real(3.0));
                set(row, "original point", TagFieldData::RealPoint3d(RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }));
                set(row, "original normal", TagFieldData::RealPoint3d(RealPoint3d { x: 0.5, y: 0.0, z: 0.0 }));
            }
            set(1, "flags", TagFieldData::ByteFlags { value: 2, names: Vec::new() });
            let root = tag.root();
            let block = root.field_path("decorators[0]/sets[0]/placements").and_then(|field| field.as_block()).expect("placements");
            let rows = PlacementRows::of(&block);
            for owner in [OwnerBspRule::First, OwnerBspRule::LowestRuntimeIndex] {
                let plain = rows.read(0, owner);
                assert_eq!((plain.position, plain.scale), ([5.0, 0.0, 0.0], 3.0), "{game}");
                let flagged = rows.read(1, owner);
                assert_eq!((flagged.position, flagged.scale), ([1.0, 2.0, 3.0], 0.5), "{game}");
            }
        }
    }
}
