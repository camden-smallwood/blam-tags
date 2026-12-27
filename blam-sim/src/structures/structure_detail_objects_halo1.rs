//! Halo CE detail objects baked into a structure BSP: cells of 8 world
//! units, each holding up to 32 layers of instances (one per scenario
//! `detail object collection palette` entry). No Ares counterpart: Halo CE's
//! `detail_objects.c`.
//!
//! They are stored in `detail objects[0]` as `cells`, `instances`, `counts`
//! and `z reference vectors`, and put together as the game's vertex builder
//! does (0x626D40; MCC `detail_object_build_vertices` 0x844470, z references
//! 0x8916D0). The structure's load step empties them unless the scenario's
//! palette, the cells, the instances and the counts all have elements
//! (0x56C4AB).

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::color_math::{RgbInterpolation, rgb_colors_interpolate_halo1};
use blam_tags::{Column, Reads, TagStruct, Want};

use super::detail_object_definitions_halo1::{DetailType, HaloCeCollection};
use super::structure_parts::StructurePartContext;
use crate::decorators::decorator_set_model::{PERMUTATION, type_name};
use crate::models::models::{LoadedRenderModel, RenderModelBatch, RenderModelMaterial, RenderModelVertex};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::render_models::{Overflow, VertexBase, expand_preview_bounds_local};
use crate::models::render_models_dx9::DecoratorStreamVertex;

/// One baked detail object.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DetailObjectInstance {
    pub position: [f32; 3],
    /// The scenario `detail object collection palette` index (the cell's
    /// layer bit).
    pub layer: u8,
    /// The instance's `data` byte: `data >> 4` picks the type (modulo the
    /// collection's type count), `data & 15` the frame within the type's
    /// sequence.
    pub data: u8,
    /// `color`, r5g6b5 expanded to 8 bits by bit replication.
    pub color: [u8; 3],
    /// The cell, `(x, y, z)` in 8-unit steps.
    pub cell: [i16; 3],
}

impl DetailObjectInstance {
    /// The collection type, given the collection's type count
    /// (`(data >> 4) % count`).
    pub fn type_index(&self, type_count: usize) -> Option<usize> {
        (type_count > 0).then(|| usize::from(self.data >> 4) % type_count)
    }

    /// The frame index within the sprite plate, given the type's first frame
    /// and frame count (`first + (data & 15) % count`).
    pub fn frame(&self, first_frame: usize, frame_count: usize) -> usize {
        first_frame + usize::from(self.data & 15).checked_rem(frame_count).unwrap_or(0)
    }
}

/// What a BSP stores of small plants: Halo CE's detail objects. Every later
/// game places its decorators in the scenario or in the lightmap.
pub type StructureDecorators = DetailObjects;

/// A BSP's detail objects.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DetailObjects {
    pub instances: Vec<DetailObjectInstance>,
    pub cells: usize,
    /// The block held data the load step empties: one of the cells, instances
    /// and counts has no element, or the scenario's palette has none
    /// ([`Self::with_palette`]).
    pub refused: bool,
    /// Layer runs that point past the instances, counts or z references.
    pub bad_runs: usize,
}

/// r5g6b5 to 8-bit channels with bit replication.
pub fn r5g6b5_to_rgb8(c: u16) -> [u8; 3] {
    let r = ((c >> 11) & 0x1F) as u8;
    let g = ((c >> 5) & 0x3F) as u8;
    let b = (c & 0x1F) as u8;
    [(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)]
}

#[derive(Debug, Clone, Copy)]
struct Cell {
    xyz: [i16; 3],
    offset_z: i16,
    layers: u32,
    start: i64,
    count_index: i64,
}

/// The cells of a `detail objects` element.
fn read_cells(element: &TagStruct<'_>) -> Vec<Cell> {
    let read = |cell: &TagStruct<'_>| Cell {
        xyz: ["cell x", "cell y", "cell z"].map(|name| cell.int(name) as i16),
        offset_z: cell.int("offset z") as i16,
        layers: cell.int("valid layers flags") as u32,
        start: cell.int("start index"),
        count_index: cell.int("count index"),
    };
    element.elements("cells").iter().map(read).collect()
}

/// One `instances` element as stored.
#[derive(Debug, Clone, Copy)]
struct StoredInstance {
    /// In 255 steps a cell.
    position: [u8; 3],
    data: u8,
    color: u16,
}

struct InstanceFields;

impl Reads for InstanceFields {
    const FIELDS: &'static [Want] =
        &[Want::new("position x"), Want::new("position y"), Want::new("position z"), Want::new("data"), Want::new("color")];
}

/// The instances of a `detail objects` element: a hundred thousand in a30's
/// grass, so by column.
fn read_instances(element: &TagStruct<'_>) -> Vec<StoredInstance> {
    let Some(block) = element.field("instances").and_then(|field| field.as_block()) else { return Vec::new() };
    let plan = block.plan::<InstanceFields>();
    let columns: [Option<Column<'_>>; InstanceFields::FIELDS.len()] = std::array::from_fn(|field| block.column(&plan, field));
    let [x, y, z, data, color] = columns;
    let stored = |column: Option<Column<'_>>, row: usize| column.map_or(0, |column| column.int(row));
    (0..block.len())
        .map(|row| StoredInstance {
            position: [x, y, z].map(|axis| stored(axis, row) as u8),
            data: stored(data, row) as u8,
            color: stored(color, row) as u16,
        })
        .collect()
}

/// The instances of `cells`, each layer's run found and set on the cell's
/// plane, with the number of runs that point past one of the blocks. A cell
/// without a reference vector lies flat.
fn place_instances(cells: &[Cell], stored: &[StoredInstance], counts: &[u16], references: &[[f32; 4]]) -> (Vec<DetailObjectInstance>, usize) {
    let mut instances = Vec::with_capacity(stored.len());
    let mut bad_runs = 0;
    for cell in cells {
        let cell_z = f32::from(cell.xyz[2]) + f32::from(cell.offset_z) / 255.0;
        let mut first = cell.start;
        for (ordinal, layer) in (0..32u8).filter(|&bit| cell.layers & (1 << bit) != 0).enumerate() {
            let at = usize::try_from(cell.count_index).ok().and_then(|index| index.checked_add(ordinal));
            let Some(&count) = at.and_then(|at| counts.get(at)) else {
                bad_runs += 1;
                continue;
            };
            let [i, j, k, l] = at.and_then(|at| references.get(at)).copied().unwrap_or_default();
            let run = usize::try_from(first).ok().and_then(|first| stored.get(first..first.checked_add(usize::from(count))?));
            first = first.saturating_add(i64::from(count));
            let Some(run) = run else {
                bad_runs += 1;
                continue;
            };
            for instance in run {
                let [x, y, z] = instance.position.map(|step| f32::from(step) / 255.0);
                instances.push(DetailObjectInstance {
                    position: [
                        8.0 * f32::from(cell.xyz[0]) + 8.0 * x,
                        8.0 * f32::from(cell.xyz[1]) + 8.0 * y,
                        8.0 * cell_z + 8.0 * (l + i * x + j * y + k * z),
                    ],
                    layer,
                    data: instance.data,
                    color: r5g6b5_to_rgb8(instance.color),
                    cell: cell.xyz,
                });
            }
        }
    }
    (instances, bad_runs)
}

impl DetailObjects {
    /// The detail objects of a BSP, as its tag alone gives them: the
    /// scenario's palette has its say in [`Self::with_palette`].
    pub fn read(root: &TagStruct<'_>, cx: &StructurePartContext<'_>) -> Self {
        match cx.game {
            GameId::HaloCe => {
                let objects = Self::of_root(root);
                if objects.bad_runs > 0 {
                    cx.notes.note(format!("{} runs of the BSP's detail objects point past its instances or counts", objects.bad_runs));
                }
                objects
            }
            GameId::Halo2
            | GameId::Halo2Amp
            | GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::CampaignEvolved
            | GameId::Halo5
            | GameId::HaloCeSpeartest => Self::default(),
        }
    }

    fn of_root(root: &TagStruct<'_>) -> Self {
        let Some(element) = root.elements("detail objects").into_iter().next() else { return Self::default() };
        let cells = read_cells(&element);
        let stored = read_instances(&element);
        let counts: Vec<u16> = element.elements("counts").iter().map(|count| count.int("count") as u16).collect();
        if cells.is_empty() || stored.is_empty() || counts.is_empty() {
            return Self { refused: !(cells.is_empty() && stored.is_empty() && counts.is_empty()), ..Self::default() };
        }
        let references: Vec<[f32; 4]> = element
            .elements("z reference vectors")
            .iter()
            .map(|vector| ["z reference i", "z reference j", "z reference k", "z reference l"].map(|name| vector.real(name)))
            .collect();
        let (instances, bad_runs) = place_instances(&cells, &stored, &counts, &references);
        Self { instances, cells: cells.len(), refused: false, bad_runs }
    }

    /// The same under the scenario's `detail object collection palette`:
    /// `z_offsets` is each entry's `global z offset`, 0 where its collection
    /// did not load. Shares `self` when the palette changes nothing.
    ///
    /// The game adds an eighth of the offset to each layer's `z reference l`
    /// when the structure loads (0x5A9040, called at 0x56C539), and its vertex
    /// builder takes that times the cell's 8 units (0x626D40), so an instance
    /// moves by the offset itself. The tag keeps what it stores. Without a
    /// palette nothing is left (0x56C4AB).
    pub fn with_palette(self: &Arc<Self>, z_offsets: &[f32]) -> Arc<Self> {
        if z_offsets.is_empty() {
            if self.cells == 0 {
                return Arc::clone(self);
            }
            return Arc::new(Self { refused: true, ..Self::default() });
        }
        if z_offsets.iter().all(|&offset| offset == 0.0) {
            return Arc::clone(self);
        }
        let mut objects = Self::clone(self);
        for instance in &mut objects.instances {
            instance.position[2] += z_offsets.get(usize::from(instance.layer)).copied().unwrap_or(0.0);
        }
        Arc::new(objects)
    }
}

// A detail object's color as Sapien paints it (MCC `haloce_mcc_sapien`'s
// `detail_object_tool_handler.cpp`), which the brush
// (`super::detail_object_tool_handler_halo1`) keeps in each instance.

/// The light Sapien's color reads off the lightmap under a detail object
/// (0x427EC0): 0.5 gray where it finds none, plus the 0.1 it adds.
const GROUND_LIGHT: f32 = 0.6;

/// The color it reads off the ground's base map: 0.5 gray where none.
const GROUND_COLOR: f32 = 0.5;

/// A detail object's color as Sapien bakes it (0x423590): between the
/// type's least and most color at `along`, in HSV where it says so, lit by
/// the ground's light and its ambient color, tinted by the ground's color
/// but for its override, and kept in RGB565. `light` is the Lighting card's
/// level, a share of the ground light's stand-in. `mixed` is the bake's color
/// buffer, carried from one object to the next.
pub fn detail_object_color(
    kind: &DetailType,
    along: f32,
    light: f32,
    mixed: &mut [f32; 3],
) -> [f32; 3] {
    // A hue of exactly 1 writes nothing (Sapien 0x578670) and `mixed` keeps
    // the previous object's color, as the game's own loop buffers do; before
    // the first object it is black. That the brush, too, keeps one buffer over
    // its objects is taken from those loops.
    let flags = RgbInterpolation { hsv: kind.hsv, long_way: kind.more_colors };
    rgb_colors_interpolate_halo1(flags, kind.colors[0], kind.colors[1], along, mixed);
    let mixed = *mixed;
    let [ambient_alpha, ambient @ ..] = kind.ambient;
    let color: [f32; 3] = std::array::from_fn(|channel| {
        let base = ambient[channel] * ambient_alpha + (1.0 - ambient_alpha) * GROUND_LIGHT * light;
        let tint = (mixed[channel]
            * ((1.0 - kind.color_override) * GROUND_COLOR + kind.color_override))
            .min(1.0);
        (base * tint).clamp(0.0, 1.0)
    });
    rgb565(color)
}

/// A color kept in RGB565 as Sapien packs it (each channel cut to its bits,
/// 0x423590) and read back to eight bits a channel by repeating its high bits,
/// as the vertex builder widens it.
fn rgb565(color: [f32; 3]) -> [f32; 3] {
    let byte = |channel: f32| (channel * 255.0) as u32;
    let widen = |bits: u32, count: u32| {
        let wide = bits << (8 - count) | bits >> (2 * count - 8);
        wide as f32 / 255.0
    };
    let [r, g, b] = color.map(byte);
    [widen(r >> 3, 5), widen(g >> 2, 6), widen(b >> 3, 5)]
}

// A collection's instances built into a model: each a quad of its sprite,
// standing on its bottom edge, as the detail object vertex shaders build it
// from their corner table (`c15` to `c18`: across −½ to ½, up 0 to 1) and
// their type's size (`c19 + type`: the sprite's texels times `size`).
/// The corners, across then up, and the triangles of each face.
const CORNERS: [[f32; 2]; 4] = [[-0.5, 0.0], [0.5, 0.0], [0.5, 1.0], [-0.5, 1.0]];
const FACES: [[u32; 6]; 2] = [[0, 1, 2, 0, 2, 3], [0, 2, 1, 0, 3, 2]];

/// `collection`'s instances as a model, drawn with `material` (its plate): a
/// region and batch per type. Each quad draws both faces, as it turns to face
/// the eye in game.
pub fn bake_halo_ce(
    collection: &HaloCeCollection,
    material: RenderModelMaterial,
) -> LoadedRenderModel {
    let mut preview = LoadedRenderModel {
        bounds_min: [f32::INFINITY; 3],
        bounds_max: [f32::NEG_INFINITY; 3],
        materials: vec![material],
        ..Default::default()
    };
    let mut vertices: Vec<RenderModelVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    for (type_index, kind) in collection.types.iter().enumerate() {
        let name = type_name(type_index, &kind.name);
        preview.regions.push(RenderModelPreviewRegion {
            name: name.clone(),
            permutations: vec![PERMUTATION.to_owned()],
        });
        let Some(sprites) = collection
            .plate
            .sequences
            .get(kind.sequence)
            .filter(|sprites| !sprites.is_empty())
        else {
            continue;
        };
        let index_start = indices.len() as u32;
        for instance in collection
            .instances
            .iter()
            .filter(|instance| instance.type_index == type_index)
        {
            let sprite = sprites[instance.frame % sprites.len()];
            let [left, right, top, bottom] = sprite.bounds;
            let texels = collection
                .plate
                .images
                .get(sprite.image)
                .copied()
                .unwrap_or([0.0; 2]);
            let size = [
                (right - left) * texels[0] * kind.size,
                (bottom - top) * texels[1] * kind.size,
            ];
            let Some(base) = VertexBase::of(
                vertices.len(),
                CORNERS.len(),
                Overflow::RefusesAppend,
            ) else {
                break;
            };
            for (corner, [across, up]) in CORNERS.into_iter().enumerate() {
                let [x, y, z] = instance.position;
                let position = [x + across * size[0], y, z + up * size[1]];
                expand_preview_bounds_local(
                    &mut preview.bounds_min,
                    &mut preview.bounds_max,
                    position,
                );
                vertices.push(RenderModelVertex {
                    position,
                    normal: [0.0, -1.0, 0.0],
                    texcoord: [
                        if across < 0.0 { left } else { right },
                        if up > 0.0 { top } else { bottom },
                    ],
                    ..Default::default()
                });
                let index = (kind.first_frame + instance.frame % sprites.len()) as f32;
                preview.decorator_stream.push(DecoratorStreamVertex {
                    origin: instance.position,
                    color: [instance.color[0], instance.color[1], instance.color[2], 1.0],
                    offset: [index, type_index as f32, corner as f32].map(|value| value / 255.0),
                    axis: [0.0; 3],
                });
            }
            for face in FACES {
                indices.extend(face.map(|corner| base.offset(corner)));
            }
        }
        let index_count = indices.len() as u32 - index_start;
        if index_count > 0 {
            preview.batches.push(RenderModelBatch {
                region_name: name,
                permutation_name: PERMUTATION.to_owned(),
                material_index: 0,
                index_start,
                index_count,
                ..Default::default()
            });
        }
    }
    preview.vertices = vertices.into();
    preview.indices = indices.into();
    preview
}

/// The camera's cell (`int(camera / 8 − 0.5)`, truncated).
pub fn camera_cell(camera: [f32; 3]) -> [i32; 3] {
    camera.map(|axis| (axis / 8.0 - 0.5) as i32)
}

/// Whether `cell` is drawn from a camera in `camera` (within one on every
/// axis).
pub fn cell_drawn(cell: [i16; 3], camera: [i32; 3]) -> bool {
    (0..3).all(|k| (i32::from(cell[k]) - camera[k]).abs() <= 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The camera's cell truncates `camera / 8 − 0.5`, and the window is
    /// one cell each way; a cell two away is not drawn.
    #[test]
    fn the_cell_window_follows_the_camera() {
        assert_eq!(camera_cell([20.0, -3.0, 4.1]), [2, 0, 0]);
        assert!(cell_drawn([3, 1, 0], [2, 0, 0]));
        assert!(!cell_drawn([4, 0, 0], [2, 0, 0]), "two cells off");
        assert!(!cell_drawn([2, 0, 2], [2, 0, 0]), "two cells up");
    }

    fn cell(layers: u32, start: i64, count_index: i64) -> Cell {
        Cell { xyz: [2, -1, 0], offset_z: 51, layers, start, count_index }
    }

    fn stored(count: usize) -> Vec<StoredInstance> {
        (0..count).map(|index| StoredInstance { position: [255, 0, 0], data: index as u8, color: 0 }).collect()
    }

    /// A cell's layers take their runs one after another, each with its own
    /// count and plane; a layer whose count lies past the block is left out
    /// and counted.
    #[test]
    fn layers_take_their_runs_in_turn() {
        let references = [[0.0, 0.0, 0.0, 0.25], [0.5, 0.0, 0.0, 0.0]];
        let (placed, bad) = place_instances(&[cell(0b1010, 1, 0)], &stored(4), &[1, 2], &references);
        assert_eq!(bad, 0);
        assert_eq!(placed.iter().map(|i| (i.layer, i.data)).collect::<Vec<_>>(), [(1, 1), (3, 2), (3, 3)]);
        // The cell's height is 0.2 of a cell; the first plane lifts it by a
        // quarter, the second by half at the far side.
        let heights: Vec<f32> = placed.iter().map(|i| i.position[2]).collect();
        assert!((heights[0] - 3.6).abs() < 1e-5 && (heights[1] - 5.6).abs() < 1e-5, "{heights:?}");
        assert_eq!(placed[0].position[..2], [24.0, -8.0]);
        let (placed, bad) = place_instances(&[cell(0b111, 0, 0)], &stored(4), &[1, 9], &[]);
        assert_eq!((placed.len(), bad), (1, 2), "one run past the instances, one count past the counts");
    }

    /// Each layer moves by its own collection's `global z offset`, in world
    /// units, and an empty palette leaves nothing.
    #[test]
    fn the_palette_moves_its_layers() {
        let (instances, _) = place_instances(&[cell(0b11, 0, 0)], &stored(2), &[1, 1], &[]);
        let read = Arc::new(DetailObjects { instances, cells: 1, refused: false, bad_runs: 0 });
        let moved = read.with_palette(&[0.0, -0.015]);
        assert_eq!(moved.instances[0].position, read.instances[0].position);
        assert!((moved.instances[1].position[2] - (read.instances[1].position[2] - 0.015)).abs() < 1e-6);
        assert!(Arc::ptr_eq(&read, &read.with_palette(&[0.0])), "nothing to move");
        let refused = read.with_palette(&[]);
        assert!(refused.refused && refused.instances.is_empty());
    }

    /// Without `...more colors` the hue takes the short way round: red to
    /// magenta through the pinks, not the greens; with it, the long way.
    #[test]
    fn hsv_takes_the_way_round_the_flag_names() {
        let colors = [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]];
        let blend = |long_way| {
            let mut out = [0.0; 3];
            rgb_colors_interpolate_halo1(RgbInterpolation { hsv: true, long_way }, colors[0], colors[1], 0.5, &mut out);
            out
        };
        let short = blend(false);
        assert!(
            short[1] < 0.01 && short[0] > 0.9 && short[2] > 0.4,
            "{short:?}"
        );
        let long = blend(true);
        assert!(long[1] > 0.9, "the long way crosses green: {long:?}");
    }

    /// RGB565 keeps five, six and five bits: white stays white, and a
    /// channel between steps falls to the one below.
    #[test]
    fn rgb565_keeps_its_bits() {
        assert_eq!(rgb565([1.0; 3]), [1.0; 3]);
        let [r, g, _] = rgb565([0.5, 0.5, 0.0]);
        assert!(r < 0.5 && (r - 0.5).abs() < 8.0 / 255.0, "{r}");
        assert!(g <= 0.5 && (g - 0.5).abs() < 4.0 / 255.0, "{g}");
    }

    #[test]
    fn r5g6b5_replicates_its_high_bits() {
        assert_eq!(r5g6b5_to_rgb8(0xFFFF), [255, 255, 255]);
        assert_eq!(r5g6b5_to_rgb8(0x0000), [0, 0, 0]);
        // Pure red 0b11111 → 255, green 0b100000 → 130.
        assert_eq!(r5g6b5_to_rgb8(0xF800 | (0x20 << 5)), [255, 130, 0]);
    }

    #[test]
    fn type_and_frame_wrap() {
        let i = DetailObjectInstance { position: [0.0; 3], layer: 0, data: 0x53, color: [0; 3], cell: [0; 3] };
        assert_eq!(i.type_index(3), Some(2));
        assert_eq!(i.type_index(0), None);
        assert_eq!(i.frame(10, 2), 11);
        assert_eq!(i.frame(10, 0), 10);
    }
}
