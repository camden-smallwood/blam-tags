//! Halo CE detail objects baked into a structure BSP: cells of 8 world
//! units, each holding up to 32 layers of instances (one per scenario
//! `detail object collection palette` entry). Package CE-E (no Ares
//! counterpart: Halo CE's `detail_objects.c`).
//!
//! Storage is `sbsp.detail objects[0]` (2-ce §4.1): `cells`, `instances`,
//! `counts`, `z reference vectors`. The decode is 2-ce §4.2 (MCC
//! `detail_object_build_vertices` `0x844470` and its z-reference lookup
//! `0x8916D0`). The load postprocess (3-ce §F.1.2 step 3, MCC `0x8906F0`)
//! empties the data unless the scenario's palette is non-empty and cells,
//! instances and counts all are.

use blam_tags::TagStruct;
use super::detail_object_definitions_halo1::DetailType;
use crate::models::render_models::{Overflow, VertexBase, expand_preview_bounds_local};
use crate::models::models::LoadedRenderModel;
use crate::models::models::RenderModelBatch;
use crate::models::models::RenderModelMaterial;
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::models::RenderModelVertex;
use crate::decorators::decorator_set_model::{PERMUTATION, type_name};
use crate::models::render_models_dx9::DecoratorStreamVertex;
use super::detail_object_definitions_halo1::HaloCeCollection;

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

/// A BSP's detail objects.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DetailObjects {
    pub instances: Vec<DetailObjectInstance>,
    pub cells: usize,
    /// The block held data the postprocess refused (an empty scenario
    /// palette, or one of cells, instances, counts empty).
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

/// The detail objects of a BSP's root, decoded. `palette_len` is the
/// scenario's `detail object collection palette` count.
pub fn structure_detail_objects_read(root: &TagStruct<'_>, palette_len: usize) -> DetailObjects {
    let Some(element) = root.field("detail objects").and_then(|f| f.as_block()).and_then(|b| b.element(0)) else { return DetailObjects::default() };
    let block = |name: &str| element.field(name).and_then(|f| f.as_block());
    let int = |s: &TagStruct<'_>, name: &str| s.read_int_any(name).unwrap_or(0);
    let cells: Vec<Cell> = block("cells")
        .map(|b| {
            b.iter()
                .map(|c| Cell {
                    xyz: [int(&c, "cell x") as i16, int(&c, "cell y") as i16, int(&c, "cell z") as i16],
                    offset_z: int(&c, "offset z") as i16,
                    layers: int(&c, "valid layers flags") as u32,
                    start: int(&c, "start index") as i64,
                    count_index: int(&c, "count index") as i64,
                })
                .collect()
        })
        .unwrap_or_default();
    let raw: Vec<([u8; 3], u8, u16)> = block("instances")
        .map(|b| {
            b.iter()
                .map(|i| {
                    let byte = |name: &str| (int(&i, name) & 0xFF) as u8;
                    ([byte("position x"), byte("position y"), byte("position z")], byte("data"), (int(&i, "color") & 0xFFFF) as u16)
                })
                .collect()
        })
        .unwrap_or_default();
    let counts: Vec<u16> = block("counts").map(|b| b.iter().map(|c| (int(&c, "count") & 0xFFFF) as u16).collect()).unwrap_or_default();
    let zref: Vec<[f32; 4]> = block("z reference vectors")
        .map(|b| {
            b.iter()
                .map(|z| {
                    let r = |name: &str| z.read_real(name).unwrap_or(0.0);
                    [r("z reference i"), r("z reference j"), r("z reference k"), r("z reference l")]
                })
                .collect()
        })
        .unwrap_or_default();

    let any = !cells.is_empty() || !raw.is_empty() || !counts.is_empty();
    if palette_len == 0 || cells.is_empty() || raw.is_empty() || counts.is_empty() {
        return DetailObjects { refused: any, ..DetailObjects::default() };
    }
    let mut out = DetailObjects { cells: cells.len(), ..DetailObjects::default() };
    for c in &cells {
        let cell_z = f32::from(c.xyz[2]) + f32::from(c.offset_z) / 255.0;
        let mut first = c.start;
        for (k, layer) in (0..32u8).filter(|&i| c.layers & (1 << i) != 0).enumerate() {
            let at = c.count_index + k as i64;
            let Some(&count) = usize::try_from(at).ok().and_then(|a| counts.get(a)) else {
                out.bad_runs += 1;
                continue;
            };
            let z = usize::try_from(at).ok().and_then(|a| zref.get(a)).copied().unwrap_or_default();
            let run = usize::try_from(first).ok().and_then(|f| raw.get(f..f + usize::from(count)));
            first += i64::from(count);
            let Some(run) = run else {
                out.bad_runs += 1;
                continue;
            };
            for &(p, data, color) in run {
                let f = p.map(|v| f32::from(v) / 255.0);
                out.instances.push(DetailObjectInstance {
                    position: [
                        8.0 * f32::from(c.xyz[0]) + 8.0 * f[0],
                        8.0 * f32::from(c.xyz[1]) + 8.0 * f[1],
                        8.0 * cell_z + 8.0 * (z[3] + z[0] * f[0] + z[1] * f[1] + z[2] * f[2]),
                    ],
                    layer,
                    data,
                    color: r5g6b5_to_rgb8(color),
                    cell: c.xyz,
                });
            }
        }
    }
    out
}

// A detail object's colour as Sapien paints it (MCC `haloce_mcc_sapien`'s
// `detail_object_tool_handler.cpp`), which the brush
// (`super::detail_object_tool_handler_halo1`) keeps in each instance.

/// The light Sapien's colour reads off the lightmap under a detail object
/// (`sub_427EC0`): 0.5 grey where it finds none, plus the 0.1 it adds.
const GROUND_LIGHT: f32 = 0.6;

/// The colour it reads off the ground's base map: 0.5 grey where none.
const GROUND_COLOR: f32 = 0.5;

/// A detail object's colour as Sapien bakes it (`sub_423590`): between the
/// type's least and most colour at `along`, in HSV where it says so, lit by
/// the ground's light and its ambient colour, tinted by the ground's colour
/// but for its override, and kept in RGB565.
pub fn detail_object_color(
    kind: &DetailType,
    along: f32,
    // The Lighting card's level, of the ground light's stand-in.
    light: f32,
) -> [f32; 3] {
    let mixed = if kind.hsv {
        hsv_mix(kind.colors, along, kind.more_colors)
    } else {
        std::array::from_fn(|channel| {
            kind.colors[0][channel] + (kind.colors[1][channel] - kind.colors[0][channel]) * along
        })
    };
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

/// `sub_578670` in HSV: the hue the short way round the wheel, or with
/// `...more colors` the long way.
fn hsv_mix(colors: [[f32; 3]; 2], along: f32, more_colors: bool) -> [f32; 3] {
    let [mut first, mut second] = colors.map(to_hsv);
    if ((first[0] - second[0]).abs() > 0.5) != more_colors {
        if first[0] < second[0] {
            first[0] += 1.0;
        } else {
            second[0] += 1.0;
        }
    }
    let mut mixed: [f32; 3] =
        std::array::from_fn(|at| first[at] + (second[at] - first[at]) * along);
    if mixed[0] > 1.0 {
        mixed[0] -= 1.0;
    }
    from_hsv(mixed)
}

fn to_hsv([r, g, b]: [f32; 3]) -> [f32; 3] {
    let most = r.max(g).max(b);
    let least = r.min(g).min(b);
    let span = most - least;
    let hue = if span <= 0.0 {
        0.0
    } else if most == r {
        ((g - b) / span).rem_euclid(6.0) / 6.0
    } else if most == g {
        ((b - r) / span + 2.0) / 6.0
    } else {
        ((r - g) / span + 4.0) / 6.0
    };
    [hue, if most > 0.0 { span / most } else { 0.0 }, most]
}

fn from_hsv([hue, saturation, value]: [f32; 3]) -> [f32; 3] {
    let sixth = (hue * 6.0).rem_euclid(6.0);
    let chroma = value * saturation;
    let x = chroma * (1.0 - ((sixth % 2.0) - 1.0).abs());
    let [r, g, b] = match sixth as u32 {
        0 => [chroma, x, 0.0],
        1 => [x, chroma, 0.0],
        2 => [0.0, chroma, x],
        3 => [0.0, x, chroma],
        4 => [x, 0.0, chroma],
        _ => [chroma, 0.0, x],
    };
    let least = value - chroma;
    [r + least, g + least, b + least]
}

/// A colour kept in RGB565 as Sapien packs it (each channel cut to its
/// bits, `sub_423590`) and read back to eight bits a channel by repeating
/// its high bits [inferred: `detail_object_build_vertices`' widening].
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
        // Where the type's sequence starts among every sequence's sprites,
        // as the vertex shader's sprite table lists them.
        let first_sprite: usize = collection
            .plate
            .sequences
            .iter()
            .take(kind.sequence)
            .map(Vec::len)
            .sum();
        let index_start = preview.indices.len() as u32;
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
                preview.vertices.len(),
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
                preview.vertices.push(RenderModelVertex {
                    position,
                    normal: [0.0, -1.0, 0.0],
                    texcoord: [
                        if across < 0.0 { left } else { right },
                        if up > 0.0 { top } else { bottom },
                    ],
                    ..Default::default()
                });
                let index = (first_sprite + instance.frame % sprites.len()) as f32;
                preview.decorator_stream.push(DecoratorStreamVertex {
                    origin: instance.position,
                    color: [instance.color[0], instance.color[1], instance.color[2], 1.0],
                    offset: [index, type_index as f32, corner as f32].map(|value| value / 255.0),
                    axis: [0.0; 3],
                });
            }
            for face in FACES {
                preview
                    .indices
                    .extend(face.map(|corner| base.offset(corner)));
            }
        }
        let index_count = preview.indices.len() as u32 - index_start;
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

    /// Without `...more colors` the hue takes the short way round: red to
    /// magenta through the pinks, not the greens; with it, the long way.
    #[test]
    fn hsv_takes_the_way_round_the_flag_names() {
        let colors = [[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]];
        let short = hsv_mix(colors, 0.5, false);
        assert!(
            short[1] < 0.01 && short[0] > 0.9 && short[2] > 0.4,
            "{short:?}"
        );
        let long = hsv_mix(colors, 0.5, true);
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
