//! Halo 2 decorators: the scenario's `decorators[0]` octree of cells, its
//! groups and the placements baked into its cache blocks, decoded into
//! world-space instances, and the camera's visible cells (MCC
//! `halo2_tag_test.exe`, `decorators\decorator_visibility.cpp`,
//! `rasterizer\dx11\rasterizer_dx11_decorators.cpp`). No Ares counterpart.
//! Package H2-E.
//!
//! - The placements are the scenario's (`decorators_get_placement_
//!   definition` M `0x6B0840`); the sbsp's `decorators` have no reader
//!   (2-h2 §4). A `scenario_decorators_resource`, when named, replaces them.
//! - The octree (`decorator_visibility_cell_recursive` M `0x6D0900`): cell 0
//!   is the root, centred on `grid origin` with half-size `cell count per
//!   dimension × 8 / 2`; child `k` of a cell sits at `centre ± half/2` with
//!   x from bit 2 of `k`, y from bit 1, z from bit 0; a cell of half-size 4
//!   (an 8 wu cube) is a leaf.
//! - Visibility (`decorator_visibility_gather` M `0x6D07E0`): the box of the
//!   camera ± 40 wu (clipped to the view's bounds), leaf cells tested against
//!   the frustum as spheres of radius 4√3, at most 256 cells.
//! - Lighting is baked in each placement; the game never relights them
//!   (`decorators_initialize_for_new_structure_bsp` M `0x6B0A50` works only
//!   in the editor).
//!
//! The placement record (`rasterizer_decorator_models_draw` M `0x94AE50`,
//! 2-h2 §4) is decoded by [`decode_placement`].

pub mod geometry;
pub mod placement;

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldData;

use crate::structures::structures::tag_ref_field;
use blam_tags_definitions::runtime::TagReference;

/// One cell (`decorator_cell_collection_block`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecoratorCell {
    /// −1 for none.
    pub children: [i16; 8],
    pub cache_block: Option<u16>,
    pub group_count: u16,
    pub group_start: u32,
}

/// One group (`decorator_group_block`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecoratorGroup {
    /// An index into [`Halo2Decorators::palette`].
    pub set: Option<u8>,
    /// `decorator_type` (model, floating decal, projected decal, screen
    /// facing quad, axis rotating quad, cross quad), as stored.
    pub decorator_type: u8,
    /// The set's class, as stored (named `shader index` in the definition).
    pub class: u8,
    pub cluster: i16,
    pub cache_block: Option<u16>,
    pub start: u16,
    pub count: u16,
    pub vertex_start: u16,
    pub vertex_count: u16,
    pub index_start: u16,
    pub index_count: u16,
}

/// One placement, as stored (24 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawPlacement {
    pub internal: u32,
    pub position: u32,
    pub tint: u32,
    pub lightmap: u32,
    pub light_direction: u32,
    pub light_2: u32,
}

/// One cache block's drawable data.
#[derive(Debug, Clone, Default)]
pub struct DecoratorCacheBlock {
    pub placements: Vec<RawPlacement>,
    /// `(position, texcoord 0, colour)` of the decal vertices.
    pub decal_vertices: Vec<([f32; 3], [f32; 2], u32)>,
    pub decal_indices: Vec<u16>,
}

/// The scenario's decorators.
#[derive(Debug, Clone, Default)]
pub struct Halo2Decorators {
    pub grid_origin: [f32; 3],
    pub cell_count_per_dimension: i32,
    pub cells: Vec<DecoratorCell>,
    pub groups: Vec<DecoratorGroup>,
    pub cache_blocks: Vec<DecoratorCacheBlock>,
    /// The `decorator palette`'s `decorator_set` tags.
    pub palette: Vec<Option<TagReference>>,
    /// Where it was read from (the scenario or its resource).
    pub source: String,
}

/// A placement decoded and placed in its cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecoratorInstance {
    pub group: u32,
    pub set: Option<u8>,
    pub class: u8,
    pub permutation: u8,
    /// `s / 15`: the size is `(1 − f)·perm.min + f·perm.max`.
    pub scale_fraction: f32,
    pub normal: [f32; 3],
    pub position: [f32; 3],
    pub tint: [f32; 3],
    pub lightmap: [f32; 3],
    pub light_direction: [f32; 3],
    /// The raw sixth word (a lighting scale read as a float by the model
    /// path).
    pub light_scale: f32,
}

fn int(s: &TagStruct<'_>, name: &str) -> i64 {
    s.read_int_any(name).map_or(0, |v| v as i64)
}

fn color_word(s: &TagStruct<'_>, name: &str) -> u32 {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RgbColor(c)) => c.0,
        Some(TagFieldData::ArgbColor(c)) => c.0,
        _ => 0,
    }
}

impl Halo2Decorators {
    /// `decorators[0]` (`decorator` in the resource) and the palette.
    pub fn read(root: &TagStruct<'_>, block: &str, palette: &str, source: &str) -> Option<Halo2Decorators> {
        let d = root.field(block).and_then(|f| f.as_block()).and_then(|b| b.element(0))?;
        let o = d.read_point3d("grid origin");
        let cells = d
            .field("cells")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|c| {
                        let mut children = [-1i16; 8];
                        if let Some(a) = c.field("child indices").and_then(|f| f.as_array()) {
                            for (slot, e) in children.iter_mut().zip(a.iter()) {
                                *slot = e.read_int_any("child index").map_or(-1, |v| v as i16);
                            }
                        }
                        DecoratorCell {
                            children,
                            cache_block: u16::try_from(int(&c, "cache block index")).ok().filter(|&v| v != u16::MAX),
                            group_count: int(&c, "group count").max(0) as u16,
                            group_start: int(&c, "group start index").max(0) as u32,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let groups = d
            .field("groups")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|g| DecoratorGroup {
                        set: u8::try_from(int(&g, "decorator set")).ok().filter(|&v| v != u8::MAX),
                        decorator_type: int(&g, "decorator_type") as u8,
                        class: int(&g, "shader index") as u8,
                        cluster: int(&g, "cluster") as i16,
                        cache_block: u16::try_from(int(&g, "cache block")).ok().filter(|&v| v != u16::MAX),
                        start: int(&g, "decorator start index") as u16,
                        count: int(&g, "decorator count") as u16,
                        vertex_start: int(&g, "vertex start offset") as u16,
                        vertex_count: int(&g, "vertex count") as u16,
                        index_start: int(&g, "index start offset") as u16,
                        index_count: int(&g, "index count") as u16,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let cache_blocks = d
            .field("cache blocks")
            .and_then(|f| f.as_block())
            .map(|b| {
                b.iter()
                    .map(|cb| {
                        let Some(data) = cb.field("cache block data").and_then(|f| f.as_block()).and_then(|x| x.element(0)) else {
                            return DecoratorCacheBlock::default();
                        };
                        let placements = data
                            .field("placements")
                            .and_then(|f| f.as_block())
                            .map(|p| {
                                p.iter()
                                    .map(|e| RawPlacement {
                                        internal: int(&e, "internal data 1") as u32,
                                        position: int(&e, "compressed position") as u32,
                                        tint: color_word(&e, "tint color"),
                                        lightmap: color_word(&e, "lightmap color"),
                                        light_direction: int(&e, "compressed light direction") as u32,
                                        light_2: int(&e, "compressed light 2 direction") as u32,
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let decal_vertices = data
                            .field("decal vertices")
                            .and_then(|f| f.as_block())
                            .map(|v| {
                                v.iter()
                                    .map(|e| {
                                        let p = e.read_point3d("position");
                                        let t = e.read_point2d("texcoord 0");
                                        ([p.x, p.y, p.z], [t.x, t.y], color_word(&e, "color"))
                                    })
                                    .collect()
                            })
                            .unwrap_or_default();
                        let decal_indices = data
                            .field("decal indices")
                            .and_then(|f| f.as_block())
                            .map(|v| v.iter().map(|e| int(&e, "index") as u16).collect())
                            .unwrap_or_default();
                        DecoratorCacheBlock { placements, decal_vertices, decal_indices }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let palette = root
            .field(palette)
            .and_then(|f| f.as_block())
            .map(|b| b.iter().map(|e| tag_ref_field(&e, "decorator set")).collect())
            .unwrap_or_default();
        Some(Halo2Decorators {
            grid_origin: [o.x, o.y, o.z],
            cell_count_per_dimension: int(&d, "cell count per dimension") as i32,
            cells,
            groups,
            cache_blocks,
            palette,
            source: source.to_owned(),
        })
    }

    /// The root's half-size.
    pub fn root_half_size(&self) -> f32 {
        self.cell_count_per_dimension as f32 * 8.0 * 0.5
    }

    /// Every leaf cell with its minimum corner, by walking the octree from
    /// the root. A cell reached twice is listed once per path, as the game's
    /// walk would visit it.
    pub fn leaf_cells(&self) -> Vec<(u16, [f32; 3])> {
        let mut out = Vec::new();
        if !self.cells.is_empty() && self.cell_count_per_dimension > 0 {
            self.walk(0, self.grid_origin, self.root_half_size(), &mut |cell, centre, half| {
                if (half - 4.0).abs() < 1e-4 {
                    out.push((cell, [centre[0] - 4.0, centre[1] - 4.0, centre[2] - 4.0]));
                    false
                } else {
                    true
                }
            });
        }
        out
    }

    /// Walks the octree: `visit(cell, centre, half)` returns whether to
    /// descend. Depth is bounded by the half-size reaching 4.
    pub fn walk(&self, cell: u16, centre: [f32; 3], half: f32, visit: &mut dyn FnMut(u16, [f32; 3], f32) -> bool) {
        let Some(c) = self.cells.get(usize::from(cell)) else { return };
        if !visit(cell, centre, half) || half <= 4.0 + 1e-4 {
            return;
        }
        let h = half * 0.5;
        for (k, &child) in c.children.iter().enumerate() {
            let Ok(child) = u16::try_from(child) else { continue };
            let sx = if k & 4 != 0 { h } else { -h };
            let sy = if k & 2 != 0 { h } else { -h };
            let sz = if k & 1 != 0 { h } else { -h };
            self.walk(child, [centre[0] + sx, centre[1] + sy, centre[2] + sz], h, visit);
        }
    }

    /// The instances of a leaf cell whose minimum corner is `corner`.
    pub fn cell_instances(&self, cell: u16, corner: [f32; 3]) -> Vec<DecoratorInstance> {
        let mut out = Vec::new();
        let Some(c) = self.cells.get(usize::from(cell)) else { return out };
        for gi in c.group_start..c.group_start + u32::from(c.group_count) {
            let Some(g) = self.groups.get(gi as usize) else { break };
            let Some(block) = g.cache_block.and_then(|b| self.cache_blocks.get(usize::from(b))) else { continue };
            for k in g.start..g.start.saturating_add(g.count) {
                let Some(p) = block.placements.get(usize::from(k)) else { break };
                out.push(decode_placement(gi, g, p, corner));
            }
        }
        out
    }

    /// Every instance of every leaf cell.
    pub fn instances(&self) -> Vec<DecoratorInstance> {
        self.leaf_cells().into_iter().flat_map(|(cell, corner)| self.cell_instances(cell, corner)).collect()
    }

    /// `decorator_visibility_gather`: the leaf cells inside the camera ±
    /// 40 wu box whose sphere (radius 4√3) passes every `planes` element
    /// (`(normal, d)`, inside where `n·p − d ≥ −r`), at most 256.
    pub fn visible_cells(&self, camera: [f32; 3], planes: &[[f32; 4]]) -> Vec<(u16, [f32; 3])> {
        let mut out = Vec::new();
        if self.cells.is_empty() || self.cell_count_per_dimension <= 0 {
            return out;
        }
        let lo = camera.map(|c| c - 40.0);
        let hi = camera.map(|c| c + 40.0);
        let r = 4.0 * 3f32.sqrt();
        self.walk(0, self.grid_origin, self.root_half_size(), &mut |cell, centre, half| {
            let overlaps = (0..3).all(|k| lo[k] <= centre[k] + half && centre[k] - half <= hi[k]);
            if !overlaps || out.len() >= 256 {
                return false;
            }
            if (half - 4.0).abs() < 1e-4 {
                let inside = planes.iter().all(|p| p[0] * centre[0] + p[1] * centre[1] + p[2] * centre[2] - p[3] >= -r);
                if inside {
                    out.push((cell, [centre[0] - 4.0, centre[1] - 4.0, centre[2] - 4.0]));
                }
                return false;
            }
            true
        });
        out
    }
}

/// `pixel32_to_real_rgb_color`.
pub fn rgb_of_word(w: u32) -> [f32; 3] {
    [((w >> 16) & 0xFF) as f32 / 255.0, ((w >> 8) & 0xFF) as f32 / 255.0, (w & 0xFF) as f32 / 255.0]
}

/// One placement record (2-h2 §4):
///
/// - word 0: class bits 0–2, permutation 3–8, scale fraction 16–19 (/15),
///   normal 20–31 as three 4-bit values `n/15·2 − 1`;
/// - word 1: position in the cell, x and y 10 bits each `v·8/1023`, z 12
///   bits `v·8/4095`, added to the cell's minimum corner;
/// - tint and lightmap colours;
/// - word 4: light direction, x and y 11 bits `v/2047·2 − 1`, z 10 bits
///   `v/1023·2 − 1`, negated when z ≥ 0;
/// - word 5: the lighting scale, read as a float.
pub fn decode_placement(group: u32, g: &DecoratorGroup, p: &RawPlacement, corner: [f32; 3]) -> DecoratorInstance {
    let w0 = p.internal;
    let nib = |shift: u32| ((w0 >> shift) & 0xF) as f32 / 15.0 * 2.0 - 1.0;
    let w1 = p.position;
    let x = (w1 & 0x3FF) as f32 * 8.0 / 1023.0;
    let y = ((w1 >> 10) & 0x3FF) as f32 * 8.0 / 1023.0;
    let z = ((w1 >> 20) & 0xFFF) as f32 * 8.0 / 4095.0;
    let w4 = p.light_direction;
    let mut light = [
        (w4 & 0x7FF) as f32 / 2047.0 * 2.0 - 1.0,
        ((w4 >> 11) & 0x7FF) as f32 / 2047.0 * 2.0 - 1.0,
        ((w4 >> 22) & 0x3FF) as f32 / 1023.0 * 2.0 - 1.0,
    ];
    if light[2] >= 0.0 {
        light = light.map(|c| -c);
    }
    DecoratorInstance {
        group,
        set: g.set,
        class: (w0 & 0x7) as u8,
        permutation: ((w0 >> 3) & 0x3F) as u8,
        scale_fraction: ((w0 >> 16) & 0xF) as f32 / 15.0,
        normal: [nib(20), nib(24), nib(28)],
        position: [corner[0] + x, corner[1] + y, corner[2] + z],
        tint: rgb_of_word(p.tint),
        lightmap: rgb_of_word(p.lightmap),
        light_direction: light,
        light_scale: f32::from_bits(p.light_2),
    }
}

/// `decorator_visibility_gather` for `view`: the instances of every leaf
/// the octree's gather keeps (camera ± 40 wu, the frustum's planes turned
/// inward as `visible_cells` takes them, at most 256 leaves).
pub fn gather_decorators(octree: &Halo2Decorators, cells: &std::collections::HashMap<u16, Vec<u32>>, view: &crate::render::render_view::View) -> Vec<u32> {
    let planes: Vec<[f32; 4]> = view.frustum().iter().map(|p| [-p[0], -p[1], -p[2], -p[3]]).collect();
    octree.visible_cells(view.position, &planes).into_iter().flat_map(|(cell, _)| cells.get(&cell).into_iter().flatten().copied()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_fields_decode() {
        let g = DecoratorGroup::default();
        // class 5, permutation 9, scale 15/15, normal (15, 0, 8)/15·2 − 1.
        let internal = 5 | (9 << 3) | (15 << 16) | (15 << 20) | (8 << 28);
        // x 1023 → 8, y 0, z 4095 → 8.
        let position = 1023 | (4095 << 20);
        // Light (2047, 0, 1023): z = 1 ≥ 0, so negated.
        let light = 2047 | (1023 << 22);
        let p = RawPlacement { internal, position, tint: 0x00FF_8000, lightmap: 0, light_direction: light, light_2: 0.5f32.to_bits() };
        let d = decode_placement(0, &g, &p, [10.0, 20.0, 30.0]);
        assert_eq!((d.class, d.permutation), (5, 9));
        assert_eq!(d.scale_fraction, 1.0);
        assert_eq!(d.normal[0], 1.0);
        assert_eq!(d.normal[1], -1.0);
        assert!((d.normal[2] - (8.0 / 15.0 * 2.0 - 1.0)).abs() < 1e-6);
        assert_eq!(d.position, [18.0, 20.0, 38.0]);
        assert_eq!(d.light_direction, [-1.0, 1.0, -1.0]);
        assert!((d.tint[1] - 128.0 / 255.0).abs() < 1e-6);
        assert_eq!(d.light_scale, 0.5);
    }

    #[test]
    fn octree_children_follow_the_bit_order() {
        // Root of 2 cells per dimension: half-size 8; its children are the
        // 8 wu leaves. Only child 5 (+x, −y, +z) exists.
        let mut root = DecoratorCell { children: [-1; 8], ..DecoratorCell::default() };
        root.children[5] = 1;
        let d = Halo2Decorators { grid_origin: [0.0; 3], cell_count_per_dimension: 2, cells: vec![root, DecoratorCell::default()], ..Halo2Decorators::default() };
        assert_eq!(d.leaf_cells(), vec![(1, [0.0, -8.0, 0.0])]);
        // Visible from nearby with no planes; not from 100 wu away.
        assert_eq!(d.visible_cells([4.0, -4.0, 4.0], &[]).len(), 1);
        assert!(d.visible_cells([100.0, 0.0, 0.0], &[]).is_empty());
        // A plane that faces away rejects it.
        assert!(d.visible_cells([4.0, -4.0, 4.0], &[[1.0, 0.0, 0.0, 50.0]]).is_empty());
    }

    /// The gather keeps a leaf the camera looks at from 3 wu (the controls:
    /// from 100 wu away, or looking away, it keeps none).
    #[test]
    fn the_gather_keeps_the_leaves_in_view() {
        use crate::decorators::decorators_halo2::{DecoratorCell, Halo2Decorators};
        use crate::camera::flying_camera::FlyingCamera;
        let mut root = DecoratorCell { children: [-1; 8], ..DecoratorCell::default() };
        root.children[7] = 1;
        let octree = Halo2Decorators { grid_origin: [0.0; 3], cell_count_per_dimension: 2, cells: vec![root, DecoratorCell::default()], ..Halo2Decorators::default() };
        let cells = std::collections::HashMap::from([(1u16, vec![42u32])]);
        let at = |x: f32, yaw: f32| FlyingCamera { position: blam_tags::math::RealPoint3d { x, y: 4.0, z: 4.0 }, yaw, pitch: 0.0, fov_y: 0.0, speed: 1.0 }.view([64, 64]);
        assert_eq!(gather_decorators(&octree, &cells, &at(1.0, 0.0)), vec![42], "leaf (0..8)³ ahead");
        assert!(gather_decorators(&octree, &cells, &at(-100.0, 0.0)).is_empty(), "outside the 40 wu box");
        assert!(gather_decorators(&octree, &cells, &at(-10.0, std::f32::consts::PI)).is_empty(), "behind the camera");
    }
}

/// A decorator's geometry classification, by what its class draws (MCC
/// `halo2_tag_test`'s `sub_94BB80`: a model draws through the rigid one, a
/// screen-facing quad the seventh, an axis-rotating quad the eighth, a cross
/// quad the first, and a decal `decorator_decal`'s first).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DecoratorSlot {
    /// A cross quad: its corners baked in place.
    World,
    /// A model, placed by `c204` to `c206`.
    Rigid,
    ScreenFacing,
    AxisRotating,
    /// A floating or projected decal, through `decorator_decal`.
    Decal,
}

impl DecoratorSlot {
    /// Its element of the vertex shader's `geometry classifications dx9`.
    pub fn classification(self) -> usize {
        match self {
            Self::World | Self::Decal => 0,
            Self::Rigid => 1,
            Self::ScreenFacing => 7,
            Self::AxisRotating => 8,
        }
    }
}

/// Whether `path`, a pass's `vertex shader`, is a decorator's.
pub fn is_decorator_vertex_shader(path: &str) -> bool {
    let leaf = path
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(path)
        .to_ascii_lowercase();
    leaf == "decorator" || leaf == "decorator_decal"
}
