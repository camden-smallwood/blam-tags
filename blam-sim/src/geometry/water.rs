//! The water of a level's structure BSPs, Halo 3 and later: which parts are
//! water, their triangles, and the records the games' water shaders read
//! (Ares `render/render_water.cpp`, `geometry/geometry_definitions.cpp`).
//!
//! Water is cluster geometry. A water part draws like any other part from the
//! mesh's `raw indices`; beside them the tag keeps `raw water data`: a second
//! index list (`raw water indices`, from the part's `water indices start` on,
//! corner after corner) into `raw water vertices`, which hold what only water
//! needs. Instanced geometry has none.
//!
//! One reader serves every game; what differs is in `WaterRules`. The
//! records are plain floats: Halo 3 and ODST ([`water_records_halo3`]) and
//! Reach ([`water_records_reach`]) step one a triangle beside a fixed
//! barycentric patch ([`water_patch`]); Halo 4 and Halo 2 Anniversary read
//! theirs from a storage buffer ([`water_records_halo4`]).
//!
//! Halo 2's water is a grid round the camera and Halo CE's a transparent
//! shader on ordinary surfaces: neither has parts here.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::render_geometry::{GeometryBuffer, GeometryMesh, GeometryPiece, RenderMeshView, VertexElement, VertexFormat, VertexIn, VertexRepair, VertexTable};
use blam_tags::render_model::RenderMeshPart;
use blam_tags::{Column, Reads, TagBlock, TagSkim, TagStruct, Want};
use blam_tags_definitions::runtime::TagReference;

use super::geometry_definitions::{GeometrySource, LevelGeometry, MeshOwner};
use super::water_halo4::{self, halo4_material_is_water};
use super::water_reach;
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::{Level, LoadedBsp, lightmap_for_bsp};
use crate::structures::structures::StructureBspModel;
use crate::tag_files::Tags;

pub use super::water_halo4::water_records_halo4;
pub use super::water_reach::{reach_water_vertex_position, water_batch_reach, water_records_reach};

/// One corner of a water triangle: the drawn mesh's vertex, and what
/// `raw water vertices` adds. A field the game's tags do not have is 0.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaterCorner {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub binormal: [f32; 3],
    pub lightmap_texcoord: [f32; 2],
    /// `z` in Halo 3 and ODST only.
    pub base_texcoord: [f32; 3],
    /// Halo 3 and ODST: `x` scales the wave displacement, `y` is the depth of
    /// the water.
    pub local_info: [f32; 3],
    /// Halo 4 and Halo 2 Anniversary: `vertex color.x`; the shader scales the
    /// waves by one minus it.
    pub water_scale: f32,
    /// The mesh vertex, which per-vertex light is found by.
    pub vertex_index: u32,
}

/// One water part of a mesh. `base_texcoord` and what follows come from
/// `per mesh temporary` of the structure, positions from the drawn mesh.
/// Reach, Halo 4 and Halo 2 Anniversary read `per mesh temporary` of the tag
/// whose meshes are drawn, which is the lightmap's where one fits.
#[derive(Clone, Debug)]
pub struct WaterPart {
    pub bsp: BspIndex,
    pub mesh: u16,
    /// The part's number in the tag's part block.
    pub part: u16,
    /// The cluster that owns the mesh.
    pub cluster: Option<u16>,
    /// `None`: the games look for water in clusters only, never in instances.
    pub instance: Option<u32>,
    /// Into the structure's materials.
    pub material: u16,
    /// `per vertex lightmap part`.
    pub per_vertex_light: bool,
    pub triangles: Arc<[[WaterCorner; 3]]>,
    /// `[min, max]` of the corners, without waves.
    pub bounds: [[f32; 3]; 2],
}

/// How one game finds its water parts and fills their corners.
#[derive(Clone, Copy, Debug)]
pub(super) struct WaterRules {
    pub listed: ListedParts,
    pub missing: MissingCorner,
    /// Tool builds no water for a mesh whose indices need 32 bits.
    pub narrow_indices_only: bool,
    /// Only meshes that a cluster owns.
    pub clusters_only: bool,
    /// The material's shader says what is water, not the part's flag.
    pub material_decides: bool,
    pub raw: RawVertexValue,
}

/// Which parts of a mesh are water, and whose `per mesh temporary` is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ListedParts {
    /// The structure's parts flagged `is water surface`, with the structure's
    /// `raw water data`.
    Flagged,
    /// The first `water indices start` count parts of the mesh, with the
    /// `raw water data` of the tag whose meshes are drawn.
    Started,
}

/// What a corner becomes when an index of it leads nowhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MissingCorner {
    /// The whole part is left out.
    LeavesPartOut,
    /// What was not found stays 0: the mesh vertex, or the water vertex.
    ZeroHalf,
    /// The whole corner stays 0.
    ZeroCorner,
}

/// A field of `raw vertices` that a water record needs and the packed
/// vertices of the drawn mesh do not keep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RawVertexValue {
    None,
    /// Packed level vertices of Reach keep the binormal's side only.
    Binormal,
    /// `vertex color`.
    Color,
}

/// Halo 3 and ODST. A water part has a start by its number in the mesh
/// (`water indices start`, X360 0x8248F940).
const HALO3: WaterRules = WaterRules {
    listed: ListedParts::Flagged,
    missing: MissingCorner::LeavesPartOut,
    narrow_indices_only: false,
    clusters_only: true,
    material_decides: false,
    raw: RawVertexValue::None,
};

/// `None`: the game has no water parts.
fn water_rules(game: GameId) -> Option<WaterRules> {
    match game {
        GameId::Halo3 | GameId::Halo3Odst => Some(HALO3),
        GameId::HaloReach => Some(water_reach::REACH),
        GameId::Halo4 | GameId::Halo2Amp => Some(water_halo4::HALO4),
        GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
    }
}

/// The water parts of the level's active BSPs, in BSP, mesh, part order. A
/// part whose look-ups fail is left out in Halo 3 and ODST and reads zeros in
/// Reach, Halo 4 and Halo 2 Anniversary, each with a note. Parts without a
/// triangle are left out.
///
/// The loaded level keeps no raw vertices, so the BSPs that have water are
/// opened again here, and only the rows water needs are read of them.
pub fn water_parts(level: &Level, tags: &Tags) -> Vec<WaterPart> {
    let mut parts = Vec::new();
    let Some(rules) = water_rules(level.scenario.game) else { return parts };
    for bsp in &level.bsps {
        read_bsp(rules, level, bsp, tags, &mut parts);
    }
    parts
}

pub(crate) fn reach_water_parts(level: &Level, bsp: &LoadedBsp, tags: &Tags) -> Vec<WaterPart> {
    if let Some(water) = bsp.reach_water(&level.scenario, tags) {
        return water.to_vec();
    }
    let mut parts = Vec::new();
    read_bsp(water_reach::REACH, level, bsp, tags, &mut parts);
    parts
}

/// Reach water from the lightmap already selected for the drawn meshes.
/// A read with diagnostics is left to the normal water pass.
pub(crate) fn reach_lightmap_water(
    tags: &Tags,
    lightmap: &TagReference,
    index: BspIndex,
    structure: &StructureBspModel,
    geometry: &LevelGeometry,
) -> Option<Box<[WaterPart]>> {
    let rules = water_reach::REACH;
    let mut parts = Vec::new();
    if has_water(rules, structure, geometry) {
        let tags = tags.with_local_report();
        let tag = tags.skim(lightmap).ok()?;
        read_parts(rules, index, structure, geometry, &tags, (tag.root(), "imported geometry"), &mut parts);
        if !tags.report().notes().is_empty() {
            return None;
        }
    }
    Some(parts.into_boxed_slice())
}

/// Twice the largest `|local_info.x|`: how far the waves of Halo 3 and ODST
/// may move a corner. The shader scales its displacement (at most half a
/// `displacement_range`, times heights and choppiness over the wave scale) by
/// `local_info.x`; the ranges are the material's, so this is a bound for
/// culling only.
pub fn displacement_reach(part: &WaterPart) -> f32 {
    2.0 * part.triangles.iter().flatten().map(|corner| corner.local_info[0].abs()).fold(0.0, f32::max)
}

// ------------------------------------------------------------------ reading

fn has_water(rules: WaterRules, structure: &StructureBspModel, geometry: &LevelGeometry) -> bool {
    match rules.listed {
        ListedParts::Flagged => !structure.water.is_empty(),
        ListedParts::Started => (0..geometry.len()).any(|mesh| geometry.mesh(mesh).is_some_and(|mesh| flagged_parts(mesh).next().is_some())),
    }
}

/// The numbers of the mesh's parts flagged `is water surface`.
fn flagged_parts(mesh: &GeometryMesh) -> impl Iterator<Item = u16> + '_ {
    mesh.pieces.iter().flat_map(|piece| piece.parts.iter().zip(&piece.part_numbers).filter(|(part, _)| part.flags.is_water_surface).map(|(_, &number)| number))
}

/// The drawn part with this number in the tag's part block.
fn drawn_part(mesh: &GeometryMesh, number: u16) -> Option<(&GeometryPiece, &RenderMeshPart)> {
    mesh.pieces.iter().find_map(|piece| {
        let at = piece.part_numbers.iter().position(|&own| own == number)?;
        Some((piece, piece.parts.get(at)?))
    })
}

/// The tag whose `per mesh temporary` holds the BSP's water, and the name of
/// its render geometry.
fn water_tag(rules: WaterRules, level: &Level, bsp: &LoadedBsp, tags: &Tags) -> Option<(TagSkim, &'static str)> {
    let of_lightmap = match (rules.listed, bsp.geometry.source) {
        (ListedParts::Flagged, _) | (ListedParts::Started, GeometrySource::Structure) => false,
        (ListedParts::Started, GeometrySource::LightmapCopy | GeometrySource::PerVertexSet) => true,
    };
    if of_lightmap {
        let Some((key, _, _)) = lightmap_for_bsp(tags, &level.scenario, &bsp.structure, bsp.index) else {
            tags.note(format!("water of BSP {}: its meshes are the lightmap's, which was not found again", bsp.index));
            return None;
        };
        return Some((tags.noted(tags.skim(&key))?, "imported geometry"));
    }
    let reference = level.scenario.bsps.get(usize::from(bsp.index))?.structure.as_ref()?;
    Some((tags.noted(tags.skim(reference))?, "render geometry"))
}

fn read_bsp(rules: WaterRules, level: &Level, bsp: &LoadedBsp, tags: &Tags, out: &mut Vec<WaterPart>) {
    if !has_water(rules, &bsp.structure, &bsp.geometry) {
        return;
    }
    let Some((tag, name)) = water_tag(rules, level, bsp, tags) else { return };
    read_parts(rules, bsp.index, &bsp.structure, &bsp.geometry, tags, (tag.root(), name), out);
}

fn read_parts(
    rules: WaterRules,
    index: BspIndex,
    structure: &StructureBspModel,
    drawn_geometry: &LevelGeometry,
    tags: &Tags,
    (root, name): (TagStruct<'_>, &str),
    out: &mut Vec<WaterPart>,
) {
    let geometry = root.field(name).and_then(|field| field.as_struct());
    let blocks = geometry.and_then(|geometry| Some((block(&geometry, "meshes")?, block(&geometry, "per mesh temporary")?)));
    let Some((meshes, raw_meshes)) = blocks else {
        tags.note(format!("water of BSP {index}: the tag has no raw {name}"));
        return;
    };
    let mut flagged_by_mesh: BTreeMap<u16, Vec<u16>> = BTreeMap::new();
    if rules.listed == ListedParts::Flagged {
        for water in &structure.water {
            flagged_by_mesh.entry(water.mesh).or_default().push(water.part);
        }
    }
    let mut water_materials = BTreeMap::new();
    for mesh_index in 0..meshes.len().min(usize::from(u16::MAX) + 1) {
        let number = mesh_index as u16;
        let flagged = flagged_by_mesh.remove(&number);
        if rules.listed == ListedParts::Flagged && flagged.is_none() {
            continue;
        }
        let Some(mesh) = drawn_geometry.mesh(mesh_index) else { continue };
        let at = format!("water of BSP {index}, mesh {number}");
        let starts = meshes.element(mesh_index).map(|element| words(tags, block(&element, "water indices start"))).unwrap_or_default();
        let mut listed = flagged.unwrap_or_else(|| started_parts(mesh, &starts, tags, &at));
        listed.sort_unstable();
        listed.dedup();
        if listed.is_empty() {
            continue;
        }
        let cluster = match drawn_geometry.owners.get(mesh_index) {
            Some(&MeshOwner::Cluster(cluster)) if cluster != u16::MAX => Some(cluster),
            Some(MeshOwner::Cluster(_) | MeshOwner::InstanceDefinition(_)) | None => None,
        };
        if rules.clusters_only && cluster.is_none() {
            tags.note(format!("{at}: no cluster owns it"));
            continue;
        }
        let Some(raw) = raw_meshes.element(mesh_index) else {
            tags.note(format!("{at}: no per mesh temporary"));
            continue;
        };
        if rules.narrow_indices_only && block(&raw, "raw indices").is_none_or(|indices| indices.is_empty()) {
            tags.note(format!("{at}: no 16-bit raw indices, which tool builds no water for"));
            continue;
        }
        let water = MeshWater::read(rules, &raw, tags);
        if water.indices.is_empty() || water.vertices.is_empty() {
            tags.note(format!("{at}: no raw water data"));
            continue;
        }
        for part in listed {
            let Some((piece, drawn)) = drawn_part(mesh, part) else {
                tags.note(format!("{at}, part {part}: not in the drawn mesh"));
                continue;
            };
            let Some(&start) = starts.get(usize::from(part)) else {
                tags.note(format!("{at}, part {part}: no water indices start"));
                continue;
            };
            if rules.material_decides {
                let is_water = *water_materials.entry(drawn.material_index).or_insert_with(|| {
                    structure.materials.get(usize::from(drawn.material_index)).is_some_and(|material| halo4_material_is_water(tags, material))
                });
                if !is_water {
                    continue;
                }
            }
            let (triangles, missing) = water.triangles(rules, piece, drawn, start);
            if missing > 0 {
                match rules.missing {
                    MissingCorner::LeavesPartOut => {
                        tags.note(format!("{at}, part {part}: {missing} corners out of range, the part is left out"));
                        continue;
                    }
                    MissingCorner::ZeroHalf | MissingCorner::ZeroCorner => tags.note(format!("{at}, part {part}: {missing} look-ups out of range, left zero")),
                }
            }
            if triangles.is_empty() {
                continue;
            }
            out.push(WaterPart {
                bsp: index,
                mesh: number,
                part,
                cluster,
                instance: None,
                material: drawn.material_index,
                per_vertex_light: drawn.flags.per_vertex_lightmap_part,
                bounds: bounds_of(&triangles),
                triangles: triangles.into(),
            });
        }
    }
}

/// The games that use water starts number them from the first part.
fn started_parts(mesh: &GeometryMesh, starts: &[u32], tags: &Tags, at: &str) -> Vec<u16> {
    let flagged: Vec<u16> = flagged_parts(mesh).collect();
    let started: Vec<u16> = (0..starts.len().min(usize::from(u16::MAX) + 1)).map(|index| index as u16).collect();
    if flagged != started {
        tags.note(format!("{at}: the parts flagged as water are {flagged:?}, the first {} have a water indices start", started.len()));
    }
    started
}

/// `raw water data[0]` of one mesh, and the raw vertices' value that the drawn
/// mesh does not keep.
struct MeshWater {
    indices: Vec<u32>,
    vertices: Vec<RawWaterVertex>,
    /// By mesh vertex: [`WaterRules::raw`].
    raw: Vec<[f32; 3]>,
}

/// One element of `raw water vertices`.
#[derive(Clone, Copy, Default)]
struct RawWaterVertex {
    base_texcoord: [f32; 3],
    local_info: [f32; 3],
}

struct WordFields;
impl Reads for WordFields {
    const FIELDS: &'static [Want] = &[Want::new("word")];
}

struct RawWaterVertexFields;
impl Reads for RawWaterVertexFields {
    const FIELDS: &'static [Want] = &[Want::new("base texcoord"), Want::new("local info")];
}

struct RawVertexFields;
impl Reads for RawVertexFields {
    const FIELDS: &'static [Want] = &[Want::new("binormal"), Want::new("vertex color")];
}

impl MeshWater {
    /// Empty lists where the tag has no `raw water data`.
    fn read(rules: WaterRules, raw: &TagStruct<'_>, tags: &Tags) -> Self {
        let Some(water) = block(raw, "raw water data").and_then(|data| data.element(0)) else {
            return Self { indices: Vec::new(), vertices: Vec::new(), raw: Vec::new() };
        };
        let vertices = block(&water, "raw water vertices").and_then(|rows| {
            with_columns::<RawWaterVertexFields, 2, _>(tags, &rows, |[base, local]| {
                (0..rows.len())
                    .map(|row| RawWaterVertex {
                        // Two floats from Reach on, which have no `local info`.
                        base_texcoord: match (&base, &local) {
                            (Some(base), Some(_)) => base.reals::<3>(row),
                            (Some(base), None) => {
                                let [u, v] = base.reals::<2>(row);
                                [u, v, 0.0]
                            }
                            (None, _) => [0.0; 3],
                        },
                        local_info: local.as_ref().map_or([0.0; 3], |local| local.reals::<3>(row)),
                    })
                    .collect()
            })
        });
        Self { indices: words(tags, block(&water, "raw water indices")), vertices: vertices.unwrap_or_default(), raw: raw_values(rules, raw, tags) }
    }

    /// The part's triangles, and how many look-ups led nowhere.
    fn triangles(&self, rules: WaterRules, piece: &GeometryPiece, part: &RenderMeshPart, start: u32) -> (Vec<[WaterCorner; 3]>, usize) {
        let view = piece.view();
        let mut missing = 0;
        // No more than the mesh has: a broken count must not ask for memory.
        let count = part.index_count.min(piece.indices.count);
        let triangles = (0..count / 3)
            .map(|triangle| {
                std::array::from_fn(|k| {
                    let at = 3 * triangle + k as u32;
                    let vertex = part.index_start.checked_add(at).and_then(|at| piece.indices.get(at)).filter(|&vertex| vertex < view.vertex_count());
                    let water = (start as usize).checked_add(at as usize).and_then(|at| self.indices.get(at)).and_then(|&row| self.vertices.get(row as usize));
                    let (vertex, water) = match (rules.missing, vertex, water) {
                        (_, Some(vertex), Some(water)) => (Some(vertex), Some(water)),
                        (MissingCorner::ZeroHalf, vertex, water) => {
                            missing += usize::from(vertex.is_none()) + usize::from(water.is_none());
                            (vertex, water)
                        }
                        (MissingCorner::LeavesPartOut | MissingCorner::ZeroCorner, _, _) => {
                            missing += 1;
                            (None, None)
                        }
                    };
                    let mut corner = vertex.map(|vertex| self.mesh_corner(rules, view, vertex)).unwrap_or_default();
                    if let Some(water) = water {
                        corner.base_texcoord = water.base_texcoord;
                        corner.local_info = water.local_info;
                    }
                    corner
                })
            })
            .collect();
        (triangles, missing)
    }

    fn mesh_corner(&self, rules: WaterRules, view: RenderMeshView<'_>, vertex: u32) -> WaterCorner {
        let raw = self.raw.get(vertex as usize).copied().unwrap_or_default();
        let (binormal, water_scale) = match rules.raw {
            RawVertexValue::None => (view.binormal(vertex), 0.0),
            RawVertexValue::Binormal => (raw, 0.0),
            RawVertexValue::Color => (view.binormal(vertex), raw[0]),
        };
        WaterCorner {
            position: view.position(vertex),
            texcoord: view.texcoord(vertex),
            normal: view.normal(vertex),
            tangent: view.tangent(vertex),
            binormal,
            lightmap_texcoord: view.lightmap_texcoord(vertex),
            water_scale,
            vertex_index: vertex,
            ..WaterCorner::default()
        }
    }
}

/// [`WaterRules::raw`] of every raw vertex of the mesh. A binormal is repaired
/// as the game's load repairs the raw vertices before it reads them.
fn raw_values(rules: WaterRules, raw: &TagStruct<'_>, tags: &Tags) -> Vec<[f32; 3]> {
    if rules.raw == RawVertexValue::None {
        return Vec::new();
    }
    let Some(rows) = block(raw, "raw vertices") else { return Vec::new() };
    let repair = VertexRepair::of(GameId::HaloReach);
    with_columns::<RawVertexFields, 2, _>(tags, &rows, |[binormal, color]| {
        let column = match rules.raw {
            RawVertexValue::None => None,
            RawVertexValue::Binormal => binormal,
            RawVertexValue::Color => color,
        };
        let Some(column) = column else { return Vec::new() };
        (0..rows.len())
            .map(|row| {
                let value = column.reals::<3>(row);
                match (rules.raw, &repair) {
                    (RawVertexValue::Binormal, Some(repair)) => {
                        let mut vertex = VertexIn { binormal: value, ..VertexIn::default() };
                        repair.apply(&mut vertex);
                        vertex.binormal
                    }
                    (RawVertexValue::Binormal, None) | (RawVertexValue::None | RawVertexValue::Color, _) => value,
                }
            })
            .collect()
    })
    .unwrap_or_default()
}

fn block<'a>(holder: &TagStruct<'a>, name: &str) -> Option<TagBlock<'a>> {
    holder.field(name).and_then(|field| field.as_block())
}

/// The rows of an `indices_word_block`, unsigned.
fn words(tags: &Tags, rows: Option<TagBlock<'_>>) -> Vec<u32> {
    let Some(rows) = rows else { return Vec::new() };
    with_columns::<WordFields, 1, _>(tags, &rows, |[word]| {
        let Some(word) = word else { return Vec::new() };
        (0..rows.len()).map(|row| u32::from(word.int(row) as u16)).collect()
    })
    .unwrap_or_default()
}

/// Hands `read` a column for each of `R`'s fields over all rows of `rows`,
/// whose bytes are fetched first when the skim passed them over. `None`: they
/// could not be read, which is noted.
fn with_columns<R: Reads, const N: usize, T>(tags: &Tags, rows: &TagBlock<'_>, read: impl FnOnce([Option<Column<'_>>; N]) -> T) -> Option<T> {
    let plan = rows.plan::<R>();
    if rows.is_read() {
        return Some(read(std::array::from_fn(|field| rows.column(&plan, field))));
    }
    let bytes = tags.noted(tags.read_data(&rows.data_at()?))?;
    Some(read(std::array::from_fn(|field| rows.column_over(&plan, field, &bytes))))
}

fn bounds_of(triangles: &[[WaterCorner; 3]]) -> [[f32; 3]; 2] {
    triangles.iter().flatten().fold([[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]], |[low, high], corner| {
        [std::array::from_fn(|axis| low[axis].min(corner.position[axis])), std::array::from_fn(|axis| high[axis].max(corner.position[axis]))]
    })
}

// ------------------------------------------------------------------ records

/// One element a triangle, for a stream that steps by instance.
#[derive(Clone, Debug)]
pub struct WaterRecords {
    pub data: GeometryBuffer,
    pub table: &'static VertexTable,
    pub triangles: u32,
}

pub(super) const fn element(semantic: &'static str, format: VertexFormat, offset: u32) -> VertexElement {
    VertexElement { semantic, format, offset }
}

/// The water vertex of Halo 3 and ODST under `PC_WATER_TESSELLATION`
/// (`water_fx`) without its barycentric weights.
static HALO3_RECORD: VertexTable = VertexTable {
    stride: 228,
    elements: &[
        element("POSITION0", VertexFormat::Float32x4, 0),
        element("POSITION1", VertexFormat::Float32x4, 16),
        element("POSITION2", VertexFormat::Float32x4, 32),
        element("POSITION3", VertexFormat::Float32x4, 48),
        element("POSITION4", VertexFormat::Float32x4, 64),
        element("POSITION5", VertexFormat::Float32x4, 80),
        element("POSITION6", VertexFormat::Float32x4, 96),
        element("POSITION7", VertexFormat::Float32x4, 112),
        element("TEXCOORD0", VertexFormat::Float32x4, 128),
        element("TEXCOORD1", VertexFormat::Float32x3, 144),
        element("NORMAL0", VertexFormat::Float32x4, 156),
        element("NORMAL1", VertexFormat::Float32x4, 172),
        element("NORMAL2", VertexFormat::Float32x4, 188),
        element("NORMAL3", VertexFormat::Float32x4, 204),
        element("NORMAL4", VertexFormat::Float32x2, 220),
    ],
};

/// Halo 3 and ODST, 228 bytes a triangle, the game's streams 0 and 2 behind
/// each other: for each corner position, texcoord, tangent, binormal and
/// lightmap texcoord (39 floats), then for each corner `local info` and
/// `base texcoord` (18 floats).
pub fn water_records_halo3(part: &WaterPart) -> WaterRecords {
    records(part, &HALO3_RECORD, |triangle, out| {
        for corner in triangle {
            push_mesh_corner(out, corner);
        }
        for corner in triangle {
            push_floats(out, &corner.local_info);
            push_floats(out, &corner.base_texcoord);
        }
    })
}

/// `write`'s bytes for every triangle, `table.stride` each.
pub(super) fn records(part: &WaterPart, table: &'static VertexTable, write: impl Fn(&[WaterCorner; 3], &mut Vec<u8>)) -> WaterRecords {
    batch_records(&part.triangles, table, write)
}

pub(super) fn batch_records(triangles: &[[WaterCorner; 3]], table: &'static VertexTable, write: impl Fn(&[WaterCorner; 3], &mut Vec<u8>)) -> WaterRecords {
    let mut bytes = Vec::with_capacity(triangles.len() * table.stride as usize);
    for triangle in triangles {
        write(triangle, &mut bytes);
    }
    WaterRecords { data: GeometryBuffer::new(bytes), table, triangles: triangles.len() as u32 }
}

/// The 13 floats that open a corner in the records of Halo 3, ODST and Reach.
pub(super) fn push_mesh_corner(out: &mut Vec<u8>, corner: &WaterCorner) {
    push_floats(out, &corner.position);
    push_floats(out, &corner.texcoord);
    push_floats(out, &corner.tangent);
    push_floats(out, &corner.binormal);
    push_floats(out, &corner.lightmap_texcoord);
}

pub(super) fn push_floats(out: &mut Vec<u8>, values: &[f32]) {
    out.extend(values.iter().flat_map(|value| value.to_le_bytes()));
}

// ---------------------------------------------------------------- the patch

/// The tessellated triangle every record is drawn with: barycentric corners,
/// one mesh a level.
#[derive(Clone, Debug)]
pub struct WaterPatchMesh {
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// Vertices of the games' own patch, `water_patch(15)`.
pub const PATCH_VERTICES: u32 = 136;

/// The barycentric weights of corners 1, 2 and 3: the shaders give corner 1
/// `z`, corner 2 `y` and corner 3 `x`.
pub const CORNER_BC: [[f32; 3]; 3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];

/// The patch's own stream in Halo 3 and ODST, 12 bytes a vertex. Reach's water
/// shaders read the same bytes as [`REACH_WATER_PATCH_TABLE`].
pub static WATER_PATCH_TABLE: VertexTable = VertexTable { stride: 12, elements: &[element("TEXCOORD2", VertexFormat::Float32x3, 0)] };

/// Reach's `TEXCOORD2` is the end of the triangle record, so its weights are
/// `TEXCOORD3`.
pub static REACH_WATER_PATCH_TABLE: VertexTable = VertexTable { stride: 12, elements: &[element("TEXCOORD3", VertexFormat::Float32x3, 0)] };

/// A triangle cut into `segments` rows (`c_water_renderer::initialize`, Halo 3
/// 0x180281034; Reach 0x14080F725 draws the same 15 rows and 675 indices).
/// Row `i` has the vertices `(1 - i/n, i/n - v/n, v/n)`, `v` 0 to `i`. Every
/// triangle keeps the winding of the triangle it is laid on. One segment or
/// none is the plain triangle.
pub fn water_patch(segments: u32) -> WaterPatchMesh {
    if segments <= 1 {
        return WaterPatchMesh { vertices: CORNER_BC.to_vec(), indices: vec![0, 1, 2] };
    }
    let rows = segments as f32;
    let vertices = (0..=segments)
        .flat_map(|i| {
            (0..=i).map(move |v| {
                let (x, y) = (i as f32 / rows, v as f32 / rows);
                [1.0 - x, x - y, y]
            })
        })
        .collect();
    let mut indices = Vec::with_capacity(3 * (segments * segments) as usize);
    for row in 0..segments {
        // The first vertex of this row and of the next.
        let above = row * (row + 1) / 2;
        let below = above + row + 1;
        indices.extend([above, below + 1, below]);
        for t in 0..row {
            indices.extend([above + t, above + t + 1, below + t + 1, above + t + 1, below + t + 2, below + t + 1]);
        }
    }
    WaterPatchMesh { vertices, indices }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// A corner whose every float is its own number, from `first` on.
    pub(in crate::geometry) fn numbered_corner(first: f32) -> WaterCorner {
        let mut next = first;
        let mut number = || {
            next += 1.0;
            next - 1.0
        };
        WaterCorner {
            position: std::array::from_fn(|_| number()),
            texcoord: std::array::from_fn(|_| number()),
            normal: std::array::from_fn(|_| number()),
            tangent: std::array::from_fn(|_| number()),
            binormal: std::array::from_fn(|_| number()),
            lightmap_texcoord: std::array::from_fn(|_| number()),
            base_texcoord: std::array::from_fn(|_| number()),
            local_info: std::array::from_fn(|_| number()),
            water_scale: number(),
            vertex_index: first as u32 + 23,
        }
    }

    /// One part of one triangle: corners numbered from 0, 100 and 200 on.
    pub(in crate::geometry) fn numbered_part() -> WaterPart {
        let triangles = vec![[numbered_corner(0.0), numbered_corner(100.0), numbered_corner(200.0)]];
        WaterPart { bsp: 0, mesh: 0, part: 0, cluster: Some(0), instance: None, material: 0, per_vertex_light: false, bounds: bounds_of(&triangles), triangles: triangles.into() }
    }

    pub(in crate::geometry) fn floats(buffer: &GeometryBuffer) -> Vec<f32> {
        buffer.bytes().as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect()
    }

    /// Every table names its bytes without a gap: a wrong offset draws water
    /// as noise.
    pub(in crate::geometry) fn assert_covers(table: &VertexTable) {
        let end = table.elements.iter().fold(0, |at, element| {
            assert_eq!(element.offset, at, "{}", element.semantic);
            at + element.format.size()
        });
        assert_eq!(end, table.stride);
    }

    #[test]
    fn the_halo_3_record_holds_the_corners_then_their_water() {
        let records = water_records_halo3(&numbered_part());
        assert_eq!((records.triangles, records.data.bytes().len()), (1, 228));
        assert_covers(records.table);
        let floats = floats(&records.data);
        // Position, texcoord, tangent, binormal, lightmap texcoord; the
        // normal (5 to 7) is not in it.
        assert_eq!(floats[13..26], [100.0, 101.0, 102.0, 103.0, 104.0, 108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0, 115.0]);
        // Corner 2's `local info`, then its `base texcoord`.
        assert_eq!(floats[45..51], [119.0, 120.0, 121.0, 116.0, 117.0, 118.0]);
    }

    /// Laid on a triangle as the shaders blend it, every small triangle turns
    /// as the triangle does: the cull must not tell them apart. The control:
    /// two corners swapped turns all of them over.
    #[test]
    fn the_patch_keeps_the_winding_of_its_triangle() {
        let patch = water_patch(15);
        assert_eq!((patch.vertices.len(), patch.indices.len()), (PATCH_VERTICES as usize, 675));
        assert!(patch.vertices.iter().all(|weights| (weights.iter().sum::<f32>() - 1.0).abs() < 1e-5));
        let area = |corners: [[f32; 2]; 3], mesh: &WaterPatchMesh| -> Vec<f32> {
            let at = |index: u32| -> [f32; 2] {
                let w = mesh.vertices[index as usize];
                std::array::from_fn(|axis| corners[0][axis] * w[2] + corners[1][axis] * w[1] + corners[2][axis] * w[0])
            };
            mesh.indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|triangle| {
                    let [a, b, c] = triangle.map(at);
                    0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                })
                .collect()
        };
        let corners = [[0.0, 0.0], [4.0, 0.0], [0.0, 3.0]];
        for mesh in [&patch, &water_patch(1), &water_patch(2)] {
            let areas = area(corners, mesh);
            assert!(areas.iter().all(|&area| area > 0.0));
            assert!((areas.iter().sum::<f32>() - 6.0).abs() < 1e-3, "the patch covers its triangle once");
        }
        assert!(area([corners[1], corners[0], corners[2]], &patch).iter().all(|&area| area < 0.0));
    }

    #[test]
    fn waves_reach_twice_the_largest_scale() {
        let mut part = numbered_part();
        // `local_info.x` of the third corner is 219.
        assert_eq!(displacement_reach(&part), 438.0);
        part.triangles = Vec::new().into();
        assert_eq!(displacement_reach(&part), 0.0);
    }
}
