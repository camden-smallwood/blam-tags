//! [`RenderGeometry`] and [`H2Prt`] as runtime forms of their tags, and which
//! of a model's meshes an object shows.

use std::sync::Arc;

use blam_tags::game::{Game, GameId};
use blam_tags::render_geometry::{
    GeometryMesh, GeometryMeshes, GeometryParams, GeometryPiece, IndexRange, LevelVertexLayout, MeshReader, RenderGeometry, build_render_geometry,
    gen3_mesh_reader,
};
use blam_tags::render_model::{RenderMeshPart, SortingPosition};
use blam_tags::{Column, Reads, TagDataAt, TagLoadError, TagStruct};

use crate::geometry::geometry_definitions::undrawn;
use crate::geometry::geometry_definitions_halo1::model_mesh_reader_halo1;
use crate::geometry::geometry_definitions_halo2::{
    H2Prt, lightmap_mesh_reader_halo2, model_mesh_reader_halo2, structure_mesh_reader_halo2, transfer_mesh_reader_halo2,
};
use crate::objects::object_definitions::ObjectModel;
use crate::structures::structures_halo1::Halo1DrawnBsp;
use crate::tag_files::Tags;
use crate::tag_files::runtime_tag::{BuildContext, Keep, RuntimeTag, layer};

/// The error of a form whose tag holds nothing it could be made of.
pub(crate) fn not_usable(cx: &BuildContext<'_>, why: impl Into<Arc<str>>) -> TagLoadError {
    let key = cx.key();
    let name = key.name.as_str();
    let file = match cx.group_name(key.group) {
        Some(extension) => format!("{name}.{extension}"),
        None => name.to_owned(),
    };
    TagLoadError::NotUsable { file, why: why.into() }
}

/// The game whose rules read this form's tag. A file opened by itself is of no
/// kit: a classic tag shows its game, and any later one is read as Halo 3's.
pub(crate) fn game_of(cx: &BuildContext<'_>) -> Result<GameId, TagLoadError> {
    if let Some(game) = cx.game() {
        return Ok(game);
    }
    let tag = cx.own_raw()?;
    Ok(match Game::of(&tag) {
        Game::Halo1 => GameId::HaloCe,
        Game::Halo2 => GameId::Halo2,
        Game::Halo3 => GameId::Halo3,
    })
}

/// The fields that `R` wants, of every row of one block. A field the rows do
/// not have reads as zeros, as a missing block has no rows.
pub(crate) struct Rows<'a, const N: usize> {
    columns: [Option<Column<'a>>; N],
    len: usize,
}

impl<'a, const N: usize> Rows<'a, N> {
    pub(crate) fn of<R: Reads>(owner: &TagStruct<'a>, path: &str) -> Self {
        let Some(block) = owner.field_path(path).and_then(|field| field.as_block()) else {
            return Self { columns: [None; N], len: 0 };
        };
        let plan = block.plan::<R>();
        Self { columns: std::array::from_fn(|field| block.column(&plan, field)), len: block.len() }
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// `missing`: for a field the rows do not have.
    pub(crate) fn int_or(&self, field: usize, row: usize, missing: i64) -> i64 {
        self.columns[field].map_or(missing, |column| column.int(row))
    }

    pub(crate) fn real(&self, field: usize, row: usize) -> f32 {
        self.columns[field].map_or(0.0, |column| column.real(row))
    }

    pub(crate) fn reals<const M: usize>(&self, field: usize, row: usize) -> [f32; M] {
        self.columns[field].map_or([0.0; M], |column| column.reals(row))
    }
}

const STRUCTURE: u32 = u32::from_be_bytes(*b"sbsp");
const HALO2_LIGHTMAP: u32 = u32::from_be_bytes(*b"ltmp");
const LIGHTMAP_BSP: u32 = u32::from_be_bytes(*b"Lbsp");

impl RuntimeTag for RenderGeometry {
    type Params = GeometryParams;
    const LAYER: u8 = layer::GEOMETRY;
    const KEEP: Keep = Keep::WhileHeld;

    fn build(cx: &BuildContext<'_>, params: &GeometryParams) -> Result<Self, TagLoadError> {
        let group = cx.key().group;
        match game_of(cx)? {
            GameId::HaloCe => {
                if group == STRUCTURE {
                    let drawn = cx.runtime::<Halo1DrawnBsp>(cx.file_name(), &())?;
                    if drawn.geometry.meshes.iter().all(|mesh| mesh.pieces.is_empty()) {
                        return Err(nothing_drawn(cx));
                    }
                    Ok(select_halo1_meshes(&drawn.geometry, &params.meshes))
                } else {
                    let tag = cx.own_raw()?;
                    convert(cx, &*model_mesh_reader_halo1(&tag.root()), params)
                }
            }
            GameId::Halo2 => {
                let tag = cx.own_raw()?;
                let root = tag.root();
                match group {
                    STRUCTURE => convert(cx, &*structure_mesh_reader_halo2(&root), params),
                    HALO2_LIGHTMAP => convert(cx, &*lightmap_mesh_reader_halo2(&root), params),
                    _ => {
                        let mut geometry = convert(cx, &*model_mesh_reader_halo2(&root), params)?;
                        if let Some(transfer) = transfer_mesh_reader_halo2(&root) {
                            add_transfer(cx, &mut geometry, &*transfer, params)?;
                        }
                        Ok(geometry)
                    }
                }
            }
            game @ (GameId::Halo3
            | GameId::Halo3Odst
            | GameId::HaloReach
            | GameId::Halo4
            | GameId::Halo2Amp
            | GameId::CampaignEvolved
            | GameId::Halo5) => {
                // The rows of vertices and indices are asked for one mesh at a
                // time: a level's are never in memory all together.
                let tag = cx.own_skim()?;
                let tags: &Tags = cx;
                let payload = |at: &TagDataAt| tags.read_data(at);
                let geometry = if group == LIGHTMAP_BSP { "imported geometry" } else { "render geometry" };
                match gen3_mesh_reader(tag.root(), geometry, game, params, &payload) {
                    Some(reader) => convert(cx, &*reader, params),
                    None => Err(nothing_drawn(cx)),
                }
            }
        }
    }

    fn heap_bytes(&self) -> usize {
        RenderGeometry::heap_bytes(self)
    }

    /// By content, bytes first. A model whose materials or markers changed
    /// keeps its geometry, and with it the buffers' ids and the GPU's copies.
    fn same(&self, old: &Self) -> bool {
        same_geometry(self, old)
    }
}

fn nothing_drawn(cx: &BuildContext<'_>) -> TagLoadError {
    not_usable(cx, "it has no drawn geometry")
}

fn select_halo1_meshes(geometry: &RenderGeometry, wanted: &GeometryMeshes) -> RenderGeometry {
    let GeometryMeshes::Of(wanted) = wanted else { return geometry.clone() };
    // Keep tag mesh numbers, but don't clone the part/stream tables of
    // unrequested meshes just to replace them with empty slots.
    let meshes = geometry.meshes.iter().enumerate().map(|(index, mesh)| {
        if u16::try_from(index).is_ok_and(|index| wanted.binary_search(&index).is_ok()) {
            mesh.clone()
        } else {
            undrawn()
        }
    }).collect();
    RenderGeometry { meshes }
}

fn convert(cx: &BuildContext<'_>, reader: &dyn MeshReader, params: &GeometryParams) -> Result<RenderGeometry, TagLoadError> {
    // An object may show no mesh of a model that has some.
    if (0..reader.mesh_count()).all(|mesh| reader.plan(mesh).is_none()) {
        return Err(nothing_drawn(cx));
    }
    build_render_geometry(reader, params, conversion_threads(cx, reader, params), &|note| cx.note(note))
}

pub(crate) fn conversion_threads(cx: &BuildContext<'_>, reader: &dyn MeshReader, params: &GeometryParams) -> usize {
    let threads = cx.threads();
    if threads > 1 && conversion_is_large(reader, &params.meshes) { threads } else { 1 }
}

fn conversion_is_large(reader: &dyn MeshReader, meshes: &GeometryMeshes) -> bool {
    /// Fewer vertices than this are converted before a thread has started.
    const WORTH_THREADS: u64 = 1 << 20;
    let mut remaining = WORTH_THREADS;
    // Planning can allocate draw metadata. Once we know a conversion warrants
    // threads, let the builder plan the remaining meshes itself.
    let enough = |mesh| {
        if let Some(plan) = reader.plan(mesh) {
            remaining = remaining.saturating_sub(u64::from(plan.vertices) * u64::from(plan.layout.stride()));
        }
        remaining == 0
    };
    match meshes {
        GeometryMeshes::All => (0..reader.mesh_count()).any(enough),
        GeometryMeshes::Of(meshes) => meshes.iter().copied().map(usize::from).any(enough),
    }
}

/// Puts the stream that `reader` makes of a Halo 2 model's transfer data
/// beside the vertices it belongs to.
///
/// It has a row for each vertex of the tag. A mesh that was split for its
/// nodes has them in another order and goes without. No kit model is split: a
/// section with transfer data has 20 nodes at most.
fn add_transfer(cx: &BuildContext<'_>, geometry: &mut RenderGeometry, reader: &dyn MeshReader, params: &GeometryParams) -> Result<(), TagLoadError> {
    let tags: &Tags = cx;
    let params = GeometryParams { meshes: params.meshes.clone(), ..GeometryParams::level() };
    let transfer = build_render_geometry(reader, &params, 1, &|note| tags.note(note))?;
    for (number, (mesh, transfer)) in geometry.meshes.iter_mut().zip(&transfer.meshes).enumerate() {
        let [source] = &*transfer.pieces else { continue };
        match &mut *mesh.pieces {
            [piece] if piece.vertex_count == source.vertex_count => {
                piece.streams = piece.streams.iter().chain(&source.streams).cloned().collect();
            }
            _ => tags.note(format!("mesh {number}: split for its nodes, so it is drawn without its transfer data")),
        }
    }
    Ok(())
}

pub(crate) fn same_geometry(geometry: &RenderGeometry, old: &RenderGeometry) -> bool {
    geometry.meshes.len() == old.meshes.len() && geometry.meshes.iter().zip(&old.meshes).all(|(mesh, old)| same_mesh(mesh, old))
}

fn same_mesh(mesh: &GeometryMesh, old: &GeometryMesh) -> bool {
    let GeometryMesh { vertex_type, lighting, flags, rigid_node, bounds, pieces } = mesh;
    *vertex_type == old.vertex_type
        && *lighting == old.lighting
        && *flags == old.flags
        && *rigid_node == old.rigid_node
        && *bounds == old.bounds
        && pieces.len() == old.pieces.len()
        && pieces.iter().zip(&old.pieces).all(|(piece, old)| same_piece(piece, old))
}

fn same_piece(piece: &GeometryPiece, old: &GeometryPiece) -> bool {
    piece.layout == old.layout
        && piece.vertex_count == old.vertex_count
        && piece.vertices.bytes() == old.vertices.bytes()
        && same_indices(&piece.indices, &old.indices)
        && piece.streams.len() == old.streams.len()
        && piece.streams.iter().zip(&old.streams).all(|((kind, range), (old_kind, old))| kind == old_kind && range.bytes() == old.bytes())
        && piece.parts.len() == old.parts.len()
        && piece.parts.iter().zip(&old.parts).all(|(part, old)| same_part(part, old))
        && piece.part_numbers == old.part_numbers
        && piece.subparts == old.subparts
        && piece.subpart_lights == old.subpart_lights
        && piece.nodes == old.nodes
        && same_exact_values(piece, old)
}

fn same_indices(indices: &IndexRange, old: &IndexRange) -> bool {
    indices.format == old.format && indices.count == old.count && indices.iter().eq(old.iter())
}

fn same_part(part: &RenderMeshPart, old: &RenderMeshPart) -> bool {
    let RenderMeshPart { material_index, index_start, index_count, part_type, sort_position, flags } = part;
    let same_place = match (sort_position, &old.sort_position) {
        (Some(place), Some(old)) => {
            let SortingPosition { plane, position, radius, node_indices, node_weights } = place;
            *plane == old.plane
                && *position == old.position
                && *radius == old.radius
                && *node_indices == old.node_indices
                && *node_weights == old.node_weights
        }
        (None, None) => true,
        (Some(_), None) | (None, Some(_)) => false,
    };
    *material_index == old.material_index
        && *index_start == old.index_start
        && *index_count == old.index_count
        && *part_type == old.part_type
        && *flags == old.flags
        && same_place
}

/// Whether the tag's values are the same too where a level's layout rounds
/// them: light samples read those, not the bytes.
fn same_exact_values(piece: &GeometryPiece, old: &GeometryPiece) -> bool {
    match piece.layout {
        LevelVertexLayout::ReachWorld | LevelVertexLayout::Halo4World => {
            let (view, old) = (piece.view(), old.view());
            (0..piece.vertex_count).all(|vertex| {
                view.texcoord(vertex) == old.texcoord(vertex)
                    && view.lightmap_texcoord(vertex) == old.lightmap_texcoord(vertex)
                    && view.normal(vertex) == old.normal(vertex)
                    && view.tangent(vertex) == old.tangent(vertex)
            })
        }
        LevelVertexLayout::Plain
        | LevelVertexLayout::Halo1Structure
        | LevelVertexLayout::World
        | LevelVertexLayout::Skinned
        | LevelVertexLayout::ReachSkinned
        | LevelVertexLayout::Halo4Skinned => true,
    }
}

impl RuntimeTag for H2Prt {
    type Params = ();
    const LAYER: u8 = layer::GEOMETRY;
    const KEEP: Keep = Keep::WhileHeld;

    fn build(cx: &BuildContext<'_>, (): &()) -> Result<Self, TagLoadError> {
        if game_of(cx)? != GameId::Halo2 {
            return Err(not_usable(cx, "only Halo 2 has this transfer data"));
        }
        Self::read(&cx.own_raw()?.root()).ok_or_else(|| not_usable(cx, "it has no transfer data"))
    }

    fn heap_bytes(&self) -> usize {
        H2Prt::heap_bytes(self)
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

/// The meshes an object shows, for [`GeometryMeshes::Of`].
///
/// `permutations`: by region, `None` for a region that draws nothing.
/// `instances`: the chosen ones of the model's `instance placements`.
/// `levels`: a bit for each level of detail, 0 the finest.
pub fn shown_meshes(model: &ObjectModel, permutations: &[Option<u16>], instances: u128, levels: u8) -> Arc<[u16]> {
    let mesh = |section: &i16| u16::try_from(*section).ok();
    let mut shown = Vec::new();
    for (region, permutation) in model.regions.iter().zip(permutations) {
        let Some(permutation) = permutation.and_then(|number| region.permutations.get(usize::from(number))) else { continue };
        // Stored from the coarsest to the finest.
        for (level, section) in permutation.sections.iter().rev().enumerate() {
            if u32::from(levels).checked_shr(level as u32).is_some_and(|levels| levels & 1 == 1) {
                shown.extend(mesh(section));
            }
        }
    }
    if instances != 0 {
        // `instance mesh index` names the mesh right behind the last one of
        // any permutation, in all 873 models of the five kits that have it.
        let named = model.regions.iter().flat_map(|region| &region.permutations).flat_map(|permutation| &permutation.sections);
        shown.push(named.filter_map(mesh).max().map_or(0, |last| last.saturating_add(1)));
    }
    shown.sort_unstable();
    shown.dedup();
    shown.into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use blam_tags::render_geometry::{GeometryMeshFlags, MeshFault, MeshLighting, MeshPlan, MeshWriter, TexcoordRounding};
    use blam_tags::render_model::MeshVertexType;

    use crate::objects::object_definitions::{ModelPermutation, ModelRegion};

    #[test]
    fn selecting_ce_meshes_preserves_tag_numbers_and_bounds() {
        let geometry = RenderGeometry {
            meshes: (0..3).map(|index| GeometryMesh { bounds: [[0.0; 3], [index as f32; 3]], ..undrawn() }).collect(),
        };
        let selected = select_halo1_meshes(&geometry, &GeometryMeshes::Of(Arc::from([1, 4])));
        assert_eq!(selected.meshes.len(), 3);
        assert_eq!(selected.meshes[0].bounds, undrawn().bounds);
        assert_eq!(selected.meshes[1].bounds, geometry.meshes[1].bounds);
        assert_eq!(selected.meshes[2].bounds, undrawn().bounds);
    }

    #[test]
    fn estimating_threads_stops_planning_at_the_threshold() {
        #[derive(Default)]
        struct Reader(Mutex<Vec<usize>>);

        impl MeshReader for Reader {
            fn mesh_count(&self) -> usize {
                4
            }

            fn plan(&self, mesh: usize) -> Option<MeshPlan> {
                self.0.lock().unwrap().push(mesh);
                (mesh != 0).then(|| MeshPlan {
                    vertex_type: MeshVertexType::World,
                    layout: LevelVertexLayout::Plain,
                    texcoord: TexcoordRounding::None,
                    lighting: MeshLighting::Probe,
                    flags: GeometryMeshFlags::default(),
                    rigid_node: None,
                    vertices: (1 << 19) / LevelVertexLayout::Plain.stride(),
                    streams: Vec::new(),
                    parts: Vec::new(),
                    subparts: Vec::new(),
                    subpart_lights: Vec::new(),
                    node_maps: Vec::new(),
                })
            }

            fn write(&self, _: usize, _: &mut MeshWriter<'_>) -> Result<(), MeshFault> {
                unreachable!("thread estimation only asks for plans")
            }
        }

        let mut reader = Reader::default();
        assert!(conversion_is_large(&reader, &GeometryMeshes::All));
        assert_eq!(std::mem::take(reader.0.get_mut().unwrap()), [0, 1, 2]);
        assert!(!conversion_is_large(&reader, &GeometryMeshes::Of(Arc::from([0, 3]))));
        assert_eq!(*reader.0.get_mut().unwrap(), [0, 3]);
    }

    fn model(regions: &[&[&[i16]]]) -> ObjectModel {
        let permutation = |sections: &&[i16]| ModelPermutation { name: String::new(), sections: sections.to_vec() };
        let region = |permutations: &&[&[i16]]| ModelRegion { name: String::new(), permutations: permutations.iter().map(permutation).collect() };
        ObjectModel { regions: regions.iter().map(region).collect(), ..ObjectModel::default() }
    }

    #[test]
    fn an_object_shows_the_meshes_of_its_permutations_and_levels() {
        // Two regions with two levels each, coarsest first.
        let model = model(&[&[&[4, 0], &[5, 1]], &[&[-1, 2], &[5, 3]]]);
        assert_eq!(*shown_meshes(&model, &[Some(1), Some(0)], 0, 0b01), [1, 2]);
        assert_eq!(*shown_meshes(&model, &[Some(1), Some(1)], 0, 0b11), [1, 3, 5]);
        // A hidden region, a level nobody has, a permutation the region lacks.
        assert_eq!(*shown_meshes(&model, &[None, Some(1)], 0, 0b01), [3]);
        assert!(shown_meshes(&model, &[Some(0), Some(0)], 0, 0b100).is_empty());
        assert!(shown_meshes(&model, &[Some(7)], 0, 0xFF).is_empty());
    }

    #[test]
    fn chosen_instances_add_the_mesh_behind_the_permutations() {
        let model = model(&[&[&[0], &[1]], &[&[2]]]);
        assert_eq!(*shown_meshes(&model, &[Some(0), Some(0)], 1 << 7, 0xFF), [0, 2, 3]);
        assert_eq!(*shown_meshes(&model, &[Some(0), Some(0)], 0, 0xFF), [0, 2]);
    }
}
