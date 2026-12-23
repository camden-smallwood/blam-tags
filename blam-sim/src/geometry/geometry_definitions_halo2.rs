//! Halo 2's drawn meshes, as [`MeshReader`]s, and its precomputed radiance
//! transfer. No Ares counterpart.
//!
//! A section is `raw vertices` (196 bytes each in the tag), `strip indices`
//! and `parts`. The game builds its vertex buffers from the raw vertices at
//! load (`geometry_section_build_vertex_buffers` M `0x5DA530`), so a loose
//! tag holds everything as blocks (1-h2 §2.3). Structure parts are always
//! triangle **lists**: the rasterizer picks strips only for a render-visible
//! record with flag `0x200`, which structure and instance records never carry
//! (`visibility_collection_get_section_flags` M `0x57C0A0`), and every kit
//! part sets `override triangle list` besides (5-h2 §C1).
//!
//! A level's sections are numbered clusters first, then instance definitions,
//! then the structure's water sections. The lightmap tag has a copy of the
//! first two kinds in the same order.
//!
//! Of the radiance transfer a tag holds only the raw form. The game turns the
//! render model's `PRT info` into data of each vertex and constants of each
//! cluster at load: `prt_project_cluster_basis` and `prt_setup_draw`.

use std::collections::HashMap;

use blam_tags::render_geometry::{
    GeometryBuffer, GeometryMeshes, GeometryPiece, LevelVertexLayout, MeshReader, RenderGeometry, VertexIn, VertexRange, VertexStream,
    halo2_section_reader, halo2_section_reader_with_info, vertex_layout::pack_stream,
};
use blam_tags::{Reads, TagStruct, Want};

use crate::geometry::render_geometry::Rows;
use crate::render::render_globals_dx9::{DEFAULT_AMBIENT, DEFAULT_DIRECT_COLOR, DEFAULT_INDIRECT_COLOR, DEFAULT_INDIRECT_VECTOR};
use crate::render::render_lights_dx9::{DEFAULT_LIGHTS, light_direction};
use crate::structures::structures_halo2::{H2Probes, h2_probe_sample};

// ------------------------------------------------------------------- sections

/// The struct at `path` in every element of `block`. An element without one
/// stands for itself: it has no vertices, and the numbers of those behind it
/// stay what they are.
fn sections_of<'a>(
    owner: &TagStruct<'a>, block: &str, path: &str, info: &str,
) -> Vec<(TagStruct<'a>, Option<TagStruct<'a>>)> {
    owner.elements(block).into_iter()
        .map(|element| (element.descend(path).unwrap_or(element), element.descend(info)))
        .collect()
}

/// The sections of the structure BSP at `root` by mesh number: its clusters',
/// its instance definitions' and its water definitions'.
pub(crate) fn structure_sections_halo2<'a>(root: &TagStruct<'a>) -> Vec<TagStruct<'a>> {
    structure_sections_with_info(root).into_iter().map(|(section, _)| section).collect()
}

fn structure_sections_with_info<'a>(root: &TagStruct<'a>) -> Vec<(TagStruct<'a>, Option<TagStruct<'a>>)> {
    let mut sections = sections_of(root, "clusters", "cluster data[0]/section", "section info");
    sections.extend(sections_of(root, "instanced geometries definitions", "render info/render data[0]/section", "render info/section info"));
    sections.extend(root.elements("water definitions").iter().filter_map(|water| {
        Some((water.descend("section[0]/section")?, None))
    }));
    sections
}

/// The meshes of the structure BSP at `root`.
pub(crate) fn structure_mesh_reader_halo2<'a>(root: &TagStruct<'a>) -> Box<dyn MeshReader + 'a> {
    halo2_section_reader_with_info(structure_sections_with_info(root), LevelVertexLayout::World)
}

/// The copy of a structure's meshes in the lightmap at `root`, its vertices
/// split where the lightmap has a seam.
pub(crate) fn lightmap_mesh_reader_halo2<'a>(root: &TagStruct<'a>) -> Box<dyn MeshReader + 'a> {
    let mut sections = Vec::new();
    if let Some(group) = root.descend("lightmap groups[0]") {
        sections.extend(sections_of(&group, "clusters", "cache data[0]/geometry", "geometry info"));
        sections.extend(sections_of(&group, "poop definitions", "cache data[0]/geometry", "geometry info"));
    }
    halo2_section_reader_with_info(sections, LevelVertexLayout::World)
}

/// The meshes of the render model at `root`, one for each of its `sections`.
pub(crate) fn model_mesh_reader_halo2<'a>(root: &TagStruct<'a>) -> Box<dyn MeshReader + 'a> {
    halo2_section_reader(root.elements("sections"), LevelVertexLayout::Skinned)
}

// --------------------------------------------------------- radiance transfer

/// `info->m_sh_order` is asserted to be 3 in the game.
const SH_ORDER: i64 = 3;
const SH_COEFFICIENTS: usize = 9;
/// Red, green and blue coefficients, for the mean and for each PCA vector.
const CLUSTER_VECTOR: usize = SH_COEFFICIENTS * 3;
/// `pca data offset` counts floats: a cluster id and four weights a vertex.
const VERTEX_FLOATS: usize = 5;
/// The vertex stage takes exactly four PCA vectors, in one `vec4` each.
const PCA_VECTORS: usize = 4;
/// Mean, then red, green and blue weights.
const CLUSTER_REGISTERS: usize = 4;
/// The size of the vertex stage's constant array: ten clusters on each of the
/// scarab's three LODs, the most in the kit. Beside the bone palette, twice
/// this is more than a driver links.
pub const H2_PRT_REGISTERS: usize = 120;

/// What a model's `sh prt` passes draw with, beside each vertex's
/// [`VertexStream::Halo2Prt`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H2Prt {
    /// Under the default lights. The clusters count across the levels of
    /// detail, which each have a basis of their own.
    pub clusters: Vec<[f32; 4]>,
    pub light: [f32; 3],
    /// Every LOD's clusters in order, for lighting them again.
    basis: Vec<f32>,
}

impl H2Prt {
    /// Of the render model at `root`, lit by the default lights' two
    /// directions. `None` for a model without transfer data, and for one
    /// whose data does not fit what the vertex stage takes.
    pub(crate) fn read(root: &TagStruct<'_>) -> Option<Self> {
        let TransferInfo { basis, .. } = TransferInfo::read(&root.descend("PRT info[0]")?)?;
        let lights = h2_prt_lights();
        Some(Self { clusters: cluster_constants(&basis, &sh_project(&lights)), light: lights.first()?.direction, basis })
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        size_of_val(&*self.clusters) + size_of_val(&*self.basis)
    }

    /// The constants of every cluster under `lights` and an ambient color.
    pub fn clusters_lit_by(
        &self,
        lights: &[H2PrtLight],
        ambient: [f32; 3],
    ) -> Vec<[f32; 4]> {
        let mut coefficients = sh_project(lights);
        // A uniform light holds only the first band, at root(4 pi) a unit.
        let band = 2.0 * std::f32::consts::PI.sqrt();
        for (channel, ambient) in coefficients.iter_mut().zip(ambient) {
            channel[0] += ambient * band;
        }
        cluster_constants(&self.basis, &coefficients)
    }

    /// The constants of every cluster under lighting already in SH, that of a
    /// level's probes: `prt_project_cluster_basis` of the coefficients as
    /// given, nothing added.
    fn clusters_from_sh(&self, sh: &[[f32; SH_COEFFICIENTS]; 3]) -> Vec<[f32; 4]> {
        cluster_constants(&self.basis, sh)
    }
}

/// Order-3 SH lighting (red, green, blue) rotated into a model's frame:
/// the coefficients of `d ↦ L(rotation · d)`, `rotation` taking the model's
/// axes to the world's (rows of the 3×3). `prt_build_cluster_constants` (M
/// `0x6CB6E0`) rotates each probe sample by its node's inverse
/// (`sub_63BC40` on `sub_4B9050`'s inverse) before projecting the basis.
/// Each band rotates within itself, so its coefficients are solved from the
/// band's values at fixed directions (least squares over more directions
/// than the band has coefficients: exact for a rotation).
fn sh_rotate(sh: &[[f32; SH_COEFFICIENTS]; 3], rotation: [[f32; 3]; 3]) -> [[f32; SH_COEFFICIENTS]; 3] {
    const DIRECTIONS: [[f32; 3]; 12] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.6, 0.8, 0.0],
        [0.0, 0.6, 0.8],
        [0.8, 0.0, 0.6],
        [0.48, 0.6, 0.64],
        [-0.48, 0.6, 0.64],
        [0.48, -0.6, 0.64],
        [0.64, 0.48, -0.6],
        [-0.6, -0.64, 0.48],
        [0.36, -0.48, -0.8],
    ];
    let turn = |d: [f32; 3]| -> [f32; 3] { std::array::from_fn(|r| rotation[r][0] * d[0] + rotation[r][1] * d[1] + rotation[r][2] * d[2]) };
    let mut out = *sh;
    for band in [1..4usize, 4..9] {
        let n = band.len();
        // Normal equations: (AᵀA) x = Aᵀ b, per channel, A[k][j] = Y_j(n_k),
        // b[k] = Σ_j c_j Y_j(R n_k).
        let a: Vec<Vec<f64>> = DIRECTIONS.iter().map(|d| sh_evaluate(*d)[band.clone()].iter().map(|v| f64::from(*v)).collect()).collect();
        let turned: Vec<[f32; SH_COEFFICIENTS]> = DIRECTIONS.iter().map(|d| sh_evaluate(turn(*d))).collect();
        for (channel, coefficients) in sh.iter().enumerate() {
            let b: Vec<f64> = turned.iter().map(|y| band.clone().map(|j| f64::from(coefficients[j] * y[j])).sum()).collect();
            let mut m = vec![vec![0.0f64; n + 1]; n];
            for row in 0..n {
                for col in 0..n {
                    m[row][col] = a.iter().map(|r| r[row] * r[col]).sum();
                }
                m[row][n] = a.iter().zip(&b).map(|(r, b)| r[row] * b).sum();
            }
            // Gaussian elimination with partial pivoting.
            for col in 0..n {
                let pivot = (col..n).max_by(|&x, &y| m[x][col].abs().total_cmp(&m[y][col].abs())).unwrap_or(col);
                m.swap(col, pivot);
                let p = m[col][col];
                if p.abs() < 1e-12 {
                    continue;
                }
                for row in 0..n {
                    if row != col {
                        let f = m[row][col] / p;
                        for k in col..=n {
                            m[row][k] -= f * m[col][k];
                        }
                    }
                }
            }
            for (i, j) in band.clone().enumerate() {
                out[channel][j] = if m[i][i].abs() < 1e-12 { 0.0 } else { (m[i][n] / m[i][i]) as f32 };
            }
        }
    }
    out
}

/// One light of what stands in for a level's light probes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2PrtLight {
    pub direction: [f32; 3],
    pub color: [f32; 3],
}

/// `sh_evaluate_direction`, for order 3. A direction that is not a unit long
/// is taken as it is.
pub(crate) fn sh_evaluate(direction: [f32; 3]) -> [f32; SH_COEFFICIENTS] {
    let [x, y, z] = direction;
    let inverse_root_pi = 1.0 / std::f32::consts::PI.sqrt();
    let root_3 = 3f32.sqrt() * inverse_root_pi;
    let root_15 = 15f32.sqrt() * inverse_root_pi;
    let root_5 = 5f32.sqrt() * inverse_root_pi;
    [
        inverse_root_pi * 0.5,
        root_3 * y * -0.5,
        root_3 * z * 0.5,
        root_3 * x * -0.5,
        root_15 * y * x * 0.5,
        root_15 * y * z * -0.5,
        root_5 * (z * z * 3.0 - 1.0) * 0.25,
        root_15 * z * x * -0.5,
        root_15 * (x * x - y * y) * 0.25,
    ]
}

/// `sh_project_directional`, for order 3, summed over `lights`.
pub(crate) fn sh_project(lights: &[H2PrtLight]) -> [[f32; SH_COEFFICIENTS]; 3] {
    let mut channels = [[0.0; SH_COEFFICIENTS]; 3];
    for light in lights {
        let shape = sh_evaluate(light.direction);
        for (channel, color) in channels.iter_mut().zip(light.color) {
            for (coefficient, value) in channel.iter_mut().zip(shape) {
                *coefficient += value * color * (std::f32::consts::PI / 1.0625);
            }
        }
    }
    channels
}

fn sh_dot(basis: &[f32], light: &[f32; SH_COEFFICIENTS]) -> f32 {
    basis
        .iter()
        .zip(light)
        .map(|(basis, light)| basis * light)
        .sum()
}

/// `prt_project_cluster_basis`: a cluster's mean, then its red, green and blue
/// PCA weights, one register each.
fn cluster_constants(basis: &[f32], light: &[[f32; SH_COEFFICIENTS]; 3]) -> Vec<[f32; 4]> {
    let cluster_size = CLUSTER_VECTOR * (PCA_VECTORS + 1);
    let channel = |vector: usize, channel: usize| {
        move |cluster: &[f32]| {
            let start = vector * CLUSTER_VECTOR + channel * SH_COEFFICIENTS;
            sh_dot(&cluster[start..start + SH_COEFFICIENTS], &light[channel])
        }
    };
    let mut registers = Vec::new();
    for cluster in basis.chunks_exact(cluster_size) {
        registers.push([
            channel(0, 0)(cluster),
            channel(0, 1)(cluster),
            channel(0, 2)(cluster),
            0.0,
        ]);
        for color in 0..3 {
            registers.push(std::array::from_fn(|vector| {
                channel(vector + 1, color)(cluster)
            }));
        }
    }
    registers
}

struct ClusterBasisField;

impl Reads for ClusterBasisField {
    const FIELDS: &'static [Want] = &[Want::new("basis data")];
}

struct RawTransferField;

impl Reads for RawTransferField {
    const FIELDS: &'static [Want] = &[Want::new("raw pca data")];
}

/// Where the transfer data of one section starts.
#[derive(Clone, Copy)]
struct SectionTransfer {
    /// The first of its reals in `raw_pca_data`.
    first: usize,
    /// The first cluster of its level of detail.
    first_cluster: usize,
}

/// A render model's `PRT info`, checked.
struct TransferInfo {
    /// The clusters of every level of detail, one after the other.
    basis: Vec<f32>,
    /// By section.
    sections: HashMap<usize, SectionTransfer>,
}

impl TransferInfo {
    /// The counts and offsets are the tag's, so the sums are checked: a
    /// corrupt one makes no transfer rather than a wrapped slice.
    fn read(info: &TagStruct<'_>) -> Option<Self> {
        if info.int("SH Order") != SH_ORDER || info.int("pca vectors per cluster") != PCA_VECTORS as i64 {
            return None;
        }
        let count = |element: &TagStruct<'_>, name: &str| usize::try_from(element.int_or(name, -1)).ok();
        let cluster_count = count(info, "num of clusters")?;
        let cluster_floats = cluster_count.checked_mul(CLUSTER_VECTOR * (PCA_VECTORS + 1))?;
        let stored = Rows::<1>::of::<ClusterBasisField>(info, "cluster basis");
        let mut out = Self { basis: Vec::new(), sections: HashMap::new() };
        for (level, lod) in info.elements("lod info").iter().enumerate() {
            let offset = count(lod, "cluster offset")?;
            let end = offset.checked_add(cluster_floats).filter(|&end| end <= stored.len())?;
            out.basis.extend((offset..end).map(|row| stored.real(0, row)));
            let first_cluster = level.checked_mul(cluster_count)?;
            for section in lod.elements("section info") {
                let first = count(&section, "pca data offset")?;
                out.sections.insert(count(&section, "section index")?, SectionTransfer { first, first_cluster });
            }
        }
        let registers = out.basis.len() / (CLUSTER_VECTOR * (PCA_VECTORS + 1)) * CLUSTER_REGISTERS;
        (registers > 0 && registers <= H2_PRT_REGISTERS).then_some(out)
    }
}

struct TransferRun<'a> {
    piece: &'a mut GeometryPiece,
    source: SectionTransfer,
    len: u32,
}

/// Put transfer directly beside the model's vertices. The transfer rows are
/// in tag vertex order, so only attach them to single pieces of the same size.
pub(crate) fn add_transfer_halo2(root: &TagStruct<'_>, geometry: &mut RenderGeometry, wanted: &GeometryMeshes, mut note: impl FnMut(String)) {
    let Some(info) = root.descend("PRT info[0]") else { return };
    let Some(TransferInfo { sections, .. }) = TransferInfo::read(&info) else { return };
    let stored = Rows::of::<RawTransferField>(&info, "raw_pca_data");
    let stride = VertexStream::Halo2Prt.table().stride;
    const PAGE_BYTES: u32 = 64 * 1024 * 1024;
    let mut runs = Vec::new();
    let mut page_len = 0;

    for (number, (mesh, section)) in geometry.meshes.iter_mut().zip(root.elements("sections")).enumerate() {
        if let GeometryMeshes::Of(wanted) = wanted
            && !u16::try_from(number).is_ok_and(|number| wanted.binary_search(&number).is_ok())
        {
            continue;
        }
        let Some(&source) = sections.get(&number) else { continue };
        let Some(vertices) = section.field_path("section data[0]/section/raw vertices").and_then(|field| field.as_block()) else { continue };
        let Ok(count) = u32::try_from(vertices.len()) else { continue };
        if count == 0 {
            continue;
        }
        let piece = match &mut *mesh.pieces {
            [piece] if piece.vertex_count == count => piece,
            _ => {
                note(format!("mesh {number}: split for its nodes, so it is drawn without its transfer data"));
                continue;
            }
        };
        let Some(len) = count.checked_mul(stride) else {
            note(format!("mesh {number}: its transfer stream exceeds the buffer range"));
            continue;
        };
        if page_len != 0 && len > PAGE_BYTES.saturating_sub(page_len) {
            pack_transfer_page(&stored, &mut runs, page_len);
            page_len = 0;
        }
        runs.push(TransferRun { piece, source, len });
        page_len += len;
    }
    pack_transfer_page(&stored, &mut runs, page_len);
}

fn pack_transfer_page(stored: &Rows<'_, 1>, runs: &mut Vec<TransferRun<'_>>, len: u32) {
    if runs.is_empty() {
        return;
    }
    let stream = VertexStream::Halo2Prt;
    let mut bytes = vec![0; len as usize];
    let mut elements = bytes.chunks_exact_mut(stream.table().stride as usize);
    for run in runs.iter() {
        let SectionTransfer { first, first_cluster } = run.source;
        for (vertex, element) in elements.by_ref().take(run.piece.vertex_count as usize).enumerate() {
            let start = vertex.checked_mul(VERTEX_FLOATS).and_then(|step| first.checked_add(step));
            let Some(start) = start.filter(|start| start.checked_add(VERTEX_FLOATS).is_some_and(|end| end <= stored.len())) else {
                // A missing row gets cluster 0 with zero weights.
                continue;
            };
            let mut prt = [0.0; 9];
            for (at, value) in prt.iter_mut().take(VERTEX_FLOATS).enumerate() {
                *value = stored.real(0, start + at);
            }
            prt[0] += first_cluster as f32;
            pack_stream(stream, &VertexIn { prt, ..VertexIn::default() }, element);
        }
    }
    let buffer = GeometryBuffer::new(bytes);
    let mut offset = 0;
    for TransferRun { piece, len, .. } in runs.drain(..) {
        let range = VertexRange { buffer: buffer.clone(), offset, len };
        let mut streams = std::mem::take(&mut piece.streams).into_vec();
        streams.push((stream, range));
        piece.streams = streams.into_boxed_slice();
        offset += len;
    }
}

/// The object path's lighting as a PRT pass takes it: the indirect light,
/// then the direct one from `direction`. The game samples a level's probes
/// here, which a preview stands in for with the same colors the other passes
/// light by. The indirect light alone is what a shadow leaves.
pub fn h2_prt_object_lights(direction: [f32; 3]) -> ([H2PrtLight; 2], [f32; 3]) {
    let channels = |[r, g, b, _]: [f32; 4]| [r, g, b];
    let [x, y, z, _] = DEFAULT_INDIRECT_VECTOR;
    let lights = [
        H2PrtLight {
            direction: [-x, -y, -z],
            color: channels(DEFAULT_INDIRECT_COLOR),
        },
        H2PrtLight {
            direction,
            color: channels(DEFAULT_DIRECT_COLOR),
        },
    ];
    (lights, channels(DEFAULT_AMBIENT))
}

/// What a model's `sh prt` passes are lit by. The game samples the level's
/// light probes here, and with none it falls back on a stand-in from straight
/// below; a preview uses its own lights instead.
pub fn h2_prt_lights() -> [H2PrtLight; 2] {
    DEFAULT_LIGHTS.map(|light| H2PrtLight {
        direction: light_direction(&light),
        color: light.color,
    })
}

/// What a PRT object's `sh prt` passes read (`prt_build_cluster_constants` M
/// `0x6CB6E0`, `prt_setup_draw` M `0x6CC030`): its clusters projected from the level probe at its origin
/// (rotated into the model's frame), and that probe's `bump direction`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H2PrtLighting {
    pub clusters: Vec<[f32; 4]>,
    pub light: [f32; 3],
}

/// A PRT object's lighting (`prt_build_cluster_constants` M `0x6CB6E0`): the
/// probe sample at its origin and `time`, rotated into the model's frame by
/// its placement's rotation, projected on every cluster; the sample's bump
/// direction as `c68`. The game samples at each section's node and rotates by
/// that node, which is the same for a level object at rest.
pub fn h2_prt_lighting(prt: &H2Prt, probes: &H2Probes, transform: &[f32; 12], time: f64) -> Option<H2PrtLighting> {
    let (sh, bump) = h2_probe_sample(probes, [transform[9], transform[10], transform[11]], time)?;
    let axis = |c: usize| {
        let v = [transform[3 * c], transform[3 * c + 1], transform[3 * c + 2]];
        let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        v.map(|x| x / l)
    };
    let [x, y, z] = [axis(0), axis(1), axis(2)];
    let rotation = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
    let local = sh_rotate(&sh, rotation);
    Some(H2PrtLighting { clusters: prt.clusters_from_sh(&local), light: bump })
}

#[cfg(test)]
mod prt_tests {
    use super::*;

    #[test]
    fn model_transfer_packs_only_compatible_selected_pieces_into_the_same_page() {
        use blam_tags::render_geometry::{GeometryParams, build_render_geometry};
        use blam_tags::{TagFieldData, TagFile};
        use std::sync::Arc;

        fn add_rows(tag: &mut TagFile, path: &str, count: usize) {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut(path).unwrap();
            let mut block = field.as_block_mut().unwrap();
            for _ in 0..count {
                block.add_element();
            }
        }

        let mut tag = TagFile::new(blam_tags::test_kits::definition("halo2_mcc/render_model.json")).unwrap();
        add_rows(&mut tag, "sections", 5);
        for section in 0..5 {
            let section = format!("sections[{section}]/section data");
            add_rows(&mut tag, &section, 1);
            add_rows(&mut tag, &format!("{section}[0]/section/raw vertices"), 2);
        }
        add_rows(&mut tag, "PRT info", 1);
        let mut set = |path: &str, value| tag.root_mut().field_path_mut(path).unwrap().set(value).unwrap();
        set("PRT info[0]/SH Order", TagFieldData::ShortInteger(3));
        set("PRT info[0]/num of clusters", TagFieldData::ShortInteger(1));
        set("PRT info[0]/pca vectors per cluster", TagFieldData::ShortInteger(4));
        add_rows(&mut tag, "PRT info[0]/cluster basis", CLUSTER_VECTOR * (PCA_VECTORS + 1));
        add_rows(&mut tag, "PRT info[0]/lod info", 2);
        add_rows(&mut tag, "PRT info[0]/lod info[0]/section info", 1);
        add_rows(&mut tag, "PRT info[0]/lod info[1]/section info", 4);
        for section in 1..5 {
            let path = format!("PRT info[0]/lod info[1]/section info[{}]/section index", section - 1);
            tag.root_mut().field_path_mut(&path).unwrap().set(TagFieldData::LongInteger(section)).unwrap();
        }
        add_rows(&mut tag, "PRT info[0]/raw_pca_data", VERTEX_FLOATS);
        for (row, value) in [2.0, 0.25, -0.5, 0.75, 1.0].into_iter().enumerate() {
            let path = format!("PRT info[0]/raw_pca_data[{row}]/raw pca data");
            tag.root_mut().field_path_mut(&path).unwrap().set(TagFieldData::Real(value)).unwrap();
        }

        let root = tag.root();
        let mut geometry = build_render_geometry(&*model_mesh_reader_halo2(&root), &GeometryParams::model(64, false), 1, &|note| panic!("{note}")).unwrap();
        let first = &mut geometry.meshes[0].pieces[0];
        let vertices = first.vertices.buffer.id();
        let indices = first.indices.buffer.id();
        let original_stream = VertexRange::from(vec![1, 2, 3, 4]);
        first.streams = Box::new([(VertexStream::Halo2Bones, original_stream.clone())]);
        let piece = geometry.meshes[2].pieces[0].clone();
        geometry.meshes[2].pieces = Box::new([piece.clone(), piece]);
        geometry.meshes[4].pieces[0].vertex_count = 1;

        let mut notes = Vec::new();
        add_transfer_halo2(&root, &mut geometry, &GeometryMeshes::Of(Arc::from([0, 1, 2, 4])), |note| notes.push(note));
        assert_eq!(
            notes,
            [
                "mesh 2: split for its nodes, so it is drawn without its transfer data",
                "mesh 4: split for its nodes, so it is drawn without its transfer data",
            ]
        );
        let first = &geometry.meshes[0].pieces[0];
        assert_eq!(first.vertices.buffer.id(), vertices);
        assert_eq!(first.indices.buffer.id(), indices);
        assert_eq!(first.streams[0].1.buffer.id(), original_stream.buffer.id());
        let first = first.stream(VertexStream::Halo2Prt).unwrap();
        let second = geometry.meshes[1].pieces[0].stream(VertexStream::Halo2Prt).unwrap();
        assert_eq!(first.buffer.id(), second.buffer.id());
        assert_eq!(first.offset, 0);
        assert_eq!(second.offset, first.len);
        let floats = |range: &VertexRange| {
            range.bytes().as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect::<Vec<_>>()
        };
        assert_eq!(floats(first), [2.0, 0.25, -0.5, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(floats(second), [3.0, 0.25, -0.5, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(geometry.meshes[2..].iter().flat_map(|mesh| &mesh.pieces).all(|piece| piece.stream(VertexStream::Halo2Prt).is_none()));
    }

    /// SH lighting rotated into a model's frame is the light
    /// seen from that frame: a directional light along `d` in the world
    /// reads as one along `Rᵀ d` in a model turned by `R`; the control, the
    /// identity, leaves the coefficients as they are.
    #[test]
    fn rotating_sh_lighting_turns_its_light_into_the_model_frame() {
        let light = |direction| H2PrtLight { direction, color: [1.0, 0.5, 0.25] };
        let world = sh_project(&[light([0.6, 0.0, 0.8])]);
        let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let same = sh_rotate(&world, identity);
        for (a, b) in same.as_flattened().iter().zip(world.as_flattened()) {
            assert!((a - b).abs() < 1e-4, "identity: {a} vs {b}");
        }
        // A 90° yaw (model x along world y) and a tilt about x.
        let (s, c) = (0.3f32.sin(), 0.3f32.cos());
        let yaw = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let tilt = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
        let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| -> [[f32; 3]; 3] { std::array::from_fn(|r| std::array::from_fn(|k| (0..3).map(|j| a[r][j] * b[j][k]).sum())) };
        for rotation in [yaw, tilt, mul(yaw, tilt)] {
            let d = [0.6, 0.0, 0.8];
            let local_direction: [f32; 3] = std::array::from_fn(|k| (0..3).map(|r| rotation[r][k] * d[r]).sum());
            let expected = sh_project(&[light(local_direction)]);
            let got = sh_rotate(&world, rotation);
            for (a, b) in got.as_flattened().iter().zip(expected.as_flattened()) {
                assert!((a - b).abs() < 1e-3, "rotated: {a} vs {b}");
            }
        }
        // And the projection of a cluster follows the rotated light.
        let mut basis = vec![0.0; CLUSTER_VECTOR * (PCA_VECTORS + 1)];
        basis[3] = 1.0;
        let prt = H2Prt { basis, ..H2Prt::default() };
        assert!((prt.clusters_from_sh(&world)[0][0] - world[0][3]).abs() < 1e-6);
    }

    #[test]
    fn evaluation_matches_the_constant_band_and_the_signs_the_game_uses() {
        let up = sh_evaluate([0.0, 0.0, 1.0]);
        assert!((up[0] - 0.282_095).abs() < 1e-5);
        assert!((up[2] - 0.488_603).abs() < 1e-5);
        assert_eq!((up[1], up[3]), (0.0, 0.0));
        assert!((up[6] - 0.630_783).abs() < 1e-5);
        let right = sh_evaluate([1.0, 0.0, 0.0]);
        assert!((right[3] + 0.488_603).abs() < 1e-5);
    }

    #[test]
    fn relighting_keeps_what_each_light_adds_apart() {
        let mut basis = vec![0.0; CLUSTER_VECTOR * (PCA_VECTORS + 1)];
        basis[0] = 1.0;
        let prt = H2Prt {
            basis,
            ..H2Prt::default()
        };
        let light = H2PrtLight {
            direction: [0.0, 0.0, 1.0],
            color: [1.0; 3],
        };
        let lit = prt.clusters_lit_by(&[light], [0.0; 3])[0][0];
        let ambient = prt.clusters_lit_by(&[], [0.5; 3])[0][0];
        assert!(lit > 0.0);
        assert!((ambient - std::f32::consts::PI.sqrt()).abs() < 1e-5);
        let both = prt.clusters_lit_by(&[light], [0.5; 3])[0][0];
        assert!((both - lit - ambient).abs() < 1e-5);
    }

    #[test]
    fn a_cluster_holds_its_mean_then_a_weight_register_per_channel() {
        let mut basis = vec![0.0; CLUSTER_VECTOR * (PCA_VECTORS + 1)];
        let light = [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 3];
        // Mean red, green and blue.
        basis[0] = 1.0;
        basis[SH_COEFFICIENTS] = 2.0;
        basis[SH_COEFFICIENTS * 2] = 3.0;
        // Red and blue of the second PCA vector.
        basis[CLUSTER_VECTOR * 2] = 4.0;
        basis[CLUSTER_VECTOR * 2 + SH_COEFFICIENTS * 2] = 5.0;
        let registers = cluster_constants(&basis, &light);
        assert_eq!(registers.len(), CLUSTER_REGISTERS);
        assert_eq!(registers[0], [1.0, 2.0, 3.0, 0.0]);
        assert_eq!(registers[1], [0.0, 4.0, 0.0, 0.0]);
        assert_eq!(registers[2], [0.0; 4]);
        assert_eq!(registers[3], [0.0, 5.0, 0.0, 0.0]);
    }
}
