//! Imposters of Reach, Halo 4 and Halo 2 Anniversary: the low, untextured
//! model the game swaps in far away, its look baked into each vertex.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::math::real_math::Aabb;
use blam_tags::render_model::extract_render_geometry_meshes_at;
use blam_tags_definitions::runtime::TagReference;

use crate::models::models::{LoadedRenderModel, RenderModelBatch, RenderModelMaterial, RenderModelVertex};
use crate::models::render_model_markers::RenderModelPreviewRegion;
use crate::models::render_models::{
    Overflow, PlainMesh, VertexBase, part_indices, point3_to_array, valid_triangles, vector3_to_array,
};

/// Levels each color channel is rounded to, so triangles of near colors
/// share a batch.
const COLOR_LEVELS: f32 = 24.0;

/// An `imposter_model` (`impo`) with its own vertices. Its regions and
/// permutations name `meshes` by number.
#[derive(Debug, Clone)]
pub struct ImposterGeometry {
    pub tag: TagReference,
    pub vertices: Arc<[ObjectImposterVertex]>,
    pub indices: Arc<[u32]>,
    /// By the tag's mesh, what of `indices` its first part draws, which is all
    /// the game draws of it. `None`: no vertices or no triangles.
    pub meshes: Vec<Option<Range<u32>>>,
    pub bounds: Aabb,
    /// At most one node map: every vertex follows its object's one matrix.
    pub rigid: bool,
    /// `brightness adjustment` + 1.
    pub brightness: f32,
}

/// One vertex of an [`ImposterGeometry`], with its `raw imposter data`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObjectImposterVertex {
    pub position: [f32; 3],
    pub node: u8,
    pub normal: [f32; 3],
    pub diffuse: [f32; 3],
    pub ambient: [f32; 3],
    pub specular: [f32; 3],
    pub shininess: f32,
    /// The change color's share of `diffuse`; alpha last.
    pub change_diffuse: [f32; 4],
    /// The change color's share of `specular`; alpha last.
    pub change_specular: [f32; 4],
}

/// The geometry of `impo`, the imposter `tag` names. Fails when none of its
/// meshes draws anything, as the game's own load step says of such a tag.
pub fn read_imposter(tag: &TagReference, impo: &TagFile) -> Result<ImposterGeometry, String> {
    let root = impo.root();
    let stored = extract_render_geometry_meshes_at(&root, "geometry").map_err(|error| error.to_string())?;
    let baked = root.elements("geometry/per mesh temporary");
    let mut vertices: Vec<ObjectImposterVertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut meshes = Vec::with_capacity(stored.len());
    for (number, mesh) in stored.iter().enumerate() {
        let base = VertexBase::of(vertices.len(), mesh.vertices.len(), Overflow::RefusesAppend);
        let (Some(part), Some(base)) = (mesh.parts.first(), base) else {
            meshes.push(None);
            continue;
        };
        let looks = baked.get(number).map(|mesh| mesh.elements("raw imposter data")).unwrap_or_default();
        vertices.extend(mesh.vertices.iter().enumerate().map(|(vertex, stored)| {
            let look = looks.get(vertex);
            let rgb = |name| look.map_or([0.0; 3], |look| look.rgb(name));
            let argb = |name| look.map_or([0.0; 4], |look| look.argb(name));
            ObjectImposterVertex {
                position: point3_to_array(stored.position),
                node: stored.node_indices[0],
                normal: vector3_to_array(stored.normal),
                diffuse: rgb("diffuse"),
                ambient: rgb("ambient"),
                specular: rgb("specular"),
                shininess: look.map_or(0.0, |look| look.real("shininess")),
                change_diffuse: argb("change color tint of diffuse"),
                change_specular: argb("change color tint of specular"),
            }
        }));
        let start = indices.len() as u32;
        let own = part_indices(&mesh.indices, part.index_start as usize, part.index_count as usize);
        let whole = valid_triangles(own, mesh.vertices.len()).filter(|[a, b, c]| a != b && b != c && a != c);
        indices.extend(whole.flatten().map(|index| base.offset(index)));
        let end = indices.len() as u32;
        meshes.push((end > start).then_some(start..end));
    }
    if meshes.iter().all(Option::is_none) {
        return Err("all vertex or index buffers are empty".to_owned());
    }
    Ok(ImposterGeometry {
        tag: tag.clone(),
        bounds: Aabb::from_points(vertices.iter().map(|vertex| vertex.position)),
        vertices: vertices.into(),
        indices: indices.into(),
        meshes,
        rigid: root.elements("node maps").len() <= 1,
        brightness: root.real("brightness adjustment") + 1.0,
    })
}

/// The plain mesh of an imposter opened on its own, each triangle drawn in the
/// color baked into its vertices. Its regions are its own (`region_00`…), not
/// its model's, and it is not posed: its vertices draw where the tag puts them.
pub fn imposter_model_geometry(tag: &TagReference, impo: &TagFile) -> Result<LoadedRenderModel, String> {
    let geometry = read_imposter(tag, impo)?;
    let mut plain = PlainMesh::new(LoadedRenderModel {
        materials: vec![RenderModelMaterial::default()],
        ..LoadedRenderModel::default()
    });
    // No weight: a vertex draws at its bind position.
    let vertices = geometry.vertices.iter().map(|vertex| RenderModelVertex {
        position: vertex.position,
        normal: vertex.normal,
        ..RenderModelVertex::default()
    });
    let Some(base) = plain.push_vertices(vertices) else {
        return Err("This imposter has more vertices than can be shown.".to_owned());
    };
    let bright = brightest(&geometry.vertices);
    let batches: Vec<_> = geometry.meshes.iter().map(|mesh| triangles_by_color(&geometry, mesh.clone(), bright)).collect();
    let mut regions = Vec::new();
    for region in impo.root().elements("regions") {
        let mut entry = RenderModelPreviewRegion { name: region.string_id("name").to_owned(), permutations: Vec::new() };
        for permutation in region.elements("permutations") {
            let name = permutation.string_id("name");
            entry.permutations.push(name.to_owned());
            let Some(first) = permutation.index("mesh index") else {
                continue;
            };
            let count = usize::try_from(permutation.int_or("mesh count", 1)).unwrap_or(1).max(1);
            for (color, triangles) in batches.iter().skip(first).take(count).flatten() {
                let batch = RenderModelBatch {
                    region_name: entry.name.clone(),
                    permutation_name: name.to_owned(),
                    flat_color: Some(*color),
                    ..RenderModelBatch::default()
                };
                plain.push_batch(base, triangles.iter().copied(), batch);
            }
        }
        regions.push(entry);
    }
    if plain.model.batches.is_empty() {
        return Err("This imposter has no previewable geometry.".to_owned());
    }
    plain.model.regions = regions;
    Ok(plain.finish())
}

/// The triangles `mesh` draws, by the color each is shown in; `bright` as
/// [`display_color`] has it.
fn triangles_by_color(
    geometry: &ImposterGeometry,
    mesh: Option<Range<u32>>,
    bright: f32,
) -> BTreeMap<[u8; 3], Vec<[u32; 3]>> {
    let mut by_color: BTreeMap<[u8; 3], Vec<[u32; 3]>> = BTreeMap::new();
    let Some(mesh) = mesh else {
        return by_color;
    };
    let indices = part_indices(&geometry.indices, mesh.start as usize, mesh.len());
    let diffuse = |corner: u32| geometry.vertices[corner as usize].diffuse;
    // A mesh without baked data reads as black everywhere.
    let baked = indices.iter().any(|&corner| diffuse(corner) != [0.0; 3]);
    for corners in valid_triangles(indices, geometry.vertices.len()) {
        let colors = baked.then(|| corners.map(|corner| display_color(diffuse(corner), bright)));
        by_color.entry(triangle_color(colors)).or_default().push(corners);
    }
    by_color
}

/// The brightest baked channel of `vertices` but for a few: one hot vertex
/// should not darken the rest. 1 where nothing is baked.
fn brightest(vertices: &[ObjectImposterVertex]) -> f32 {
    let mut channels: Vec<f32> = vertices.iter().map(|vertex| vertex.diffuse.into_iter().fold(0.0, f32::max)).collect();
    channels.sort_by(f32::total_cmp);
    let at = channels.len().saturating_sub(1) * 95 / 100;
    channels.get(at).copied().filter(|bright| *bright > 0.0).unwrap_or(1.0)
}

/// A baked diffuse as a display color. The game lights it in HDR, so it is
/// scaled for the `bright` ones to sit near the middle, as lit albedo would.
fn display_color(diffuse: [f32; 3], bright: f32) -> [f32; 3] {
    diffuse.map(|channel| (channel.max(0.0) / bright * 0.55).clamp(0.0, 1.0))
}

/// A triangle's color, its corners' averaged and rounded; mid gray for one
/// whose mesh has none.
fn triangle_color(corners: Option<[[f32; 3]; 3]>) -> [u8; 3] {
    let Some(corners) = corners else {
        return [128; 3];
    };
    std::array::from_fn(|channel| {
        let mean: f32 = corners.iter().map(|corner| corner[channel] / 3.0).sum();
        let rounded = (mean * COLOR_LEVELS).round() / COLOR_LEVELS;
        (rounded * 255.0).round().clamp(0.0, 255.0) as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_triangle_takes_its_corners_rounded_color() {
        let [red, green, blue] = triangle_color(Some([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]));
        assert!(red > 160 && red < 180, "{red}");
        assert_eq!(green, 0);
        assert!(blue > 75 && blue < 95, "{blue}");
        assert_eq!(triangle_color(None), [128; 3]);
    }

    /// One hot vertex does not set the scale, and what does sits near the
    /// middle.
    #[test]
    fn baked_colors_are_scaled_by_their_bright_end() {
        let vertex = |diffuse| ObjectImposterVertex {
            position: [0.0; 3],
            node: 0,
            normal: [0.0, 0.0, 1.0],
            diffuse,
            ambient: [0.0; 3],
            specular: [0.0; 3],
            shininess: 0.0,
            change_diffuse: [0.0; 4],
            change_specular: [0.0; 4],
        };
        let mut vertices = vec![vertex([0.5, 2.0, 0.0]); 99];
        vertices.push(vertex([90.0; 3]));
        let bright = brightest(&vertices);
        assert_eq!(bright, 2.0);
        assert_eq!(display_color([2.0, 90.0, -1.0], bright), [0.55, 1.0, 0.0]);
        assert_eq!(brightest(&[]), 1.0);
    }
}
