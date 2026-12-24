//! Halo 4's adaptive subdivisions and buffered water vertices.
//!
//! `water_tess_dx11.fxh` measures the first edge of each triangle, using its
//! angular size and a distance damp over 40 world units. The resulting
//! subdivisions share barycentric vertices. Technique 2 samples and applies
//! both displacement waves in its vertex stage; the depth pass uses the
//! same positions.

use std::sync::{Arc, LazyLock};
use std::sync::atomic::{AtomicU64, Ordering};

use blam_sim::geometry::water::{WaterCorner, WaterPart, water_corners_halo4};
use blam_sim::render::render_view::{View, invert};
use blam_sim::render_methods::surface_shader::SurfaceShader;
use blam_tags::game::GameId;
use blam_tags::math::real_math::Aabb;

use crate::main::preview_load::LoadCx;
use crate::rasterizer::rasterizer_vertex_definitions::placeholder_layout;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render::render_object_model::PrtKind;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{DrawOverrides, OverrideValue, ViewIndices};
use crate::render::render_structure::LightKind;
use crate::render::render_visibility::WorldClipVolume;
use crate::render_methods::gen3_entries::{H2A_WATER, H4_WATER};
use crate::render_methods::gen3_material::Gen3Material;
use crate::render_methods::material_build::{MaterialBuild, SurfaceInputs, guarded_result};
use crate::render_methods::material_refresh::MaterialOrigin;
use crate::render_methods::render_method_submit::{MaterialEntry, StorageData};

use super::render_water::{diagonal_sin, matrix};

const EDGE: u32 = 8;
const CORNERS: u32 = (EDGE + 1) * (EDGE + 2) / 2;
const BASIS: [[u32; 2]; 3] = [[EDGE, 0], [0, EDGE], [0, 0]];
static TOPOLOGY: LazyLock<[Vec<u32>; 4]> = LazyLock::new(|| {
    std::array::from_fn(|level| {
        let mut indices = Vec::new();
        subdivide(&mut indices, level as u32, BASIS);
        indices
    })
});

pub(super) struct Tessellation {
    faces: Vec<Face>,
}

struct Face {
    edge_center: [f32; 3],
    edge_radius: f32,
    bounds: Aabb,
}

#[expect(clippy::too_many_arguments, reason = "the water patch shares the caller's load and material contexts and needs the surface's material inputs")]
pub(super) fn surface(
    cx: &LoadCx<'_>, build: &MaterialBuild<'_>, sink: &mut SceneSink, part: &WaterPart, shader: &SurfaceShader,
    origin: Option<MaterialOrigin>, light: LightKind, mut inputs: SurfaceInputs,
) -> Option<(MeshDesc, Tessellation)> {
    let tessellation = Tessellation { faces: part.triangles.iter().map(Face::new).collect() };
    let mut vertices = Vec::with_capacity(part.triangles.len() * CORNERS as usize);
    let mut indices = Vec::with_capacity(part.triangles.len() * 3);
    for corners in part.triangles.iter() {
        let start = u32::try_from(vertices.len()).ok()?;
        if start.checked_add(CORNERS).is_none() { cx.note("water: too many buffered vertices"); return None; }
        for a in 0..=EDGE {
            for b in 0..=EDGE - a {
                let scale = EDGE as f32;
                let weights = [a as f32 / scale, b as f32 / scale, (EDGE - a - b) as f32 / scale];
                vertices.push(interpolate(corners, weights));
            }
        }
        indices.extend(TOPOLOGY[0].iter().map(|index| start + index));
    }
    // The geometry packer describes the engine's s_water_render_vertex_out.
    // It writes corners by triples; the dense grid has 45 vertices per face.
    let patch = WaterPart { triangles: Arc::from(vertices.as_chunks::<3>().0), ..part.clone() };
    let records = water_corners_halo4(&patch);
    let count = u32::try_from(indices.len()).ok()?;
    let vertex_count = u32::try_from(records.data.bytes().len() / records.table.stride as usize).ok()?;
    inputs.storage.push(("vertexInputTriangles", StorageData::new(Arc::from(records.data.bytes()))));
    let shader_key = origin.as_ref().map(|origin| &origin.shader);
    let entries = if build.game == GameId::Halo2Amp { H2A_WATER } else { H4_WATER };
    let passes = match guarded_result(build.tags, shader_key, || Gen3Material::new(build, shader, entries, light, PrtKind::None, inputs)) {
        Ok(passes) => passes,
        Err(error) => { cx.note(error); return None; }
    };
    let id = sink.material(MaterialEntry { passes, origin, wants_scope_camera: false });
    let bounds = Aabb { min: [part.bounds[0][0], part.bounds[0][1], part.bounds[0][2] - 0.15], max: [part.bounds[1][0], part.bounds[1][1], part.bounds[1][2] + 0.15] };
    let mesh = MeshDesc::new(placeholder_layout(), vec![0u8; vertex_count as usize * 4], indices, vec![MeshPart::new(0, count, id)], bounds);
    Some((mesh, tessellation))
}

impl Face {
    fn new(corners: &[WaterCorner; 3]) -> Self {
        let [a, b, _] = corners.map(|corner| corner.position);
        let edge_center = std::array::from_fn(|axis| (a[axis] + b[axis]) * 0.5);
        let edge_radius = distance(a, edge_center);
        let mut bounds = Aabb::from_points(corners.iter().map(|corner| corner.position));
        // The BSP's own water bounds include this vertical margin (0x1404E0DB0).
        bounds.min[2] -= 0.15;
        bounds.max[2] += 0.15;
        Self { edge_center, edge_radius, bounds }
    }

    fn level(&self, eye: [f32; 3], diagonal: f32) -> u32 {
        let distance = distance(self.edge_center, eye).max(0.001);
        if self.edge_radius > distance { return 3; }
        let damp = (1.0 - distance / 40.0).clamp(0.0, 1.0);
        // Sapien 0x140C42804 passes wave_tessellation_level = 4. Its
        // capped level 4 follows the level 3 (64-triangle) shader branch.
        ((self.edge_radius / distance) * (40.0 * damp * damp * 4.0) / diagonal).floor().clamp(0.0, 3.0) as u32
    }
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.into_iter().zip(b).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt()
}

fn interpolate(corners: &[WaterCorner; 3], weights: [f32; 3]) -> WaterCorner {
    let blend = |values: [f32; 3]| values.into_iter().zip(weights).map(|(value, weight)| value * weight).sum();
    WaterCorner {
        position: std::array::from_fn(|i| blend(corners.map(|corner| corner.position[i]))),
        texcoord: std::array::from_fn(|i| blend(corners.map(|corner| corner.texcoord[i]))),
        normal: std::array::from_fn(|i| blend(corners.map(|corner| corner.normal[i]))),
        tangent: std::array::from_fn(|i| blend(corners.map(|corner| corner.tangent[i]))),
        lightmap_texcoord: std::array::from_fn(|i| blend(corners.map(|corner| corner.lightmap_texcoord[i]))),
        base_texcoord: std::array::from_fn(|i| blend(corners.map(|corner| corner.base_texcoord[i]))),
        water_scale: blend(corners.map(|corner| corner.water_scale)),
        ..WaterCorner::default()
    }
}

fn index([a, b]: [u32; 2]) -> u32 { a * (EDGE + 1) - a * a.saturating_sub(1) / 2 + b }

fn subdivide(out: &mut Vec<u32>, level: u32, [a, b, c]: [[u32; 2]; 3]) {
    if level == 0 {
        out.extend([a, b, c].map(index));
        return;
    }
    let midpoint = |a: [u32; 2], b: [u32; 2]| [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
    let (ab, bc, ca) = (midpoint(a, b), midpoint(b, c), midpoint(c, a));
    for face in [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]] {
        subdivide(out, level - 1, face);
    }
}

pub(super) fn view_indices<'a>(view: &View, parts: impl Iterator<Item = (u32, &'a Tessellation)>) -> Option<Arc<ViewIndices>> {
    static REVISION: AtomicU64 = AtomicU64::new(1);
    let clip = WorldClipVolume::new(view);
    let diagonal = diagonal_sin(view);
    let mut out = ViewIndices::default();
    for (slot, part) in parts {
        let first = out.indices.len() as u32;
        for (face, surface) in (0u32..).zip(&part.faces) {
            if clip.as_ref().is_some_and(|clip| clip.excludes(&surface.bounds)) { continue; }
            let topology = &TOPOLOGY[surface.level(view.position, diagonal) as usize];
            let start = face * CORNERS;
            out.indices.extend(topology.iter().map(|index| start + index));
        }
        out.runs.push((slot, 0, first..out.indices.len() as u32));
    }
    if out.runs.is_empty() { return None; }
    out.revision = REVISION.fetch_add(1, Ordering::Relaxed);
    Some(Arc::new(out))
}

pub(super) fn view_values(view: &View) -> DrawOverrides {
    let mut out = DrawOverrides::default();
    if let Some(inverse) = invert(&view.view_projection()) {
        out.values.push((None, "k_ps_water_view_xform_inverse", OverrideValue::Matrix(matrix(inverse))));
    }
    let [w, h] = view.size.map(|side| side.max(1) as f32);
    out.values.extend([
        (None, "k_ps_water_player_view_constant", OverrideValue::Vec4([0.0, 0.0, 1.0, 1.0])),
        (None, "k_ripple_buffer_radius", OverrideValue::Vec4([10.0, 0.0, 0.0, 0.0])),
        (None, "ps_pixel_size", OverrideValue::Vec4([1.0 / w, 1.0 / h, 0.0, 0.0])),
        (None, "ps_textureSize", OverrideValue::Vec4([w, h, 0.0, 0.0])),
    ]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subdivision_keeps_winding_and_uses_one_dense_grid() {
        for level in 0..=3 {
            let indices = &TOPOLOGY[level];
            assert_eq!(indices.len(), 3 * 4usize.pow(level as u32));
            assert!(indices.iter().all(|index| *index < CORNERS));
            assert!(indices.contains(&index([EDGE, 0])));
            assert!(indices.contains(&index([0, EDGE])));
            assert!(indices.contains(&index([0, 0])));
        }
    }

    #[test]
    fn edge_fills_more_triangles_near_the_camera() {
        let face = Face { edge_center: [0.0; 3], edge_radius: 1.0, bounds: Aabb::default() };
        assert_eq!(face.level([0.0; 3], 0.6), 3);
        assert_eq!(face.level([42.0, 0.0, 0.0], 0.6), 0);
    }
}
