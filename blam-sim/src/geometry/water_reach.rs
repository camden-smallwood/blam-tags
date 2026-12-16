//! Reach water as MCC draws it: each water triangle an instanced patch
//! (3-reach §4.5). Names follow Ares `render/render_water.cpp`
//! (`c_water_renderer`); Reach MCC differs from Halo 3 by dropping GPU
//! tessellation for instancing.
//!
//! - `c_water_renderer::render_water` M `0x140810560`; the part function M
//!   `0x140811200` and its helper `0x1404010E0`: stream 0 = the mesh's slot-6
//!   buffer, one 168-byte record per triangle (offset 56 · part `index
//!   start`, stepped per instance); stream 1 = the renderer's own barycentric
//!   patch, 12 bytes a vertex; stream 2 = the mesh's slot-7 buffer, 24 bytes
//!   per triangle (offset 8 · `index start`); `DrawIndexedInstanced(675,
//!   index count / 3)`, vertex type 18 (`water`), 15 patch rows (disassembly
//!   `0x14080F725`).
//! - The buffers' source in loose tags: tool's
//!   `create_mesh_water_vertex_buffer` (`0x140B168C0`, faux
//!   `geometry/geometry_definitions.cpp:632-760`): for the mesh's first
//!   `water indices start` count parts (each asserted a water surface), for
//!   each index `i` of a part, the raw vertex `raw indices[index start + i]`
//!   gives position, texcoord, tangent, binormal and (lightmap u, lightmap v,
//!   that vertex index as a float); the base texcoord is `raw water data[0]/
//!   raw water vertices[raw water indices[water indices start[part] + i]]`.
//!   Tool refuses a mesh without 16-bit `raw indices` ("more than 64K
//!   vertices").

use blam_tags::TagStruct;
use blam_tags_definitions::runtime::fold;

use crate::geometry::geometry_definitions::{GeometrySource, MeshOwner};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// Floats a water vertex record holds (56 bytes): position xyz, texcoord
/// uv, tangent xyz, binormal xyz, lightmap uv, vertex index.
pub const WATER_VERTEX_FLOATS: usize = 14;
/// One triangle's record: three vertices, 168 bytes.
pub type WaterTriangle = [f32; 3 * WATER_VERTEX_FLOATS];
/// Rows of the patch every water triangle is drawn as.
pub const WATER_PATCH_ROWS: usize = 15;
/// Indices of one patch (15² = 225 triangles).
pub const WATER_PATCH_INDEX_COUNT: usize = 675;

/// One water part of a mesh.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WaterPart {
    pub mesh: usize,
    pub part: usize,
    /// The cluster owning the mesh (water lies on `world` cluster meshes).
    pub cluster: Option<u16>,
    /// Stream 0, one record per triangle.
    pub triangles: Vec<WaterTriangle>,
    /// Stream 2, three `base texcoord`s per triangle.
    pub base_texcoords: Vec<[f32; 6]>,
    /// Lit per pixel: the part lacks `per vertex lightmap part` (the
    /// lighting of its cluster part, 3-reach §4.5 table).
    pub per_pixel: bool,
}

fn block<'a>(s: &TagStruct<'a>, name: &str) -> Option<blam_tags::TagBlock<'a>> {
    s.field(name).and_then(|f| f.as_block())
}

fn words(s: &TagStruct<'_>, name: &str, field: &str) -> Vec<u32> {
    block(s, name).map(|b| b.iter().map(|e| e.read_int_any(field).unwrap_or(0) as u16 as u32).collect()).unwrap_or_default()
}

fn has_flag(s: &TagStruct<'_>, field: &str, name: &str) -> bool {
    let want = fold(name);
    s.read_flag_names(field).unwrap_or_default().iter().any(|(_, n)| fold(n) == want)
}

/// The water parts of a render geometry (`geometry` is `imported geometry`
/// for an `Lbsp`, `render geometry` for an sbsp), as
/// `create_mesh_water_vertex_buffer` lays them out. `mesh_owner_cluster`
/// names a mesh's cluster.
pub fn water_parts_read(root: TagStruct<'_>, geometry: &str, mesh_owner_cluster: impl Fn(usize) -> Option<u16>) -> (Vec<WaterPart>, Vec<String>) {
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    let Some(g) = root.field(geometry).and_then(|f| f.as_struct()) else { return (out, warnings) };
    let Some(meshes) = block(&g, "meshes") else { return (out, warnings) };
    let raw = block(&g, "per mesh temporary");
    for (mi, mesh) in meshes.iter().enumerate() {
        let starts = words(&mesh, "water indices start", "word");
        let Some(parts) = block(&mesh, "parts") else { continue };
        let flagged = parts.iter().filter(|p| has_flag(p, "part flags", "is water surface")).count();
        if starts.is_empty() {
            if flagged > 0 {
                warnings.push(format!("{geometry} mesh {mi}: {flagged} water parts but no water indices start"));
            }
            continue;
        }
        if flagged != starts.len() {
            warnings.push(format!("{geometry} mesh {mi}: {flagged} water parts, {} water indices start", starts.len()));
        }
        let Some(r) = raw.as_ref().and_then(|b| b.element(mi)) else {
            warnings.push(format!("{geometry} mesh {mi}: no per mesh temporary"));
            continue;
        };
        let indices = words(&r, "raw indices", "word");
        if indices.is_empty() {
            warnings.push(format!("{geometry} mesh {mi}: no 16-bit raw indices; tool builds no water for it"));
            continue;
        }
        let Some(vertices) = block(&r, "raw vertices") else { continue };
        let Some(water) = block(&r, "raw water data").and_then(|b| b.element(0)) else {
            warnings.push(format!("{geometry} mesh {mi}: no raw water data"));
            continue;
        };
        let water_indices = words(&water, "raw water indices", "word");
        let water_uvs: Vec<[f32; 2]> = block(&water, "raw water vertices")
            .map(|b| {
                b.iter()
                    .map(|v| {
                        let p = v.read_point2d("base texcoord");
                        [p.x, p.y]
                    })
                    .collect()
            })
            .unwrap_or_default();
        let vertex = |vi: u32| -> Option<[f32; WATER_VERTEX_FLOATS]> {
            let v = vertices.element(vi as usize)?;
            let (p, t, tg, b, l) = (v.read_point3d("position"), v.read_point2d("texcoord"), v.read_point3d("tangent"), v.read_point3d("binormal"), v.read_point2d("lightmap texcoord"));
            Some([p.x, p.y, p.z, t.x, t.y, tg.x, tg.y, tg.z, b.x, b.y, b.z, l.x, l.y, vi as f32])
        };
        for (pi, &start) in starts.iter().enumerate() {
            let Some(part) = parts.element(pi) else { break };
            if !has_flag(&part, "part flags", "is water surface") {
                warnings.push(format!("{geometry} mesh {mi} part {pi}: under water indices start but not a water surface"));
            }
            let index_start = part.read_int_any("index start").unwrap_or(0).max(0) as usize;
            let index_count = part.read_int_any("index count").unwrap_or(0).max(0) as usize;
            let mut wp = WaterPart {
                mesh: mi,
                part: pi,
                cluster: mesh_owner_cluster(mi),
                per_pixel: !has_flag(&part, "part flags", "per vertex lightmap part"),
                ..WaterPart::default()
            };
            let mut missing = 0usize;
            for tri in 0..index_count / 3 {
                let mut record = [0.0f32; 3 * WATER_VERTEX_FLOATS];
                let mut uvs = [0.0f32; 6];
                for k in 0..3 {
                    let i = tri * 3 + k;
                    match indices.get(index_start + i).and_then(|&vi| vertex(vi)) {
                        Some(v) => record[k * WATER_VERTEX_FLOATS..(k + 1) * WATER_VERTEX_FLOATS].copy_from_slice(&v),
                        None => missing += 1,
                    }
                    match water_indices.get(start as usize + i).and_then(|&w| water_uvs.get(w as usize)) {
                        Some(uv) => uvs[k * 2..k * 2 + 2].copy_from_slice(uv),
                        None => missing += 1,
                    }
                }
                wp.triangles.push(record);
                wp.base_texcoords.push(uvs);
            }
            if missing > 0 {
                warnings.push(format!("{geometry} mesh {mi} part {pi}: {missing} vertex or water-vertex lookups out of range (left zero)"));
            }
            out.push(wp);
        }
    }
    (out, warnings)
}

/// The barycentric patch (stream 1) and its 675 indices. MCC Reach's
/// initialiser (M `0x14080ED20`) does not decompile (3-reach §9.3), but its
/// bounds read (15 rows, 675 indices, M disasm `0x14080F725`) are Halo 3's,
/// so this is Halo 3's `c_water_renderer::initialize` (Ares
/// `render/render_water.cpp`; MCC halo3.dll `0x180281034`, W5's port): rows
/// `i = 0..=15`, `v = 0..=i`, weights `(1 − i/15, i/15 − v/15, v/15)`; for
/// row `L`, `hi` its first vertex and `lo = hi + L + 1`: `(hi, lo+1, lo)`,
/// then `(hi+t, hi+t+1, lo+t+1)` and `(hi+t+1, lo+t+2, lo+t+1)` for `t < L`.
/// Under the shader's `barycentric_interpolate` (corner 1 takes `w.z`,
/// corner 2 `w.y`, corner 3 `w.x`) every patch triangle keeps the source
/// triangle's winding, so the water's cull sees the patch as it sees the
/// triangle (an earlier `[inferred]` row-major grid here wound every patch
/// triangle the other way).
pub fn water_patch_barycentrics() -> (Vec<[f32; 3]>, Vec<u16>) {
    let n = WATER_PATCH_ROWS as u16;
    let mut vertices = Vec::with_capacity(usize::from((n + 1) * (n + 2) / 2));
    for i in 0..=n {
        for v in 0..=i {
            let (x, y) = (f32::from(i) / f32::from(n), f32::from(v) / f32::from(n));
            vertices.push([1.0 - x, x - y, y]);
        }
    }
    let mut indices = Vec::with_capacity(WATER_PATCH_INDEX_COUNT);
    for level in 0..n {
        let hi = level * (level + 1) / 2;
        let lo = hi + level + 1;
        indices.extend_from_slice(&[hi, lo + 1, lo]);
        for t in 0..level {
            indices.extend_from_slice(&[hi + t, hi + t + 1, lo + t + 1, hi + t + 1, lo + t + 2, lo + t + 1]);
        }
    }
    (vertices, indices)
}

/// A patch vertex's position on the triangle `corners` as the water vertex
/// shader interpolates it (`barycentric_interpolate`: `a·w.z + b·w.y +
/// c·w.x`).
pub fn barycentric_interpolate(corners: [[f32; 3]; 3], w: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| corners[0][k] * w[2] + corners[1][k] * w[1] + corners[2][k] * w[0])
}

/// The water entry point a part draws with (M `0x140811200`; names from
/// `shaders/water.render_method_definition`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaterEntry {
    Albedo = 1,
    StaticDefault = 2,
    SinglePassPerPixel = 18,
    SinglePassPerVertex = 19,
}

impl WaterEntry {
    /// The entry's name in `shaders/water.render_method_definition`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::StaticDefault => "static_default",
            Self::SinglePassPerPixel => "single_pass_per_pixel",
            Self::SinglePassPerVertex => "single_pass_per_vertex",
        }
    }
}

/// The entry and blend mode by the part's lighting and whether a scene copy
/// exists (3-reach §4.5): with the copy the "flat" bodies, opaque (blend 0);
/// without it the "flat blend" bodies, blend mode 5 (one, inverse source
/// alpha). Entry 3 (`static_per_pixel`) is never selected in MCC.
pub fn water_entry(per_pixel: bool, refraction_available: bool) -> (WaterEntry, u8) {
    match (per_pixel, refraction_available) {
        (true, true) => (WaterEntry::SinglePassPerPixel, 0),
        (true, false) => (WaterEntry::StaticDefault, 5),
        (false, true) => (WaterEntry::SinglePassPerVertex, 0),
        (false, false) => (WaterEntry::Albedo, 5),
    }
}

/// The `Lbsp` reference of scenario BSP `bsp` from the scenario's `sLdT`.
fn lightmap_bsp_ref(p: &BackendTags, level: &Level, bsp: BspIndex, warnings: &mut Vec<String>) -> Option<TagReference> {
    let sldt = level.scenario.lightmap.as_ref()?;
    match p.read_reference_shared(sldt) {
        Ok(t) => {
            let root = t.root();
            let refs = root.field("lightmap BSP references").and_then(|f| f.as_block())?;
            let e = refs.element(usize::from(bsp))?;
            tag_ref_field(&e, "lightmap bsp data reference")
        }
        Err(e) => {
            warnings.push(format!("scenario lightmap {}: {e}", sldt.path));
            None
        }
    }
}

/// Each active BSP's water parts, read from the tag its drawn geometry came
/// from (the `Lbsp`'s `imported geometry` when the lightmap copy is drawn,
/// else the sbsp's `render geometry`). BSPs with no water part are not read.
pub fn reach_water_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<(BspIndex, Vec<WaterPart>)> {
    let mut out = Vec::new();
    for b in &level.bsps {
        if !b.geometry.meshes.iter().any(|m| m.parts.iter().any(|p| p.flags.is_water_surface)) {
            continue;
        }
        let (r, geometry) = if b.geometry.source == GeometrySource::Structure {
            (level.scenario.bsps.get(usize::from(b.index)).and_then(|s| s.structure.clone()), "render geometry")
        } else {
            (lightmap_bsp_ref(p, level, b.index, warnings), "imported geometry")
        };
        let Some(r) = r else {
            warnings.push(format!("BSP {}: water parts but no geometry tag to read them from", b.index));
            continue;
        };
        match p.read_reference_shared(&r) {
            Ok(t) => {
                let owner = |m: usize| match b.geometry.meshes.get(m).map(|x| x.owner) {
                    Some(MeshOwner::Cluster(c)) if c != u16::MAX => Some(c),
                    _ => None,
                };
                let (parts, w) = water_parts_read(t.root(), geometry, owner);
                warnings.extend(w);
                out.push((b.index, parts));
            }
            Err(e) => warnings.push(format!("water {}: {e}", r.path)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_patch_has_225_triangles_on_unit_corners() {
        let (v, i) = water_patch_barycentrics();
        assert_eq!(v.len(), 136);
        assert_eq!(i.len(), WATER_PATCH_INDEX_COUNT);
        assert_eq!(i.len() / 3, 225);
        assert!(i.iter().all(|&k| (k as usize) < v.len()));
        assert!(v.iter().all(|w| (w.iter().sum::<f32>() - 1.0).abs() < 1e-5 && w.iter().all(|&x| x >= -1e-6)));
        for corner in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] {
            assert!(v.iter().any(|w| w.iter().zip(corner).all(|(a, b)| (a - b).abs() < 1e-6)), "{corner:?}");
        }
        // Every triangle is non-degenerate in barycentric space and the
        // patch covers the triangle: total area = 225 × (1/225) of the whole.
        let area: f32 = i
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [v[t[0] as usize], v[t[1] as usize], v[t[2] as usize]];
                ((b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1])).abs() * 0.5
            })
            .sum();
        assert!((area - 0.5).abs() < 1e-4, "{area}");
        // Every patch triangle, placed on a triangle by the shader's
        // interpolation, winds as the triangle does (the cull sees one
        // surface); the control: the triangle's corners swapped turns every
        // one over.
        let signed = |corners: [[f32; 3]; 3], t: &[u16]| {
            let [a, b, c] = [0, 1, 2].map(|k| barycentric_interpolate(corners, v[t[k] as usize]));
            (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        };
        let corners = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 3.0, 0.0]];
        assert!(i.chunks(3).all(|t| signed(corners, t) > 0.0), "a patch triangle winds against its triangle");
        let swapped = [corners[1], corners[0], corners[2]];
        assert!(i.chunks(3).all(|t| signed(swapped, t) < 0.0));
        assert_eq!(barycentric_interpolate(corners, [0.0, 0.0, 1.0]), corners[0], "corner 1 takes w.z");
    }

    #[test]
    fn entries_follow_lighting_and_the_scene_copy() {
        assert_eq!(water_entry(true, true), (WaterEntry::SinglePassPerPixel, 0));
        assert_eq!(water_entry(true, false), (WaterEntry::StaticDefault, 5));
        assert_eq!(water_entry(false, true), (WaterEntry::SinglePassPerVertex, 0));
        assert_eq!(water_entry(false, false), (WaterEntry::Albedo, 5));
        assert_eq!(WaterEntry::SinglePassPerPixel as u8, 18);
        assert_eq!(WaterEntry::SinglePassPerVertex.name(), "single_pass_per_vertex");
        assert_ne!(WaterEntry::StaticDefault.name(), WaterEntry::Albedo.name());
    }
}
