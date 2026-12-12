//! Halo 4 water as MCC builds and draws it (package W1c; 1-h4-level.md §8).
//!
//! Addresses: M = MCC `halo4_tag_test.exe` (read this round through the
//! bridge), X = the 360's symbolled `midnight_tag_debug.xex` (2013-01-14).
//!
//! # The triangle buffer (`sub_1404E2C60` / `sub_1404E0DB0` M, from the render-geometry build `sub_1404E3F80`)
//!
//! For a mesh whose `water indices start` is not empty, the build writes one
//! 192-byte `s_water_in_triangle` per triangle (`192 · (index count / 3)`
//! bytes for the mesh) over its first `water indices start` count parts
//! (each asserted `is water surface`, `TEST_BIT(part->flags,
//! _part_is_water_surface)`), part after part, three corners a triangle.
//! Corner `k` of triangle `t` of part `p` is raw vertex `raw indices[index
//! start + 3t + k]` (`raw indices32` when it holds any, else the 16-bit
//! `raw indices`: the assert `0==raw_indices16.count||0==raw_indices32.count`)
//! and raw water vertex `raw water data[0].raw water indices[water indices
//! start[p] + 3t + k]`; the record is struct-of-arrays
//! (`water_types_dx11.fxh`): `pos[3]` @0 (raw +0), `tex[3]` @36 (raw +12),
//! `nml[3]` @60 (raw +20), `tan[3]` @96 (raw +44, the tangent, not the
//! binormal at +32), `btex[3]` @132 (the water vertex `base texcoord`),
//! `lmtex[3]` @156 (raw +56, `lightmap texcoord`), `wscl[3]` @180 (raw +84,
//! `vertex color.x`). `sub_1404E2C60` keeps a box per part (the raw
//! vertices' bounds grown by 0.15 in z), the water renderer's culling box.
//!
//! # Which parts draw (`c_water_renderer::update_water_structure_part_list` M `0x1408A18B0`, renamed this round)
//!
//! Per visible cluster, the cluster's mesh in the drawn geometry
//! (`structure_bsp_get_render_geometry_or_lightmap_geometry`: the `Lbsp`'s
//! `imported geometry` when its lightmap is valid, else the sbsp's `render
//! geometry`), every part whose material `GetMaterialIsWater` (M
//! `sub_1408AAEE0`: a `material` whose `material_shader` has `is_water`).
//! MCC tests no part flag here; the buffer above holds only the flagged
//! parts, so a water material on an unflagged part has no triangles
//! ([`Halo4WaterPart::material`] keeps what the renderer tests).
//!
//! # The draw (`c_water_renderer::render_water` M `0x1408A0010`)
//!
//! The compute pass (explicit 239 `d3d11_water_tess`, `WaterTessellationCS`)
//! turns each visible triangle into 1, 4, 16 or 64; at edge factor 0 it writes
//! the three corners unchanged as `s_water_render_vertex_out` (`tesselate`'s
//! "special case no tesselation"), which [`untessellated_vertices`] is. The
//! material's entry 2 (refractive, non-interactive) then reads them by
//! `SV_VertexID`.

use blam_tags::TagStruct;
use blam_tags_definitions::runtime::fold;

use crate::geometry::geometry_definitions::{GeometrySource, MeshOwner};
use crate::scenario::scenario_constants::BspIndex;
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

/// Floats of one `s_water_in_triangle` (192 bytes).
pub const WATER_TRIANGLE_FLOATS: usize = 48;
/// Floats of one `s_water_render_vertex_out` (64 bytes: position 3,
/// texcoord 2, normal 3, tangent 3, base texcoord 2, lightmap texcoord 2,
/// water scale 1).
pub const WATER_VERTEX_FLOATS: usize = 16;

/// One corner as the triangle record holds it.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4WaterCorner {
    pub position: [f32; 3],
    pub texcoord: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub base_texcoord: [f32; 2],
    pub lightmap_texcoord: [f32; 2],
    /// `vertex color.x` (`wscl`): the shader's `1 − wscl` scales the waves.
    pub water_scale: f32,
}

/// One triangle's three corners (`s_water_in_triangle`).
pub type Halo4WaterTriangle = [Halo4WaterCorner; 3];

/// `triangle` as the 192-byte record's 48 floats (struct of arrays, see the
/// module doc).
pub fn triangle_record(triangle: &Halo4WaterTriangle) -> [f32; WATER_TRIANGLE_FLOATS] {
    let mut r = [0.0f32; WATER_TRIANGLE_FLOATS];
    for (k, c) in triangle.iter().enumerate() {
        r[3 * k..3 * k + 3].copy_from_slice(&c.position);
        r[9 + 2 * k..9 + 2 * k + 2].copy_from_slice(&c.texcoord);
        r[15 + 3 * k..15 + 3 * k + 3].copy_from_slice(&c.normal);
        r[24 + 3 * k..24 + 3 * k + 3].copy_from_slice(&c.tangent);
        r[33 + 2 * k..33 + 2 * k + 2].copy_from_slice(&c.base_texcoord);
        r[39 + 2 * k..39 + 2 * k + 2].copy_from_slice(&c.lightmap_texcoord);
        r[45 + k] = c.water_scale;
    }
    r
}

/// The compute pass's output for `triangle` at edge factor 0: its corners
/// as `s_water_render_vertex_out`, in order.
pub fn untessellated_vertices(triangle: &Halo4WaterTriangle) -> [[f32; WATER_VERTEX_FLOATS]; 3] {
    triangle.map(|c| {
        let mut v = [0.0f32; WATER_VERTEX_FLOATS];
        v[0..3].copy_from_slice(&c.position);
        v[3..5].copy_from_slice(&c.texcoord);
        v[5..8].copy_from_slice(&c.normal);
        v[8..11].copy_from_slice(&c.tangent);
        v[11..13].copy_from_slice(&c.base_texcoord);
        v[13..15].copy_from_slice(&c.lightmap_texcoord);
        v[15] = c.water_scale;
        v
    })
}

/// One water part of a cluster mesh.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4WaterPart {
    pub mesh: usize,
    pub part: usize,
    /// The cluster owning the mesh; `None` for a mesh no cluster owns
    /// (MCC never lists those: it walks clusters).
    pub cluster: Option<u16>,
    /// The part's `render method index` (the BSP's materials).
    pub material: u16,
    pub triangles: Vec<Halo4WaterTriangle>,
    /// Lit per vertex (`per vertex lightmap part`).
    pub per_vertex: bool,
}

impl Halo4WaterPart {
    /// Every triangle as the compute's untessellated output, three vertices a
    /// triangle (the storage buffer the material's vertex stage reads).
    pub fn vertex_records(&self) -> Vec<[f32; WATER_VERTEX_FLOATS]> {
        self.triangles.iter().flat_map(untessellated_vertices).collect()
    }

    /// The triangles' bounds.
    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut corners = self.triangles.iter().flatten().map(|c| c.position);
        let first = corners.next()?;
        Some(corners.fold((first, first), |(lo, hi), p| (std::array::from_fn(|k| lo[k].min(p[k])), std::array::from_fn(|k| hi[k].max(p[k])))))
    }
}

fn block<'a>(s: &TagStruct<'a>, name: &str) -> Option<blam_tags::TagBlock<'a>> {
    s.field(name).and_then(|f| f.as_block())
}

fn indices(s: &TagStruct<'_>, name: &str, field: &str, wide: bool) -> Vec<u32> {
    block(s, name)
        .map(|b| b.iter().map(|e| e.read_int_any(field).unwrap_or(0)).map(|v| if wide { v as u32 } else { v as u16 as u32 }).collect())
        .unwrap_or_default()
}

fn has_flag(s: &TagStruct<'_>, field: &str, name: &str) -> bool {
    let want = fold(name);
    s.read_flag_names(field).unwrap_or_default().iter().any(|(_, n)| fold(n) == want)
}

fn point3(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let p = s.read_point3d(name);
    [p.x, p.y, p.z]
}

fn point2(s: &TagStruct<'_>, name: &str) -> [f32; 2] {
    let p = s.read_point2d(name);
    [p.x, p.y]
}

/// The water parts of a render geometry (`geometry` is `imported geometry`
/// for an `Lbsp`, `render geometry` for an sbsp) as the build lays them out
/// (module doc); `mesh_owner_cluster` names a mesh's cluster. A mesh's
/// lookups out of range leave zero corners and a warning.
pub fn halo4_water_parts_read(root: TagStruct<'_>, geometry: &str, mesh_owner_cluster: impl Fn(usize) -> Option<u16>) -> (Vec<Halo4WaterPart>, Vec<String>) {
    let mut out = Vec::new();
    let mut warnings = Vec::new();
    let Some(g) = root.field(geometry).and_then(|f| f.as_struct()) else { return (out, warnings) };
    let Some(meshes) = block(&g, "meshes") else { return (out, warnings) };
    let raw = block(&g, "per mesh temporary");
    for (mi, mesh) in meshes.iter().enumerate() {
        let starts = indices(&mesh, "water indices start", "word", false);
        if starts.is_empty() {
            continue;
        }
        let Some(parts) = block(&mesh, "parts") else { continue };
        let Some(r) = raw.as_ref().and_then(|b| b.element(mi)) else {
            warnings.push(format!("{geometry} mesh {mi}: no per mesh temporary"));
            continue;
        };
        let wide = indices(&r, "raw indices32", "dword", true);
        let narrow = indices(&r, "raw indices", "word", false);
        if !wide.is_empty() && !narrow.is_empty() {
            warnings.push(format!("{geometry} mesh {mi}: both raw index lists hold indices; the 32-bit ones are read"));
        }
        let raw_indices = if wide.is_empty() { narrow } else { wide };
        let Some(vertices) = block(&r, "raw vertices") else { continue };
        let Some(water) = block(&r, "raw water data").and_then(|b| b.element(0)) else {
            warnings.push(format!("{geometry} mesh {mi}: no raw water data (`raw_data->raw_water_data.count != 0`)"));
            continue;
        };
        let water_indices = indices(&water, "raw water indices", "word", false);
        let water_uvs: Vec<[f32; 2]> = block(&water, "raw water vertices").map(|b| b.iter().map(|v| point2(&v, "base texcoord")).collect()).unwrap_or_default();
        let corner = |vi: u32, wi: Option<u32>| -> Option<Halo4WaterCorner> {
            let v = vertices.element(vi as usize)?;
            Some(Halo4WaterCorner {
                position: point3(&v, "position"),
                texcoord: point2(&v, "texcoord"),
                normal: point3(&v, "normal"),
                tangent: point3(&v, "tangent"),
                base_texcoord: wi.and_then(|w| water_uvs.get(w as usize).copied())?,
                lightmap_texcoord: point2(&v, "lightmap texcoord"),
                water_scale: point3(&v, "vertex color")[0],
            })
        };
        for (pi, &start) in starts.iter().enumerate() {
            let Some(part) = parts.element(pi) else {
                warnings.push(format!("{geometry} mesh {mi}: water indices start {pi} past the parts"));
                break;
            };
            if !has_flag(&part, "part flags", "is water surface") {
                warnings.push(format!("{geometry} mesh {mi} part {pi}: under water indices start but not a water surface"));
            }
            let index_start = part.read_int_any("index start").unwrap_or(0).max(0) as usize;
            let index_count = part.read_int_any("index count").unwrap_or(0).max(0) as usize;
            let mut wp = Halo4WaterPart {
                mesh: mi,
                part: pi,
                cluster: mesh_owner_cluster(mi),
                material: part.read_int_any("render method index").unwrap_or(-1) as u16,
                per_vertex: has_flag(&part, "part flags", "per vertex lightmap part"),
                ..Halo4WaterPart::default()
            };
            let mut missing = 0usize;
            for t in 0..index_count / 3 {
                let mut triangle = [Halo4WaterCorner::default(); 3];
                for (k, slot) in triangle.iter_mut().enumerate() {
                    let i = 3 * t + k;
                    let wi = water_indices.get(start as usize + i).copied();
                    match raw_indices.get(index_start + i).and_then(|&vi| corner(vi, wi)) {
                        Some(c) => *slot = c,
                        None => missing += 1,
                    }
                }
                wp.triangles.push(triangle);
            }
            if missing > 0 {
                warnings.push(format!("{geometry} mesh {mi} part {pi}: {missing} corners out of range (left zero)"));
            }
            out.push(wp);
        }
    }
    (out, warnings)
}

/// `GetMaterialIsWater` (M `sub_1408AAEE0`) for the `material` at `path`:
/// its `material shader`'s flags hold `is_water`.
pub fn halo4_material_is_water(p: &mut dyn TagProvider, material: &TagRef, warnings: &mut Vec<String>) -> bool {
    let shader = match p.read_tag_shared(&material.group, &material.path) {
        Ok(t) => tag_ref_field(&t.root(), "material shader"),
        Err(e) => {
            warnings.push(format!("water material {}: {e}", material.path));
            return false;
        }
    };
    let Some(shader) = shader else { return false };
    match p.read_tag_shared(&shader.group, &shader.path) {
        Ok(t) => has_flag(&t.root(), "flags", "is_water"),
        Err(e) => {
            warnings.push(format!("material shader {}: {e}", shader.path));
            false
        }
    }
}

/// The `Lbsp` reference of scenario BSP `bsp` from the scenario's `sLdT`.
fn lightmap_bsp_ref(p: &mut dyn TagProvider, level: &Level, bsp: BspIndex, warnings: &mut Vec<String>) -> Option<TagRef> {
    let sldt = level.scenario.lightmap.as_ref()?;
    match p.read_tag_shared(&sldt.group, &sldt.path) {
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

/// One BSP's water: the parts a cluster owns whose material is water.
#[derive(Debug, Clone, Default)]
pub struct Halo4BspWater {
    pub bsp: BspIndex,
    /// The tag the parts were read from.
    pub tag: Option<TagRef>,
    pub parts: Vec<Halo4WaterPart>,
    /// Parts the build holds that the renderer skips: no owning cluster, or
    /// a material that is not water.
    pub skipped: usize,
}

/// Each active BSP's water (module doc), read from the tag its drawn
/// geometry came from. BSPs whose loaded geometry flags no water part are
/// not read.
pub fn halo4_water_load(p: &mut dyn TagProvider, level: &Level, warnings: &mut Vec<String>) -> Vec<Halo4BspWater> {
    let mut out = Vec::new();
    for b in &level.bsps {
        if !b.geometry.meshes.iter().any(|m| m.parts.iter().any(|p| p.part_flags.is_water_surface)) {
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
        let tag = match p.read_tag_shared(&r.group, &r.path) {
            Ok(t) => t,
            Err(e) => {
                warnings.push(format!("water {}: {e}", r.path));
                continue;
            }
        };
        let owner = |m: usize| match b.geometry.meshes.get(m).map(|x| x.owner) {
            Some(MeshOwner::Cluster(c)) if c != u16::MAX => Some(c),
            _ => None,
        };
        let (parts, w) = halo4_water_parts_read(tag.root(), geometry, owner);
        warnings.extend(w);
        let mut water = Halo4BspWater { bsp: b.index, tag: Some(r), ..Halo4BspWater::default() };
        let mut known: Vec<(u16, bool)> = Vec::new();
        for part in parts {
            let is_water = match known.iter().find(|(m, _)| *m == part.material) {
                Some(&(_, w)) => w,
                None => {
                    let w = b.structure.materials.get(usize::from(part.material)).is_some_and(|m| halo4_material_is_water(p, m, warnings));
                    known.push((part.material, w));
                    w
                }
            };
            if part.cluster.is_some() && is_water {
                water.parts.push(part);
            } else {
                water.skipped += 1;
            }
        }
        out.push(water);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corner(k: f32) -> Halo4WaterCorner {
        Halo4WaterCorner {
            position: [k, k + 0.1, k + 0.2],
            texcoord: [k + 1.0, k + 1.1],
            normal: [k + 2.0, k + 2.1, k + 2.2],
            tangent: [k + 3.0, k + 3.1, k + 3.2],
            base_texcoord: [k + 4.0, k + 4.1],
            lightmap_texcoord: [k + 5.0, k + 5.1],
            water_scale: k + 6.0,
        }
    }

    /// The record's byte offsets are `sub_1404E0DB0`'s: pos @0, tex @36,
    /// nml @60, tan @96, btex @132, lmtex @156, wscl @180 (floats ×4), 192
    /// bytes in all. The control: an array-of-structs packing (corner after
    /// corner) puts corner 1's position where tex[0] lies.
    #[test]
    fn the_triangle_record_is_the_builds_struct_of_arrays() {
        let t = [corner(0.0), corner(10.0), corner(20.0)];
        let r = triangle_record(&t);
        assert_eq!(r.len() * 4, 192);
        assert_eq!(&r[3..6], &[10.0, 10.1, 10.2], "pos[1]");
        assert_eq!(&r[36 / 4..36 / 4 + 2], &[1.0, 1.1], "tex[0] @36");
        assert_eq!(&r[60 / 4..60 / 4 + 3], &[2.0, 2.1, 2.2], "nml[0] @60");
        assert_eq!(&r[96 / 4 + 3..96 / 4 + 6], &[13.0, 13.1, 13.2], "tan[1] @96");
        assert_eq!(&r[132 / 4 + 4..132 / 4 + 6], &[24.0, 24.1], "btex[2] @132");
        assert_eq!(&r[156 / 4..156 / 4 + 2], &[5.0, 5.1], "lmtex[0] @156");
        assert_eq!(&r[180 / 4..180 / 4 + 3], &[6.0, 16.0, 26.0], "wscl @180");
        let aos: Vec<f32> = t.iter().flat_map(|c| untessellated_vertices(&[*c, *c, *c])[0]).collect();
        assert_ne!(aos[9..11], r[9..11], "the control: corner after corner is not the record");
    }

    /// Edge factor 0 writes each corner unchanged, in order, as the 64-byte
    /// vertex; the control: the corners do not come out reversed.
    #[test]
    fn the_untessellated_output_is_the_corners() {
        let t = [corner(0.0), corner(10.0), corner(20.0)];
        let v = untessellated_vertices(&t);
        assert_eq!(v[0].len() * 4, 64);
        assert_eq!(&v[1][0..3], &[10.0, 10.1, 10.2]);
        assert_eq!(&v[2][11..13], &[24.0, 24.1], "base texcoord");
        assert_eq!(v[0][15], 6.0, "water scale last");
        assert_ne!(v[0][0..3], v[2][0..3]);
        let part = Halo4WaterPart { triangles: vec![t, t], ..Halo4WaterPart::default() };
        assert_eq!(part.vertex_records().len(), 6);
        assert_eq!(part.bounds(), Some(([0.0, 0.1, 0.2], [20.0, 20.1, 20.2])));
        assert_eq!(Halo4WaterPart::default().bounds(), None);
    }
}
