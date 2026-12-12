//! Reach's geometry sampler: a ray into the level and the dual-vMF light at
//! what it hits (`c_geometry_sampler::sample`, X `0x82F49A08`; 2-reach §2.4),
//! the nearest-airprobe blend (`c_geometry_sampler::sample_air_probes`, X
//! `0x82F48480`, M located at `0x1406BAEA0`; 2-reach §2.3 row 7) and the sky's
//! light (`lights_sky_lighting_at_point_new`, X `0x82BD23D8`). Package R-E.
//!
//! Halo 3's sampler ([`crate::geometry::geometry_sampling`], Ares
//! `geometry/geometry_sampling.cpp`) gives the shape: the collision hit, the
//! surface's run in the `surface to triangle mapping`, the best triangle and
//! its weights. Reach differs in what a hit yields: dual-vMF terms, not SH
//! (1-reach §3.3–3.5), and an analytical light index. The mappings and the
//! collision come from E-G's [`LevelSampling`] (its Halo 3 bitmaps and skies
//! are not used here); the Reach bitmaps, the direction LUT and the skies'
//! dual vMF are read by [`reach_sampling_load`].

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::geometry::geometry_definitions::LevelMesh;
use crate::geometry::geometry_sampling::{LevelSampling, StoredTexels, normalize3, part_material, point_in_triangle3d, read_tag, render_model_of, sample_diffuse_textures, shade};
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::physics::collision_instanced_geometry::to_local;
use crate::physics::collisions::LeafLocator;
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_lightmap_reach::{
    DIFFUSE_TABLE, DIRECTION_LUT, ReachBspLighting, ReachInstanceLighting, ReachSkyLighting, SKY_ANALYTICAL_LIGHT, VmfTerms, decode_dual_vmf_texel,
    decompress_per_vertex, direction_lut_read, fetch_per_vertex_bytes, reach_bsp_lighting, reach_probe, reach_sky_lighting,
};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::{TagProvider, TagRef};

/// One active BSP's Reach lightmap textures and draw bindings.
#[derive(Debug, Clone, Default)]
pub struct ReachBspSampling {
    pub bsp: BspIndex,
    /// The direction (DXN: exponent, sun visibility) and intensity (three
    /// layers) bitmaps' image 0.
    pub direction: Option<StoredTexels>,
    pub intensity: Option<StoredTexels>,
    pub scale: f32,
    pub lighting: ReachBspLighting,
}

/// What the Reach sampler reads beyond the [`Level`] and E-G's
/// [`LevelSampling`].
#[derive(Debug, Clone, Default)]
pub struct ReachSampling {
    pub bsps: Vec<ReachBspSampling>,
    /// Per scenario sky.
    pub skies: Vec<ReachSkyLighting>,
    /// `rasterizer\direction_lut_1002`.
    pub lut: Vec<[f32; 3]>,
    /// `rasterizer\diffusetable` (`g_sample_vmf_diffuse`).
    pub diffuse_table: Option<StoredTexels>,
    pub warnings: Vec<String>,
}

impl ReachSampling {
    pub fn bsp(&self, index: BspIndex) -> Option<&ReachBspSampling> {
        self.bsps.iter().find(|b| b.bsp == index)
    }

    /// Sky `k`'s light, sky 0's when `k` has none.
    pub fn sky(&self, k: usize) -> ReachSkyLighting {
        self.skies.get(k).copied().filter(|s| s.dual_vmf.is_some()).or_else(|| self.skies.first().copied()).unwrap_or_default()
    }
}

/// Read the Reach lightmap textures of every active BSP, the direction LUT,
/// the diffuse table and each sky's render model, each tag once.
pub fn reach_sampling_load(p: &mut dyn TagProvider, level: &Level) -> ReachSampling {
    let mut out = ReachSampling::default();
    let mut warnings = Vec::new();
    for b in &level.bsps {
        let lighting = reach_bsp_lighting(b.index, b.lightmap.as_ref(), b.structure.instances.len());
        let (direction, intensity, scale) = match &lighting.per_pixel {
            Some((a, i, s)) => {
                let d = read_tag(p, a, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
                let n = read_tag(p, i, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
                if d.is_none() || n.is_none() {
                    warnings.push(format!("BSP {}: a per-pixel lightmap bitmap would not decode", b.index));
                }
                (d, n, *s)
            }
            None => (None, None, 0.0),
        };
        out.bsps.push(ReachBspSampling { bsp: b.index, direction, intensity, scale, lighting });
    }
    out.lut = read_tag(p, &TagRef { group: "bitmap".into(), path: DIRECTION_LUT.into() }, &mut warnings).and_then(|t| direction_lut_read(&t)).unwrap_or_default();
    out.diffuse_table = read_tag(p, &TagRef { group: "bitmap".into(), path: DIFFUSE_TABLE.into() }, &mut warnings).and_then(|t| StoredTexels::from_tag(&t, 0));
    for sky in &level.scenario.skies {
        let light = sky.sky.as_ref().and_then(|s| render_model_of(p, s, &mut warnings)).map(|rm| reach_sky_lighting(&rm.root())).unwrap_or_default();
        out.skies.push(light);
    }
    out.warnings = warnings;
    out
}

/// What a sample hit and the light there.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachSample {
    pub terms: VmfTerms,
    /// 0 none; `0xFFBEEF00 | sky`; else an `stli` light's unique id.
    pub analytical_light_index: i32,
    pub point: RealPoint3d,
    /// The interpolated surface normal, in world space.
    pub normal: [f32; 3],
    pub bsp: BspIndex,
    pub cluster: Option<u16>,
    pub instance: Option<u16>,
    /// The hit material's albedo at the hit's UV (`sample_diffuse_textures`,
    /// [`crate::geometry::geometry_sampling::sample_diffuse_textures`]): zero
    /// when the sampling was loaded without albedo or the part names no
    /// material.
    pub albedo: [f32; 3],
}

/// How a sample ended (`e_geometry_sampler_outcome`, 2-reach §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachSampleOutcome {
    Success,
    NoHit,
    /// A surface was hit but its triangle or lightmap data could not be read.
    HitButFailure,
    /// The scenario names no `new lightmaps`: the built-in default sample.
    NoLightmaps,
    /// The hit BSP has no valid lightmap: the sky's default probe and sun.
    NoLightmapForBsp,
}

/// The vertex indices of the triangle whose last index is `last`
/// (Ares `geometry_sampling.cpp:223`: the mapping's first field is the
/// triangle's last index).
fn triangle(mesh: &LevelMesh, last: u32) -> Option<[usize; 3]> {
    let l = last as usize;
    let i = mesh.indices.get(l.checked_sub(2)?..=l)?;
    let tri = [i[0] as usize, i[1] as usize, i[2] as usize];
    tri.iter().all(|&v| v < mesh.vertices.len()).then_some(tri)
}

/// The first triangle of a run holding `point` (error above −1e-4), else
/// the best (Ares `:223–258`): `(mesh section, triangle, s, t, last index)`.
fn best_triangle<'m>(runs: &[(u32, u16)], mesh_of: &dyn Fn(u16) -> Option<&'m LevelMesh>, point: [f32; 3]) -> Option<(u16, [usize; 3], f32, f32, u32)> {
    let mut best: Option<(f32, u16, [usize; 3], f32, f32, u32)> = None;
    for &(last, section) in runs {
        let Some(mesh) = mesh_of(section) else { continue };
        let Some(tri) = triangle(mesh, last) else { continue };
        let p = tri.map(|i| {
            let v = mesh.vertices[i].position;
            [v.x, v.y, v.z]
        });
        let (epsilon, s, t) = point_in_triangle3d(point, p[0], p[1], p[2]);
        if best.as_ref().is_none_or(|b| epsilon > b.0) {
            best = Some((epsilon, section, tri, s, t, last));
            if epsilon > -0.0001 {
                break;
            }
        }
    }
    best.map(|(_, section, tri, s, t, last)| (section, tri, s, t, last))
}

/// The hit's albedo (module doc): the material of the part holding index
/// `last`, sampled at the triangle's interpolated texture coordinate.
fn hit_albedo(mappings: &LevelSampling, maps: &crate::geometry::geometry_sampling::BspSampling, mesh: &LevelMesh, last: u32, vx: &[crate::geometry::geometry_definitions::LevelVertex; 3], s: f32, t: f32) -> [f32; 3] {
    let uv = [shade(vx[0].texcoord.x, vx[1].texcoord.x, vx[2].texcoord.x, s, t), shade(vx[0].texcoord.y, vx[1].texcoord.y, vx[2].texcoord.y, s, t)];
    sample_diffuse_textures(maps, &mappings.textures, part_material(mesh, last), uv)
}

fn lerp_terms(a: &VmfTerms, b: &VmfTerms, c: &VmfTerms, s: f32, t: f32) -> VmfTerms {
    std::array::from_fn(|k| std::array::from_fn(|j| shade(a[k][j], b[k][j], c[k][j], s, t)))
}

/// A per-pixel texel's terms at `uv` (point sampled, clamped; MCC binds the
/// pair with clamp addressing, 1-reach §3.2).
fn texel_terms(bs: &ReachBspSampling, uv: [f32; 2]) -> Option<VmfTerms> {
    let (d, n) = (bs.direction.as_ref()?, bs.intensity.as_ref()?);
    let mask = d.texel_at(0, uv, false)?;
    let tex = [n.texel_at(0, uv, false)?, n.texel_at(1, uv, false)?, n.texel_at(2, uv, false)?];
    Some(decode_dual_vmf_texel(mask, tex, bs.scale))
}

/// Probe `i` of a per-vertex block, decoded.
fn per_vertex_terms(bs: &ReachBspSampling, lut: &[[f32; 3]], block: u16, probe: usize) -> Option<VmfTerms> {
    let buffer = bs.lighting.per_vertex.get(usize::from(block))?.as_ref()?;
    if probe >= buffer.probes {
        return None;
    }
    Some(decompress_per_vertex(fetch_per_vertex_bytes(&buffer.bytes, probe)?, lut, buffer.hdr_scale))
}

/// The sky's sample for a BSP with no lightmap: `default dual vmf` and sky
/// `k`'s sun (`0xFFBEEF00 | k`).
pub fn reach_sky_sample(sampling: &ReachSampling, sky: usize) -> Option<(VmfTerms, i32)> {
    let s = sampling.sky(sky);
    Some((s.dual_vmf?, SKY_ANALYTICAL_LIGHT | (sky as i32 & 0xFF)))
}

/// `c_geometry_sampler::sample` for Reach (X `0x82F49A08`; 2-reach §2.4): the
/// first front-facing structure or instance surface along `v` from `start`
/// and its light:
///
/// - cluster parts and per-pixel instances: the per-pixel texel at the hit's
///   lightmap UV; the analytical light is the BSP's default sky's
///   (`0xFFBEEF00 | default sky`) for a cluster, the record's for an
///   instance;
/// - per-vertex clusters (a part flagged `per vertex lightmap part`) and
///   instances: the three vertices' probes decoded and interpolated
///   `[inferred: the 360 interpolates the probe data; decoded terms are
///   interpolated here]`; a cluster's probe of vertex `j` is `j +
///   pervertex block offset` `[inferred]`;
/// - probe instances: the probe;
/// - a BSP with no valid lightmap: the sky (outcome `NoLightmapForBsp`).
///
/// Another object's cached light (the game's object hits) is not modelled:
/// rays meet only the level.
pub fn reach_sample(level: &Level, mappings: &LevelSampling, sampling: &ReachSampling, start: RealPoint3d, v: RealVector3d) -> (ReachSampleOutcome, Option<ReachSample>) {
    if level.scenario.lightmap.is_none() {
        return (ReachSampleOutcome::NoLightmaps, None);
    }
    let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
    let Some(hit) = level.collision.test_vector(level.active, start, v, flags) else { return (ReachSampleOutcome::NoHit, None) };
    let Some(loaded) = level.bsps.iter().find(|b| b.index == hit.bsp) else { return (ReachSampleOutcome::HitButFailure, None) };
    let default_sky = level.scenario.bsps.get(usize::from(hit.bsp)).and_then(|b| b.default_sky).map_or(0, usize::from);
    let mut out = ReachSample {
        terms: [[0.0; 4]; 4],
        analytical_light_index: 0,
        point: hit.point,
        normal: [hit.normal.i, hit.normal.j, hit.normal.k],
        bsp: hit.bsp,
        cluster: None,
        instance: hit.instance,
        albedo: [0.0; 3],
    };
    let (Some(bs), Some(maps)) = (sampling.bsp(hit.bsp), mappings.bsp(hit.bsp)) else { return (ReachSampleOutcome::HitButFailure, None) };
    if loaded.lightmap.is_none() {
        return match reach_sky_sample(sampling, default_sky) {
            Some((terms, light)) => {
                out.terms = terms;
                out.analytical_light_index = light;
                (ReachSampleOutcome::NoLightmapForBsp, Some(out))
            }
            None => (ReachSampleOutcome::HitButFailure, None),
        };
    }
    let sbsp = &loaded.structure;
    let meshes = &loaded.geometry.meshes;
    let pt = [hit.point.x, hit.point.y, hit.point.z];
    match hit.instance {
        Some(ii) => {
            let i = usize::from(ii);
            let Some(info) = sbsp.instances.get(i) else { return (ReachSampleOutcome::HitButFailure, None) };
            let Some(def) = info.definition else { return (ReachSampleOutcome::HitButFailure, None) };
            let Some(mesh) = sbsp.definitions.get(usize::from(def)).and_then(|d| d.mesh).and_then(|m| meshes.get(usize::from(m))) else {
                return (ReachSampleOutcome::HitButFailure, None);
            };
            let Some(d) = maps.definitions.get(usize::from(def)) else { return (ReachSampleOutcome::HitButFailure, None) };
            let (local, _) = to_local(&info.transform, pt, [0.0; 3]);
            let Some((_, tri, s, t, last)) = best_triangle(d.mapping.triangles(hit.surface), &|_| Some(mesh), [local.x, local.y, local.z]) else {
                return (ReachSampleOutcome::HitButFailure, None);
            };
            let vx = tri.map(|k| mesh.vertices[k]);
            out.albedo = hit_albedo(mappings, maps, mesh, last, &vx, s, t);
            let n = [
                shade(vx[0].normal.i, vx[1].normal.i, vx[2].normal.i, s, t),
                shade(vx[0].normal.j, vx[1].normal.j, vx[2].normal.j, s, t),
                shade(vx[0].normal.k, vx[1].normal.k, vx[2].normal.k, s, t),
            ];
            let m = &info.transform;
            out.normal = normalize3([0, 1, 2].map(|k| {
                let (f, l, u) = ([m.forward.i, m.forward.j, m.forward.k], [m.left.i, m.left.j, m.left.k], [m.up.i, m.up.j, m.up.k]);
                n[0] * f[k] + n[1] * l[k] + n[2] * u[k]
            }));
            let Some(&(lighting, analytical)) = bs.lighting.instances.get(i) else { return (ReachSampleOutcome::HitButFailure, None) };
            out.analytical_light_index = analytical;
            let terms = match lighting {
                ReachInstanceLighting::PerVertex { block, .. } => {
                    let [a, b, c] = tri.map(|k| per_vertex_terms(bs, &sampling.lut, block, k));
                    a.zip(b).zip(c).map(|((a, b), c)| lerp_terms(&a, &b, &c, s, t))
                }
                ReachInstanceLighting::Probe { terms, .. } => Some(terms),
                ReachInstanceLighting::PerPixel => loaded.lightmap.as_ref().and_then(|lm| lm.per_instance_uvs.get(i)).and_then(|u| {
                    let [a, b, c] = tri.map(|k| u.uvs.get(k).copied());
                    let (a, b, c) = (a?, b?, c?);
                    texel_terms(bs, [shade(a.x, b.x, c.x, s, t), shade(a.y, b.y, c.y, s, t)])
                }),
                ReachInstanceLighting::Default => None,
            };
            match terms {
                Some(terms) => {
                    out.terms = terms;
                    (ReachSampleOutcome::Success, Some(out))
                }
                None => (ReachSampleOutcome::HitButFailure, None),
            }
        }
        None => {
            let mesh_of = |section: u16| sbsp.clusters.get(usize::from(section)).and_then(|c| c.mesh).and_then(|m| meshes.get(usize::from(m)));
            let Some((section, tri, s, t, last)) = best_triangle(maps.structure.triangles(hit.surface), &mesh_of, pt) else {
                return (ReachSampleOutcome::HitButFailure, None);
            };
            let Some(mesh) = mesh_of(section) else { return (ReachSampleOutcome::HitButFailure, None) };
            out.cluster = Some(section);
            let vx = tri.map(|k| mesh.vertices[k]);
            out.albedo = hit_albedo(mappings, maps, mesh, last, &vx, s, t);
            out.normal = normalize3([
                shade(vx[0].normal.i, vx[1].normal.i, vx[2].normal.i, s, t),
                shade(vx[0].normal.j, vx[1].normal.j, vx[2].normal.j, s, t),
                shade(vx[0].normal.k, vx[1].normal.k, vx[2].normal.k, s, t),
            ]);
            out.analytical_light_index = SKY_ANALYTICAL_LIGHT | (default_sky as i32 & 0xFF);
            // The part holding the triangle's last index (the run's own
            // index-buffer position, as `find_render_method_index_from_collision`
            // finds the part).
            let per_vertex_part = mesh
                .parts
                .iter()
                .find(|p| (p.index_start..p.index_start + p.index_count).contains(&last))
                .is_some_and(|p| p.part_flags.per_vertex_lightmap_part);
            let terms = if per_vertex_part {
                bs.lighting.clusters.get(usize::from(section)).copied().flatten().and_then(|c| {
                    let off = c.offset.max(0) as usize;
                    let [a, b, cc] = tri.map(|k| per_vertex_terms(bs, &sampling.lut, c.block, k + off));
                    a.zip(b).zip(cc).map(|((a, b), cc)| lerp_terms(&a, &b, &cc, s, t))
                })
            } else {
                let uv = [
                    shade(vx[0].lightmap_texcoord.x, vx[1].lightmap_texcoord.x, vx[2].lightmap_texcoord.x, s, t),
                    shade(vx[0].lightmap_texcoord.y, vx[1].lightmap_texcoord.y, vx[2].lightmap_texcoord.y, s, t),
                ];
                texel_terms(bs, uv)
            };
            match terms {
                Some(terms) => {
                    out.terms = terms;
                    (ReachSampleOutcome::Success, Some(out))
                }
                None => (ReachSampleOutcome::HitButFailure, None),
            }
        }
    }
}

/// `c_geometry_sampler::sample_air_probes` (X `0x82F48480`; 2-reach §2.3
/// row 7): over the active BSPs' Lbsp `airprobes` whose `manual bsp flags`
/// are empty or meet `bsps`, up to the six nearest, weighted `1/max(d,
/// 0.01)³` and normalised; the 16 terms blended, the two direction triples
/// renormalised; the analytical light of the heaviest probe. `None` with no
/// probe.
pub fn reach_sample_air_probes(level: &Level, bsps: BspMask, point: RealPoint3d) -> Option<(VmfTerms, i32)> {
    let mut near: Vec<(f32, VmfTerms, i32)> = Vec::with_capacity(6);
    for a in level.bsps.iter().filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter()) {
        let flags = u32::from(a.manual_bsp_flags as u16);
        if flags != 0 && flags & bsps.0 == 0 {
            continue;
        }
        let Some((terms, light)) = a.probe.as_ref().and_then(reach_probe) else { continue };
        let d = a.position.distance_to(point);
        if near.len() < 6 {
            near.push((d, terms, light));
        } else if let Some((f, _)) = near.iter().enumerate().max_by(|x, y| x.1.0.total_cmp(&y.1.0))
            && d < near[f].0
        {
            near[f] = (d, terms, light);
        }
    }
    blend_air_probes(&near)
}

/// The blend of [`reach_sample_air_probes`] over `(distance, terms, light)`.
pub fn blend_air_probes(near: &[(f32, VmfTerms, i32)]) -> Option<(VmfTerms, i32)> {
    if near.is_empty() {
        return None;
    }
    let weights: Vec<f32> = near.iter().map(|(d, _, _)| 1.0 / d.max(0.01).powi(3)).collect();
    let total: f32 = weights.iter().sum();
    let mut out = [[0.0f32; 4]; 4];
    for ((_, terms, _), w) in near.iter().zip(&weights) {
        for k in 0..4 {
            for j in 0..4 {
                out[k][j] += terms[k][j] * w / total;
            }
        }
    }
    for k in [0, 2] {
        let d = normalize3([out[k][0], out[k][1], out[k][2]]);
        out[k][..3].copy_from_slice(&d);
    }
    let heaviest = weights.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    Some((out, near[heaviest].2))
}

/// `lights_sky_lighting_at_point_new` (X `0x82BD23D8`; 2-reach §2.3 row 8):
/// the sky of the point's cluster (its visible sky, the BSP's default sky
/// outside every cluster), its `default dual vmf` and sun.
pub fn reach_sky_lighting_at_point(level: &Level, sampling: &ReachSampling, point: RealPoint3d) -> Option<(VmfTerms, i32)> {
    let sky = match level.collision.cluster_at(level.active, point) {
        Some(c) => level.portals.visible_sky(c).and_then(|s| usize::try_from(s).ok()),
        None => None,
    }
    .or_else(|| level.bsps.first().and_then(|b| level.scenario.bsps.get(usize::from(b.index))?.default_sky.map(usize::from)))
    .unwrap_or(0);
    reach_sky_sample(sampling, sky)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_air_probe_blend_weights_by_inverse_cube() {
        let probe = |c: f32, dir: [f32; 3]| -> VmfTerms { [[dir[0], dir[1], dir[2], 1.0], [c, c, c, 1.0], [dir[0], dir[1], dir[2], 1.0], [c, c, c, 0.0]] };
        // One at 1 wu (colour 1), one at 2 wu (colour 9): weights 1 and 1/8.
        let (t, light) = blend_air_probes(&[(1.0, probe(1.0, [0.0, 0.0, 1.0]), 7), (2.0, probe(9.0, [1.0, 0.0, 0.0]), 9)]).unwrap();
        let expect = (1.0 * 1.0 + 9.0 / 8.0) / (1.0 + 1.0 / 8.0);
        assert!((t[1][0] - expect).abs() < 1e-5);
        // Directions renormalised; the heaviest probe's light.
        let len = (t[0][0] * t[0][0] + t[0][1] * t[0][1] + t[0][2] * t[0][2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert_eq!(light, 7);
        // The disagreeing weighting (1/d) would give another colour.
        let wrong = (1.0 + 9.0 / 2.0) / 1.5;
        assert!((t[1][0] - wrong).abs() > 0.5);
        assert!(blend_air_probes(&[]).is_none());
    }
}
