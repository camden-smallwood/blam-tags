//! Halo 2 level geometry: sections, and the lightmap tag's copy swapped in
//! where its checksum matches. No Ares counterpart. Owned by package E-B.
//!
//! A section is `raw vertices` (196 bytes each in the tag), `strip indices`
//! and `parts`. The game builds its vertex buffers from the raw vertices at
//! load (`geometry_section_build_vertex_buffers` M `0x5DA530`), so a loose
//! tag holds everything as blocks (1-h2 §2.3). Structure parts are always
//! triangle **lists**: the rasteriser picks strips only for a render-visible
//! record with flag `0x200`, which structure and instance records never carry
//! (`visibility_collection_get_section_flags` M `0x57C0A0`), and every kit
//! part sets `override triangle list` besides (5-h2 §C1).

use blam_tags::TagStruct;
use blam_tags::math::RealPlane3d;
use blam_tags::render_model::{GeometryPartType, MeshVertexType, RenderMeshSubpart, SortingPosition};

use crate::geometry::geometry_definitions::{LevelMesh, LevelPart, LevelVertex, MeshOwner, PartFlagsByName};

/// What a section's parts and lighting streams held, for the census.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SectionStats {
    pub parts: usize,
    /// Parts with `override triangle list` set.
    pub list_parts: usize,
    /// Parts whose triangles named a vertex past the section's.
    pub dropped_triangles: usize,
    /// `section lighting flags`: `has lm texcoords`, `has lm inc. rad.`,
    /// `has lm colors`.
    pub has_lightmap_texcoords: bool,
    pub has_incident_radiosity: bool,
    pub has_lightmap_colors: bool,
}

/// One section as a [`LevelMesh`]. `info` is the section's `section info`
/// (or the lightmap copy's `geometry info`), which holds its lighting flags.
/// A vertex's [`LevelVertex::color`] is its `primary lightmap incident
/// direction` (the attribute `incident radiosity`, whose length is the
/// accuracy; 1-h2 §3.5): the per-vertex stream the world's lightmap pass
/// draws with.
pub fn read_section(section: &TagStruct<'_>, info: Option<&TagStruct<'_>>, owner: MeshOwner) -> (LevelMesh, SectionStats) {
    let mut stats = SectionStats::default();
    if let Some(info) = info {
        let flags = info.read_flag_names("section lighting flags").unwrap_or_default();
        let has = |name: &str| flags.iter().any(|(_, n)| n.eq_ignore_ascii_case(name));
        stats.has_lightmap_texcoords = has("has lm texcoords");
        stats.has_incident_radiosity = has("has lm inc. rad.");
        stats.has_lightmap_colors = has("has lm colors");
    }
    let vertices: Vec<LevelVertex> = section
        .field("raw vertices")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|v| LevelVertex {
                    position: v.read_point3d("position"),
                    texcoord: v.read_point2d("texcoord"),
                    normal: v.read_vec3("normal"),
                    tangent: v.read_vec3("tangent"),
                    binormal: v.read_vec3("binormal"),
                    lightmap_texcoord: v.read_point2d("primary lightmap texcoord"),
                    color: v.read_vec3("primary lightmap incident direction"),
                    texcoord1: blam_tags::math::RealPoint2d::ZERO,
                })
                .collect()
        })
        .unwrap_or_default();
    // `index` is a short: vertex 32,768 and up reads back negative and is
    // masked back to its sixteen bits.
    let strip: Vec<u32> = section
        .field("strip indices")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|e| e.read_int_any("index").unwrap_or(0) as u16 as u32).collect())
        .unwrap_or_default();

    let mut indices = Vec::with_capacity(strip.len());
    let mut parts = Vec::new();
    let mut subparts = Vec::new();
    let subpart_block = section.field("subparts").and_then(|f| f.as_block());
    if let Some(part_block) = section.field("parts").and_then(|f| f.as_block()) {
        for (pi, part) in part_block.iter().enumerate() {
            stats.parts += 1;
            let flags = part.read_flag_names("flags").unwrap_or_default();
            let override_list = flags.iter().any(|(_, n)| n.eq_ignore_ascii_case("override triangle list"));
            if override_list {
                stats.list_parts += 1;
            }
            let start = part.read_int_any("strip start index").unwrap_or(0) as u16 as usize;
            let length = part.read_int_any("strip length").unwrap_or(0) as u16 as usize;
            let index_start = indices.len() as u32;
            let end = start.saturating_add(length).min(strip.len());
            // The section's own index run, kept as triples; a triangle naming
            // a vertex the section lacks is dropped whole.
            let mut map_start = None;
            if start < end {
                for tri in strip[start..end].as_chunks::<3>().0 {
                    if tri.iter().any(|&v| v as usize >= vertices.len()) {
                        stats.dropped_triangles += 1;
                        continue;
                    }
                    indices.extend_from_slice(tri);
                }
                map_start = Some(start);
            }
            let index_count = indices.len() as u32 - index_start;
            // Subparts index the section's strip indices; carried as spans of
            // this mesh's list where the part kept every triangle.
            let first = part.read_int_any("first subpart index").unwrap_or(0).max(0) as usize;
            let count = part.read_int_any("subpart count").unwrap_or(0).max(0) as usize;
            if let (Some(sb), Some(map_start)) = (subpart_block.as_ref(), map_start)
                && index_count as usize == end - start
            {
                for k in first..first + count {
                    let Some(sp) = sb.element(k) else { break };
                    let s = sp.read_int_any("indices_start_index").unwrap_or(0) as u16 as usize;
                    let l = sp.read_int_any("indices_length").unwrap_or(0) as u16 as usize;
                    if s >= map_start && s + l <= end {
                        subparts.push(RenderMeshSubpart {
                            part_index: pi as u32,
                            index_start: index_start + (s - map_start) as u32,
                            index_count: l as u32,
                        });
                    }
                }
            }
            let position = part.read_point3d("position");
            parts.push(LevelPart {
                material: part.read_int_any("material").unwrap_or(0).max(0) as u16,
                index_start,
                index_count,
                part_type: GeometryPartType::from_raw(part.read_int_any("type").unwrap_or(0) as i8),
                part_flags: PartFlagsByName { override_triangle_list: override_list, ..PartFlagsByName::default() },
                sort: Some(SortingPosition {
                    plane: RealPlane3d::default(),
                    position,
                    radius: 0.0,
                    node_indices: [0; 4],
                    node_weights: [0.0; 3],
                }),
            });
        }
    }
    let vertex_type = match owner {
        MeshOwner::Cluster(_) => MeshVertexType::World,
        MeshOwner::InstanceDefinition(_) => MeshVertexType::Rigid,
    };
    let mesh = LevelMesh {
        vertices,
        indices,
        parts,
        subparts,
        vertex_type,
        prt: None,
        owner,
        per_vertex_lighting_offset: None,
    };
    (mesh, stats)
}

/// A bucket raw vertex's colour and incident direction as six `f32`s.
pub fn bucket_vertex(v: &TagStruct<'_>) -> [f32; 6] {
    let c = v.read_rgb("primary lightmap color");
    let d = v.read_vec3("primary lightmap incident direction");
    [c.red, c.green, c.blue, d.i, d.j, d.k]
}

// Halo 2 precomputed radiance transfer: what the `sh prt` layer needs that a
// tag only holds in raw form. The game turns the render_model's `PRT info`
// into per-vertex data and per-cluster constants at load; see
// `prt_project_cluster_basis` and `prt_setup_draw`.

use std::collections::HashMap;

use blam_tags::{RenderMesh, RenderModel, TagFile};

use crate::render::render_globals_dx9::DEFAULT_AMBIENT;
use crate::render::render_globals_dx9::DEFAULT_DIRECT_COLOR;
use crate::render::render_globals_dx9::DEFAULT_INDIRECT_COLOR;
use crate::render::render_globals_dx9::DEFAULT_INDIRECT_VECTOR;
use crate::render::render_lights_dx9::DEFAULT_LIGHTS;
use crate::render::render_lights_dx9::light_direction;

/// `info->m_sh_order` is asserted to be 3 in the game.
const SH_ORDER: i128 = 3;
const SH_COEFFICIENTS: usize = 9;
/// Red, green and blue coefficients, for the mean and for each PCA vector.
const CLUSTER_VECTOR: usize = SH_COEFFICIENTS * 3;
/// `pca data offset` counts floats: a cluster id and four weights a vertex.
const VERTEX_FLOATS: usize = 5;
/// The vertex stage takes exactly four PCA vectors, in one `vec4` each.
const PCA_VECTORS: usize = 4;
/// Mean, then red, green and blue weights.
#[cfg(test)]
const CLUSTER_REGISTERS: usize = 4;
/// The size of the vertex stage's constant array: ten clusters on each of the
/// scarab's three LODs, the most in the kit. Beside the bone palette, twice
/// this is more than a driver links.
pub const H2_PRT_REGISTERS: usize = 120;

/// What a model's `sh prt` passes draw with.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H2Prt {
    /// Parallel to the preview's vertices: cluster, then four PCA weights.
    /// Clusters count across LODs, which each have their own basis.
    pub vertices: Vec<[f32; VERTEX_FLOATS]>,
    pub clusters: Vec<[f32; 4]>,
    pub light: [f32; 3],
    /// Every LOD's clusters in order, for lighting them again.
    basis: Vec<f32>,
}

impl H2Prt {
    /// Stay parallel to vertices that have none of this.
    pub fn pad(&mut self, count: usize) {
        self.vertices
            .resize(self.vertices.len() + count, [0.0; VERTEX_FLOATS]);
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

    /// The constants of every cluster under lighting already in SH (F16
    /// H2-MAT, the level's probes): `prt_project_cluster_basis` of the
    /// coefficients as given, nothing added.
    pub fn clusters_from_sh(&self, sh: &[[f32; SH_COEFFICIENTS]; 3]) -> Vec<[f32; 4]> {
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
pub fn sh_rotate(sh: &[[f32; SH_COEFFICIENTS]; 3], rotation: [[f32; 3]; 3]) -> [[f32; SH_COEFFICIENTS]; 3] {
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

/// `sh_evaluate_direction`, for order 3.
fn sh_evaluate(direction: [f32; 3]) -> [f32; SH_COEFFICIENTS] {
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
fn sh_project(lights: &[H2PrtLight]) -> [[f32; SH_COEFFICIENTS]; 3] {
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

fn reals(info: &TagStruct<'_>, block: &str, field: &str) -> Option<Vec<f32>> {
    let block = info.field(block)?.as_block()?;
    block
        .iter()
        .map(|element| element.read_real(field))
        .collect()
}

/// A render model's PRT data, lit by the default lights' two directions.
pub fn read_model_prt(
    tag: &TagFile,
    model: &RenderModel,
    meshes: &[RenderMesh],
) -> Option<H2Prt> {
    read_h2_prt(tag, model, meshes, &h2_prt_lights())
}

/// Read a Halo 2 render_model's PRT data, walking `meshes` in the order the
/// preview appended them. `None` for a model without any, and for one whose
/// data does not fit what the vertex stage takes.
pub fn read_h2_prt(
    tag: &TagFile,
    model: &RenderModel,
    meshes: &[RenderMesh],
    lights: &[H2PrtLight],
) -> Option<H2Prt> {
    let root = tag.root();
    let info = root.field("PRT info")?.as_block()?;
    let info = info.element(0)?;
    if info.read_int_any("SH Order*")? != SH_ORDER
        || info.read_int_any("pca vectors per cluster*")? != PCA_VECTORS as i128
    {
        return None;
    }
    let cluster_count = usize::try_from(info.read_int_any("num of clusters*")?).ok()?;
    let basis = reals(&info, "cluster basis*", "basis data")?;
    let raw = reals(&info, "raw_pca_data*", "raw pca data")?;
    let light_coefficients = sh_project(lights);
    // The counts and offsets are the tag's, so the sums are checked: a
    // corrupt one makes no PRT rather than a wrapped slice.
    let cluster_floats = cluster_count.checked_mul(CLUSTER_VECTOR * (PCA_VECTORS + 1))?;

    let mut clusters = Vec::new();
    let mut all_basis = Vec::new();
    // Section index to where its data starts and the first cluster of its LOD.
    let mut sections = HashMap::new();
    let lods = info.field("lod info*")?.as_block()?;
    for lod_index in 0..lods.len() {
        let lod = lods.element(lod_index)?;
        let offset = usize::try_from(lod.read_int_any("cluster offset*")?).ok()?;
        let first_cluster = lod_index.checked_mul(cluster_count)?;
        let lod_basis = basis.get(offset..offset.checked_add(cluster_floats)?)?;
        all_basis.extend_from_slice(lod_basis);
        clusters.extend(cluster_constants(lod_basis, &light_coefficients));
        let block = lod.field("section info*")?.as_block()?;
        for index in 0..block.len() {
            let section = block.element(index)?;
            sections.insert(
                usize::try_from(section.read_int_any("section index*")?).ok()?,
                (
                    usize::try_from(section.read_int_any("pca data offset*")?).ok()?,
                    first_cluster,
                ),
            );
        }
    }
    if clusters.len() > H2_PRT_REGISTERS {
        return None;
    }

    let mut vertices = Vec::new();
    for (_, _, mesh_index) in crate::models::render_models::mesh_order(model, meshes.len()) {
        let section = sections.get(&mesh_index);
        for vertex in 0..meshes[mesh_index].vertices.len() {
            let floats = section.and_then(|(offset, first_cluster)| {
                let start = vertex
                    .checked_mul(VERTEX_FLOATS)
                    .and_then(|step| offset.checked_add(step))?;
                let data = raw.get(start..start.checked_add(VERTEX_FLOATS)?)?;
                Some([
                    data[0] + *first_cluster as f32,
                    data[1],
                    data[2],
                    data[3],
                    data[4],
                ])
            });
            vertices.push(floats.unwrap_or_default());
        }
    }
    Some(H2Prt {
        vertices,
        clusters,
        light: lights.first()?.direction,
        basis: all_basis,
    })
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

/// What a PRT object's `sh prt` passes read (F16 H2-MAT,
/// `prt_build_cluster_constants` M `0x6CB6E0`, `prt_setup_draw` M
/// `0x6CC030`): its clusters projected from the level probe at its origin
/// (rotated into the model's frame), and that probe's `bump direction`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H2PrtLighting {
    pub clusters: Vec<[f32; 4]>,
    pub light: [f32; 3],
}

/// A PRT object's lighting (F16 H2-MAT, `prt_build_cluster_constants` M
/// `0x6CB6E0`): the probe sample at its origin, rotated into the model's
/// frame by its placement's rotation, projected on every cluster; the
/// probe's bump direction as `c68`. `[divergence: the game samples at each
/// section's node and rotates by that node; a level object at rest is
/// sampled at its origin with its placement's rotation]`.
pub fn h2_prt_lighting(prt: &H2Prt, probes: &[crate::structures::structures_halo2::H2Probe], transform: &[f32; 12]) -> Option<H2PrtLighting> {
    let (sh, bump) = crate::structures::structures_halo2::h2_probe_sample(probes, [transform[9], transform[10], transform[11]])?;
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

    /// F16 H2-MAT: SH lighting rotated into a model's frame is the light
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
