//! What happens to instanced geometry across the trip.
//!
//! Diagnostic. Run with `cargo run --release --example instanced_geometry_probe [probe…]`.
//! `axis_flip_face_normal_correlation` measures the inverted-span winding
//! swap (E04-a-S9-02) over every kit whose `BLAM_TEST_*` root is set.
//!
//! The round-trip test keeps `instanced_geometry` off because the
//! geometry does not come back unchanged with it on. This one turns it
//! on and asks what specifically differs, which is the thing that has to
//! be known before it can be fixed.

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::PathBuf;

use blam_tags::ass::{AssFile, AssObjectPayload};
use blam_tags::sbsp_import::{mesh_role, MeshRole, SbspOptions};
use blam_tags::TagFile;
use common::placed::{placed_scene, worst_point_distance};

fn schema() -> PathBuf {
    common::definitions("halo3_mcc").join("scenario_structure_bsp.json")
}

/// A render mesh: its vertices and triangles.
type Mesh<'a> = (&'a [blam_tags::ass::AssVertex], &'a [blam_tags::ass::AssTriangle]);

fn render_meshes(ass: &AssFile) -> Vec<Mesh<'_>> {
    ass.objects
        .iter()
        .filter_map(|o| match &o.payload {
            AssObjectPayload::Mesh { vertices, triangles }
                if !vertices.is_empty() && !triangles.is_empty() =>
            {
                let role = mesh_role(ass, triangles);
                (role == MeshRole::Render).then_some((vertices.as_slice(), triangles.as_slice()))
            }
            _ => None,
        })
        .collect()
}

/// The object index of each render mesh, in the same order.
fn render_object_indices(ass: &AssFile) -> Vec<usize> {
    ass.objects
        .iter()
        .enumerate()
        .filter_map(|(i, o)| match &o.payload {
            AssObjectPayload::Mesh { vertices, triangles }
                if !vertices.is_empty() && !triangles.is_empty() =>
            {
                let role = mesh_role(ass, triangles);
                (role == MeshRole::Render).then_some(i)
            }
            _ => None,
        })
        .collect()
}

/// A mesh's shape, independent of where it sits: vertex and triangle
/// counts, and its extent. Enough to pair a mesh with itself across the
/// trip without assuming the order held.
fn shape(m: &Mesh<'_>) -> (usize, usize) {
    (m.0.len(), m.1.len())
}

fn centre(m: &Mesh<'_>) -> [f32; 3] {
    let inv = 1.0 / m.0.len().max(1) as f32;
    m.0.iter().fold([0.0f32; 3], |a, v| {
        [a[0] + v.position.x * inv, a[1] + v.position.y * inv, a[2] + v.position.z * inv]
    })
}

fn what_differs_about_instanced_geometry() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };
    let schema = schema();
    let limit: usize =
        std::env::var("BLAM_SBSP_MODELS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);

    for path in common::walk(&kit.tags(), "scenario_structure_bsp").iter().take(limit) {
        let name = path.file_name().unwrap_or_default().to_string_lossy().to_string();
        let Ok(tag) = TagFile::read(path) else { continue };
        let Ok(source) = AssFile::from_scenario_structure_bsp(&tag) else { continue };

        let opts = SbspOptions { instanced_geometry: true };
        let (built, report) =
            match blam_tags::sbsp_import::structure_bsp_from_ass_with(&source, &schema, opts) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{name}: refused — {e}");
                    continue;
                }
            };
        let Ok(bytes) = built.write_to_bytes() else { continue };
        let Ok(reread) = TagFile::read_from_bytes(&bytes) else { continue };
        let Ok(back) = AssFile::from_scenario_structure_bsp(&reread) else { continue };

        let a = render_meshes(&source);
        let obj_index = render_object_indices(&source);
        let b = render_meshes(&back);
        eprintln!(
            "{name}: {} meshes in, {} out; {} definitions, {} placements",
            a.len(),
            b.len(),
            report.instance_definitions,
            report.instance_placements
        );

        // Matched on content, within the tolerance the trip actually
        // has, and against every candidate rather than the first.
        //
        // Two wrong instruments were tried before this one. Pairing by
        // vertex and triangle counts mispairs whenever a scene holds
        // several meshes the same size — a level full of repeated props
        // does constantly — and then reports the mismatch it caused
        // itself. Keying on exact float bits fails everything, because
        // positions go to world units and back and land a fraction of a
        // millimetre away; it called `anchor_point` broken, and that
        // scene has no instanced geometry at all.
        //
        // So: group the returned meshes by shape, and for each source
        // mesh accept any unused candidate whose vertices, texture
        // coordinates and triangles all agree.
        let same = |x: &Mesh<'_>, y: &Mesh<'_>| -> bool {
            if x.0.len() != y.0.len() || x.1.len() != y.1.len() {
                return false;
            }
            for (p, q) in x.0.iter().zip(y.0.iter()) {
                if (p.position.x - q.position.x).abs() > 0.05
                    || (p.position.y - q.position.y).abs() > 0.05
                    || (p.position.z - q.position.z).abs() > 0.05
                {
                    return false;
                }
                if let (Some(u1), Some(u2)) = (p.uvs.first(), q.uvs.first())
                    && ((u1.x - u2.x).abs() > 1e-4 || (u1.y - u2.y).abs() > 1e-4) {
                        return false;
                    }
            }
            x.1.iter().zip(y.1.iter()).all(|(p, q)| p.v == q.v && p.material == q.material)
        };

        let mut by_shape: std::collections::HashMap<(usize, usize), Vec<usize>> =
            Default::default();
        for (j, m) in b.iter().enumerate() {
            by_shape.entry(shape(m)).or_default().push(j);
        }
        let mut used = vec![false; b.len()];
        let mut unpaired = 0usize;
        let mut shown = 0usize;
        for (i, m) in a.iter().enumerate() {
            let hit = by_shape
                .get(&shape(m))
                .and_then(|cands| cands.iter().copied().find(|&j| !used[j] && same(m, &b[j])));
            match hit {
                Some(j) => used[j] = true,
                None => {
                    unpaired += 1;
                    if shown < 5 {
                        let c = centre(m);
                        let obj = obj_index.get(i).copied().unwrap_or(usize::MAX);
                        let places: Vec<&blam_tags::ass::AssInstance> = source
                            .instances
                            .iter()
                            .filter(|inst| inst.object_index == obj as i32)
                            .collect();
                        let moved = places.iter().any(|inst| {
                            blam_tags::math::RealOrientation {
                                rotation: inst.local_rotation,
                                translation: inst.local_translation,
                                scale: inst.local_scale,
                            }
                            .moves(1e-5)
                        });
                        // Does another source mesh carry the same
                        // geometry? The exporter collapses definitions
                        // whose vertex and triangle data match, so a twin
                        // is the difference between "lost" and "merged".
                        let twins = a
                            .iter()
                            .enumerate()
                            .filter(|(k, o)| *k != i && same(m, o))
                            .count();
                        let twins_no_uv = a
                            .iter()
                            .enumerate()
                            .filter(|(k, o)| {
                                *k != i
                                    && o.0.len() == m.0.len()
                                    && o.1.len() == m.1.len()
                                    && o.0.iter().zip(m.0.iter()).all(|(p, q)| {
                                        (p.position.x - q.position.x).abs() <= 0.05
                                            && (p.position.y - q.position.y).abs() <= 0.05
                                            && (p.position.z - q.position.z).abs() <= 0.05
                                    })
                                    && o.1.iter().zip(m.1.iter()).all(|(p, q)| p.v == q.v)
                            })
                            .count();
                        eprintln!(
                            "  source mesh {i} (object {obj}): {twins} exact twins, {twins_no_uv} twins ignoring UVs; {} verts {} tris at ({:.1},{:.1},{:.1}); {} placements, moved={moved} — did not come back",
                            m.0.len(),
                            m.1.len(),
                            c[0],
                            c[1],
                            c[2],
                            places.len()
                        );
                        shown += 1;
                    }
                }
            }
        }
        let unmatched_returned = used.iter().filter(|u| !**u).count();
        // And the check that matters: the same scene, placed.
        let (ps, pb) = (placed_scene(&source), placed_scene(&back));
        // Paired by shape and then by best fit, and reported as a
        // distance. A quantised key only says "different"; what matters
        // is whether a prop is a rounding error away from where it was
        // or somewhere else entirely.
        let mut taken = vec![false; pb.len()];
        let mut worst = 0.0f32;
        let mut unplaced = 0usize;
        for placed in &ps {
            let mut best: Option<(usize, f32)> = None;
            for (j, b) in pb.iter().enumerate() {
                if taken[j] || b.vertex_count != placed.vertex_count || b.triangle_count != placed.triangle_count {
                    continue;
                }
                let d = worst_point_distance(placed, b);
                if best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((j, d));
                }
            }
            match best {
                Some((j, d)) => {
                    taken[j] = true;
                    worst = worst.max(d);
                }
                None => {
                    unplaced += 1;
                    if let Some(inst) =
                        source.instances.iter().find(|i| i.unique_id.max(0) as usize == placed.unique_id)
                    {
                        let q = &inst.local_rotation;
                        let t = &inst.local_translation;
                        eprintln!(
                            "    unplaced: object {} shape {}v/{}t scale {:.4} quat ({:.4},{:.4},{:.4},{:.4}) pos ({:.1},{:.1},{:.1})",
                            inst.object_index, placed.vertex_count, placed.triangle_count, inst.local_scale, q.i, q.j, q.k, q.w, t.x, t.y, t.z
                        );
                    }
                }
            }
        }
        eprintln!(
            "  placed scene: {} in, {} out; {unplaced} unplaced, worst vertex moved {worst:.4} cm",
            ps.len(),
            pb.len()
        );
        eprintln!("  {unpaired} source meshes did not come back; {unmatched_returned} returned meshes matched nothing");
    }
}

/// The face-normal correlation the strip/list probe used, over every
/// instanced-geometry definition whose compression bounds have an odd
/// number of inverted spans (`max < min`), the case the exporter's
/// `compute_axis_flip` used to swap the winding of (E04-a-S9-02; deleted
/// after this probe found no such definition in any kit).
///
/// For each such definition the exported object's triangles (as exported)
/// are compared with the stored vertex normals:
/// the mean over triangles of the sign of `face normal · mean vertex
/// normal`. About +1 means the exported winding agrees with the normals, so
/// the swap is right; about -1 means the swap turned the definition inside
/// out. Definitions with no inverted span are the control. Walks every kit
/// whose `BLAM_TEST_*` variable is set (H3EK, ODSTEK, HREK, H4EK); prints
/// `skipped:` and exits nonzero when none is.
fn axis_flip_face_normal_correlation() {
    use blam_tags::geometry::read_compression_bounds_at;
    let kits = ["BLAM_TEST_H3EK", "BLAM_TEST_ODSTEK", "BLAM_TEST_HREK", "BLAM_TEST_H4EK"];
    let mut any_kit = false;
    for env in kits {
        let Some(root) = std::env::var_os(env).map(PathBuf::from) else {
            eprintln!("  {env}: not set");
            continue;
        };
        any_kit = true;
        let tags = root.join("tags");
        let (mut bsps, mut exported, mut defs_total, mut defs_compressed) = (0usize, 0usize, 0usize, 0usize);
        let (mut inverted_any, mut inverted_odd) = (0usize, 0usize);
        let (mut odd_sum, mut odd_tris) = (0.0f64, 0usize);
        let (mut ctl_sum, mut ctl_tris) = (0.0f64, 0usize);
        let mut no_defs_path = 0usize;
        let mut rows: Vec<String> = Vec::new();
        for path in common::walk(&tags, "scenario_structure_bsp") {
            let Ok(tag) = TagFile::read(&path) else { continue };
            bsps += 1;
            let tag_root = tag.root();
            let Some(defs) = tag_root
                .field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
                .and_then(|f| f.as_block())
            else {
                no_defs_path += 1;
                continue;
            };
            let Some(meshes) = tag_root.field_path("render geometry/meshes").and_then(|f| f.as_block()) else { continue };
            let comp_count =
                tag_root.field_path("render geometry/compression info").and_then(|f| f.as_block()).map_or(0, |b| b.len());
            // Per definition: whether its bounds have an odd number of inverted spans.
            let mut odd: Vec<Option<bool>> = vec![None; defs.len()];
            for (di, slot) in odd.iter_mut().enumerate() {
                let def = defs.element(di).expect("in range");
                defs_total += 1;
                let mesh_idx = def.read_int_any("mesh index").unwrap_or(-1);
                let comp_idx = def.read_int_any("compression index").unwrap_or(0).max(0) as usize;
                if mesh_idx < 0 || mesh_idx as usize >= meshes.len() || mesh_idx as usize >= comp_count {
                    continue;
                }
                let mesh = meshes.element(mesh_idx as usize).expect("in range");
                let b = read_compression_bounds_at(&tag_root, comp_idx).for_mesh(&mesh);
                if !b.pos_compressed {
                    continue;
                }
                defs_compressed += 1;
                let flips = (b.px_max < b.px_min) as u32 + (b.py_max < b.py_min) as u32 + (b.pz_max < b.pz_min) as u32;
                if flips > 0 {
                    inverted_any += 1;
                }
                if flips % 2 == 1 {
                    inverted_odd += 1;
                }
                *slot = Some(flips % 2 == 1);
            }
            let Ok(ass) = AssFile::from_scenario_structure_bsp(&tag) else { continue };
            exported += 1;
            // Each placement's ASS instance, matched by name in order, gives
            // the definition's exported object.
            let Some(placements) = tag_root.field_path("instanced geometry instances").and_then(|f| f.as_block()) else {
                continue;
            };
            let mut object_of_def: Vec<Option<usize>> = vec![None; defs.len()];
            let mut cursor = 0usize;
            for ii in 0..placements.len() {
                let inst = placements.element(ii).expect("in range");
                let def_idx = inst.read_int_any("instance definition").unwrap_or(-1);
                if def_idx < 0 || def_idx as usize >= defs.len() {
                    continue;
                }
                let name = inst.read_string_id("name").unwrap_or_else(|| format!("instance_{ii}"));
                if let Some(offset) = ass.instances[cursor..].iter().position(|i| i.name == name) {
                    cursor += offset;
                    let object = ass.instances[cursor].object_index;
                    cursor += 1;
                    if object >= 0 {
                        object_of_def[def_idx as usize] = Some(object as usize);
                    }
                }
            }
            let name = path.strip_prefix(&tags).unwrap_or(&path).display().to_string();
            for (di, object) in object_of_def.iter().enumerate() {
                let (Some(object), Some(is_odd)) = (object, odd[di]) else { continue };
                let Some(o) = ass.objects.get(*object) else { continue };
                let AssObjectPayload::Mesh { vertices, triangles } = &o.payload else { continue };
                let (mut sum, mut n) = (0.0f64, 0usize);
                for t in triangles {
                    let [Some(a), Some(b), Some(c)] = t.v.map(|i| vertices.get(i as usize)) else { continue };
                    let e1 = [b.position.x - a.position.x, b.position.y - a.position.y, b.position.z - a.position.z];
                    let e2 = [c.position.x - a.position.x, c.position.y - a.position.y, c.position.z - a.position.z];
                    let face = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
                    let normal = [
                        a.normal.i + b.normal.i + c.normal.i,
                        a.normal.j + b.normal.j + c.normal.j,
                        a.normal.k + b.normal.k + c.normal.k,
                    ];
                    let dot = face[0] * normal[0] + face[1] * normal[1] + face[2] * normal[2];
                    if dot == 0.0 || !dot.is_finite() {
                        continue;
                    }
                    sum += dot.signum() as f64;
                    n += 1;
                }
                if is_odd {
                    odd_sum += sum;
                    odd_tris += n;
                    if n > 0 {
                        rows.push(format!("    {name} def {di}: {n} triangles, correlation {:+.3} as exported", sum / n as f64));
                    }
                } else {
                    ctl_sum += sum;
                    ctl_tris += n;
                }
            }
        }
        println!(
            "{env}: {bsps} sbsp read, {exported} exported, {no_defs_path} without the H3 definitions path; {defs_total} definitions, {defs_compressed} position-compressed, {inverted_any} with an inverted span, {inverted_odd} with an odd number (the flipped case)"
        );
        let mean = |s: f64, n: usize| if n == 0 { f64::NAN } else { s / n as f64 };
        println!(
            "  flipped definitions: {odd_tris} triangles, correlation {:+.4} as exported (so {:+.4} without the swap)",
            mean(odd_sum, odd_tris),
            -mean(odd_sum, odd_tris)
        );
        println!("  control (no odd inversion): {ctl_tris} triangles, correlation {:+.4}", mean(ctl_sum, ctl_tris));
        for row in rows.iter().take(40) {
            println!("{row}");
        }
    }
    if !any_kit {
        eprintln!("skipped: no BLAM_TEST_H3EK/ODSTEK/HREK/H4EK");
        std::process::exit(1);
    }
}

fn main() {
    common::run_probes(&[
        ("what_differs_about_instanced_geometry", what_differs_about_instanced_geometry),
        ("axis_flip_face_normal_correlation", axis_flip_face_normal_correlation),
    ]);
}
