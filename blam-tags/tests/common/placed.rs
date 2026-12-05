//! A structure BSP's scene as placed, for comparing two exports of it.

use blam_tags::ass::{AssFile, AssObjectPayload};
use blam_tags::math::RealPoint3d;
use blam_tags::sbsp_import::{mesh_role, MeshRole};

/// One instance of a render mesh, its geometry carried through the
/// instance's own transform.
///
/// This is the invariant, not object-for-object equality. A level repeats
/// a prop; the trip through world units quantises two near-identical
/// copies onto the same values, and they merge into one definition placed
/// twice. That is what instancing is for and the scene is unchanged: only
/// the object count moved. Comparing placed geometry sees through that and
/// still catches a prop that went missing or landed somewhere else.
///
/// Each placement also carries its texture coordinates and its triangles
/// as `(corners, material name)`, the corners rotated to start at the
/// smallest index so the order of a triangle's corners (its winding)
/// survives the comparison while where its listing starts does not.
pub struct Placed {
    /// The instance's `unique_id`, 0 when it has none.
    pub unique_id: usize,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub points: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    pub triangles: Vec<([u32; 3], String)>,
}

/// Every instance of a render mesh in `ass`, placed.
pub fn placed_scene(ass: &AssFile) -> Vec<Placed> {
    let mut out = Vec::new();
    for inst in &ass.instances {
        let Ok(object) = usize::try_from(inst.object_index) else { continue };
        let Some(o) = ass.objects.get(object) else { continue };
        let AssObjectPayload::Mesh { vertices, triangles } = &o.payload else { continue };
        if vertices.is_empty() || triangles.is_empty() || mesh_role(ass, triangles) != MeshRole::Render {
            continue;
        }
        let (s, t) = (inst.local_scale, &inst.local_translation);
        let points = vertices
            .iter()
            .map(|v| {
                let p = RealPoint3d { x: v.position.x * s, y: v.position.y * s, z: v.position.z * s };
                let r = inst.local_rotation.rotate_point(p);
                [r.x + t.x, r.y + t.y, r.z + t.z]
            })
            .collect();
        let uvs = vertices.iter().map(|v| v.uvs.first().map_or([0.0, 0.0], |uv| [uv.x, uv.y])).collect();
        let mut tris: Vec<([u32; 3], String)> = triangles
            .iter()
            .map(|t| {
                let at = (0..3).min_by_key(|&k| t.v[k]).unwrap_or(0);
                let corners = [t.v[at], t.v[(at + 1) % 3], t.v[(at + 2) % 3]];
                let material =
                    ass.materials.get(t.material.max(0) as usize).map(|m| m.name.clone()).unwrap_or_default();
                (corners, material)
            })
            .collect();
        tris.sort();
        out.push(Placed {
            unique_id: inst.unique_id.max(0) as usize,
            vertex_count: vertices.len(),
            triangle_count: triangles.len(),
            points,
            uvs,
            triangles: tris,
        });
    }
    out
}

/// The largest per-axis distance between two placements' points, paired
/// in order.
pub fn worst_point_distance(a: &Placed, b: &Placed) -> f32 {
    a.points.iter().zip(&b.points).fold(0.0f32, |acc, (p, q)| {
        acc.max((p[0] - q[0]).abs()).max((p[1] - q[1]).abs()).max((p[2] - q[2]).abs())
    })
}
