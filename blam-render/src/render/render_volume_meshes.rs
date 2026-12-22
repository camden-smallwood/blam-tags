//! Closed meshes that bound what a pass may touch (lights, shadow boxes, fog
//! volumes), and the one triangle for a pass over the whole picture.
//!
//! All have one part and [`position_layout`]. Faces look outward, front under
//! the renderer's winding, so a pass that culls front faces still covers its
//! volume with the camera inside.

use std::f32::consts::PI;

use blam_sim::render::render_lightmap_shadows::OCTAGON_QUADS;
use blam_tags::math::real_math::{Aabb, cross, dot};

use crate::rasterizer::rasterizer_vertex_definitions::position_layout;
use crate::render::render_mesh::{MeshDesc, MeshPart};
use crate::render_methods::render_method_submit::MaterialId;

/// A closed mesh of `triangles`, each turned to face away from the middle of
/// `positions`. The volume has to be convex round that middle.
pub fn volume_mesh(positions: &[[f32; 3]], triangles: &[[u32; 3]], material: MaterialId) -> MeshDesc {
    let center = positions.iter().fold([0.0; 3], |a, p| std::array::from_fn(|i| a[i] + p[i] / positions.len() as f32));
    let mut indices = Vec::with_capacity(triangles.len() * 3);
    for t in triangles {
        let [a, b, c] = t.map(|i| positions[i as usize]);
        let n = cross(std::array::from_fn(|i| b[i] - a[i]), std::array::from_fn(|i| c[i] - a[i]));
        let mid: [f32; 3] = std::array::from_fn(|i| (a[i] + b[i] + c[i]) / 3.0 - center[i]);
        if dot(n, mid) >= 0.0 { indices.extend(*t) } else { indices.extend([t[0], t[2], t[1]]) }
    }
    position_mesh(positions, indices, material)
}

/// One part over `positions`, triangles as given.
fn position_mesh(positions: &[[f32; 3]], indices: Vec<u32>, material: MaterialId) -> MeshDesc {
    let vertices: Vec<u8> = positions.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    let parts = vec![MeshPart::new(0, indices.len() as u32, material)];
    MeshDesc::new(position_layout(), vertices, indices, parts, Aabb::from_points(positions.iter().copied()))
}

/// Cube -1..1, outward faces.
pub fn cube_mesh(material: MaterialId) -> MeshDesc {
    // Corner `i` is at +1 along x, y and z where its bits 0, 1 and 2 are set.
    let corners: [[f32; 3]; 8] = std::array::from_fn(|i| std::array::from_fn(|axis| if (i >> axis) & 1 == 0 { -1.0 } else { 1.0 }));
    const FACES: [[u32; 4]; 6] = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
    volume_mesh(&corners, &quad_triangles(&FACES), material)
}

/// The octagon prism of a shadow box, in box units: 14 quads of their own
/// corners ([`OCTAGON_QUADS`], `shadow_octagon_quad_vertices`).
pub fn prism_mesh(material: MaterialId) -> MeshDesc {
    let corners: Vec<[f32; 3]> = OCTAGON_QUADS.iter().map(|v| v.map(|c| f32::from(c) / 32767.0)).collect();
    let quads: Vec<[u32; 4]> = (0..corners.len() as u32 / 4).map(|q| std::array::from_fn(|k| 4 * q + k as u32)).collect();
    volume_mesh(&corners, &quad_triangles(&quads), material)
}

fn quad_triangles(quads: &[[u32; 4]]) -> Vec<[u32; 3]> {
    quads.iter().flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]]).collect()
}

/// `0x141A5F818`: the factor on a light's reach that Halo 4's Sapien scales
/// its icosahedron with.
const SPHERE_SCALE: f32 = 1.1;

/// The volume of a light that shines all round, for a reach of 1: put in
/// place by the light's position and its reach as the scale of all three axes.
///
/// It is Sapien's icosahedron (`0x14277E040`), corners 1.17557 from its middle,
/// times 1.1. The faces stand 1.0276 from the middle and the corners 1.2931,
/// so the whole unit sphere is inside.
pub fn light_sphere_mesh(material: MaterialId) -> MeshDesc {
    // Three golden rectangles, one across each axis: 1 and 1 / 1.618034.
    const A: f32 = 0.618_034 * SPHERE_SCALE;
    const B: f32 = SPHERE_SCALE;
    const CORNERS: [[f32; 3]; 12] = [
        [-A, B, 0.0], [A, B, 0.0], [-A, -B, 0.0], [A, -B, 0.0],
        [0.0, -A, B], [0.0, A, B], [0.0, -A, -B], [0.0, A, -B],
        [B, 0.0, -A], [B, 0.0, A], [-B, 0.0, -A], [-B, 0.0, A],
    ];
    const FACES: [[u32; 3]; 20] = [
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ];
    volume_mesh(&CORNERS, &FACES, material)
}

/// Sides of a spot light's volume (`0x140C5C150`).
const CONE_SIDES: u32 = 7;

/// The volume of a spot light, unit size: the apex at the origin, open toward
/// **+x**, 7 sides that touch the cone of radius 1 at `x = 1`, closed there by
/// a cap round its middle.
///
/// The shape is that of Sapien's spot (`0x140C5C150`: apex, ring of 7, cap
/// tip), whose ring is wider by `1 / cos(pi / 7)` so that its sides hold the
/// lit cone. Sapien works the corners out for each light and pushes the ring
/// back by `1 / cos(outer / 4)`, which no single transform of one mesh can do;
/// here the cap lies flat across the end of the reach. Both hold all that the
/// light can reach, and past that its shader gives 0, so the picture is the
/// same.
///
/// A light's transform has these columns, a right-handed set, for the unit
/// vectors `axis`, `side`, `up` and `half` = half the outer angle:
/// `axis * reach`, `side * reach * tan(half)`, `up * reach * tan(half)`, and
/// the light's position.
pub fn light_cone_mesh(material: MaterialId) -> MeshDesc {
    let radius = 1.0 / (PI / CONE_SIDES as f32).cos();
    let mut corners = vec![[0.0; 3], [1.0, 0.0, 0.0]];
    corners.extend((0..CONE_SIDES).map(|k| {
        let (sin, cos) = (2.0 * PI * k as f32 / CONE_SIDES as f32).sin_cos();
        [1.0, radius * cos, radius * sin]
    }));
    let triangles: Vec<[u32; 3]> = (0..CONE_SIDES)
        .flat_map(|k| {
            let (a, b) = (2 + k, 2 + (k + 1) % CONE_SIDES);
            [[0, a, b], [1, a, b]]
        })
        .collect();
    volume_mesh(&corners, &triangles, material)
}

/// One triangle over the screen for a material that is drawn as a mesh. The
/// positions are clip positions already: x and y from -1 to 3, z 0.
pub fn screen_mesh(material: MaterialId) -> MeshDesc {
    position_mesh(&[[-1.0, -1.0, 0.0], [3.0, -1.0, 0.0], [-1.0, 3.0, 0.0]], vec![0, 1, 2], material)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The triangles of `mesh` as corners.
    fn triangles(mesh: &MeshDesc) -> Vec<[[f32; 3]; 3]> {
        let bytes = mesh.vertices.bytes();
        let float = |at: usize| f32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let corner = |i: u32| -> [f32; 3] { std::array::from_fn(|k| float(i as usize * 12 + k * 4)) };
        let index = |at: u32| mesh.indices.get(at).expect("an index of the part");
        (0..mesh.parts[0].index_count / 3).map(|t| std::array::from_fn(|k| corner(index(t * 3 + k as u32)))).collect()
    }

    /// The outward plane of a triangle: `(unit normal, distance)`.
    fn plane([a, b, c]: [[f32; 3]; 3]) -> ([f32; 3], f32) {
        let n = cross(std::array::from_fn(|i| b[i] - a[i]), std::array::from_fn(|i| c[i] - a[i]));
        let n = n.map(|v| v / dot(n, n).sqrt());
        (n, dot(n, a))
    }

    /// A light's shader gives 0 past its reach, so nothing is lost as long as
    /// the volume holds the whole reach.
    #[test]
    fn the_light_volumes_hold_the_reach() {
        let sphere = light_sphere_mesh(MaterialId(0));
        let faces = triangles(&sphere);
        assert_eq!(faces.len(), 20);
        for face in faces {
            let (_, distance) = plane(face);
            assert!((distance - 1.0276).abs() < 1e-3, "a face at {distance}");
        }
        let cone = triangles(&light_cone_mesh(MaterialId(0)));
        assert_eq!(cone.len(), 14);
        for k in 0..64 {
            let (sin, cos) = (k as f32 * PI / 32.0).sin_cos();
            for face in &cone {
                let (n, distance) = plane(*face);
                assert!(dot(n, [1.0, cos, sin]) <= distance + 1e-5, "the lit rim is outside at {k}");
                assert!(distance >= -1e-6, "the apex is outside");
            }
        }
    }

    #[test]
    fn faces_look_outward() {
        for mesh in [cube_mesh(MaterialId(0)), prism_mesh(MaterialId(0))] {
            for face in triangles(&mesh) {
                assert!(plane(face).1 > 0.0, "a face toward the middle: {face:?}");
            }
        }
    }
}
