//! The geometry pipelines, end to end, on inputs built in the test.
//!
//! Every other test of these importers and exporters is kit-gated: it
//! takes shipped tags or the kit's own source files as input, and it
//! skips without them. That leaves CI with nothing between a change to
//! `sbsp_import`, `ass`, `collision_verify` or `extract` and a release.
//!
//! Shipped content cannot be committed, so the inputs here are made from
//! code: one box, written as a JMS or an ASS scene, and the tag
//! definitions under `definitions/`. A box is small enough to know every
//! answer by hand — eight corners, six faces, twelve triangles, and a
//! bounding box chosen lopsided so a dropped offset or a swapped axis
//! moves a number this asserts on.
//!
//! What a box cannot show, and the kit-gated suites still own: welding
//! and splitting under real density, PRT, portals and clusters partitioned
//! by visibility, instancing of repeated props, and agreement with tool's
//! own output byte for byte.

mod common;

use std::path::PathBuf;

use blam_tags::ass::{AssFile, AssInstance, AssMaterial, AssObject, AssObjectPayload, AssTriangle, AssVertex};
use blam_tags::math::{RealPoint2d, RealPoint3d, RealQuaternion, RealRgbColor, RealVector3d};
use blam_tags::{JmsFile, JmsMaterial, JmsNode, JmsTriangle, JmsVertex, TagFile};

// ------------------------------------------------------------------ inputs

/// The box, in source units (centimetres): deliberately not centred and
/// not a cube, so each axis has its own extent.
const LO: [f32; 3] = [-50.0, -100.0, 0.0];
const HI: [f32; 3] = [150.0, 100.0, 300.0];

/// The same box in world units — source divided by 100.
const WORLD_LO: [f32; 3] = [-0.5, -1.0, 0.0];
const WORLD_HI: [f32; 3] = [1.5, 1.0, 3.0];

fn schema(game: &str, group: &str) -> PathBuf {
    let p = common::definitions(game).join(format!("{group}.json"));
    assert!(p.exists(), "{} is missing — is the definitions submodule checked out?", p.display());
    p
}

/// The box as six quads, each wound counter-clockwise seen from outside,
/// with its outward normal. Four vertices a face, so normals and UVs are
/// per face the way a modelling package exports a hard-edged box.
fn box_faces() -> Vec<([[f32; 3]; 4], [f32; 3])> {
    let (l, h) = (LO, HI);
    vec![
        // -X
        ([[l[0], l[1], l[2]], [l[0], l[1], h[2]], [l[0], h[1], h[2]], [l[0], h[1], l[2]]], [-1.0, 0.0, 0.0]),
        // +X
        ([[h[0], l[1], l[2]], [h[0], h[1], l[2]], [h[0], h[1], h[2]], [h[0], l[1], h[2]]], [1.0, 0.0, 0.0]),
        // -Y
        ([[l[0], l[1], l[2]], [h[0], l[1], l[2]], [h[0], l[1], h[2]], [l[0], l[1], h[2]]], [0.0, -1.0, 0.0]),
        // +Y
        ([[l[0], h[1], l[2]], [l[0], h[1], h[2]], [h[0], h[1], h[2]], [h[0], h[1], l[2]]], [0.0, 1.0, 0.0]),
        // -Z
        ([[l[0], l[1], l[2]], [l[0], h[1], l[2]], [h[0], h[1], l[2]], [h[0], l[1], l[2]]], [0.0, 0.0, -1.0]),
        // +Z
        ([[l[0], l[1], h[2]], [h[0], l[1], h[2]], [h[0], h[1], h[2]], [l[0], h[1], h[2]]], [0.0, 0.0, 1.0]),
    ]
}

/// Texcoords for a face's four corners. Deliberately not the unit
/// square: that is symmetric under `v -> 1 - v`, so a dropped V flip
/// would map every corner onto another corner and pass unseen.
const QUAD_UV: [[f32; 2]; 4] = [[0.125, 0.25], [0.625, 0.25], [0.625, 0.875], [0.125, 0.875]];

/// The box as a one-node, one-material JMS.
fn box_jms() -> JmsFile {
    let mut jms = JmsFile::default();
    jms.nodes.push(JmsNode {
        name: "frame".into(),
        parent: -1,
        rotation: RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 },
        translation: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
    });
    jms.materials.push(JmsMaterial { name: "box_mat".into(), material_name: "(1) default".into() });
    for (corners, n) in box_faces() {
        let base = jms.vertices.len() as u32;
        for (c, uv) in corners.iter().zip(QUAD_UV) {
            jms.vertices.push(JmsVertex {
                position: RealPoint3d { x: c[0], y: c[1], z: c[2] },
                normal: RealVector3d { i: n[0], j: n[1], k: n[2] },
                tangent: None,
                binormal: None,
                node_sets: vec![(0, 1.0)],
                uvs: vec![RealPoint2d { x: uv[0], y: uv[1] }],
                color: None,
            });
        }
        jms.triangles.push(JmsTriangle { material: 0, v: [base, base + 1, base + 2], region: 0 });
        jms.triangles.push(JmsTriangle { material: 0, v: [base, base + 2, base + 3], region: 0 });
    }
    jms
}

/// The box as an ASS scene: one material, one MESH, the scene root and
/// one instance placing the mesh at the origin.
fn box_ass() -> AssFile {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    for (corners, n) in box_faces() {
        let base = vertices.len() as u32;
        for (c, uv) in corners.iter().zip(QUAD_UV) {
            vertices.push(AssVertex {
                position: RealPoint3d { x: c[0], y: c[1], z: c[2] },
                normal: RealVector3d { i: n[0], j: n[1], k: n[2] },
                color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
                node_set: Vec::new(),
                uvs: vec![RealPoint3d { x: uv[0], y: uv[1], z: 0.0 }],
            });
        }
        triangles.push(AssTriangle { material: 0, v: [base, base + 1, base + 2] });
        triangles.push(AssTriangle { material: 0, v: [base, base + 2, base + 3] });
    }
    AssFile {
        header_tool: "synthetic".into(),
        header_tool_version: "1".into(),
        header_user: "test".into(),
        header_machine: "test".into(),
        materials: vec![AssMaterial {
            name: "box_mat".into(),
            material_name: String::new(),
            bm_strings: Vec::new(),
        }],
        objects: vec![AssObject {
            xref_filepath: String::new(),
            xref_objectname: String::new(),
            payload: AssObjectPayload::Mesh { vertices, triangles },
        }],
        instances: vec![
            AssInstance { object_index: -1, name: "Scene Root".into(), unique_id: -1, ..Default::default() },
            AssInstance { object_index: 0, name: "box".into(), unique_id: 0, parent_id: -1, ..Default::default() },
        ],
    }
}

// --------------------------------------------------------------- helpers

/// Every MESH vertex position in a scene, as placed in the object.
fn mesh_positions(ass: &AssFile) -> Vec<[f32; 3]> {
    let mut out = Vec::new();
    for o in &ass.objects {
        if let AssObjectPayload::Mesh { vertices, .. } = &o.payload {
            out.extend(vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]));
        }
    }
    out
}

fn bounds_of(points: &[[f32; 3]]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in points {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    (lo, hi)
}

fn assert_close3(got: [f32; 3], want: [f32; 3], tol: f32, what: &str) {
    for a in 0..3 {
        assert!((got[a] - want[a]).abs() <= tol, "{what}: {got:?} vs {want:?}");
    }
}

/// The set of box corners a list of positions touches, so a test can say
/// "all eight, nothing else" whatever order or duplication a pipeline
/// chose.
fn distinct_corners(points: &[[f32; 3]], scale: f32, tol: f32) -> Vec<[f32; 3]> {
    let mut out: Vec<[f32; 3]> = Vec::new();
    for p in points {
        let p = [p[0] * scale, p[1] * scale, p[2] * scale];
        if !out.iter().any(|q| (0..3).all(|a| (q[a] - p[a]).abs() <= tol)) {
            out.push(p);
        }
    }
    out
}

fn is_box_corner(p: [f32; 3], tol: f32) -> bool {
    (0..3).all(|a| (p[a] - LO[a]).abs() <= tol || (p[a] - HI[a]).abs() <= tol)
}

fn block_len(tag: &TagFile, path: &str) -> usize {
    tag.root().field_path(path).and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or_else(|| {
        panic!("no block at `{path}`")
    })
}

/// The scene written as ASS text and parsed back, the way an importer
/// receives it — so the writer and the reader are on the path too.
fn through_text(ass: &AssFile) -> AssFile {
    let mut text = Vec::new();
    ass.write(&mut text).expect("write ASS");
    let text = String::from_utf8(text).expect("ASS is text");
    let (parsed, version) = blam_tags::ass_parse::parse(&text).expect("our own ASS must parse");
    assert_eq!(version, 7, "the default writer emits Halo 3's version");
    parsed
}

fn sbsp_from(ass: &AssFile) -> (TagFile, blam_tags::sbsp_import::SbspReport) {
    use blam_tags::sbsp_import::{structure_bsp_from_ass_resolving, SbspOptions};
    use blam_tags::shader_collections::{ShaderResolver, ShaderTag};
    /// Every material names a shader of its own name, as a kit with that
    /// shader resolves it; unresolved, it would be `shaders\invalid`.
    struct EveryName;
    impl ShaderResolver for EveryName {
        fn resolve(&self, name: &str) -> Option<ShaderTag> {
            Some(ShaderTag { group_tag: u32::from_be_bytes(*b"rmsh"), path: format!(r"levels\synthetic\shaders\{name}") })
        }
    }
    structure_bsp_from_ass_resolving(
        &through_text(ass),
        &schema("halo3_mcc", "scenario_structure_bsp"),
        SbspOptions::default(),
        &EveryName,
    )
    .expect("a closed box is a valid structure")
}

/// A triangle's normal points away from the box's centre — the winding
/// survived, rather than coming back inside out.
fn faces_outward(tri: [[f32; 3]; 3], centre: [f32; 3]) -> bool {
    let e1 = [tri[1][0] - tri[0][0], tri[1][1] - tri[0][1], tri[1][2] - tri[0][2]];
    let e2 = [tri[2][0] - tri[0][0], tri[2][1] - tri[0][1], tri[2][2] - tri[0][2]];
    let n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
    let c = [
        (tri[0][0] + tri[1][0] + tri[2][0]) / 3.0 - centre[0],
        (tri[0][1] + tri[1][1] + tri[2][1]) / 3.0 - centre[1],
        (tri[0][2] + tri[1][2] + tri[2][2]) / 3.0 - centre[2],
    ];
    n[0] * c[0] + n[1] * c[1] + n[2] * c[2] > 0.0
}

const CENTRE: [f32; 3] = [(LO[0] + HI[0]) / 2.0, (LO[1] + HI[1]) / 2.0, (LO[2] + HI[2]) / 2.0];

// ----------------------------------------------------------- sbsp_import

/// A box scene becomes one cluster whose geometry, bounds and material
/// are the box's — and the sealed world built from it is the box's six
/// faces, each a four-cornered ring on the box.
#[test]
fn an_ass_box_becomes_a_structure_bsp() {
    let (tag, report) = sbsp_from(&box_ass());

    assert_eq!(report.materials, 1);
    assert_eq!(report.clusters, 1);
    assert_eq!(report.vertices, 24, "four vertices a face, none welded away");
    assert_eq!(report.triangles, 12);
    assert_eq!(report.skipped_objects, 0);
    assert_eq!((report.instance_definitions, report.instance_placements), (0, 0),
        "a mesh placed once at identity is a cluster, not instanced geometry");
    assert!(report.collision_from_render, "no collision mesh was marked, so render seals the world");

    // The two coplanar triangles of each face merge into one quad.
    assert_eq!(report.collision_surfaces, 6, "{:?}", report.collision_rings);
    assert!(report.worst_plane_offset < 1e-4, "{}", report.worst_plane_offset);
    let mut normals: Vec<[i32; 3]> = Vec::new();
    for ring in &report.collision_rings {
        assert_eq!(ring.len(), 4, "a box face is a quad: {ring:?}");
        for p in ring {
            let cm = [p[0] * 100.0, p[1] * 100.0, p[2] * 100.0];
            assert!(is_box_corner(cm, 1e-3), "collision vertex {p:?} is not a box corner");
        }
        // The axis this face is flat in, and which side of the box.
        let (lo, hi) = bounds_of(ring);
        let flat: Vec<usize> = (0..3).filter(|&a| (hi[a] - lo[a]).abs() < 1e-5).collect();
        assert_eq!(flat.len(), 1, "a face is flat in exactly one axis: {ring:?}");
        let a = flat[0];
        let mut n = [0; 3];
        n[a] = if (lo[a] - WORLD_LO[a]).abs() < 1e-5 { -1 } else { 1 };
        normals.push(n);
    }
    normals.sort();
    assert_eq!(
        normals,
        vec![[-1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1], [0, 1, 0], [1, 0, 0]],
        "one ring on each of the six sides"
    );

    // What is written into the tag, read back off it.
    assert_eq!(block_len(&tag, "materials"), 1);
    assert_eq!(block_len(&tag, "clusters"), 1);
    assert_eq!(block_len(&tag, "render geometry/meshes"), 1);
    let root = tag.root();
    let cluster = root.field_path("clusters").unwrap().as_block().unwrap().element(0).unwrap();
    for (a, name) in ["bounds x", "bounds y", "bounds z"].iter().enumerate() {
        let b = cluster.read_real_bounds(name);
        assert!(
            (b.lower - WORLD_LO[a]).abs() < 1e-5 && (b.upper - WORLD_HI[a]).abs() < 1e-5,
            "cluster {name} is {:?}, the box spans {}..{}",
            (b.lower, b.upper),
            WORLD_LO[a],
            WORLD_HI[a]
        );
    }
    for (a, name) in ["world bounds x", "world bounds y", "world bounds z"].iter().enumerate() {
        let b = root.read_real_bounds(name);
        assert!(
            b.lower <= WORLD_LO[a] + 1e-5 && b.upper >= WORLD_HI[a] - 1e-5,
            "{name} {:?} does not contain the box",
            (b.lower, b.upper)
        );
    }
}

/// Export the structure back to a scene and the box comes back: the
/// same vertices in the same centimetres, the same twelve triangles on
/// the same material, still wound outward.
#[test]
fn a_structure_bsp_exports_its_box_back() {
    let (tag, _) = sbsp_from(&box_ass());
    // Through bytes too: what is exported is what a reader would load.
    let tag = TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).expect("reread sbsp");
    let back = AssFile::from_scenario_structure_bsp(&tag).expect("export");

    let render: Vec<&AssObject> = back
        .objects
        .iter()
        .filter(|o| match &o.payload {
            AssObjectPayload::Mesh { triangles, .. } => triangles
                .first()
                .is_some_and(|t| back.materials[t.material as usize].name == "box_mat"),
            _ => false,
        })
        .collect();
    assert_eq!(render.len(), 1, "one cluster mesh");
    let AssObjectPayload::Mesh { vertices, triangles } = &render[0].payload else { unreachable!() };
    assert_eq!(vertices.len(), 24);
    assert_eq!(triangles.len(), 12);

    let positions: Vec<[f32; 3]> =
        vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]).collect();
    let (lo, hi) = bounds_of(&positions);
    assert_close3(lo, LO, 1e-2, "exported lower bound (cm)");
    assert_close3(hi, HI, 1e-2, "exported upper bound (cm)");
    assert_eq!(distinct_corners(&positions, 1.0, 1e-2).len(), 8, "all eight corners, nothing else");
    for p in &positions {
        assert!(is_box_corner(*p, 1e-2), "{p:?} is not a corner of the box");
    }
    for t in triangles {
        let tri = t.v.map(|i| positions[i as usize]);
        assert!(faces_outward(tri, CENTRE), "triangle {:?} came back inside out", t.v);
        // And the check can tell: the same triangle reversed is inward.
        assert!(!faces_outward([tri[0], tri[2], tri[1]], CENTRE));
    }

    // V is flipped on the way in and must be flipped back on the way
    // out: every face's UVs are still the corners it was authored with.
    for v in vertices {
        let uv = v.uvs.first().expect("a texcoord");
        assert!(
            QUAD_UV.iter().any(|q| (q[0] - uv.x).abs() < 1e-3 && (q[1] - uv.y).abs() < 1e-3),
            "texcoord {:?} is not one the box was authored with",
            (uv.x, uv.y)
        );
    }

    // The sealed world comes back as its own collision-only mesh.
    let coll: Vec<&AssObject> = back
        .objects
        .iter()
        .filter(|o| match &o.payload {
            AssObjectPayload::Mesh { triangles, .. } => triangles
                .first()
                .is_some_and(|t| back.materials[t.material as usize].name == "@collision_only"),
            _ => false,
        })
        .collect();
    assert_eq!(coll.len(), 1, "one collision mesh");
    let AssObjectPayload::Mesh { vertices: cv, triangles: ct } = &coll[0].payload else { unreachable!() };
    assert_eq!(ct.len(), 12, "six quads, fanned to two triangles each");
    let cpos: Vec<[f32; 3]> = cv.iter().map(|v| [v.position.x, v.position.y, v.position.z]).collect();
    assert_eq!(distinct_corners(&cpos, 1.0, 1e-2).len(), 8);
    for t in ct {
        assert!(faces_outward(t.v.map(|i| cpos[i as usize]), CENTRE), "collision triangle inside out");
    }
}

/// The structure collision exports each surface on its collision
/// material's own `@` material, `@` and the shader's name, as tool reads
/// a collision-only material back into that collision material; a surface
/// whose material names no entry keeps the `@collision_only` marker. One
/// marker for every face lost which surface was rock and which metal.
#[test]
fn structure_collision_exports_each_collision_material_on_its_own_material() {
    use blam_tags::{TagFieldData, TagReferenceData};
    let (mut tag, _) = sbsp_from(&box_ass());
    {
        let mut root = tag.root_mut();
        let mut f = root.field_mut("collision materials").expect("collision materials");
        let mut block = f.as_block_mut().unwrap();
        for name in ["rock", "metal"] {
            let i = block.add_element();
            block
                .element_mut(i)
                .unwrap()
                .field_mut("render method")
                .expect("render method")
                .set(TagFieldData::TagReference(TagReferenceData {
                    group_tag_and_name: Some((u32::from_be_bytes(*b"rmsh"), format!(r"levels\synthetic\shaders\{name}"))),
                }))
                .unwrap();
        }
    }
    {
        let mut root = tag.root_mut();
        let mut f = root
            .field_path_mut("resource interface/raw_resources[0]/raw_items/collision bsp[0]/surfaces")
            .expect("surfaces");
        let mut surfaces = f.as_block_mut().unwrap();
        assert_eq!(surfaces.len(), 6, "the box's six faces");
        // Three rock, two metal, one naming no entry.
        for (i, material) in [0, 0, 0, 1, 1, -1].into_iter().enumerate() {
            surfaces
                .element_mut(i)
                .unwrap()
                .field_mut("material")
                .expect("material")
                .set(TagFieldData::ShortBlockIndex(material))
                .unwrap();
        }
    }
    let back = AssFile::from_scenario_structure_bsp(&tag).expect("export");
    let hull = back
        .instances
        .iter()
        .find(|instance| instance.name == "@CollideOnly")
        .and_then(|instance| back.objects.get(instance.object_index as usize))
        .expect("the structure collision is exported");
    let AssObjectPayload::Mesh { triangles, .. } = &hull.payload else { panic!("the hull is a mesh") };
    let mut by_material: Vec<(String, usize)> = Vec::new();
    for t in triangles {
        let name = back.materials[t.material as usize].name.clone();
        match by_material.iter_mut().find(|(seen, _)| *seen == name) {
            Some((_, count)) => *count += 1,
            None => by_material.push((name, 1)),
        }
    }
    by_material.sort();
    assert_eq!(
        by_material,
        [("@collision_only".to_owned(), 2), ("@metal".to_owned(), 4), ("@rock".to_owned(), 6)],
        "two triangles a face, each face on its collision material"
    );
    // And tool reads each back as collision only.
    for name in ["@rock", "@metal", "@collision_only"] {
        assert_eq!(blam_tags::sbsp_import::role_of_material(name), blam_tags::sbsp_import::MeshRole::Collision);
    }
}

/// A single placement that moves its object is baked into the cluster:
/// the tag has nowhere else to carry a cluster's transform, so if it is
/// dropped the structure lands at the origin.
#[test]
fn a_moved_placement_is_baked_into_the_cluster() {
    let mut ass = box_ass();
    ass.instances[1].local_translation = RealPoint3d { x: 1000.0, y: -500.0, z: 0.0 };
    let (tag, report) = sbsp_from(&ass);
    assert_eq!(report.clusters, 1);
    assert_eq!(report.instance_placements, 0, "the only object stays a cluster");
    let cluster = tag.root().field_path("clusters").unwrap().as_block().unwrap().element(0).unwrap();
    let shift = [10.0, -5.0, 0.0];
    for (a, name) in ["bounds x", "bounds y", "bounds z"].iter().enumerate() {
        let b = cluster.read_real_bounds(name);
        assert!(
            (b.lower - (WORLD_LO[a] + shift[a])).abs() < 1e-4
                && (b.upper - (WORLD_HI[a] + shift[a])).abs() < 1e-4,
            "cluster {name} {:?} was not moved by {}",
            (b.lower, b.upper),
            shift[a]
        );
    }
}

/// An object placed by two `%` instances is instanced geometry: one
/// definition, two placements, and the placements carry their translations
/// back out. The `%` decides it, as in tool (H3 MCC tool.exe
/// `sub_140189700`), not the number of placements.
#[test]
fn a_twice_placed_object_is_instanced_geometry() {
    let mut ass = box_ass();
    // A second, smaller object: a copy of the box scaled down, placed
    // twice beside the first.
    let mut prop = ass.objects[0].clone();
    if let AssObjectPayload::Mesh { vertices, .. } = &mut prop.payload {
        for v in vertices {
            v.position.x *= 0.1;
            v.position.y *= 0.1;
            v.position.z *= 0.1;
        }
    }
    ass.objects.push(prop);
    for (k, x) in [(2, 500.0f32), (3, 900.0)] {
        ass.instances.push(AssInstance {
            object_index: 1,
            name: format!("%prop{k}"),
            unique_id: k,
            local_translation: RealPoint3d { x, y: 0.0, z: 0.0 },
            ..Default::default()
        });
    }
    let (tag, report) = sbsp_from(&ass);
    assert_eq!(report.clusters, 1, "the box stays the structure");
    assert_eq!(report.instance_definitions, 1);
    assert_eq!(report.instance_placements, 2);
    assert_eq!(block_len(&tag, "instanced geometry instances"), 2);

    let back = AssFile::from_scenario_structure_bsp(&tag).expect("export");
    let mut xs: Vec<f32> = back
        .instances
        .iter()
        .filter(|i| {
            i.object_index >= 0
                && back.objects[i.object_index as usize].vertices_len() == 24
                && i.local_translation.x.abs() > 1.0
        })
        .map(|i| i.local_translation.x)
        .collect();
    xs.sort_by(f32::total_cmp);
    assert_eq!(xs.len(), 2, "both placements come back: {:?}", back.instances.len());
    assert!((xs[0] - 500.0).abs() < 1e-2 && (xs[1] - 900.0).abs() < 1e-2, "placements at {xs:?}");

    // E04-c-S6-04: tool's layout. Definition `k` reads its own `compression
    // info[k]` and draws mesh `k`; the cluster's mesh comes after.
    let root = tag.root();
    let compression = block_len(&tag, "render geometry/compression info");
    let definitions = root
        .field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
        .and_then(|f| f.as_block())
        .expect("definitions");
    for k in 0..definitions.len() {
        let definition = definitions.element(k).unwrap();
        let index = definition.read_int_any("compression index").unwrap();
        assert_eq!(index, k as i128, "definition {k}'s compression index");
        assert!((index as usize) < compression, "compression index {index} of {compression}");
        assert_eq!(definition.read_int_any("mesh index").unwrap(), k as i128);
    }
    let cluster = root.field_path("clusters").unwrap().as_block().unwrap().element(0).unwrap();
    assert_eq!(cluster.read_int_any("mesh index").unwrap(), definitions.len() as i128);
    // The prop comes back at its own size through its bounds.
    let prop = back
        .objects
        .iter()
        .filter(|o| o.vertices_len() == 24)
        .filter_map(|o| match &o.payload {
            AssObjectPayload::Mesh { vertices, .. } => Some(vertices),
            _ => None,
        })
        .map(|vertices| vertices.iter().map(|v| v.position.x.abs()).fold(0.0f32, f32::max))
        .fold(f32::MAX, f32::min);
    let authored = match &ass.objects[1].payload {
        AssObjectPayload::Mesh { vertices, .. } => vertices.iter().map(|v| v.position.x.abs()).fold(0.0f32, f32::max),
        _ => unreachable!(),
    };
    assert!((prop - authored).abs() < 0.05, "prop extent {prop} vs authored {authored}");
}

/// Render-only geometry draws but does not collide: a material whose
/// `BM_FLAGS` carries `!` adds nothing to the structure collision, as tool
/// clears its collision bit (H3 MCC tool.exe `sub_14010E0F0`). Docks' source
/// is mostly such "RO" materials; taking them in made 40,136 collision
/// planes where tool's tag has 8,317.
#[test]
fn render_only_geometry_stays_out_of_the_structure_collision() {
    let mut ass = box_ass();
    ass.materials.push(AssMaterial {
        name: "glass".into(),
        material_name: "RO".into(),
        bm_strings: vec!["BM_FLAGS 0001000000000000000000".into()],
    });
    let mut pane = ass.objects[0].clone();
    if let AssObjectPayload::Mesh { vertices, triangles } = &mut pane.payload {
        for v in vertices.iter_mut() {
            v.position.x = v.position.x * 0.1 + 1000.0;
            v.position.y *= 0.1;
            v.position.z *= 0.1;
        }
        for t in triangles.iter_mut() {
            t.material = 1;
        }
    }
    ass.objects.push(pane);
    ass.instances.push(AssInstance { object_index: 1, name: "pane".into(), unique_id: 1, parent_id: -1, ..Default::default() });
    let (_, report) = sbsp_from(&ass);
    assert_eq!(report.clusters, 2, "the render-only box still draws");
    assert_eq!(report.collision_surfaces, 6, "only the plain box collides: {:?}", report.collision_rings);
}

/// A scene with nothing to render is refused rather than written empty.
/// What the importer reports it could not write keeps every entry it made
/// along the way: a refused portal stays in the list beside the standing
/// notes about what a level still lacks, rather than being replaced by them.
#[test]
fn a_refused_portal_stays_in_the_not_written_report() {
    let mut ass = box_ass();
    ass.materials.push(AssMaterial {
        name: "+portal".into(),
        material_name: String::new(),
        bm_strings: Vec::new(),
    });
    let corner = |x: f32| AssVertex {
        position: RealPoint3d { x, y: 0.0, z: 0.0 },
        normal: RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        color: RealRgbColor { red: 1.0, green: 1.0, blue: 1.0 },
        node_set: Vec::new(),
        uvs: vec![RealPoint3d::default()],
    };
    // Two distinct corners: too few for a portal ring.
    ass.objects.push(AssObject {
        xref_filepath: String::new(),
        xref_objectname: String::new(),
        payload: AssObjectPayload::Mesh {
            vertices: vec![corner(0.0), corner(1.0)],
            triangles: vec![AssTriangle { material: 1, v: [0, 0, 1] }],
        },
    });
    ass.instances.push(AssInstance {
        object_index: 1,
        name: "portal".into(),
        unique_id: 1,
        parent_id: -1,
        ..Default::default()
    });
    let (_tag, report) = sbsp_from(&ass);
    assert_eq!(report.portals, 1);
    assert!(
        report.not_written.iter().any(|line| line.starts_with("a cluster portal with 2 vertices")),
        "{:#?}",
        report.not_written
    );
    assert!(report.not_written.iter().any(|line| line == "pathfinding data"), "{:#?}", report.not_written);
    assert!(
        report.not_written.iter().all(|line| !line.contains('\n')),
        "a report line carries a raw newline: {:#?}",
        report.not_written
    );
}

/// A scene whose only mesh is placed only by `%` instances has geometry,
/// all of it instanced; it is refused for having no cluster, not as empty.
#[test]
fn a_scene_whose_every_mesh_is_instanced_is_refused_for_having_no_cluster() {
    use blam_tags::sbsp_import::{structure_bsp_from_ass, SbspError};
    let mut ass = box_ass();
    ass.instances[1].name = "%box".into();
    ass.instances.push(AssInstance { object_index: 0, name: "%box copy".into(), unique_id: 1, parent_id: -1, ..Default::default() });
    let err = structure_bsp_from_ass(&ass, &schema("halo3_mcc", "scenario_structure_bsp")).unwrap_err();
    assert_eq!(err, SbspError::NoClusters);
}

/// Tool's rule for instanced geometry is the instance's name, not how often
/// its object is placed (H3 MCC tool.exe `sub_140189700`): a prop placed
/// twice by instances without `%` is structure, two clusters each baked
/// where its instance puts it; the same prop placed once by a `%` instance
/// is instanced geometry. Docks' source has 213 structure instances and
/// 515 `%` ones; counting placements made 454 clusters of it where tool's
/// tag has 57.
#[test]
fn instanced_geometry_is_named_by_a_percent_not_counted_by_placements() {
    let mut ass = box_ass();
    let mut prop = ass.objects[0].clone();
    if let AssObjectPayload::Mesh { vertices, .. } = &mut prop.payload {
        for v in vertices {
            v.position.x *= 0.1;
            v.position.y *= 0.1;
            v.position.z *= 0.1;
        }
    }
    ass.objects.push(prop);
    let placed = |name: &str, unique_id: i32, x: f32| AssInstance {
        object_index: 1,
        name: name.into(),
        unique_id,
        local_translation: RealPoint3d { x, y: 0.0, z: 0.0 },
        ..Default::default()
    };

    // Twice, without `%`: both copies are structure.
    let mut twice = ass.clone();
    twice.instances.push(placed("prop_a", 2, 500.0));
    twice.instances.push(placed("prop_b", 3, 900.0));
    let (tag, report) = sbsp_from(&twice);
    assert_eq!(report.clusters, 3, "the box and both copies of the prop are structure");
    assert_eq!((report.instance_definitions, report.instance_placements), (0, 0));
    let clusters = tag.root().field_path("clusters").unwrap().as_block().unwrap();
    let mut lows: Vec<f32> = (0..clusters.len())
        .map(|i| clusters.element(i).unwrap().read_real_bounds("bounds x").lower)
        .collect();
    lows.sort_by(f32::total_cmp);
    // The prop spans x in a tenth of the box's, moved 5 and 9 world units.
    assert!((lows[1] - (WORLD_LO[0] * 0.1 + 5.0)).abs() < 1e-3, "{lows:?}");
    assert!((lows[2] - (WORLD_LO[0] * 0.1 + 9.0)).abs() < 1e-3, "{lows:?}");

    // Once, with `%`: instanced geometry, the box alone is structure.
    let mut once = ass.clone();
    once.instances.push(placed("%prop", 2, 500.0));
    let (_, report) = sbsp_from(&once);
    assert_eq!(report.clusters, 1, "only the box is structure");
    assert_eq!((report.instance_definitions, report.instance_placements), (1, 1));
}

#[test]
fn a_scene_without_render_geometry_is_refused() {
    use blam_tags::sbsp_import::{structure_bsp_from_ass, SbspError};
    let mut ass = box_ass();
    ass.objects[0] = AssObject::empty_mesh();
    let err = structure_bsp_from_ass(&ass, &schema("halo3_mcc", "scenario_structure_bsp")).unwrap_err();
    assert_eq!(err, SbspError::Empty);
}

/// Each edge of a collision BSP as `(left surface, right surface)`.
fn edge_sides(bsp: &blam_tags::TagStruct<'_>) -> Vec<(i16, i16)> {
    bsp.field("edges")
        .and_then(|f| f.as_block())
        .expect("edges")
        .iter()
        .map(|e| {
            (
                e.read_int_any("left surface").unwrap() as i16,
                e.read_int_any("right surface").unwrap() as i16,
            )
        })
        .collect()
}

fn sealed_world(tag: &TagFile) -> blam_tags::TagStruct<'_> {
    tag.root()
        .field_path("resource interface/raw_resources[0]/raw_items/collision bsp")
        .and_then(|f| f.as_block())
        .and_then(|b| b.element(0))
        .expect("a structure collision BSP")
}

/// The sealed world's tree agrees with its surfaces: every ray the
/// verifier casts finds the same face through the tree as by testing the
/// polygons directly.
#[test]
fn the_structure_collision_of_a_box_verifies_clean() {
    let (tag, _) = sbsp_from(&box_ass());
    let report = blam_tags::collision_verify::test_collision_bsp(&sealed_world(&tag), 64)
        .expect("a box's collision can be tested");
    assert_eq!(report.bsps, 1);
    assert_eq!(report.surfaces, 6);
    // Six face planes, plus the splitting planes the tree adds where a
    // face plane will not separate a cell.
    assert!(report.planes >= 6, "{} planes", report.planes);
    assert_eq!(report.open_rings, 0);
    assert!(report.rays >= 6, "one ray a surface at least, got {}", report.rays);
    assert!(report.clean(), "{report:#?}");
    assert_eq!(report.agreed, report.rays);
}

/// The sealed world built from render geometry shares no edges.
///
/// Render vertices are split wherever a normal or texcoord changes —
/// every edge of a hard-edged box — and the structure collision is built
/// from those positions without welding them. So each face becomes its
/// own island: 24 edges, every one with a surface on one side only,
/// where the box has 12 edges with a face on each side.
///
/// Shipped Halo 3 structure BSPs do not look like that. Measured on the
/// local H3 kit with a throwaway reader: `levels/test/box` has 1,115
/// collision edges and `levels/multi/riverworld` 39,962, and in both
/// every edge has a surface on each side — zero one-sided. The
/// `collision_model` importer welds before it builds (see
/// `a_jms_box_becomes_a_collision_model_with_shared_edges`); the
/// structure path does not.
#[test]
#[ignore = "bug: sbsp_import builds the structure collision from unwelded render vertices, so no edge is shared"]
fn the_structure_collision_of_a_box_shares_its_edges() {
    let (tag, _) = sbsp_from(&box_ass());
    let sides = edge_sides(&sealed_world(&tag));
    let one_sided = sides.iter().filter(|(l, r)| *l < 0 || *r < 0).count();
    assert_eq!(sides.len(), 12, "a box has twelve edges");
    assert_eq!(one_sided, 0, "every box edge has a face on each side");
}

// ------------------------------------------------- render + collision JMS

fn render_from_box() -> (TagFile, blam_tags::render_import::RenderReport) {
    use blam_tags::render_import::{render_model_from_jms, RenderOptions};
    // No PRT: the solve is its own suite, and the box needs none of it.
    let opts = RenderOptions { prt_samples: None, ..Default::default() };
    render_model_from_jms(&box_jms(), &schema("halo3_mcc", "render_model"), &opts)
        .expect("a box is a valid render model")
}

fn collision_from_box() -> (TagFile, blam_tags::collision_import::CollisionReport) {
    use blam_tags::collision_import::{collision_model_from_jms, CollisionOptions};
    collision_model_from_jms(&box_jms(), &schema("halo3_mcc", "collision_model"), &CollisionOptions::default())
        .expect("a box is a valid collision model")
}

/// A render model from a box JMS exports back to a scene with the box
/// in it — through [`AssFile::from_render_model`] — at the right size,
/// the right way out, on the right material.
#[test]
fn a_jms_box_render_model_exports_to_ass() {
    let (tag, report) = render_from_box();
    assert_eq!(report.triangles, 12);
    assert_eq!(report.source_vertices, 24);
    assert_eq!(report.welded_vertices, 24, "per-face normals keep the faces' vertices apart");
    assert_eq!((report.regions, report.permutations, report.meshes), (1, 1, 1));
    let tag = TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).expect("reread render_model");

    let ass = AssFile::from_render_model(&tag).expect("export");
    assert_eq!(ass.materials.len(), 1, "{:?}", ass.materials.iter().map(|m| &m.name).collect::<Vec<_>>());
    // The JMS material name does not survive: the importer leaves the
    // shader reference null (a JMS names a material, not a tag path), so
    // there is nothing to name it by on the way out.
    let tris: usize = ass.objects.iter().map(|o| o.triangles_len()).sum();
    assert_eq!(tris, 12, "strips decoded back to the twelve triangles");
    let positions = mesh_positions(&ass);
    let (lo, hi) = bounds_of(&positions);
    assert_close3(lo, LO, 0.05, "lower bound (cm)");
    assert_close3(hi, HI, 0.05, "upper bound (cm)");
    assert_eq!(distinct_corners(&positions, 1.0, 0.05).len(), 8);
    for o in &ass.objects {
        let AssObjectPayload::Mesh { vertices, triangles } = &o.payload else { continue };
        let p: Vec<[f32; 3]> = vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]).collect();
        for t in triangles {
            assert!(faces_outward(t.v.map(|i| p[i as usize]), CENTRE), "triangle {:?} inside out", t.v);
        }
    }
}

/// A triangle whose material index is out of range is imported with
/// material 0, as H3 MCC tool.exe repairs it when it loads the JMS
/// (`sub_1400E3F40`), not dropped: its vertices stay in the mesh and in the
/// compression bounds. The armory sky's source has 18 such triangles
/// reaching 1,816 units past the rest, and its shipped bounds include them.
#[test]
fn a_triangle_with_an_out_of_range_material_is_imported_with_material_zero() {
    use blam_tags::render_import::{render_model_from_jms, RenderOptions};
    let mut jms = box_jms();
    // A face far out along +X on material -1, and one on material 7 (one
    // material in the list).
    for (material, x) in [(-1, 900.0f32), (7, 950.0)] {
        let base = jms.vertices.len() as u32;
        for (y, z) in [(0.0f32, 0.0f32), (10.0, 0.0), (0.0, 10.0)] {
            jms.vertices.push(JmsVertex {
                position: RealPoint3d { x, y, z },
                normal: RealVector3d { i: 1.0, j: 0.0, k: 0.0 },
                tangent: None,
                binormal: None,
                node_sets: vec![(0, 1.0)],
                uvs: vec![RealPoint2d { x: 0.0, y: 0.0 }],
                color: None,
            });
        }
        jms.triangles.push(JmsTriangle { material, v: [base, base + 1, base + 2], region: 0 });
    }
    let opts = RenderOptions { prt_samples: None, ..Default::default() };
    let (tag, report) =
        render_model_from_jms(&jms, &schema("halo3_mcc", "render_model"), &opts).expect("import");
    assert_eq!(report.welded_triangles, 14, "both repaired triangles are kept");
    assert_eq!((report.meshes, report.materials), (1, 1), "on the box's mesh and material");
    let ci = tag.root().field_path("render geometry/compression info").and_then(|f| f.as_block()).unwrap();
    // (min x, max x) are the first pair; the far face sets max x.
    let max_x = ci.element(0).unwrap().read_point3d("position bounds 0").y;
    assert!((max_x - 950.0 * 0.01).abs() < 1e-4, "max x {max_x}");
}

/// The JMS a render model exports is the JMS it was built from: same
/// triangles, same corners, same node.
#[test]
fn a_jms_box_render_model_exports_its_jms_back() {
    let (tag, _) = render_from_box();
    let back = JmsFile::from_render_model(&tag).expect("export");
    assert_eq!(back.nodes.len(), 1);
    assert_eq!(back.nodes[0].name, "frame");
    assert_eq!(back.triangles.len(), 12);
    let positions: Vec<[f32; 3]> =
        back.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]).collect();
    for p in &positions {
        assert!(is_box_corner(*p, 0.05), "{p:?} is not a box corner");
    }
    assert_eq!(distinct_corners(&positions, 1.0, 0.05).len(), 8);
    for t in &back.triangles {
        assert!(faces_outward(t.v.map(|i| positions[i as usize]), CENTRE), "triangle {:?} inside out", t.v);
    }
    // Through text, as a file on disk would be.
    let mut buf = Vec::new();
    back.write(&mut buf, 8213).unwrap();
    let (again, version) = JmsFile::parse(std::str::from_utf8(&buf).unwrap()).expect("parse our own JMS");
    assert_eq!(version, 8213);
    assert_eq!((again.vertices.len(), again.triangles.len()), (back.vertices.len(), 12));
}

/// The collision importer welds before it builds, so the box comes out
/// as a closed solid: six quads, twelve edges, each with a face on both
/// sides — and a tree the verifier agrees with on every ray.
#[test]
fn a_jms_box_becomes_a_collision_model_with_shared_edges() {
    let (tag, report) = collision_from_box();
    assert_eq!((report.regions, report.permutations, report.bsps), (1, 1, 1));
    assert_eq!(report.vertices, 8, "welded down to the box's corners");
    assert_eq!(report.surfaces, 6, "coplanar triangles merged into quads");
    assert_eq!(report.edges, 12);

    let tag = TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).expect("reread collision_model");
    let root = tag.root();
    let bsp = root
        .field_path("regions[0]/permutations[0]/bsps[0]/bsp")
        .and_then(|f| f.as_struct())
        .expect("the box's bsp");
    let sides = edge_sides(&bsp);
    assert_eq!(sides.len(), 12);
    assert!(sides.iter().all(|(l, r)| *l >= 0 && *r >= 0), "an open edge on a closed box: {sides:?}");

    let verify = blam_tags::collision_verify::test_collision_model(&tag, 64).expect("testable");
    assert_eq!(verify.bsps, 1);
    assert_eq!(verify.surfaces, 6);
    assert_eq!(verify.open_rings, 0);
    assert!(verify.leaf_refs > 0);
    assert!(verify.clean(), "{verify:#?}");
    assert_eq!(verify.agreed, verify.rays);
    assert_eq!(verify.unreachable_surfaces, 0);

    let rings = blam_tags::collision_verify::decoded_rings(&bsp).expect("rings");
    assert_eq!(rings.len(), 6);
    for ring in &rings {
        assert_eq!(ring.len(), 4);
        for p in ring {
            assert!(is_box_corner([p[0] * 100.0, p[1] * 100.0, p[2] * 100.0], 1e-2), "{p:?}");
        }
    }
    let (worst, _, _, no_plane) = blam_tags::collision_verify::ring_planarity(&bsp).expect("planarity");
    assert!(worst < 1e-4, "ring off its plane by {worst}");
    assert_eq!(no_plane, 0);
    let (dangling, _, leaves) = blam_tags::collision_verify::dangling_leaf_refs(&bsp).expect("leaf refs");
    assert_eq!(dangling, 0);
    assert!(leaves > 0);
}

/// Replace an integer field with `v`, keeping its width.
fn set_int(el: &mut blam_tags::TagStructMut<'_>, name: &str, v: i64) {
    use blam_tags::TagFieldData as D;
    let mut f = el.field_mut(name).unwrap_or_else(|| panic!("no field {name}"));
    let new = match f.as_ref().value() {
        Some(D::CharInteger(_)) => D::CharInteger(v as i8),
        Some(D::ShortInteger(_)) => D::ShortInteger(v as i16),
        Some(D::LongInteger(_)) => D::LongInteger(v as i32),
        Some(D::Int64Integer(_)) => D::Int64Integer(v),
        other => panic!("{name} is not an integer: {other:?}"),
    };
    f.set(new).unwrap();
}

/// A tree whose leaves index nothing is caught: the surfaces are still
/// there to hit, the tree no longer finds them, and the verifier says
/// so instead of agreeing.
#[test]
fn the_verifier_catches_leaves_that_index_nothing() {
    let (mut tag, _) = collision_from_box();
    {
        let mut root = tag.root_mut();
        let mut f = root.field_path_mut("regions[0]/permutations[0]/bsps[0]/bsp/leaves").expect("leaves");
        let mut leaves = f.as_block_mut().expect("a block");
        assert!(!leaves.is_empty());
        for i in 0..leaves.len() {
            set_int(&mut leaves.element_mut(i).unwrap(), "bsp2d reference count", 0);
        }
    }
    let verify = blam_tags::collision_verify::test_collision_model(&tag, 64).expect("testable");
    assert!(!verify.clean(), "the verifier agreed with a tree that finds nothing: {verify:#?}");
    assert_eq!(verify.leaf_refs, 0);
    // Rays that miss the box agree trivially — nothing either way. Every
    // ray that strikes it is now a miss through the tree.
    assert!(verify.missed > 0, "{verify:#?}");
    assert_eq!(verify.agreed + verify.missed, verify.rays, "{verify:#?}");
    assert_eq!(verify.unreachable_surfaces, 6, "every face is now unreachable");
}

/// A tree that reaches no leaf at all is refused as untestable — the
/// shape `bird_quadwing` ships in — rather than counted as misses.
#[test]
fn the_verifier_refuses_a_tree_that_reaches_no_leaf() {
    use blam_tags::collision_verify::VerifyError;
    let (mut tag, _) = collision_from_box();
    {
        let mut root = tag.root_mut();
        let mut f =
            root.field_path_mut("regions[0]/permutations[0]/bsps[0]/bsp/bsp3d nodes").expect("nodes");
        let mut nodes = f.as_block_mut().expect("a block");
        for i in 0..nodes.len() {
            set_int(&mut nodes.element_mut(i).unwrap(), "node data designator", 0);
        }
    }
    match blam_tags::collision_verify::test_collision_model(&tag, 8) {
        Err(VerifyError::NoUsableTree { surfaces, .. }) => assert_eq!(surfaces, 6),
        other => panic!("expected NoUsableTree, got {other:?}"),
    }
}

/// A collision model with no BSPs has nothing to test.
#[test]
fn the_verifier_reports_an_empty_model_as_empty() {
    let tag = TagFile::new(schema("halo3_mcc", "collision_model")).unwrap();
    assert_eq!(
        blam_tags::collision_verify::test_collision_model(&tag, 8).unwrap_err(),
        blam_tags::collision_verify::VerifyError::Empty
    );
}

/// A fresh, empty directory under the system temp dir, removed on drop.
use common::TempDir;

// ---------------------------------------------------------------- extract

/// Resolves references against tags held as bytes, so every resolve
/// reads a fresh tag the way one off disk would.
struct MemoryResolver(Vec<(String, Vec<u8>)>);

impl blam_tags::extract::TagResolver for MemoryResolver {
    fn resolve(
        &self,
        reference: &str,
        _group_ext: &str,
        _group_tag: u32,
    ) -> Result<TagFile, blam_tags::extract::ExtractError> {
        let (_, bytes) = self
            .0
            .iter()
            .find(|(p, _)| p.eq_ignore_ascii_case(reference))
            .ok_or_else(|| blam_tags::extract::ExtractError::msg(format!("no tag `{reference}`")))?;
        TagFile::read_from_bytes(bytes).map_err(|e| blam_tags::extract::ExtractError::msg(e.to_string()))
    }
}

/// A Halo 3 scenario whose `structure bsps` names each of these paths.
fn scenario_naming(bsps: &[&str]) -> TagFile {
    use blam_tags::{TagFieldData, TagReferenceData};
    let mut tag = TagFile::new(schema("halo3_mcc", "scenario")).unwrap();
    let mut root = tag.root_mut();
    let mut f = root.field_mut("structure bsps").expect("structure bsps");
    let mut block = f.as_block_mut().unwrap();
    for path in bsps {
        let i = block.add_element();
        let mut el = block.element_mut(i).unwrap();
        el.field_mut("structure bsp")
            .expect("structure bsp")
            .set(TagFieldData::TagReference(TagReferenceData {
                group_tag_and_name: Some((u32::from_be_bytes(*b"sbsp"), (*path).to_owned())),
            }))
            .unwrap();
    }
    tag
}

/// A scenario's structure is written out as an ASS under the source-tree
/// layout, and that file reads back as the box: the extraction glue, not
/// just the exporter it calls.
#[test]
fn a_scenario_extracts_its_structure_as_ass() {
    let (sbsp, _) = sbsp_from(&box_ass());
    let resolver = MemoryResolver(vec![(r"levels\synthetic\box".into(), sbsp.write_to_bytes().unwrap())]);
    let scenario = scenario_naming(&[r"levels\synthetic\box"]);
    let out = TempDir::new("synthetic_geometry");

    let summary = blam_tags::extract::geometry::scenario_geometry_to_dir(&scenario, &resolver, out.path(), "synthetic")
        .expect("extract");
    assert_eq!(summary.emitted.len(), 1);
    let emitted = &summary.emitted[0];
    assert_eq!(emitted.bsp_index, 0);
    assert_eq!(emitted.path, out.path().join("synthetic").join("structure").join("box.ASS"));
    assert!(
        summary.warnings.iter().any(|w| w.contains("no lighting_info")),
        "a missing lighting reference is reported: {:?}",
        summary.warnings
    );

    let text = std::fs::read_to_string(&emitted.path).expect("the ASS was written");
    let (ass, version) = blam_tags::ass_parse::parse(&text).expect("the written ASS parses");
    assert_eq!(version, 7, "Halo 3 structure is written as ASS 7");
    let box_mesh = ass
        .objects
        .iter()
        .find(|o| match &o.payload {
            AssObjectPayload::Mesh { triangles, .. } => triangles
                .first()
                .is_some_and(|t| ass.materials[t.material as usize].name == "box_mat"),
            _ => false,
        })
        .expect("the box's cluster is in the file");
    assert_eq!((box_mesh.vertices_len(), box_mesh.triangles_len()), (24, 12));
    let (lo, hi) = bounds_of(&mesh_positions(&AssFile { objects: vec![box_mesh.clone()], ..Default::default() }));
    assert_close3(lo, LO, 1e-2, "extracted lower bound (cm)");
    assert_close3(hi, HI, 1e-2, "extracted upper bound (cm)");
    // The cluster and the sealed world, 24 vertices and 12 triangles
    // each, placed under the scene root; the three marker materials are
    // always declared.
    assert_eq!(emitted.summary, "4 mats, 2 objects (0 lights), 3 instances, 48 verts, 24 tris");
}

/// The flat layout names the file after the scenario and the BSP, and a
/// reference that cannot be resolved is a warning beside the BSPs that
/// can, not a failure of the whole extraction.
#[test]
fn a_scenario_extracts_flat_and_reports_a_missing_bsp() {
    let (sbsp, _) = sbsp_from(&box_ass());
    let resolver = MemoryResolver(vec![(r"levels\synthetic\box".into(), sbsp.write_to_bytes().unwrap())]);
    let scenario = scenario_naming(&[r"levels\synthetic\missing", r"levels\synthetic\box"]);
    let out = TempDir::new("synthetic_geometry_flat");

    let summary = blam_tags::extract::geometry::scenario_geometry(&scenario, &resolver, out.path(), "synthetic", true)
        .expect("one BSP still extracts");
    assert_eq!(summary.emitted.len(), 1);
    assert_eq!(summary.emitted[0].bsp_index, 1, "the second entry is the one that resolved");
    assert_eq!(summary.emitted[0].path, out.path().join("synthetic.box.ass"));
    assert!(summary.emitted[0].path.is_file());
    assert!(
        summary.warnings.iter().any(|w| w.starts_with("structure_bsps[0]") && w.contains("missing")),
        "{:?}",
        summary.warnings
    );

    // Nothing resolvable at all is an error, not an empty success.
    let none = scenario_naming(&[r"levels\synthetic\missing"]);
    assert!(blam_tags::extract::geometry::scenario_geometry_to_dir(&none, &resolver, out.path(), "x").is_err());
    let empty = scenario_naming(&[]);
    assert!(blam_tags::extract::geometry::scenario_geometry_to_dir(&empty, &resolver, out.path(), "x").is_err());
}

/// A Halo 3 particle model holding one quad as a four-index strip.
///
/// No compression info, so positions and texcoords are stored as they
/// are; no variants, so the whole buffer is one object named after the
/// stem.
fn quad_particle_model() -> TagFile {
    use blam_tags::TagFieldData as D;
    let mut tag = TagFile::new(schema("halo3_mcc", "particle_model")).unwrap();
    let mut root = tag.root_mut();
    let mut f = root.field_path_mut("render geometry/per mesh temporary").expect("per mesh temporary");
    let mut pmt = f.as_block_mut().unwrap();
    let i = pmt.add_element();
    let mut mesh = pmt.element_mut(i).unwrap();
    {
        let mut vf = mesh.field_mut("raw vertices").expect("raw vertices");
        let mut verts = vf.as_block_mut().unwrap();
        // A strip 0-1-2-3 over a unit quad in the XY plane, facing +Z.
        for (p, uv) in [
            ([0.0f32, 0.0], [0.125f32, 0.25]),
            ([1.0, 0.0], [0.625, 0.25]),
            ([0.0, 2.0], [0.125, 0.875]),
            ([1.0, 2.0], [0.625, 0.875]),
        ] {
            let k = verts.add_element();
            let mut v = verts.element_mut(k).unwrap();
            v.field_mut("position").unwrap().set(D::RealPoint3d(RealPoint3d { x: p[0], y: p[1], z: 0.5 })).unwrap();
            v.field_mut("normal").unwrap().set(D::RealPoint3d(RealPoint3d { x: 0.0, y: 0.0, z: 1.0 })).unwrap();
            v.field_mut("texcoord").unwrap().set(D::RealPoint2d(RealPoint2d { x: uv[0], y: uv[1] })).unwrap();
        }
    }
    let mut xf = mesh.field_mut("raw indices").expect("raw indices");
    let mut idx = xf.as_block_mut().unwrap();
    for n in [0i16, 1, 2, 3] {
        let k = idx.add_element();
        idx.element_mut(k).unwrap().field_mut("word").unwrap().set(D::ShortInteger(n)).unwrap();
    }
    tag
}

/// A particle model extracts to its manifest and one JMS, and the JMS
/// holds the quad: two triangles from a four-index strip, in
/// centimetres, with V flipped back.
#[test]
fn a_particle_model_extracts_its_manifest_and_jms() {
    let tag = TagFile::read_from_bytes(&quad_particle_model().write_to_bytes().unwrap()).expect("reread pmdf");
    let out = TempDir::new("synthetic_particle");
    let summary = blam_tags::extract::particle_model::particle_model_to_dir(&tag, out.path(), "quad").expect("extract");

    assert!(!summary.names_are_authentic, "gen3 stores no object names");
    assert_eq!(summary.emitted.len(), 2, "the manifest and one JMS");
    assert_eq!(summary.emitted[0].object, None);
    assert_eq!(summary.emitted[0].path, out.path().join("quad").join("quad.jmi"));
    assert_eq!(summary.emitted[1].object.as_deref(), Some("quad"));
    assert_eq!(summary.emitted[1].path, out.path().join("quad").join("quad").join("render").join("quad.JMS"));

    let jmi = std::fs::read_to_string(&summary.emitted[0].path).expect("manifest written");
    assert!(jmi.lines().any(|l| l.trim() == "quad"), "manifest names the object:\n{jmi}");

    let text = std::fs::read_to_string(&summary.emitted[1].path).expect("JMS written");
    let (jms, version) = JmsFile::parse(&text).expect("the written JMS parses");
    assert_eq!(version, 8213, "Halo 3's JMS version");
    assert_eq!(jms.triangles.len(), 2, "a four-index strip is two triangles");
    let pos: Vec<[f32; 3]> = jms.vertices.iter().map(|v| [v.position.x, v.position.y, v.position.z]).collect();
    let (lo, hi) = bounds_of(&pos);
    assert_close3(lo, [0.0, 0.0, 50.0], 1e-3, "quad lower bound (cm)");
    assert_close3(hi, [100.0, 200.0, 50.0], 1e-3, "quad upper bound (cm)");
    // Both triangles face the stored normal: the strip's alternating
    // winding was undone.
    for t in &jms.triangles {
        let [a, b, c] = t.v.map(|i| pos[i as usize]);
        let z = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        assert!(z > 0.0, "triangle {:?} faces away from +Z", t.v);
    }
    for v in &jms.vertices {
        let uv = v.uvs[0];
        assert!(
            QUAD_UV.iter().any(|q| (q[0] - uv.x).abs() < 1e-4 && (1.0 - q[1] - uv.y).abs() < 1e-4),
            "texcoord {:?} is not a stored one with V flipped",
            (uv.x, uv.y)
        );
    }
}

/// A particle model with no geometry is refused, not written as an
/// empty manifest.
#[test]
fn an_empty_particle_model_is_refused() {
    let tag = TagFile::new(schema("halo3_mcc", "particle_model")).unwrap();
    let out = TempDir::new("synthetic_particle_empty");
    assert!(blam_tags::extract::particle_model::particle_model_to_dir(&tag, out.path(), "nothing").is_err());
}

// -------------------------------------------------------------- animation

/// Frames in the synthetic animation.
const ANIM_FRAMES: usize = 3;

/// `bone`'s rotation about +Z at each frame, in radians.
const BONE_YAW: [f32; ANIM_FRAMES] = [0.0, std::f32::consts::FRAC_PI_4, std::f32::consts::FRAC_PI_2];
/// `bone`'s X translation at each frame, in world units.
const BONE_X: [f32; ANIM_FRAMES] = [0.1, 0.2, 0.3];
/// `frame`'s rest translation, held by the static stream.
const ROOT_Z: f32 = 1.0;

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// A fullframe codec header: codec, node counts, the absolute offsets of
/// the translation and scale runs, and the per-node strides.
fn codec_header(codec: u8, counts: [u8; 3], offsets: [u32; 2], strides: [u32; 3]) -> Vec<u8> {
    let mut h = vec![codec, counts[0], counts[1], counts[2]];
    h.extend_from_slice(&[0; 8]); // error value, compression rate
    put_u32(&mut h, offsets[0]);
    put_u32(&mut h, offsets[1]);
    for s in strides {
        put_u32(&mut h, s);
    }
    assert_eq!(h.len(), 32);
    h
}

/// A Halo 3 `animation_data` blob for a two-node skeleton, laid out the
/// way the H3 decoder reads it:
///
/// * the static stream (codec 1, uncompressed static): `frame`'s
///   rotation and translation, and both nodes' scale;
/// * the animated stream (codec 2, uncompressed animated): `bone`'s
///   rotation (f32 quaternions) and translation, per frame;
/// * the static and then the animated node-flag bit arrays, three
///   32-bit words each (rotation, translation, scale).
///
/// Returns the blob and the `(default_data, animated stream)` sizes.
fn two_node_blob() -> (Vec<u8>, usize, usize) {
    // Static: one rotated, one translated, two scaled node(s).
    let mut s = codec_header(1, [1, 1, 2], [40, 52], [0, 0, 0]);
    for c in [0i16, 0, 0, 32767] {
        s.extend_from_slice(&c.to_le_bytes());
    }
    for c in [0.0, 0.0, ROOT_Z] {
        put_f32(&mut s, c);
    }
    put_f32(&mut s, 1.0);
    put_f32(&mut s, 1.0);
    assert_eq!(s.len(), 60);

    // Animated: one rotated and one translated node over three frames.
    let rot_stride = 16 * ANIM_FRAMES as u32;
    let trans_stride = 12 * ANIM_FRAMES as u32;
    let trans_at = 32 + rot_stride;
    let mut a = codec_header(2, [1, 1, 0], [trans_at, trans_at + trans_stride], [rot_stride, trans_stride, 0]);
    for yaw in BONE_YAW {
        for c in [0.0, 0.0, (yaw / 2.0).sin(), (yaw / 2.0).cos()] {
            put_f32(&mut a, c);
        }
    }
    for x in BONE_X {
        for c in [x, 0.0, 0.0] {
            put_f32(&mut a, c);
        }
    }
    let animated_len = a.len();

    let mut blob = s;
    blob.extend_from_slice(&a);
    // Static flags: rotation {frame}, translation {frame}, scale {frame, bone}.
    for word in [0b01u32, 0b01, 0b11] {
        put_u32(&mut blob, word);
    }
    // Animated flags: rotation {bone}, translation {bone}, scale {}.
    for word in [0b10u32, 0b10, 0b00] {
        put_u32(&mut blob, word);
    }
    (blob, 60, animated_len)
}

/// A Halo 3 animation graph: skeleton `frame` -> `bone`, one base
/// animation `combat:idle` whose payload lives in a tag resource.
fn two_node_jmad() -> TagFile {
    use blam_tags::{StringIdData, TagFieldData as D};
    let sid = |s: &str| D::StringId(StringIdData { string: s.into() });
    let (blob, default_data, _) = two_node_blob();

    let mut tag = TagFile::new(schema("halo3_mcc", "model_animation_graph")).unwrap();
    let mut root = tag.root_mut();
    {
        let mut f = root.field_path_mut("definitions/skeleton nodes").expect("skeleton nodes");
        let mut nodes = f.as_block_mut().unwrap();
        for (name, parent, first_child) in [("frame", -1i16, 1i16), ("bone", 0, -1)] {
            let i = nodes.add_element();
            let mut n = nodes.element_mut(i).unwrap();
            n.field_mut("name").unwrap().set(sid(name)).unwrap();
            n.field_mut("parent node index").unwrap().set(D::ShortBlockIndex(parent)).unwrap();
            n.field_mut("first child node index").unwrap().set(D::ShortBlockIndex(first_child)).unwrap();
            n.field_mut("next sibling node index").unwrap().set(D::ShortBlockIndex(-1)).unwrap();
        }
    }
    {
        let mut f = root.field_path_mut("definitions/animations").expect("animations");
        let mut anims = f.as_block_mut().unwrap();
        let i = anims.add_element();
        let mut a = anims.element_mut(i).unwrap();
        a.field_mut("name").unwrap().set(sid("combat:idle")).unwrap();
        a.field_mut("node count").unwrap().set(D::CharInteger(2)).unwrap();
        a.field_mut("frame count").unwrap().set(D::ShortInteger(ANIM_FRAMES as i16)).unwrap();
        a.field_mut("animation type").unwrap().set_option("base").unwrap();
        a.field_mut("frame info type").unwrap().set_option("none").unwrap();
        a.field_mut("node list checksum").unwrap().set(D::LongInteger(0x1234_5678)).unwrap();
        a.field_mut("resource_group").unwrap().set(D::ShortInteger(0)).unwrap();
        a.field_mut("resource_group_member").unwrap().set(D::ShortInteger(0)).unwrap();
    }
    {
        let mut f = root.field_path_mut("tag resource groups").expect("tag resource groups");
        let mut groups = f.as_block_mut().unwrap();
        let i = groups.add_element();
        let mut g = groups.element_mut(i).unwrap();
        let mut rf = g.field_mut("tag_resource").expect("tag_resource");
        rf.init_resource().expect("a fresh resource");
        let mut header = rf.as_resource_struct_mut().expect("the resource's struct");
        let mut mf = header.field_mut("group_members").expect("group_members");
        let mut members = mf.as_block_mut().unwrap();
        let k = members.add_element();
        let mut m = members.element_mut(k).unwrap();
        m.field_mut("animation_index").unwrap().set(D::LongInteger(0)).unwrap();
        m.field_mut("frame count").unwrap().set(D::ShortInteger(ANIM_FRAMES as i16)).unwrap();
        m.field_mut("node count").unwrap().set(D::CharInteger(2)).unwrap();
        {
            let mut sf = m.field_mut("data sizes").expect("data sizes");
            let mut sizes = sf.as_struct_mut().unwrap();
            sizes.field_mut("static_node_flags").unwrap().set(D::CharInteger(12)).unwrap();
            sizes.field_mut("animated_node_flags").unwrap().set(D::CharInteger(12)).unwrap();
            sizes.field_mut("default_data").unwrap().set(D::ShortInteger(default_data as i16)).unwrap();
            sizes
                .field_mut("uncompressed_data")
                .unwrap()
                .set(D::LongInteger((blob.len() - default_data - 24) as i32))
                .unwrap();
        }
        m.field_mut("animation_data").unwrap().set(D::Data(blob)).unwrap();
    }
    tag
}

fn approx(a: f32, b: f32, tol: f32) -> bool {
    (a - b).abs() <= tol
}

/// The animation graph reads back as one base animation whose static
/// and animated streams decode to the frames written, and whose pose
/// puts each node where those frames say.
#[test]
fn a_synthetic_animation_graph_decodes_and_poses() {
    use blam_tags::animation::{AnimatedStreamStatus, Animation, Skeleton};
    let tag = TagFile::read_from_bytes(&two_node_jmad().write_to_bytes().unwrap()).expect("reread jmad");
    let animation = Animation::new(&tag).expect("an animation graph");
    assert_eq!(animation.len(), 1);
    assert!(animation.parent().is_none());
    let group = animation.find("combat:idle").expect("found by name");
    assert_eq!(group.animation_type.as_ref().map(blam_tags::animation::OptionName::name), Some("base"));
    assert_eq!(group.frame_count, ANIM_FRAMES as i16);
    assert_eq!(group.node_count, 2);
    assert_eq!(group.codec_byte, Some(1), "the blob opens with the static stream");
    assert_eq!(group.animated_codec_byte(), Some(2), "the animated stream follows at default_data");

    let clip = group.decode().expect("decode");
    assert!(matches!(clip.animated_status, AnimatedStreamStatus::Decoded), "{:?}", clip.animated_status);
    assert_eq!(clip.frame_count as usize, ANIM_FRAMES);

    let skeleton = Skeleton::from_tag(&tag);
    assert_eq!(skeleton.nodes.iter().map(|n| n.name.as_str()).collect::<Vec<_>>(), ["frame", "bone"]);
    assert_eq!(skeleton.nodes[1].parent, 0);

    let pose = clip.pose(&skeleton, None);
    assert_eq!(pose.frames.len(), ANIM_FRAMES);
    for (f, frame) in pose.frames.iter().enumerate() {
        assert_eq!(frame.len(), 2);
        let root = frame[0];
        assert!(approx(root.translation.z, ROOT_Z, 1e-6), "frame {f}: root {:?}", root.translation);
        assert!(approx(root.rotation.w.abs(), 1.0, 1e-4), "frame {f}: root rotation {:?}", root.rotation);
        let bone = frame[1];
        assert!(approx(bone.translation.x, BONE_X[f], 1e-6), "frame {f}: bone at {:?}", bone.translation);
        let half = BONE_YAW[f] / 2.0;
        assert!(
            approx(bone.rotation.k, half.sin(), 1e-5) && approx(bone.rotation.w, half.cos(), 1e-5),
            "frame {f}: bone rotation {:?}, wanted yaw {}",
            bone.rotation,
            BONE_YAW[f]
        );
        assert!(approx(bone.scale, 1.0, 1e-6) && approx(root.scale, 1.0, 1e-6));
    }
}

/// The JMA a graph extracts to carries the same frames, in object space
/// and centimetres, with the held trailing frame Tool expects.
#[test]
fn a_synthetic_animation_graph_extracts_to_jmm() {
    let tag = TagFile::read_from_bytes(&two_node_jmad().write_to_bytes().unwrap()).expect("reread jmad");
    let out = TempDir::new("synthetic_animation");
    let summary = blam_tags::extract::animation::animations_to_dir(
        &tag,
        &MemoryResolver(Vec::new()),
        out.path(),
        "synthetic",
        blam_tags::game::Game::Halo3,
    )
    .expect("extract");
    assert_eq!((summary.written, summary.skipped), (1, 0), "{:?}", summary.warnings);

    let path = out.path().join("synthetic").join("animations").join("combat idle.JMM"); // `:` becomes a space
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{} was not written: {e}", path.display()));
    let mut t = text.split_whitespace();
    let mut next = || t.next().expect("the JMA ended early");
    assert_eq!(next(), "16394", "Halo 3 writes the absolute JMA version");
    assert_eq!(next(), (0x1234_5678).to_string(), "the node list checksum");
    assert_eq!(next(), (ANIM_FRAMES + 1).to_string(), "codec frames plus the held frame");
    assert_eq!(next(), "30");
    assert_eq!(next(), "1");
    assert_eq!(next(), "synthetic");
    assert_eq!(next(), "2");
    assert_eq!((next(), next()), ("frame", "-1"));
    assert_eq!((next(), next()), ("bone", "0"));

    let mut read = |n: usize| -> Vec<f32> { (0..n).map(|_| next().parse::<f32>().expect("a number")).collect() };
    for f in 0..=ANIM_FRAMES {
        let src = f.min(ANIM_FRAMES - 1); // the last frame is held
        let root = read(8);
        assert!(approx(root[2], ROOT_Z * 100.0, 1e-3), "frame {f}: root {root:?}");
        let bone = read(8);
        // Object space: the bone sits on top of the root.
        assert!(approx(bone[0], BONE_X[src] * 100.0, 1e-3), "frame {f}: bone {bone:?}");
        assert!(approx(bone[2], ROOT_Z * 100.0, 1e-3), "frame {f}: bone {bone:?}");
        let half = BONE_YAW[src] / 2.0;
        assert!(approx(bone[5], half.sin(), 1e-4) && approx(bone[6], half.cos(), 1e-4), "frame {f}: bone {bone:?}");
    }
    assert!(t.next().is_none(), "nothing after the last frame");
}
