use super::JmsFile;
use crate::tag_files::single_tag_file::TagFile;
use crate::iostore::IoStoreArchive;

/// Campaign Evolved's `pakchunk0-WinGDK.utoc`, named by `BLAM_TEST_CE_PAK0`.
fn pak0() -> Option<std::path::PathBuf> {

    std::env::var_os("BLAM_TEST_CE_PAK0").map(std::path::PathBuf::from)

}
const PELICAN: &str = "objects/vehicles/human/pelican/pelican";

fn read(archive: &IoStoreArchive, group: &str) -> Option<TagFile> {
    let needle = format!("{PELICAN}-{group}.ubulk");
    let entry = archive
        .ublock_entries()
        .find(|e| e.path.to_ascii_lowercase().replace('\\', "/").ends_with(&needle))?;
    let path = entry.path.clone();
    TagFile::read_from_bytes(&archive.read(&path).ok()?).ok()
}

/// The Pelican's whole hull is 38 polyhedra behind a MOPP-wrapped list, and
/// its doors hang off bones the physics tag does not store transforms for.
/// Both were exported wrong: every hull piece unparented, every bone at the
/// origin.
#[test]
fn pelican_physics_binds_its_hull_and_poses_its_bones() {
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let archive = IoStoreArchive::open(&pak0).expect("open pakchunk0");
    let (Some(phmo), Some(skel)) = (read(&archive, "physics_model"), read(&archive, "skeleton_model"))
    else {
        panic!("pelican physics_model/skeleton_model not found in pakchunk0");
    };
    let rest = JmsFile::skeleton_rest_pose(&skel).expect("rest pose");
    let jms = JmsFile::from_physics_model_with_skeleton(&phmo, &rest).expect("physics jms");

    assert_eq!(jms.convex_shapes.len(), 38, "the hull is 38 convex pieces");
    let unparented = jms
        .spheres
        .iter()
        .map(|s| s.parent)
        .chain(jms.capsules.iter().map(|c| c.parent))
        .chain(jms.boxes.iter().map(|b| b.parent))
        .chain(jms.convex_shapes.iter().map(|c| c.parent))
        .filter(|p| *p < 0)
        .count();
    assert_eq!(unparented, 0, "every shape reaches a bone through the mopp/list");

    let posed = jms
        .nodes
        .iter()
        .filter(|n| {
            n.translation.x != 0.0 || n.translation.y != 0.0 || n.translation.z != 0.0
        })
        .count();
    assert!(posed > 50, "expected a posed armature, got {posed}/{} bones", jms.nodes.len());
}

/// Reorienting the armature to match the render JMS must not move anything:
/// bone positions are preserved by construction, and each node-local shape is
/// counter-rotated so its world placement holds.
#[test]
fn reorienting_preserves_where_every_shape_sits() {
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let archive = IoStoreArchive::open(&pak0).expect("open pakchunk0");
    let (Some(phmo), Some(skel)) = (read(&archive, "physics_model"), read(&archive, "skeleton_model"))
    else {
        panic!("pelican physics_model/skeleton_model not found in pakchunk0");
    };
    let rest = JmsFile::skeleton_rest_pose(&skel).expect("rest pose");
    let before = JmsFile::from_physics_model_with_skeleton(&phmo, &rest).expect("physics jms");
    let mut after = JmsFile::from_physics_model_with_skeleton(&phmo, &rest).expect("physics jms");
    after.reorient_for_campaign_evolved(&skel);

    // World placement of a shape = its bone's transform composed with its own.
    let world = |jms: &JmsFile, parent: i32, local: crate::math::RealPoint3d| {
        let node = &jms.nodes[parent.max(0) as usize];
        node.translation + node.rotation * local.as_vector()
    };
    let mut rotated = 0;
    for (a, b) in before.boxes.iter().zip(after.boxes.iter()) {
        let (wa, wb) = (world(&before, a.parent, a.translation), world(&after, b.parent, b.translation));
        let drift = (wa.x - wb.x).abs() + (wa.y - wb.y).abs() + (wa.z - wb.z).abs();
        assert!(drift < 0.01, "box {} moved by {drift}", a.name);
    }
    // A hull point is placed by the hull's own transform first, as the
    // physics importer places it, then by its bone.
    let in_node = |hull: &super::JmsConvex, v: crate::math::RealPoint3d| {
        hull.translation + hull.rotation * v.as_vector()
    };
    for (a, b) in before.convex_shapes.iter().zip(after.convex_shapes.iter()) {
        for (va, vb) in a.vertices.iter().zip(b.vertices.iter()) {
            let (wa, wb) =
                (world(&before, a.parent, in_node(a, *va)), world(&after, b.parent, in_node(b, *vb)));
            let drift = (wa.x - wb.x).abs() + (wa.y - wb.y).abs() + (wa.z - wb.z).abs();
            assert!(drift < 0.05, "hull point of {} moved by {drift}", a.name);
        }
    }
    for (a, b) in before.nodes.iter().zip(after.nodes.iter()) {
        let drift = (a.translation.x - b.translation.x).abs()
            + (a.translation.y - b.translation.y).abs()
            + (a.translation.z - b.translation.z).abs();
        assert!(drift < 0.001, "bone {} moved", a.name);
        let dot = a.rotation.i * b.rotation.i
            + a.rotation.j * b.rotation.j
            + a.rotation.k * b.rotation.k
            + a.rotation.w * b.rotation.w;
        if dot.abs() < 0.9999 {
            rotated += 1;
        }
    }
    assert!(rotated > 40, "expected the armature to actually be reoriented, {rotated} bones changed");
}

/// A collision JMS used to carry an armature of bones all sitting at the
/// origin, whatever skeleton it was given.
#[test]
fn pelican_collision_carries_a_posed_armature() {
    let Some(pak0) = pak0() else {
        eprintln!("skipped: no BLAM_TEST_CE_PAK0");
        return;
    };
    let archive = IoStoreArchive::open(&pak0).expect("open pakchunk0");
    let (Some(coll), Some(skel)) = (read(&archive, "collision_model"), read(&archive, "skeleton_model"))
    else {
        panic!("pelican collision_model/skeleton_model not found in pakchunk0");
    };
    let rest = JmsFile::skeleton_rest_pose(&skel).expect("rest pose");
    let plain = JmsFile::from_collision_model(&coll).expect("collision jms");
    let posed = JmsFile::from_collision_model_with_skeleton(&coll, &rest).expect("collision jms");

    assert!(
        plain.nodes.iter().all(|n| n.translation.x == 0.0 && n.translation.z == 0.0),
        "without a skeleton there is nothing to pose with"
    );
    let posed_bones = posed
        .nodes
        .iter()
        .filter(|n| {
            n.translation.x != 0.0 || n.translation.y != 0.0 || n.translation.z != 0.0
        })
        .count();
    assert!(posed_bones > 50, "expected a posed armature, got {posed_bones}");
    // And the geometry itself lands out at the wings rather than stacked on
    // the fuselage centre.
    let spread = |jms: &JmsFile| {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for v in &jms.vertices {
            lo = lo.min(v.position.y);
            hi = hi.max(v.position.y);
        }
        hi - lo
    };
    assert!(spread(&posed) > spread(&plain) + 100.0, "composing should spread the hulls out");
}
/// Every gen3 physics sphere used to export as a point: radius 0 at the node
/// origin. The reader asked the sphere element for `radius`, but the struct
/// keeps it in `sphere shape` and the centre in `translate shape`, and `field`
/// does not descend — so both reads fell through to their defaults, and a tag
/// with a hundred spheres produced a hundred zero-radius points stacked on the
/// same vertex. H3, ODST, Reach, H4 and CE all use this layout; only H2, whose
/// spheres are flat, was right.
///
/// Built from the definitions rather than a shipped tag, so it runs anywhere.
#[test]
fn a_gen3_physics_sphere_exports_its_radius_and_its_centre() {
    use super::physics::{read_phmo_spheres, PhmoLayout};
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::math::RealVector3d;
    use crate::TagFile;
    use std::collections::HashMap;

    let mut tag = TagFile::new("../definitions/halo3_mcc/physics_model.json")
        .expect("a Reach/H3 physics_model");
    {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut("spheres").expect("the spheres block");
        field.as_block_mut().expect("spheres is a block").add_element();
    }
    {
        let mut root = tag.root_mut();
        root.field_path_mut("spheres[0]/sphere shape/radius")
            .expect("a radius inside `sphere shape`")
            .set(TagFieldData::Real(1.64))
            .expect("set the radius");
        root.field_path_mut("spheres[0]/translate shape/translation")
            .expect("a translation inside `translate shape`")
            .set(TagFieldData::RealVector3d(RealVector3d { i: 0.5, j: 0.25, k: 0.0 }))
            .expect("set the translation");
    }

    let spheres = read_phmo_spheres(&tag.root(), &PhmoLayout::Gen3 { parents: &HashMap::new() });

    assert_eq!(spheres.len(), 1);
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    assert!(
        near(spheres[0].radius, 1.64 * crate::geometry::SCALE),
        "sphere radius read as {}, not the {} in `sphere shape/radius`",
        spheres[0].radius,
        1.64 * crate::geometry::SCALE,
    );
    assert!(
        near(spheres[0].translation.x, 0.5 * crate::geometry::SCALE)
            && near(spheres[0].translation.y, 0.25 * crate::geometry::SCALE),
        "sphere centre read as {:?}, not the {} in `translate shape/translation`",
        spheres[0].translation,
        "0.5, 0.25",
    );
}

/// A polyhedron reached through a list a rigid body names takes that
/// body's node, with the shape types read by option name.
#[test]
fn a_shape_behind_a_list_takes_its_rigid_bodys_node() {
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::tag_writer::try_set_option;
    use crate::TagFile;
    let mut tag = TagFile::new("../definitions/halo3_mcc/physics_model.json").expect("a physics_model");
    for block in ["rigid bodies", "lists", "list shapes"] {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(block).unwrap();
        field.as_block_mut().unwrap().add_element();
    }
    {
        let mut root = tag.root_mut();
        root.field_path_mut("rigid bodies[0]/node").unwrap().set(TagFieldData::ShortBlockIndex(3)).unwrap();
        root.field_path_mut("lists[0]/child shapes size").unwrap().set(TagFieldData::LongInteger(1)).unwrap();
    }
    for (path, kind) in [("rigid bodies[0]/shape reference", "list"), ("list shapes[0]/shape reference", "polyhedron")] {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).unwrap();
        let mut reference = field.as_struct_mut().unwrap();
        assert!(try_set_option(&mut reference, "shape type", kind));
        reference.field_mut("shape").unwrap().set(TagFieldData::CustomShortBlockIndex(0)).unwrap();
    }
    let lookup = super::physics::build_phmo_parent_lookup(&tag.root());
    assert_eq!(lookup.get(&(super::physics::SHAPE_TYPE_POLYHEDRON, 0)), Some(&3));
    assert_eq!(lookup.get(&(super::physics::SHAPE_TYPE_LIST, 0)), Some(&3));
}

/// H2's Tool builds a box from half the JMS dimensions and takes no
/// convex radius off, so nothing is added back on export: the shipped
/// elevator_lockout box, 120 × 160 × 20 in its source JMS, stores half
/// extents 0.6, 0.8, 0.1. The rotation columns read straight through.
#[test]
fn an_h2_box_exports_its_stored_size_without_a_radius() {
    use super::physics::{read_phmo_boxes, PhmoLayout};
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::math::{RealQuaternion, RealVector3d};
    use crate::TagFile;
    use std::collections::HashMap;

    let mut tag = TagFile::new("../definitions/halo2_mcc/physics_model.json")
        .expect("an H2 physics_model");
    {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut("boxes").expect("the boxes block");
        field.as_block_mut().expect("boxes is a block").add_element();
    }
    let yaw = RealQuaternion::from_yaw(30f32.to_radians());
    let cols = yaw.to_basis_columns();
    let v = |c: [f32; 3]| TagFieldData::RealVector3d(RealVector3d { i: c[0], j: c[1], k: c[2] });
    {
        let mut root = tag.root_mut();
        for (path, value) in [
            ("boxes[0]/half extents", v([0.6, 0.8, 0.1])),
            ("boxes[0]/radius", TagFieldData::Real(0.05)),
            ("boxes[0]/rotation i", v(cols[0])),
            ("boxes[0]/rotation j", v(cols[1])),
            ("boxes[0]/rotation k", v(cols[2])),
        ] {
            root.field_path_mut(path)
                .unwrap_or_else(|| panic!("{path}"))
                .set(value)
                .unwrap_or_else(|_| panic!("set {path}"));
        }
    }

    let boxes = read_phmo_boxes(
        &tag.root(),
        &PhmoLayout::H2 { parent_map: &HashMap::new(), name_to_node: &HashMap::new(), default_node: -1 },
    );
    assert_eq!(boxes.len(), 1);
    let near = |a: f32, b: f32| (a - b).abs() < 1e-3;
    let b = &boxes[0];
    assert!(near(b.width, 120.0) && near(b.length, 160.0) && near(b.height, 20.0),
        "box read as {} × {} × {}", b.width, b.length, b.height);
    let dot = yaw.i * b.rotation.i + yaw.j * b.rotation.j + yaw.k * b.rotation.k + yaw.w * b.rotation.w;
    assert!(dot.abs() > 1.0 - 1e-5, "rotation {:?} is not the stored {yaw:?}", b.rotation);
}
