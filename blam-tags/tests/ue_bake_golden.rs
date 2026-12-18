//! The two Campaign Evolved Unreal bakes, pinned on inputs built in the test.
//!
//! `JmsFile::from_ue_meshes` and `RenderModel::from_ue_meshes` turn Unreal
//! skeletal, static and MetaHuman world-space meshes into classic geometry
//! on a classic `skeleton_model`. Shipped Campaign Evolved packages cannot be
//! committed, so the skeleton is made from the definitions and the meshes from
//! code, chosen to reach every branch of both bakes: a bone the skeleton lacks,
//! a vertex with five influences (the render model keeps four), an unweighted
//! vertex, a degenerate triangle, a section past the index buffer, a static
//! piece with a relative transform, a world-anchored hat and a MetaHuman face
//! whose clavicles drive the shoulder-line yaw.
//!
//! Each output is pinned by an FNV-1a hash of its `Debug` text (which prints
//! every float exactly) and, for the JMS, of the written file, so a change
//! to either bake's arithmetic, ordering or naming moves a hash.
#![cfg(feature = "iostore")]

use std::path::PathBuf;

use blam_tags::tag_files::tag_fields::{StringIdData, TagFieldData};
use blam_tags::iostore::asset::skeletal_mesh::{Influence, SkelBone, SkelSection, SkelVertex, SkeletalMesh};
use blam_tags::iostore::asset::static_mesh::{StaticMesh, StaticVertex};
use blam_tags::iostore::object::unversioned::MeshTransform;
use blam_tags::jms::{UeMeshPart, UeStaticPart, UeWorldPart};
use blam_tags::math::{RealPoint3d, RealQuaternion};
use blam_tags::render_model::RenderModel;
use blam_tags::{JmsFile, TagFile};

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |hash, &b| (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

fn set(element: &mut blam_tags::TagStructMut<'_>, field: &str, value: TagFieldData) {
    element.field_mut(field).unwrap_or_else(|| panic!("no field {field}")).set(value).unwrap();
}

fn sid(text: &str) -> TagFieldData {
    TagFieldData::StringId(StringIdData { string: text.into() })
}

/// A Campaign Evolved `skeleton_model`: five nodes off the identity, two
/// regions with permutations and one marker group.
fn skeleton() -> TagFile {
    let schema = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions/haloce_evolved/skeleton_model.json");
    let mut tag = TagFile::new(&schema).unwrap();
    let mut root = tag.root_mut();
    {
        let mut field = root.field_mut("nodes").unwrap();
        let mut nodes = field.as_block_mut().unwrap();
        // name, parent, translation (wu), rotation (unnormalized on purpose)
        let rows: [(&str, i16, [f32; 3], [f32; 4]); 5] = [
            ("pelvis", -1, [0.0, 0.0, 0.31], [0.0, 0.0, 0.1, 0.99]),
            ("spine", 0, [0.05, 0.01, 0.12], [0.02, 0.1, 0.0, 1.0]),
            ("shoulder_l", 1, [0.03, 0.17, 0.09], [0.3, 0.0, 0.2, 0.9]),
            ("shoulder_r", 1, [0.03, -0.16, 0.08], [-0.3, 0.05, -0.2, 0.9]),
            ("head", 1, [0.01, 0.0, 0.21], [0.0, -0.1, 0.0, 0.995]),
        ];
        for (name, parent, t, q) in rows {
            let i = nodes.add_element();
            let mut e = nodes.element_mut(i).unwrap();
            set(&mut e, "name", sid(name));
            set(&mut e, "parent node", TagFieldData::ShortBlockIndex(parent));
            set(&mut e, "default translation", TagFieldData::RealPoint3d(RealPoint3d { x: t[0], y: t[1], z: t[2] }));
            set(
                &mut e,
                "default rotation",
                TagFieldData::RealQuaternion(RealQuaternion { i: q[0], j: q[1], k: q[2], w: q[3] }),
            );
        }
    }
    {
        let mut field = root.field_mut("regions").unwrap();
        let mut regions = field.as_block_mut().unwrap();
        for (name, perms) in [("body", &["base", "armored"][..]), ("head", &["default"][..])] {
            let i = regions.add_element();
            let mut e = regions.element_mut(i).unwrap();
            set(&mut e, "name", sid(name));
            let mut pf = e.field_mut("permutations").unwrap();
            let mut pb = pf.as_block_mut().unwrap();
            for perm in perms {
                let j = pb.add_element();
                let mut p = pb.element_mut(j).unwrap();
                set(&mut p, "name", sid(perm));
            }
        }
    }
    {
        let mut field = root.field_mut("marker groups").unwrap();
        let mut groups = field.as_block_mut().unwrap();
        let i = groups.add_element();
        let mut g = groups.element_mut(i).unwrap();
        set(&mut g, "name", sid("primary_trigger"));
        let mut mf = g.field_mut("markers").unwrap();
        let mut markers = mf.as_block_mut().unwrap();
        let j = markers.add_element();
        let mut m = markers.element_mut(j).unwrap();
        set(&mut m, "node index", TagFieldData::ShortBlockIndex(4));
        set(&mut m, "translation", TagFieldData::RealPoint3d(RealPoint3d { x: 0.02, y: 0.0, z: 0.05 }));
        set(&mut m, "rotation", TagFieldData::RealQuaternion(RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }));
    }
    tag
}

fn bone(name: &str, parent: i32, rotation: [f32; 4], translation: [f32; 3]) -> SkelBone {
    SkelBone { name: name.into(), parent, rest_rotation: rotation, rest_translation: translation }
}

fn section(material_index: u16, base_index: u32, num_triangles: u32) -> SkelSection {
    SkelSection { material_index, base_index, num_triangles, base_vertex: 0, num_vertices: 0, bone_map: Vec::new() }
}

fn skel_vertex(position: [f32; 3], normal: [f32; 3], uv: [f32; 2], influences: &[(u16, f32)]) -> SkelVertex {
    SkelVertex {
        position,
        normal,
        uv,
        influences: influences.iter().map(|&(bone, weight)| Influence { bone, weight }).collect(),
    }
}

/// A body on a UE rig: an extra `World` root, the classic bones Y-flipped
/// with a bind that differs from the tag's, and a bone the tag lacks.
fn body() -> SkeletalMesh {
    SkeletalMesh {
        bones: vec![
            bone("World", -1, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
            bone("Pelvis", 0, [0.0, 0.0, -0.1, 0.99], [0.0, 0.0, 94.5]),
            bone("SPINE", 1, [-0.02, 0.1, 0.0, 1.0], [15.2, -3.0, 36.6]),
            bone("Shoulder_L", 2, [-0.3, 0.0, -0.2, 0.9], [9.1, -51.8, 27.4]),
            bone("cloth_extra", 2, [0.0, 0.7, 0.0, 0.7], [1.0, 2.0, 3.0]),
        ],
        sections: vec![section(1, 0, 3), section(0, 9, 2), section(1, 300, 4)],
        indices: vec![0, 1, 2, 2, 1, 3, 3, 3, 4, 4, 5, 0, 1, 5, 4],
        vertices: vec![
            skel_vertex([0.0, 0.0, 100.0], [0.0, 0.0, 1.0], [0.1, 0.2], &[(1, 1.0)]),
            skel_vertex([12.5, -3.25, 130.0], [0.6, -0.8, 0.0], [0.3, 0.7], &[(1, 0.5), (2, 0.5)]),
            skel_vertex([5.0, -48.0, 150.0], [0.0, -1.0, 0.1], [0.9, 0.05], &[(2, 0.25), (3, 0.75)]),
            skel_vertex(
                [-7.0, 20.0, 110.0],
                [0.2, 0.3, 0.9],
                [0.45, 0.55],
                &[(0, 0.1), (1, 0.15), (2, 0.2), (3, 0.3), (4, 0.25)],
            ),
            skel_vertex([3.0, 4.0, 5.0], [1.0, 0.0, 0.0], [0.0, 1.0], &[]),
            skel_vertex([-20.0, 9.0, 140.0], [0.0, 0.7, 0.7], [0.75, 0.125], &[(4, 1.0), (9, 0.0)]),
        ],
    }
}

/// A MetaHuman face on a foreign rig whose clavicles set the yaw.
fn face() -> SkeletalMesh {
    SkeletalMesh {
        bones: vec![
            bone("root", -1, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0]),
            bone("clavicle_l", 0, [0.0, 0.0, 0.0, 1.0], [-14.0, 3.0, 145.0]),
            bone("clavicle_r", 0, [0.0, 0.0, 0.0, 1.0], [15.0, 2.0, 146.0]),
            bone("head", 0, [0.0, 0.0, 0.0, 1.0], [0.5, -1.0, 165.0]),
        ],
        sections: vec![section(0, 0, 2)],
        indices: vec![0, 1, 2, 0, 2, 3],
        vertices: vec![
            skel_vertex([0.0, -9.0, 170.0], [0.0, -1.0, 0.0], [0.5, 0.5], &[(3, 1.0)]),
            skel_vertex([4.0, -8.0, 172.0], [0.3, -0.9, 0.1], [0.6, 0.5], &[]),
            skel_vertex([4.0, -7.0, 160.0], [0.3, -0.9, -0.2], [0.6, 0.7], &[]),
            skel_vertex([-4.0, -7.5, 161.0], [-0.3, -0.9, -0.2], [0.4, 0.7], &[]),
        ],
    }
}

fn static_vertex(position: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> StaticVertex {
    StaticVertex { position, normal, uv }
}

fn gun() -> StaticMesh {
    StaticMesh {
        indices: vec![0, 1, 2, 2, 2, 3, 1, 3, 2],
        vertices: vec![
            static_vertex([10.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0]),
            static_vertex([10.0, 5.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
            static_vertex([10.0, 0.0, 7.5], [0.0, 0.0, 1.0], [0.0, 1.0]),
            static_vertex([-2.5, 3.0, 1.0], [0.6, 0.0, 0.8], [0.25, 0.75]),
        ],
    }
}

fn hat() -> StaticMesh {
    StaticMesh {
        indices: vec![0, 1, 2],
        vertices: vec![
            static_vertex([0.0, 0.0, 12.0], [0.0, 0.0, 1.0], [0.5, 0.5]),
            static_vertex([11.0, 0.0, 8.0], [0.7, 0.0, 0.7], [1.0, 0.5]),
            static_vertex([0.0, 11.0, 8.0], [0.0, 0.7, 0.7], [0.5, 1.0]),
        ],
    }
}

struct Inputs {
    body: SkeletalMesh,
    face: SkeletalMesh,
    gun: StaticMesh,
    hat: StaticMesh,
}

impl Inputs {
    fn new() -> Self {
        Self { body: body(), face: face(), gun: gun(), hat: hat() }
    }

    fn parts(&self) -> (Vec<UeMeshPart<'_>>, Vec<UeStaticPart<'_>>, Vec<UeWorldPart<'_>>) {
        let parts = vec![
            UeMeshPart {
                mesh: &self.body,
                region: "body".into(),
                permutation: String::new(),
                name: "SK_Marine_Body_Armored".into(),
                material_names: vec!["skin".into()],
            },
            UeMeshPart {
                mesh: &self.body,
                region: "body".into(),
                permutation: "base".into(),
                name: "SK_Marine_Body".into(),
                material_names: vec!["skin".into(), "cloth".into()],
            },
        ];
        let statics = vec![
            UeStaticPart {
                mesh: &self.gun,
                bone_name: "Shoulder_R".into(),
                region: "body".into(),
                permutation: String::new(),
                name: "SM_Gun".into(),
                material_names: Vec::new(),
                rel_transform: MeshTransform {
                    rotation: [0.0, 0.2, 0.0, 0.98],
                    translation: [3.0, -1.0, 2.0],
                    scale: [1.0, 1.5, 0.75],
                },
                world_anchor: None,
            },
            UeStaticPart {
                mesh: &self.hat,
                bone_name: "head".into(),
                region: "head".into(),
                permutation: "default".into(),
                name: "SM_Hat".into(),
                material_names: vec!["felt".into()],
                rel_transform: MeshTransform::default(),
                world_anchor: Some([0.0, 0.0, 165.0]),
            },
        ];
        let worlds = vec![UeWorldPart {
            mesh: &self.face,
            node_name: "Head".into(),
            head_anchor: [0.5, -1.0, 165.0],
            region: "head".into(),
            permutation: "default".into(),
            name: "SK_Face".into(),
            material_names: vec!["face_skin".into()],
        }];
        (parts, statics, worlds)
    }
}

#[test]
fn the_unreal_bakes_keep_their_pinned_output() {
    let skel = skeleton();
    let inputs = Inputs::new();
    let (parts, statics, worlds) = inputs.parts();

    let jms = JmsFile::from_ue_meshes(&parts, &statics, &worlds, &skel).unwrap();
    let mut written = Vec::new();
    jms.write(&mut written, 8213).unwrap();
    let (model, meshes) = RenderModel::from_ue_meshes(&parts, &statics, &worlds, &skel).unwrap();

    assert_eq!(jms.vertices.len(), 6 + 6 + 4 + 3 + 4);
    // Two triangles of each body section that draws, less the degenerate
    // one; the section past the buffer draws none. Two of the gun's three,
    // the hat's one and the face's two.
    assert_eq!(jms.triangles.len(), 4 + 4 + 2 + 1 + 2);
    assert_eq!(meshes.len(), 5);

    let jms_debug = fnv1a(format!("{jms:?}").as_bytes());
    let jms_text = fnv1a(&written);
    let model_debug = fnv1a(format!("{model:?}{meshes:?}").as_bytes());
    assert_eq!(jms_debug, 0x016b_2237_7464_ac14, "JmsFile::from_ue_meshes changed");
    assert_eq!(jms_text, 0xb693_3226_e679_f6a2, "the written JMS changed");
    // Re-pinned 2026-12-18 for shape only, as 135eaa95 was: since that pin
    // the Debug text only gained fields at their defaults (each vertex's
    // `texcoord1` 0,0 and `has_vertex_color: false`, each part's
    // `MeshPartFlags` all false, each mesh's `vertex_type: World`); no
    // existing value moved (a diff of the two dumps has no removed line).
    // Re-pinned 2026-12-18 again for shape only: each part's `MeshPartFlags`
    // gained `transparent_should_output_depth_for_dof: false` (9 parts);
    // with those removed the text hashes to the previous pin,
    // 0xdac0_0dfd_65ab_333c.
    assert_eq!(model_debug, 0x3d56_1882_06b7_a69b, "RenderModel::from_ue_meshes changed");
}
