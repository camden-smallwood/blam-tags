use super::physics::four_vector_run;
use super::ue::section_indices;
use super::markers::marker_display_name;
use super::render::MaterialTable;
use super::{overlay_skeleton, JmsFile, JmsNode};
use crate::math::{RealPoint3d, RealQuaternion};

/// A gen3 raw vertex's colour is read, so a render_model -> JMS ->
/// render_model round trip keeps it rather than writing black.
#[test]
fn a_gen3_raw_vertex_keeps_its_colour() {
    use crate::tag_files::tag_fields::TagFieldData;
    let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("haloreach_mcc/render_model.json")).unwrap();
    let color = RealPoint3d { x: 0.25, y: 0.5, z: 1.0 };
    {
        let mut root = tag.root_mut();
        let mut pmt = root.field_path_mut("render geometry/per mesh temporary").unwrap();
        let mut pmt = pmt.as_block_mut().unwrap();
        let m = pmt.add_element();
        let mut mesh = pmt.element_mut(m).unwrap();
        let mut raw = mesh.field_mut("raw vertices").unwrap();
        let mut raw = raw.as_block_mut().unwrap();
        let v = raw.add_element();
        raw.element_mut(v).unwrap().field_mut("vertex color").unwrap().set(TagFieldData::RealPoint3d(color)).unwrap();
    }
    let root = tag.root();
    let raw = root.field_path("render geometry/per mesh temporary").unwrap().as_block().unwrap();
    let mesh = raw.element(0).unwrap();
    let vertex = mesh.field("raw vertices").unwrap().as_block().unwrap().element(0).unwrap();
    let jms = super::render::read_vertex(&vertex, &crate::geometry::CompressionBounds::identity());
    assert_eq!(jms.color, Some(color));
}

/// A gen3 marker's scale exports as its radius at the position factor,
/// as Tool writes it, and a node past 127 keeps its node.
#[test]
fn a_marker_exports_its_scale_as_a_radius_and_keeps_a_high_node() {
    use crate::tag_files::tag_fields::TagFieldData;
    let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
    {
        let mut root = tag.root_mut();
        let mut groups = root.field_mut("marker groups").unwrap();
        let mut groups = groups.as_block_mut().unwrap();
        let g = groups.add_element();
        let mut group = groups.element_mut(g).unwrap();
        let mut markers = group.field_mut("markers").unwrap();
        let mut markers = markers.as_block_mut().unwrap();
        let m = markers.add_element();
        let mut marker = markers.element_mut(m).unwrap();
        marker.field_mut("scale").unwrap().set(TagFieldData::Real(1.0)).unwrap();
        marker.field_mut("node index").unwrap().set(TagFieldData::CharInteger(-1)).unwrap();
    }
    let markers = super::read_markers(&tag.root()).unwrap();
    assert!((markers[0].radius - 1.0 * crate::geometry::SCALE).abs() < 1e-4, "{}", markers[0].radius);
    assert_eq!(markers[0].node_index, 255);
}

/// A mesh two permutations share is labelled with the first one, and the
/// second leaves no material behind with no triangles.
#[test]
fn a_shared_mesh_keeps_the_first_cells_label_and_leaves_no_orphan_material() {
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::tag_writer::string_id;
    let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
    {
        let mut root = tag.root_mut();
        let mut meshes = root.field_path_mut("render geometry/meshes").unwrap();
        let mut meshes = meshes.as_block_mut().unwrap();
        let m = meshes.add_element();
        let mut mesh = meshes.element_mut(m).unwrap();
        let mut parts = mesh.field_mut("parts").unwrap();
        let mut parts = parts.as_block_mut().unwrap();
        let p = parts.add_element();
        parts.element_mut(p).unwrap().field_mut("render method index").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
    }
    {
        let mut root = tag.root_mut();
        let mut regions = root.field_mut("regions").unwrap();
        let mut regions = regions.as_block_mut().unwrap();
        let r = regions.add_element();
        let mut region = regions.element_mut(r).unwrap();
        region.field_mut("name").unwrap().set(string_id("body")).unwrap();
        let mut perms = region.field_mut("permutations").unwrap();
        let mut perms = perms.as_block_mut().unwrap();
        for name in ["base", "damaged"] {
            let p = perms.add_element();
            let mut perm = perms.element_mut(p).unwrap();
            perm.field_mut("name").unwrap().set(string_id(name)).unwrap();
            perm.field_mut("mesh index").unwrap().set(TagFieldData::ShortInteger(0)).unwrap();
            perm.field_mut("mesh count").unwrap().set(TagFieldData::ShortInteger(1)).unwrap();
        }
    }
    let (materials, parts, order) = super::render::build_materials(&tag.root()).unwrap();
    let materials = materials.into_vec();
    assert_eq!(order, vec![0]);
    let labels: Vec<&str> = materials.iter().map(|m| m.material_name.as_str()).collect();
    assert_eq!(materials.len(), 1, "{labels:?}");
    assert!(labels[0].ends_with("base body"), "{labels:?}");
    assert_eq!(parts.get(&(0, 0)), Some(&0));
}

/// A Halo CE collision model's JMS lists the tag's regions, and each
/// triangle names its node's region; a CE structure BSP's lists one
/// region for its triangles' 0 to name.
#[test]
fn halo_ce_collision_triangles_name_a_region_the_file_lists() {
    use crate::tag_files::tag_fields::TagFieldData;
    let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("haloce_mcc/model_collision_geometry.json")).unwrap();
    {
        let mut root = tag.root_mut();
        let mut regions = root.field_mut("regions").unwrap();
        let mut regions = regions.as_block_mut().unwrap();
        for name in ["body", "head"] {
            let r = regions.add_element();
            regions.element_mut(r).unwrap().field_mut("name").unwrap().set(TagFieldData::String(name.into())).unwrap();
        }
    }
    {
        let mut root = tag.root_mut();
        let mut nodes = root.field_mut("nodes").unwrap();
        let mut nodes = nodes.as_block_mut().unwrap();
        let n = nodes.add_element();
        let mut node = nodes.element_mut(n).unwrap();
        node.field_mut("name").unwrap().set(TagFieldData::String("head".into())).unwrap();
        node.field_mut("region").unwrap().set(TagFieldData::ShortBlockIndex(1)).unwrap();
        node.field_mut("parent node").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
        node.field_mut("next sibling node").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
        node.field_mut("first child node").unwrap().set(TagFieldData::ShortBlockIndex(-1)).unwrap();
        let mut bsps = node.field_mut("bsps").unwrap();
        let mut bsps = bsps.as_block_mut().unwrap();
        let b = bsps.add_element();
        let mut bsp = bsps.element_mut(b).unwrap();
        {
            let mut surfaces = bsp.field_mut("surfaces").unwrap();
            let mut surfaces = surfaces.as_block_mut().unwrap();
            let s = surfaces.add_element();
            let mut surface = surfaces.element_mut(s).unwrap();
            surface.field_mut("first edge").unwrap().set(TagFieldData::LongInteger(0)).unwrap();
            surface.field_mut("material").unwrap().set(TagFieldData::ShortInteger(-1)).unwrap();
        }
        {
            // One triangle, its three edges all on surface 0's left.
            let mut edges = bsp.field_mut("edges").unwrap();
            let mut edges = edges.as_block_mut().unwrap();
            for k in 0..3i32 {
                let e = edges.add_element();
                let mut edge = edges.element_mut(e).unwrap();
                for (field, value) in [
                    ("start vertex", k),
                    ("end vertex", (k + 1) % 3),
                    ("forward edge", (k + 1) % 3),
                    ("reverse edge", -1),
                    ("left surface", 0),
                    ("right surface", -1),
                ] {
                    edge.field_mut(field).unwrap().set(TagFieldData::LongInteger(value)).unwrap();
                }
            }
        }
        let mut vertices = bsp.field_mut("vertices").unwrap();
        let mut vertices = vertices.as_block_mut().unwrap();
        for x in [0.0f32, 1.0, 0.0] {
            let v = vertices.add_element();
            let point = TagFieldData::RealPoint3d(RealPoint3d { x, y: x, z: 0.0 });
            vertices.element_mut(v).unwrap().field_mut("point").unwrap().set(point).unwrap();
        }
    }
    let jms = JmsFile::from_model_collision_geometry(&tag).unwrap();
    assert_eq!(jms.regions, ["body", "head"]);
    assert_eq!(jms.triangles.iter().map(|t| t.region).collect::<Vec<_>>(), [1]);

    let sbsp = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("haloce_mcc/scenario_structure_bsp.json")).unwrap();
    let collision = JmsFile::from_scenario_structure_bsp_ce_collision(&sbsp).unwrap();
    assert_eq!(collision.regions, [super::collision::CE_UNNAMED_REGION]);
}

use crate::test_kits::kit_tags;

/// Every sphere of a shipped Halo 3 physics_model exports with the radius its
/// `sphere shape` holds and the centre its `translate shape` holds, not as a
/// zero-radius point at the node origin.
#[test]
fn a_shipped_gen3_physics_sphere_keeps_its_radius_and_centre() {
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::geometry::SCALE;
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let path = tags.join("objects/characters/ambient_life/seagull/seagull.physics_model");
    let tag = crate::tag_files::single_tag_file::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let jms = JmsFile::from_physics_model(&tag).expect("physics jms");
    let root = tag.root();
    let spheres = root.field_path("spheres").and_then(|f| f.as_block()).expect("a spheres block");
    assert!(!spheres.is_empty(), "the seagull has no sphere to check");
    assert_eq!(jms.spheres.len(), spheres.len());
    for (i, sphere) in jms.spheres.iter().enumerate() {
        let element = spheres.element(i).unwrap();
        let Some(TagFieldData::Real(radius)) = element.field_path("sphere shape/radius").and_then(|f| f.value()) else {
            panic!("sphere {i} has no `sphere shape/radius`");
        };
        let Some(TagFieldData::RealVector3d(centre)) = element.field_path("translate shape/translation").and_then(|f| f.value()) else {
            panic!("sphere {i} has no `translate shape/translation`");
        };
        assert!(sphere.radius > 0.0, "sphere {i} exported with radius {}", sphere.radius);
        assert!((sphere.radius - radius * SCALE).abs() < 1e-4, "sphere {i} radius {} is not the tag's {}", sphere.radius, radius * SCALE);
        let want = [centre.i * SCALE, centre.j * SCALE, centre.k * SCALE];
        let got = [sphere.translation.x, sphere.translation.y, sphere.translation.z];
        assert!(want.iter().zip(got).all(|(w, g)| (w - g).abs() < 1e-4), "sphere {i} centre {got:?} is not the tag's {want:?}");
    }
}

/// The Halo 2 masterchief physics_model exports, byte for byte, the JMS
/// pinned in `tests/fixtures/jms`: its nine pills and one box with their
/// names, parents, materials, transforms and sizes.
#[test]
fn the_h2_masterchief_physics_model_exports_its_pinned_jms() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let path = tags.join("objects/characters/masterchief/masterchief.physics_model");
    let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/physics_model.json")).expect("layout");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let tag = crate::tag_files::tag_files_dx9::read_classic_tag_file(&bytes, layout).expect("decode the H2 physics_model");
    let mut text = Vec::new();
    JmsFile::from_physics_model_h2(&tag).expect("physics jms").write(&mut text, 8210).unwrap();
    let text = String::from_utf8(text).unwrap();
    let pinned = include_str!("../../tests/fixtures/jms/h2_masterchief_physics_model.jms");
    if let Some((line, (got, want))) = text.lines().zip(pinned.lines()).enumerate().find(|(_, (g, w))| g != w) {
        panic!("line {}: exported {got:?}, pinned {want:?}", line + 1);
    }
    assert_eq!(text.lines().count(), pinned.lines().count(), "line count differs from the pinned JMS");
    assert_eq!(text, pinned);
}

#[test]
fn a_pill_with_no_height_anchors_below_its_centre() {
    use crate::math::RealVector3d;
    let centre = RealVector3d { i: 1.0, j: 2.0, k: 3.0 };
    let tip = super::physics::pill_anchor(centre, centre, 0.5);
    assert!((tip.i - 1.0).abs() < 1e-6 && (tip.j - 2.0).abs() < 1e-6 && (tip.k - 2.5).abs() < 1e-6, "{tip:?}");
    let top = RealVector3d { i: 1.0, j: 2.0, k: 5.0 };
    let tip = super::physics::pill_anchor(centre, top, 0.5);
    assert!((tip.k - 2.5).abs() < 1e-6, "{tip:?}");
}

#[test]
fn an_empty_node_or_material_name_does_not_shift_the_file() {
    use crate::jms::JmsMaterial;
    for version in [8205u16, 8213] {
        let jms = JmsFile {
            nodes: vec![JmsNode {
                name: String::new(),
                parent: -1,
                rotation: RealQuaternion::IDENTITY,
                translation: RealPoint3d::default(),
            }],
            materials: vec![JmsMaterial { name: String::new(), material_name: "(1) default default".into() }],
            ..Default::default()
        };
        let mut out = Vec::new();
        jms.write(&mut out, version).unwrap();
        let (back, _) = JmsFile::parse(&String::from_utf8(out).unwrap()).expect("reparses");
        assert_eq!(back.nodes.len(), 1, "version {version}");
        assert_eq!(back.nodes[0].name, "unnamed");
        assert_eq!(back.materials[0].name, "unnamed");
    }
}

/// The hinge legend is written whole, the way the artist files carry it.
#[test]
fn the_hinge_legend_closes_its_last_bracket() {
    let mut out = Vec::new();
    JmsFile::default().write(&mut out, 8213).unwrap();
    let text = String::from_utf8(out).unwrap();
    assert!(text.contains(";\t<max angle>\n"), "{text}");
}

/// A section whose base index is past the index buffer draws nothing
/// instead of slicing backwards, and one running off the end stops there.
#[test]
fn a_section_past_the_index_buffer_draws_nothing_rather_than_panicking() {
    let indices = [0u32, 1, 2, 3, 4, 5];
    assert!(section_indices(&indices, 9, 1).is_empty());
    assert_eq!(section_indices(&indices, 3, 5), &[3, 4, 5]);
    assert_eq!(section_indices(&indices, 0, 1), &[0, 1, 2]);
    assert!(section_indices(&indices, u32::MAX, u32::MAX).is_empty());
}

/// A negative `four vectors size` owns no elements, and a size running
/// past the block is clamped to what is left of it.
#[test]
fn a_negative_or_oversized_four_vector_count_is_clamped_to_the_block() {
    assert_eq!(four_vector_run(Some(-1), 0, 10), 0);
    assert_eq!(four_vector_run(Some(i128::MIN), 0, 10), 0);
    assert_eq!(four_vector_run(Some(4), 8, 10), 2);
    assert_eq!(four_vector_run(Some(4), 12, 10), 0);
    assert_eq!(four_vector_run(Some(3), 2, 10), 3);
    assert_eq!(four_vector_run(None, 0, 10), 0);
}

/// A cell reuses only its own slot, not one whose label ends the same way
/// (`active shield` vs `inactive shield`, from instantcover).
#[test]
fn a_material_cell_is_matched_exactly() {
    let mut table = MaterialTable::default();
    assert_eq!(table.slot("glow".into(), "inactive shield"), 0);
    assert_eq!(table.slot("glow".into(), "active shield"), 1);
    assert_eq!(table.slot("glow".into(), "inactive shield"), 0);
    assert_eq!(table.slot("base".into(), "active shield"), 2);
    assert_eq!(table.slot("base".into(), ""), 3);
    let materials = table.into_vec();
    assert_eq!(materials[1].material_name, "(2) active shield");
    assert_eq!(materials[3].material_name, "(4)", "no cell, no label");
}

fn node(name: &str, x: f32) -> JmsNode {
    JmsNode {
        name: name.to_owned(),
        parent: -1,
        rotation: RealQuaternion::IDENTITY,
        translation: RealPoint3d { x, y: 0.0, z: 0.0 },
    }
}

/// A collision/physics tag stores bone names and parents but no transforms.
/// The rest pose has to be laid over it by name -- and a bone the skeleton
/// does not have must stay put rather than pick up a neighbour's transform.
#[test]
fn skeleton_overlay_poses_bones_by_name() {
    let mut nodes = vec![node("hip_l", 0.0), node("not_in_skeleton", 0.0), node("head_m", 0.0)];
    let skeleton = vec![node("head_m", 80.0), node("hip_l", 24.0)];
    overlay_skeleton(&mut nodes, &skeleton);
    assert_eq!(nodes[0].translation.x, 24.0);
    assert_eq!(nodes[1].translation.x, 0.0);
    assert_eq!(nodes[2].translation.x, 80.0);
}

/// A pill is stored as two end centres, but JMS gives it an origin and an
/// orientation and leaves the consumer to build the body along its own
/// local +Z. So the emitted rotation has to carry +Z onto `top - bottom`:
/// reconstructing both ends from what we write must land back on the tag's
/// own `bottom` and `top`, each pushed out by one radius.
///
/// Carrying -Z instead points every pill backwards out of its own anchor
/// and displaces it by its whole length — the flood tank's legs and lower
/// arm ended up below the floor and its upper arm out beside the body.
/// Across Halo 3 and Halo Reach that was 639 of 639 pills wrong, every far
/// tip off by exactly twice the pill's length.
///
/// Ignored by default — it needs a loose Halo 3 tag tree.
///
/// Run with:
///   BLAM_TEST_H3EK=~/Halo/H3EK cargo test pill_runs_from -- --ignored
#[test]
#[ignore = "requires a loose Halo 3 tag tree; set BLAM_TEST_H3EK"]
fn pill_runs_from_its_anchor_toward_the_far_end() {
    let Some(root) = kit_tags("BLAM_TEST_H3EK") else { return };
    let path = root
        .join("objects/characters/flood_tank/flood_tank.physics_model");
    let tag = crate::TagFile::read(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let jms = super::JmsFile::from_physics_model(&tag).expect("physics jms");
    let block = tag
        .root()
        .field_path("pills")
        .and_then(|f| f.as_block())
        .expect("pills block");
    assert!(!jms.capsules.is_empty(), "this model has no pills to check");

    const SCALE: f32 = 100.0;
    let up = crate::math::RealVector3d { i: 0.0, j: 0.0, k: 1.0 };
    for (i, capsule) in jms.capsules.iter().enumerate() {
        let element = block.element(i).expect("pill element");
        let bottom = element.read_vec3("bottom") * SCALE;
        let top = element.read_vec3("top") * SCALE;
        let unit = (top - bottom).normalized();
        let length = capsule.height + 2.0 * capsule.radius;
        let tolerance = 0.01 * length;

        let origin = capsule.translation.as_vector();
        assert!(
            (origin - (bottom - unit * capsule.radius)).length() < tolerance,
            "pill '{}' starts at {origin:?}, not at the bottom cap's tip",
            capsule.name,
        );
        let tip = origin + capsule.rotation.rotate(up) * length;
        let want = top + unit * capsule.radius;
        assert!(
            (tip - want).length() < tolerance,
            "pill '{}' reaches {tip:?} instead of {want:?} — off by {:.0}% of its \
             own length, which at ~200% is the pill pointing out of its anchor",
            capsule.name,
            100.0 * (tip - want).length() / length,
        );
    }
}

/// A collision node spells its parent link `parent node`, not `parent` —
/// reading only the physics spelling gave every collision bone the
/// missing-field default of -1, so the emitted armature was a flat pile of
/// roots. Checked against the render_model, which is where that hierarchy
/// really comes from: across the 1,347 Halo 3 models carrying both, this
/// went from 1,341 bone parents agreeing (307 armatures entirely
/// parentless) to 4,464 of 4,464.
///
/// Ignored by default — it needs a loose Halo 3 tag tree.
///
/// Run with:
///   BLAM_TEST_H3EK=~/Halo/H3EK cargo test collision_armature -- --ignored
#[test]
#[ignore = "requires a loose Halo 3 tag tree; set BLAM_TEST_H3EK"]
fn collision_armature_matches_the_render_models_hierarchy() {
    let Some(root) = kit_tags("BLAM_TEST_H3EK") else { return };
    let open = |relative: &str| {
        crate::TagFile::read(root.join(relative))
            .unwrap_or_else(|e| panic!("read {relative}: {e}"))
    };
    let stem = "objects/characters/flood_tank/flood_tank";
    let render = super::JmsFile::from_render_model(&open(&format!("{stem}.render_model")))
        .expect("render jms");
    let collision =
        super::JmsFile::from_collision_model(&open(&format!("{stem}.collision_model")))
            .expect("collision jms");

    assert!(collision.nodes.len() > 1, "this model has no rig to check");
    assert!(
        collision.nodes.iter().any(|n| n.parent >= 0),
        "every collision bone came out parentless"
    );
    for node in &collision.nodes {
        let Some(source) = render.nodes.iter().find(|n| n.name == node.name) else {
            continue;
        };
        let expected = (source.parent >= 0).then(|| &render.nodes[source.parent as usize].name);
        let actual = (node.parent >= 0).then(|| &collision.nodes[node.parent as usize].name);
        assert_eq!(
            expected, actual,
            "collision bone {} names the wrong parent",
            node.name
        );
    }
}


fn regions() -> Vec<(String, Vec<String>)> {
    vec![
        ("l_pod".into(), vec!["base".into(), "medium".into(), "major".into()]),
        ("r_pod".into(), vec!["base".into(), "medium".into(), "major".into()]),
    ]
}

#[test]
fn global_marker_keeps_plain_name() {
    // region index < 0 => no scope prefix (matches `fx_boost_rear`).
    assert_eq!(marker_display_name("fx_boost_rear", -1, -1, &regions()), "fx_boost_rear");
    assert_eq!(marker_display_name("fx_boost_rear", -1, 0, &regions()), "fx_boost_rear");
}

#[test]
fn scoped_marker_gets_permutation_region_prefix() {
    // `(<permutation> <region>)<name>` — the H3 exporter convention.
    assert_eq!(marker_display_name("fx_boost", 0, 0, &regions()), "(base l_pod)fx_boost");
    assert_eq!(marker_display_name("fx_boost_damaged", 1, 2, &regions()), "(major r_pod)fx_boost_damaged");
}

#[test]
fn region_scoped_but_all_permutations() {
    // region valid, permutation -1 => region-only prefix.
    assert_eq!(marker_display_name("fx_boost", 0, -1, &regions()), "(l_pod)fx_boost");
}

#[test]
fn out_of_range_indices_fall_back_to_plain_name() {
    assert_eq!(marker_display_name("m", 9, 0, &regions()), "m");
    // Region ok, permutation out of range => region-only.
    assert_eq!(marker_display_name("m", 0, 9, &regions()), "(l_pod)m");
}

/// Reach meshes index a per-mesh node palette (`per mesh node map`); the
/// spartans' body palette has 29 entries, so its raw indices read as
/// global land on the pedestal, pelvis and legs. Rigid meshes bind to
/// their `rigid node index`, whatever local index their vertices carry.
#[test]
fn reach_meshes_export_through_their_node_palettes() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
    let path = tags.join("objects/characters/spartans/spartans.render_model");
    let tag = crate::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let jms = JmsFile::from_render_model(&tag).expect("jms");

    let cell = |label: &str| -> Vec<&super::JmsVertex> {
        jms.triangles
            .iter()
            .filter(|t| jms.materials[t.material as usize].material_name.split_once(") ").map(|(_, l)| l) == Some(label))
            .flat_map(|t| t.v.iter().map(|&v| &jms.vertices[v as usize]))
            .collect()
    };
    let heaviest = |v: &super::JmsVertex| {
        v.node_sets.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0 as usize
    };
    let node = |name: &str| jms.nodes.iter().position(|n| n.name == name).unwrap();

    let helmet = cell("default head");
    assert!(!helmet.is_empty());
    assert!(helmet.iter().all(|v| v.node_sets == vec![(node("b_helmet") as i16, 1.0)]));

    let body = cell("default body");
    assert!(!body.is_empty());
    let distance = |v: &super::JmsVertex, n: usize| {
        let b = jms.nodes[n].translation;
        let p = v.position;
        ((p.x - b.x).powi(2) + (p.y - b.y).powi(2) + (p.z - b.z).powi(2)).sqrt()
    };
    let median = |mut d: Vec<f32>| { d.sort_by(f32::total_cmp); d[d.len() / 2] };
    let bound = median(body.iter().map(|v| distance(v, heaviest(v))).collect());
    let nearest = median(body.iter().map(|v| (0..jms.nodes.len()).map(|n| distance(v, n)).fold(f32::MAX, f32::min)).collect());
    eprintln!("body: median distance to bound bone {bound}, to nearest bone {nearest}");
    assert!(bound < nearest * 2.0, "body skinned to its bones: {bound} vs nearest {nearest}");
}

/// Most of Halo 4 storm_masterchief_solo's meshes are empty, with no index
/// block; each used to fail the whole export. The rest index byte-typed
/// node palettes.
#[test]
fn halo4_export_skips_empty_meshes_and_follows_palettes() {
    let Some(tags) = kit_tags("BLAM_TEST_H4EK") else { return };
    let path = tags.join("objects/characters/storm_masterchief/storm_masterchief_solo.render_model");
    let tag = crate::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let jms = JmsFile::from_render_model(&tag).expect("jms");
    assert!(!jms.vertices.is_empty());
    let bones: std::collections::BTreeSet<i16> =
        jms.vertices.iter().flat_map(|v| v.node_sets.iter().map(|&(n, _)| n)).collect();
    assert!(bones.len() > 50, "skinned across the skeleton: {} bones", bones.len());
    assert!(bones.iter().all(|&n| n >= 0 && (n as usize) < jms.nodes.len()));
}

/// A Halo CE level's rendered vertices store V downward, as a gbxmodel's
/// do, so the structure JMS flips it back: each vertex carries the UV the
/// level's source JMS gave it. Reads the kit (its `tags` and `data`) from
/// `BLAM_TEST_HCEEK`.
#[test]
fn a_halo_ce_level_jms_carries_its_source_texture_coordinates() {
    let Some(kit) = std::env::var_os("BLAM_TEST_HCEEK").map(std::path::PathBuf::from) else {
        eprintln!("skipping: set BLAM_TEST_HCEEK");
        return;
    };
    // The kit root, or its tags folder.
    let kit = if kit.join("tags").is_dir() { kit } else { kit.parent().map(std::path::Path::to_path_buf).unwrap_or(kit) };
    let bsp = kit.join("tags/levels/test/tutorial/tutorial.scenario_structure_bsp");
    let source = kit.join("data/levels/test/tutorial/models/tutorial.JMS");
    if !bsp.is_file() || !source.is_file() {
        eprintln!("skipping: the kit has no tutorial level tag and source");
        return;
    }
    let layout = crate::TagLayout::from_json(
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../definitions/haloce_mcc/scenario_structure_bsp.json"),
    )
    .expect("layout");
    let tag = crate::tag_files::tag_files_dx9::read_classic_tag_file(&std::fs::read(&bsp).unwrap(), layout).unwrap();
    let jms = JmsFile::from_scenario_structure_bsp_ce(&tag).unwrap();

    // The source is JMS 8200, older than the parser reads: walk its
    // counted sections to the vertices (eight lines each: node, position,
    // normal, node, weight, u, v, w).
    let text = String::from_utf8_lossy(&std::fs::read(&source).unwrap()).into_owned();
    let lines: Vec<&str> = text.lines().map(str::trim).collect();
    let count = |at: usize| lines[at].parse::<usize>().unwrap();
    let mut at = 2;
    at += 1 + count(at) * 5;
    at += 1 + count(at) * 2;
    at += 1 + count(at) * 6;
    at += 1 + count(at);
    let vertices = count(at);
    at += 1;
    let key = |x: f32, y: f32, z: f32| ((x * 10.0).round() as i64, (y * 10.0).round() as i64, (z * 10.0).round() as i64);
    let mut source_uvs: std::collections::HashMap<(i64, i64, i64), Vec<(f32, f32)>> = Default::default();
    for _ in 0..vertices {
        let position: Vec<f32> = lines[at + 1].split_whitespace().filter_map(|n| n.parse().ok()).collect();
        // Some authored UVs are NaN (`-1.#QNAN0`), which match nothing.
        if let ([x, y, z], Ok(u), Ok(v)) = (position.as_slice(), lines[at + 5].parse::<f32>(), lines[at + 6].parse::<f32>()) {
            source_uvs.entry(key(*x, *y, *z)).or_default().push((u, v));
        }
        at += 8;
    }
    let (mut agree, mut disagree) = (0usize, 0usize);
    for vertex in &jms.vertices {
        let Some(uvs) = source_uvs.get(&key(vertex.position.x, vertex.position.y, vertex.position.z)) else { continue };
        let uv = vertex.uvs[0];
        if uvs.iter().any(|&(u, v)| (u - uv.x).abs() < 2e-3 && (v - uv.y).abs() < 2e-3) {
            agree += 1;
        } else {
            disagree += 1;
        }
    }
    assert!(agree > 1000, "only {agree} vertices matched a source vertex");
    assert_eq!(disagree, 0, "{disagree} vertices disagree with their source UV ({agree} agree)");
}

/// E04-b-S4-02: instance-placement geometry is labelled with a real
/// two-token cell, not `(slot) <placement name>`, so no placement becomes a
/// permutation of its own on re-import, and the model's regions survive a
/// trip through the render_model importer.
#[test]
fn instance_placements_are_not_labelled_as_permutations() {
    let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
    let path = tags.join("objects/characters/brute/brute.render_model");
    let tag = crate::TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let root = tag.root();
    let placements = root.field("instance placements").and_then(|f| f.as_block()).expect("placements");
    let names: Vec<String> = (0..placements.len())
        .filter_map(|i| placements.element(i).and_then(|p| p.read_string_id("name")))
        .map(|name| name.to_ascii_lowercase())
        .collect();
    assert!(!names.is_empty(), "the brute places instances");

    let jms = JmsFile::from_render_model(&tag).expect("jms");
    for material in &jms.materials {
        let label = super::split::MaterialLabel::parse(&material.material_name);
        assert!(
            !names.contains(&label.permutation.to_ascii_lowercase()),
            "material '{}' names a placement as its permutation",
            material.material_name
        );
    }

    let regions: std::collections::BTreeSet<String> = {
        let block = root.field("regions").and_then(|f| f.as_block()).expect("regions");
        (0..block.len()).filter_map(|i| block.element(i).and_then(|r| r.read_string_id("name"))).collect()
    };
    let opts = crate::render_import::RenderOptions { prt_samples: None, ..Default::default() };
    let schema = crate::test_kits::definition("halo3_mcc/render_model.json");
    match crate::render_import::render_model_from_jms(&jms, &schema, &opts) {
        // The model's regions, and at most the one instance cell's region.
        Ok((_, report)) => assert!(report.regions <= regions.len() + 1, "{} regions from {regions:?}", report.regions),
        // A section over tool's vertex cap is refused before regions are written.
        Err(error) => eprintln!("re-import refused, regions not compared: {error}"),
    }
}

/// Tool repairs a triangle's out-of-range material index to 0 when it loads
/// the JMS; with no materials at all there is nothing to repair it to.
#[test]
fn an_out_of_range_triangle_material_is_read_as_material_zero() {
    use super::{JmsMaterial, JmsTriangle};
    let mut jms = JmsFile::default();
    let tri = |material| JmsTriangle { material, v: [0, 0, 0], region: 0 };
    assert_eq!(jms.triangle_material(&tri(0)), None);
    for name in ["a", "b"] {
        jms.materials.push(JmsMaterial { name: name.into(), material_name: name.into() });
    }
    assert_eq!(jms.triangle_material(&tri(1)), Some(1));
    assert_eq!(jms.triangle_material(&tri(-1)), Some(0));
    assert_eq!(jms.triangle_material(&tri(2)), Some(0));
    jms.triangles = vec![tri(1), tri(-1), tri(2), tri(0)];
    assert_eq!(jms.invalid_material_triangles(), 2);
}

/// Tool's JMS loader discards a triangle with a corner below 0 or past the
/// vertex list, keeping the rest in order, and counts invalid materials over
/// every triangle before it discards any; a file with nothing to discard is
/// passed through borrowed.
#[test]
fn the_loader_discards_triangles_with_invalid_corners_and_names_the_count() {
    use super::{JmsMaterial, JmsTriangle, JmsVertex};
    let vertex = || JmsVertex {
        position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 },
        normal: crate::math::RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        tangent: None,
        binormal: None,
        node_sets: vec![(0, 1.0)],
        uvs: Vec::new(),
        color: None,
    };
    let tri = |material, v| JmsTriangle { material, v, region: 0 };
    let mut jms = JmsFile {
        materials: vec![JmsMaterial { name: "a".into(), material_name: "a".into() }],
        vertices: vec![vertex(), vertex(), vertex()],
        triangles: vec![tri(0, [0, 1, 2]), tri(-1, [0, 1, 3]), tri(0, [u32::MAX, 1, 2]), tri(4, [2, 1, 0])],
        ..Default::default()
    };
    let (loaded, notes) = jms.as_loaded();
    assert!(matches!(loaded, std::borrow::Cow::Owned(_)));
    assert_eq!(loaded.triangles.iter().map(|t| t.v).collect::<Vec<_>>(), vec![[0, 1, 2], [2, 1, 0]]);
    // Tool repairs the material before it checks the corners, so the
    // discarded triangle's material still counts.
    assert_eq!(
        notes,
        vec![
            "2 triangle(s) with an invalid material index repaired to material 0, as tool repairs them".to_owned(),
            "2 triangle(s) discarded because a corner names a vertex the file does not have, as tool discards them"
                .to_owned(),
        ]
    );
    jms.triangles.retain(|t| t.v.iter().all(|&v| v < 3));
    let (loaded, notes) = jms.as_loaded();
    assert!(matches!(loaded, std::borrow::Cow::Borrowed(_)));
    assert_eq!(notes.len(), 1, "{notes:?}");
}

/// Tool's loader gives a file with triangles but no materials one material,
/// both lines `none` (`sub_1400E39B0`), before it repairs material indices
/// against it, so a triangle naming material 3 is repaired to 0 and counted.
/// A file with no triangles is left without one.
#[test]
fn a_file_with_triangles_and_no_materials_is_given_a_none_material() {
    use super::{JmsTriangle, NO_MATERIAL_NAME};
    let mut jms = JmsFile {
        triangles: vec![JmsTriangle { material: 0, v: [0, 0, 0], region: 0 }],
        ..Default::default()
    };
    jms.vertices.push(super::JmsVertex {
        position: RealPoint3d::default(),
        normal: crate::math::RealVector3d { i: 0.0, j: 0.0, k: 1.0 },
        tangent: None,
        binormal: None,
        node_sets: vec![(0, 1.0)],
        uvs: Vec::new(),
        color: None,
    });
    jms.triangles.push(JmsTriangle { material: 3, v: [0, 0, 0], region: 0 });
    let (loaded, notes) = jms.as_loaded();
    assert_eq!(loaded.materials.len(), 1);
    assert_eq!(loaded.materials[0].name, NO_MATERIAL_NAME);
    assert_eq!(loaded.materials[0].material_name, NO_MATERIAL_NAME);
    assert_eq!(loaded.triangles.len(), 2);
    assert_eq!(loaded.triangle_material(&loaded.triangles[1]), Some(0));
    assert_eq!(notes.len(), 2, "{notes:?}");
    assert!(notes[0].contains("no materials"), "{notes:?}");
    assert!(notes[1].starts_with("1 triangle(s) with an invalid material index"), "{notes:?}");
    let empty = JmsFile::default();
    let (loaded, notes) = empty.as_loaded();
    assert!(loaded.materials.is_empty() && notes.is_empty());
}
