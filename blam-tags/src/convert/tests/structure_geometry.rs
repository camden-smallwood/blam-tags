use super::*;
use crate::geometry::{CompressionBounds, index_start, read_compression_bounds_at};
use crate::math::{RealPoint2d, RealPoint3d, RealVector3d};
use crate::render_model::{
    GeometryPartType, MeshVertexType, RenderMesh, extract_sbsp_render_geometry_meshes, read_h2_render_vertex,
};

const SBSP: u32 = u32::from_be_bytes(*b"sbsp");
const GUARDIAN: &str = "levels/multi/guardian/guardian.scenario_structure_bsp";
const SENTINEL_OVER_LIMIT: &str = "scenarios/solo/06a_sentinelwalls/sentinelhq_1b.scenario_structure_bsp";
const DEFINITIONS: &str = "instanced geometries definitions";
const INSTANCES: &str = "instanced geometry instances";
const RAW_DEFINITIONS: &str = "resource interface/raw_resources[0]/raw_items/instanced geometries definitions";
const CLUSTER_DATA: &str = "clusters[0]/cluster data";
const RIGID_DATA: &str = "instanced geometries definitions[0]/render info/render data";

fn stock_h2(kit: &Path, name: &str, definitions: &Path) -> TagFile {
    let path = kit.join(format!("scenarios/multi/{name}/{name}.scenario_structure_bsp"));
    read_tag_for_conversion(&path, Some("halo2_mcc"), Some(definitions), SBSP)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn block<'a>(root: &TagStruct<'a>, path: &str) -> TagBlock<'a> {
    root.field_path(path).and_then(|field| field.as_block())
        .unwrap_or_else(|| panic!("missing {path}"))
}

fn number(row: &TagStruct<'_>, name: &str) -> i128 {
    row.read_int_any(name).unwrap_or_else(|| panic!("missing {name}"))
}

fn word(row: &TagStruct<'_>, name: &str) -> usize {
    index_start(number(row, name))
}

fn flag(row: &TagStruct<'_>, field: &str, name: &str) -> bool {
    row.field(field).and_then(|field| field.flag(name))
        .unwrap_or_else(|| panic!("missing {field}/{name}")).is_set()
}

fn assert_author_version(root: &TagStruct<'_>) {
    let geometry = root.descend("render geometry").unwrap();
    assert!(flag(&geometry, "runtime flags", "version 2"));
    assert!(!flag(&geometry, "runtime flags", "processed"));
    assert!(!flag(&geometry, "runtime flags", "available"));
}

fn assert_empty_compression_row(row: &TagStruct<'_>) {
    assert_eq!(row.field("compression flags").unwrap().flag_bits(), Some(0));
    for name in ["position bounds 0", "position bounds 1"] {
        assert_eq!(row.read_point3d(name), crate::math::RealPoint3d::ZERO);
    }
    for name in ["texcoord bounds 0", "texcoord bounds 1"] {
        assert_eq!(row.read_point2d(name), crate::math::RealPoint2d::ZERO);
    }
}

fn decode_structure(tag: &TagFile) -> Vec<RenderMesh> {
    // The BSP reader's own author geometry, without any lightmap substitute.
    let root = tag.root();
    let mut compression_by_mesh = vec![None; block(&root, "render geometry/meshes").len()];
    let definitions = root.field_path(RAW_DEFINITIONS).and_then(|field| field.as_block());
    for definition in definitions.iter().flat_map(|rows| rows.iter()) {
        let mesh = number(&definition, "mesh index");
        let bounds = number(&definition, "compression index");
        if let (Ok(mesh), Ok(bounds)) = (usize::try_from(mesh), usize::try_from(bounds)) {
            compression_by_mesh[mesh] = Some(bounds);
        }
    }
    extract_sbsp_render_geometry_meshes(&root, |mesh| {
        compression_by_mesh[mesh].map_or_else(CompressionBounds::identity, |bounds| {
            read_compression_bounds_at(&root, bounds)
        })
    }).expect("decode the BSP's render geometry")
}

fn assert_section(source: TagStruct<'_>, mesh: TagStruct<'_>, decoded: &RenderMesh, rigid: bool) {
    let indices: Vec<_> = block(&source, "strip indices").iter().map(|row| word(&row, "index") as u32).collect();
    // Exact index order, including triangle winding and the part/subpart
    // spans into this buffer. A collision mesh or a template mesh cannot pass.
    assert_eq!(decoded.indices, indices);
    let expected_type = if rigid { MeshVertexType::Rigid } else { MeshVertexType::World };
    assert_eq!(MeshVertexType::of_mesh(&mesh), Some(expected_type));
    assert_eq!(decoded.vertex_type, expected_type);
    assert_eq!(flag(&mesh, "mesh flags", "mesh has per-instance lighting (do not modify)"), rigid);
    assert_eq!(mesh.read_enum_name("index buffer type").as_deref(), Some("triangle list"));

    let parts = block(&source, "parts");
    let target_parts = block(&mesh, "parts");
    assert_eq!(parts.len(), target_parts.len());
    assert_eq!(parts.len(), decoded.parts.len());
    for ((part, target), decoded_part) in parts.iter().zip(target_parts.iter()).zip(&decoded.parts) {
        let material = number(&part, "material");
        assert_eq!(material, number(&target, "render method index"));
        assert_eq!(material.max(0), i128::from(decoded_part.material_index));
        assert_eq!(number(&part, "type"), number(&target, "part type"));
        if part.read_enum_name("type").as_deref() == Some("transparent") {
            assert!(number(&target, "transparent sorting index") >= 0);
            assert!(!flag(&target, "part flags", "has transparent sorting plane"));
            let sort = decoded_part.sort_position.expect("transparent part's centroid");
            assert_eq!(sort.position, part.read_point3d("position"));
            assert_eq!(sort.plane, crate::math::RealPlane3d::default());
            assert_eq!(sort.radius, 0.0);
        } else {
            assert_eq!(number(&target, "transparent sorting index"), -1);
        }
        let length = word(&part, "strip length");
        if length != 0 {
            assert_eq!(word(&part, "strip start index"), word(&target, "index start"));
        }
        assert_eq!(length, word(&target, "index count"));
        let subpart_count = word(&part, "subpart count");
        assert_eq!(subpart_count, word(&target, "subpart count"));
        if subpart_count != 0 {
            assert_eq!(word(&part, "first subpart index"), word(&target, "subpart start"));
        }
        assert_eq!(length, decoded_part.index_count as usize);
        if length != 0 {
            let start = decoded_part.index_start as usize;
            let source_start = word(&part, "strip start index");
            assert_eq!(decoded.indices[start..start + length], indices[source_start..source_start + length]);
        }
    }
    let subparts = block(&source, "subparts");
    let target_subparts = block(&mesh, "subparts");
    assert_eq!(subparts.len(), target_subparts.len());
    assert_eq!(subparts.len(), decoded.subparts.len());
    for ((from, to), decoded_subpart) in subparts.iter().zip(target_subparts.iter()).zip(&decoded.subparts) {
        let count = word(&from, "indices_length");
        let owner = number(&from, "part index");
        let mut start = word(&from, "indices_start_index");
        if count == 0 {
            let parent = target_parts.element(owner as usize).unwrap();
            let parent_start = word(&parent, "index start");
            let parent_end = parent_start + word(&parent, "index count");
            if start == u16::MAX as usize || !(parent_start..=parent_end).contains(&start) {
                // NONE first maps to zero, then to the parent start if zero
                // is not inside that parent's run.
                start = parent_start;
            }
        }
        assert_eq!(start, word(&to, "index start"));
        assert_eq!(count, word(&to, "index count"));
        assert_eq!(owner, number(&to, "part index"));
        assert_eq!(start, decoded_subpart.index_start as usize);
        assert_eq!(count, decoded_subpart.index_count as usize);
        assert_eq!(owner, i128::from(decoded_subpart.part_index));
    }

    let vertices: Vec<_> = block(&source, "raw vertices").iter().map(|v| {
        (read_h2_render_vertex(&v), v.read_point2d("primary lightmap texcoord"))
    }).collect();
    assert_eq!(vertices.len(), decoded.vertices.len());
    // Rigid vertices are normalized and decoded with f32 arithmetic. Bound
    // the roundoff of the subtraction/division/multiply/add by the section's
    // extent; world vertices must match bit-for-bit.
    let magnitude = vertices.iter().fold(1.0f32, |max, (vertex, _)| {
        let p = vertex.position;
        let uv = vertex.texcoord;
        [p.x, p.y, p.z, uv.x, uv.y].into_iter().fold(max, |max, x| max.max(x.abs()))
    });
    for ((from, lightmap), to) in vertices.iter().zip(&decoded.vertices) {
        let p = from.position;
        let q = to.position;
        for (a, b) in [(p.x, q.x), (p.y, q.y), (p.z, q.z), (from.texcoord.x, to.texcoord.x), (from.texcoord.y, to.texcoord.y)] {
            if rigid {
                assert!((a - b).abs() <= 4.0 * f32::EPSILON * magnitude, "{a} became {b}");
            } else {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        assert_eq!(from.normal, to.normal);
        assert_eq!(from.tangent, to.tangent);
        assert_eq!(from.binormal, to.binormal);
        assert_eq!(*lightmap, to.lightmap_texcoord);
    }
}

fn assert_port(source: &TagFile, target: &TagFile, expected_clusters: usize) {
    let from = source.root();
    let to = target.root();
    let source_clusters = block(&from, "clusters");
    let target_clusters = block(&to, "clusters");
    let source_definitions = block(&from, DEFINITIONS);
    let target_definitions = to.field_path(RAW_DEFINITIONS).and_then(|field| field.as_block());
    let definition_count = target_definitions.as_ref().map_or(0, |rows| rows.len());
    let source_instances = block(&from, INSTANCES);
    let target_instances = block(&to, INSTANCES);
    let meshes = block(&to, "render geometry/meshes");
    let decoded = decode_structure(target);
    assert_author_version(&to);
    assert_eq!(source_clusters.len(), expected_clusters);
    assert_eq!(target_clusters.len(), source_clusters.len());
    assert_eq!(definition_count, source_definitions.len());
    assert_eq!(target_instances.len(), source_instances.len());
    assert_eq!(meshes.len(), target_clusters.len() + definition_count);
    assert_eq!(decoded.len(), meshes.len());
    assert_eq!(block(&to, "render geometry/per mesh temporary").len(), meshes.len());
    assert_eq!(block(&to, "render geometry/compression info").len(), definition_count);

    let source_materials = block(&from, "materials");
    let target_materials = block(&to, "materials");
    assert_eq!(source_materials.len(), target_materials.len());
    for (source, target) in source_materials.iter().zip(target_materials.iter()) {
        if let Some(shader) = ["shader", "old shader"].into_iter()
            .find_map(|name| source.read_tag_ref_path(name).filter(|path| !path.is_empty()))
        {
            assert_eq!(target.read_tag_ref_with_group("render method"), Some((u32::from_be_bytes(*b"rmsh"), shader)));
        }
    }

    let target_rows = target_definitions.iter().flat_map(|rows| rows.iter());
    for (index, (source, target)) in source_definitions.iter().zip(target_rows).enumerate() {
        let mesh_index = word(&target, "mesh index");
        assert_eq!(mesh_index, index);
        assert_eq!(word(&target, "compression index"), index);
        assert_eq!(target.read_point3d("bounding sphere center"), source.read_point3d("bounding sphere center"));
        assert_eq!(target.read_real("bounding sphere radius"), source.read_real("bounding sphere radius"));
        let section = source.descend("render info/render data[0]/section").expect("stock definition render section");
        if block(&section, "raw vertices").is_empty() {
            let compression = block(&to, "render geometry/compression info");
            assert_empty_compression_row(&compression.element(index).unwrap());
        }
        assert_section(section, meshes.element(mesh_index).unwrap(), &decoded[mesh_index], true);
    }

    for (source, target) in source_instances.iter().zip(target_instances.iter()) {
        assert_eq!(word(&source, "instance definition"), word(&target, "instance definition"));
        assert_eq!(source.read_string_id("name"), target.read_string_id("name"));
        assert_eq!(source.read_point3d("position"), target.read_point3d("position"));
        assert_eq!(source.read_real("scale"), target.read_real("scale"));
        for basis in ["forward", "left", "up"] {
            assert_eq!(source.read_vec3(basis), target.read_vec3(basis));
        }
        if source.read_enum_name("lightmapping policy").as_deref() == Some("per-vertex") {
            assert_eq!(target.read_enum_name("lightmapping policy").as_deref(), Some("per-vertex"));
        }
    }

    for (index, (source, target)) in source_clusters.iter().zip(target_clusters.iter()).enumerate() {
        let mesh_index = word(&target, "mesh index");
        assert_eq!(mesh_index, definition_count + index);
        for bounds in ["bounds x", "bounds y", "bounds z"] {
            assert_eq!(source.read_real_bounds(bounds), target.read_real_bounds(bounds));
        }
        let mesh = meshes.element(mesh_index).unwrap();
        let section = source.descend("cluster data[0]/section").expect("stock cluster render section");
        assert_section(section, mesh, &decoded[mesh_index], false);
        let mut actual_placements = Vec::new();
        for bucket in block(&mesh, "instance buckets").iter() {
            let definition = word(&bucket, "definition index");
            assert_eq!(word(&bucket, "mesh index"), definition);
            for instance in block(&bucket, "instances").iter() {
                let index = word(&instance, "instance index");
                assert_eq!(word(&target_instances.element(index).unwrap(), "instance definition"), definition);
                actual_placements.push(index);
            }
        }
        let mut source_membership: Vec<_> = block(&source, "instanced geometry indices").iter()
            .map(|row| word(&row, "instanced geometry index")).collect();
        source_membership.sort_unstable();
        actual_placements.sort_unstable();
        assert_eq!(actual_placements, source_membership);
    }
}

fn check_draft(
    source: &TagFile,
    definitions: &Path,
    templates: Option<&NativeTemplateIndex>,
    guardian: Option<&Path>,
    clusters: usize,
) {
    let draft = analyze(source, "halo2_mcc", "halo3_mcc", definitions, templates, &ConversionOptions::default())
        .unwrap_or_else(|error| panic!("port stock BSP: {error}"));
    assert_eq!(draft.native_layout_template.as_deref(), guardian);
    assert_eq!(draft.target_extension, "scenario_structure_bsp");
    assert!(draft.report.issues.iter().any(|issue| issue.message.contains("collision, partition data")));
    assert_port(source, &draft.tag, clusters);
    let bytes = draft.tag.write_to_bytes().expect("serialize without touching the kit");
    let reloaded = TagFile::read_from_bytes(&bytes).expect("reopen the converted BSP");
    assert_port(source, &reloaded, clusters);
}

#[test]
fn halo2_bsp_geometry_survives_schema_built_halo3_conversion() {
    let Some(kit) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions = locate_definitions_root();
    let soccer = stock_h2(&kit, "soccer", &definitions);
    let root = soccer.root();
    let section = root.descend("clusters[0]/cluster data[0]/section").unwrap();
    assert_eq!(block(&section, "raw vertices").len(), 909);
    assert_eq!(block(&section, "strip indices").len(), 1584);
    assert_eq!(block(&section, "parts").len(), 2);
    assert_eq!(block(&section, "subparts").len(), 248);
    check_draft(&soccer, &definitions, None, None, 1);
    check_draft(&stock_h2(&kit, "example", &definitions), &definitions, None, None, 4);
}

#[test]
fn halo2_bsp_geometry_survives_native_halo3_layout() {
    let Some(halo2) = kit_tags("BLAM_TEST_H2EK") else { return };
    let Some(halo3) = kit_tags("BLAM_TEST_H3EK") else { return };
    let guardian = halo3.join(GUARDIAN);
    let native = TagFile::read(&guardian).expect("stock Halo 3 Guardian BSP");
    let root = native.root();
    assert_author_version(&root);
    assert_eq!(block(&root, "clusters").len(), 26);
    assert_eq!(word(&block(&root, "clusters").element(0).unwrap(), "mesh index"), 212);
    let definition = block(&root, RAW_DEFINITIONS).element(0).unwrap();
    assert_eq!(word(&definition, "mesh index"), 0);
    assert_eq!(word(&definition, "compression index"), 0);
    let headers = block(&root, "render geometry/meshes");
    assert_eq!(MeshVertexType::of_mesh(&headers.element(0).unwrap()), Some(MeshVertexType::Rigid));
    assert_eq!(MeshVertexType::of_mesh(&headers.element(212).unwrap()), Some(MeshVertexType::World));
    assert!(flag(&headers.element(0).unwrap(), "mesh flags", "mesh has per-instance lighting (do not modify)"));
    assert!(!flag(&headers.element(212).unwrap(), "mesh flags", "mesh has per-instance lighting (do not modify)"));
    let temporary = block(&root, "render geometry/per mesh temporary");
    assert!(block(&temporary.element(97).unwrap(), "raw vertices").is_empty());
    assert_empty_compression_row(&block(&root, "render geometry/compression info").element(97).unwrap());
    let native_meshes = decode_structure(&native);
    assert_eq!(native_meshes[0].vertex_type, MeshVertexType::Rigid);
    assert_eq!(native_meshes[212].vertex_type, MeshVertexType::World);
    assert_eq!(native_meshes[212].vertices.len(), 36);
    assert_eq!(native_meshes[212].indices.len(), 66);

    let definitions = locate_definitions_root();
    let templates = NativeTemplateIndex {
        tags_root: halo3,
        by_group: HashMap::from([(SBSP, vec![guardian.clone()])]),
        ..Default::default()
    };
    for (name, count) in [("soccer", 1), ("example", 4), ("elongation", 42)] {
        let source = stock_h2(&halo2, name, &definitions);
        check_draft(&source, &definitions, Some(&templates), Some(&guardian), count);
    }
}

fn assert_sentinel_capacity_refusal(source: &TagFile, definitions: &Path, error: &str) {
    let h3_schema = definitions.join("halo3_mcc/scenario_structure_bsp.json");
    let target = TagFile::new(h3_schema).expect("load the target BSP schema");
    let capacity = block(&target.root(), "clusters").definition().max_count() as usize;
    let clusters = block(&source.root(), "clusters");
    assert_eq!(clusters.definition().max_count(), 512);
    assert_eq!(clusters.len(), 274);
    assert_eq!(capacity, 256);
    assert_eq!(error, "Halo 2 structure render geometry: clusters count 274 exceeds the Halo 3 limit of 256. \
                      The original ordinals cannot be preserved in one Halo 3 BSP.");

    let mut overflow_vertices = 0;
    let mut overflow_indices = 0;
    for index in capacity..clusters.len() {
        let cluster = clusters.element(index).unwrap();
        let section = cluster.descend("cluster data[0]/section").expect("overflow cluster still has a render section");
        let vertices = block(&section, "raw vertices").len();
        let indices = block(&section, "strip indices");
        assert!(vertices > 0 && !indices.is_empty() && indices.len().is_multiple_of(3));
        assert!(indices.iter().all(|row| word(&row, "index") < vertices));
        overflow_vertices += vertices;
        overflow_indices += indices.len();
    }
    assert_eq!((overflow_vertices, overflow_indices), (8157, 15408));
}

#[test]
fn halo2_sentinelwalls_bsp_refuses_the_halo3_cluster_limit() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions = locate_definitions_root();
    let path = tags.join(SENTINEL_OVER_LIMIT);
    let source = read_tag_for_conversion(&path, Some("halo2_mcc"), Some(&definitions), SBSP).expect("read Sentinel Walls BSP");
    let result = analyze(&source, "halo2_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default());
    let error = result.err().expect("a 274-cluster BSP cannot retain its partition in Halo 3");
    assert_sentinel_capacity_refusal(&source, &definitions, &error);
}

/// Exercise the larger single-player sections and empty BSPs without
/// writing a converted file. In particular a populated source must not
/// turn into a cluster-only tag that still reopens successfully.
#[test]
#[ignore = "in-memory render geometry round trip across the Halo 2 scenarios kit"]
fn halo2_scenario_bsp_render_sections_survive_the_kit_round_trip() {
    let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions = locate_definitions_root();
    let mut failures = Vec::new();
    let mut checked = 0;
    let mut sections = 0;
    let mut vertices = 0usize;
    let mut indices = 0usize;
    let mut proven_capacity_refusals = 0;
    for path in walk_files(&tags.join("scenarios")) {
        if !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("scenario_structure_bsp")) || is_generated_output(&path) {
            continue;
        }
        let source = read_tag_for_conversion(&path, Some("halo2_mcc"), Some(&definitions), SBSP).expect("read classic BSP");
        let root = source.root();
        let expected = block(&root, DEFINITIONS).iter().map(|row| row.descend("render info/render data[0]/section"))
            .chain(block(&root, "clusters").iter().map(|row| row.descend("cluster data[0]/section")))
            .map(|section| section.map_or((0, 0), |s| (block(&s, "raw vertices").len(), block(&s, "strip indices").len())))
            .collect::<Vec<_>>();
        let result = analyze(&source, "halo2_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default());
        if path.strip_prefix(&tags).ok() == Some(Path::new(SENTINEL_OVER_LIMIT)) {
            let error = result.err().expect("Sentinel Walls exceeds the Halo 3 cluster limit");
            assert_sentinel_capacity_refusal(&source, &definitions, &error);
            proven_capacity_refusals += 1;
            continue;
        }
        let draft = match result {
            Ok(draft) => draft,
            Err(error) => {
                failures.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        let reloaded = TagFile::read_from_bytes(&draft.tag.write_to_bytes().unwrap()).expect("read H3 BSP back from memory");
        let rows = block(&reloaded.root(), "render geometry/per mesh temporary");
        let got: Vec<_> = rows.iter().map(|row| (block(&row, "raw vertices").len(), block(&row, "raw indices").len())).collect();
        assert_eq!(got, expected, "{}", path.display());
        // Equal counts cannot detect a flipped triangle, a lost material
        // slot, or a normalized rigid vertex decoded as a world vertex.
        eprintln!("checking {}", path.display());
        assert_port(&source, &reloaded, block(&root, "clusters").len());
        checked += 1;
        sections += got.len();
        vertices += got.iter().map(|(v, _)| v).sum::<usize>();
        indices += got.iter().map(|(_, i)| i).sum::<usize>();
    }
    eprintln!("{checked} BSPs, {sections} sections, {vertices} vertices, {indices} indices round-tripped; {proven_capacity_refusals} proven capacity refusal(s), {} unexpected refusals", failures.len());
    assert!(checked > 0 && vertices > 0);
    assert_eq!(proven_capacity_refusals, 1);
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn halo2_bsp_conversion_refuses_a_part_with_a_partial_triangle() {
    let Some(kit) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions = locate_definitions_root();
    let mut source = stock_h2(&kit, "soccer", &definitions);
    source.root_mut()
        .field_path_mut("clusters[0]/cluster data[0]/section/parts[0]/strip length").unwrap()
        .set(TagFieldData::ShortInteger(95)).unwrap();
    let result = analyze(&source, "halo2_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default());
    let error = result.err().expect("an incomplete triangle cannot silently convert");
    assert!(error.contains("clusters[0]/cluster data: part is not a valid triangle-list range"), "{error}");
}

#[test]
fn halo2_bsp_keeps_empty_rigid_rows_and_reports_unsupported_render_fields() {
    let Some(kit) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions = locate_definitions_root();
    let mut source = stock_h2(&kit, "soccer", &definitions);
    const EMPTY_DEFINITION: &str = "instanced geometries definitions[0]/render info";
    const CLUSTER_FLAGS: &str = "clusters[0]/cluster data[0]/section/parts[0]/flags";
    let mut root = source.root_mut();
    for name in ["raw vertices", "strip indices", "parts", "subparts"] {
        let path = format!("{EMPTY_DEFINITION}/render data[0]/section/{name}");
        root.field_path_mut(&path).unwrap().as_block_mut().unwrap().clear();
    }
    for name in ["total vertex count", "total triangle count"] {
        let path = format!("{EMPTY_DEFINITION}/section info/{name}");
        root.field_path_mut(&path).unwrap().set(TagFieldData::ShortInteger(0)).unwrap();
    }
    for path in [
        "instanced geometries definitions[0]/render info/index reorder table",
        "clusters[0]/index reorder table",
    ] {
        // An identity index value of zero still occupies a reorder-table row.
        root.field_path_mut(path).unwrap().as_block_mut().unwrap().resize(1);
    }
    let mut flags = root.field_path_mut(CLUSTER_FLAGS).unwrap();
    let original = flags.as_ref().flag_bits().unwrap() as u16;
    // H2 names only five bits. This is deliberately an unnamed storage bit.
    let unnamed = 1u16 << (u16::BITS - 1);
    flags.set(TagFieldData::WordFlags { value: original | unnamed, names: Vec::new() }).unwrap();
    root.field_path_mut("instanced geometry instances[0]/lightmapping policy").unwrap()
        .set_option("per-pixel").unwrap();
    root.field_path_mut("instanced geometry instances[1]/lightmapping policy").unwrap()
        .set_option("per-vertex").unwrap();

    let draft = analyze(&source, "halo2_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default())
        .unwrap_or_else(|error| panic!("port with an empty definition: {error}"));
    for (path, text) in [
        ("instanced geometries definitions[0]/render info/index reorder table", "index reorder table (entry count: 1)"),
        ("clusters[0]/index reorder table", "index reorder table (entry count: 1)"),
        (CLUSTER_FLAGS, "flag bits [15] have no names"),
        ("instanced geometry instances[0]/lightmapping policy", "source policy was not translated"),
    ] {
        assert!(draft.report.issues.iter().any(|issue| {
            issue.kind == ConversionIssueKind::Unsupported && issue.path == path && issue.message.contains(text)
        }), "missing loss report for {path}");
    }
    assert_port(&source, &draft.tag, 1);
    let reloaded = TagFile::read_from_bytes(&draft.tag.write_to_bytes().unwrap()).unwrap();
    assert_port(&source, &reloaded, 1);
}

#[test]
fn halo2_bsp_keeps_unsigned_triangle_ranges_and_the_legacy_shader() {
    let Some(kit) = kit_tags("BLAM_TEST_H2EK") else { return };
    let definitions = locate_definitions_root();
    let mut source = stock_h2(&kit, "soccer", &definitions);

    // Two valid triangle ranges, with the first count and second start
    // both past the signed-short boundary. No subparts to mask a bad
    // count in the H3 structure decoder's part-level fallback.
    const LARGE: u16 = 32_769;
    const SECTION: &str = "clusters[0]/cluster data[0]/section";
    let mut root = source.root_mut();
    let mut subparts = root.field_path_mut(&format!("{SECTION}/subparts")).unwrap();
    subparts.as_block_mut().unwrap().clear();
    let mut indices = root.field_path_mut(&format!("{SECTION}/strip indices")).unwrap();
    let mut indices = indices.as_block_mut().unwrap();
    let old_len = indices.len();
    indices.resize(usize::from(LARGE) + 3);
    for index in old_len..indices.len() {
        indices.element_mut(index).unwrap().field_mut("index").unwrap()
            .set(TagFieldData::ShortInteger((index % 3) as i16)).unwrap();
    }
    let mut parts = root.field_path_mut(&format!("{SECTION}/parts")).unwrap();
    let mut parts = parts.as_block_mut().unwrap();
    for (index, (start, length)) in [(0, LARGE), (LARGE, 3)].into_iter().enumerate() {
        let mut part = parts.element_mut(index).unwrap();
        for (name, raw) in [
            ("strip start index", start), ("strip length", length),
            ("first subpart index", u16::MAX), ("subpart count", 0),
        ] {
            part.field_mut(name).unwrap().set(TagFieldData::ShortInteger(raw as i16)).unwrap();
        }
    }
    root.field_path_mut("clusters[0]/section info/total triangle count").unwrap()
        .set(TagFieldData::ShortInteger(((LARGE + 3) / 3) as i16)).unwrap();

    let mut materials = root.field_mut("materials").unwrap();
    let mut materials = materials.as_block_mut().unwrap();
    let mut material = materials.element_mut(0).unwrap();
    let active = material.as_ref().field("shader").unwrap().value().unwrap();
    material.field_mut("old shader").unwrap().set(active).unwrap();
    material.field_mut("shader").unwrap()
        .set(TagFieldData::TagReference(TagReferenceData { group_tag_and_name: None })).unwrap();
    check_draft(&source, &definitions, None, None, 1);
}

fn resize(tag: &mut TagFile, path: &str, count: usize) {
    tag.root_mut().field_path_mut(path).unwrap().as_block_mut().unwrap().resize(count);
}

fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
    tag.root_mut().field_path_mut(path).unwrap().set(value).unwrap();
}

fn set_short(tag: &mut TagFile, path: &str, value: i16) {
    set(tag, path, TagFieldData::ShortInteger(value));
}

fn schema_bsp(definitions: &Path) -> TagFile {
    TagFile::new(definitions.join("halo2_mcc/scenario_structure_bsp.json")).expect("load H2 BSP schema")
}

fn add_schema_section(tag: &mut TagFile, data: &str) -> String {
    let (owner, _) = data.rsplit_once('/').unwrap();
    let section = format!("{data}[0]/section");
    resize(tag, data, 1);
    resize(tag, &format!("{section}/raw vertices"), 3);
    resize(tag, &format!("{section}/strip indices"), 3);
    resize(tag, &format!("{section}/parts"), 1);
    for (index, (x, y)) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)].into_iter().enumerate() {
        set(tag, &format!("{section}/raw vertices[{index}]/position"), TagFieldData::RealPoint3d(RealPoint3d { x, y, z: 0.0 }));
        set_short(tag, &format!("{section}/strip indices[{index}]/index"), index as i16);
    }
    tag.root_mut().field_path_mut(&format!("{section}/parts[0]/type")).unwrap()
        .set_option("opaque shadow-casting").unwrap();
    set_short(tag, &format!("{section}/parts[0]/strip length"), 3);
    set_short(tag, &format!("{owner}/section info/total vertex count"), 3);
    set_short(tag, &format!("{owner}/section info/total triangle count"), 1);
    section
}

fn analyze_schema_bsp(source: &TagFile, definitions: &Path) -> Result<TagConversionDraft, String> {
    analyze(source, "halo2_mcc", "halo3_mcc", definitions, None, &ConversionOptions::default())
}

#[test]
fn halo2_bsp_schema_rejects_incomplete_inline_counts() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    add_schema_section(&mut source, CLUSTER_DATA);

    set_short(&mut source, "clusters[0]/section info/total vertex count", 4);
    let error = analyze_schema_bsp(&source, &definitions).err().expect("missing fourth vertex");
    assert!(error.contains("clusters[0]/cluster data: declared 4 vertices but only 3 inline vertices"), "{error}");

    set_short(&mut source, "clusters[0]/section info/total vertex count", 3);
    set_short(&mut source, "clusters[0]/section info/total triangle count", 2);
    // Another three words in the buffer are insufficient: no part draws them.
    resize(&mut source, &format!("{CLUSTER_DATA}[0]/section/strip indices"), 6);
    let error = analyze_schema_bsp(&source, &definitions).err().expect("missing second drawable triangle");
    assert!(error.contains("clusters[0]/cluster data: declared 2 triangles but the inline parts cover only 1"), "{error}");

    resize(&mut source, CLUSTER_DATA, 0);
    let error = analyze_schema_bsp(&source, &definitions).err().expect("declared section is missing");
    assert!(error.contains("clusters[0]/cluster data: declared geometry has no inline section"), "{error}");
}

#[test]
fn halo2_bsp_schema_accepts_unset_counts_and_absent_empty_sections() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 2);
    resize(&mut source, DEFINITIONS, 1);
    add_schema_section(&mut source, CLUSTER_DATA);
    set_short(&mut source, "clusters[0]/section info/total vertex count", 0);
    set_short(&mut source, "clusters[0]/section info/total triangle count", 0);

    let draft = analyze_schema_bsp(&source, &definitions).expect("port empty owners and unset totals");
    let meshes = decode_structure(&draft.tag);
    assert_eq!(meshes.len(), 3);
    assert_eq!(meshes[0].vertex_type, MeshVertexType::Rigid);
    assert!(meshes[0].vertices.is_empty());
    assert_eq!(meshes[1].indices, [0, 1, 2]);
    assert!(meshes[2].vertices.is_empty());
    let root = draft.tag.root();
    assert_empty_compression_row(&block(&root, "render geometry/compression info").element(0).unwrap());
}

#[test]
fn halo2_bsp_schema_keeps_empty_subparts_with_valid_owners() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    let section = add_schema_section(&mut source, CLUSTER_DATA);
    resize(&mut source, &format!("{section}/strip indices"), 6);
    resize(&mut source, &format!("{section}/parts"), 2);
    resize(&mut source, &format!("{section}/subparts"), 2);
    for (path, value) in [
        ("parts[0]/first subpart index", 42), // Ignored because this part has no children.
        ("parts[1]/strip start index", 3),
        ("parts[1]/strip length", 3),
        ("parts[1]/first subpart index", 0),
        ("parts[1]/subpart count", 2),
        ("subparts[0]/part index", 1),
        ("subparts[0]/indices_start_index", -1),
        ("subparts[1]/part index", 1),
        ("subparts[1]/indices_start_index", 3),
        ("subparts[1]/indices_length", 3),
        ("strip indices[3]/index", 2),
        ("strip indices[4]/index", 1),
        ("strip indices[5]/index", 0),
    ] {
        set_short(&mut source, &format!("{section}/{path}"), value);
    }
    set_short(&mut source, "clusters[0]/section info/total triangle count", 2);
    let draft = analyze_schema_bsp(&source, &definitions).expect("empty subpart addresses no indices");
    let meshes = decode_structure(&draft.tag);
    assert_eq!(meshes[0].indices, [0, 1, 2, 2, 1, 0]);
    assert_eq!(meshes[0].parts[1].index_start, 3);
    assert_eq!(meshes[0].parts[1].index_count, 3);
    assert_eq!(meshes[0].subparts.len(), 2);
    assert_eq!(meshes[0].subparts[0].part_index, 1);
    assert_eq!(meshes[0].subparts[0].index_start, 3);
    assert_eq!(meshes[0].subparts[0].index_count, 0);

    set_short(&mut source, &format!("{section}/subparts[0]/part index"), 0);
    let error = analyze_schema_bsp(&source, &definitions).err().expect("empty subpart still needs its owner");
    assert!(error.contains("clusters[0]/cluster data: subpart does not address complete triangles of its parent part"), "{error}");
}

#[test]
fn halo2_bsp_schema_preserves_transparent_centroids_as_sort_points() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    resize(&mut source, DEFINITIONS, 1);
    let rigid = add_schema_section(&mut source, RIGID_DATA);
    let world = add_schema_section(&mut source, CLUSTER_DATA);
    let centroids = [RealPoint3d { x: 2.0, y: 3.0, z: 4.0 }, RealPoint3d::ZERO];
    for (section, centroid) in [rigid.as_str(), world.as_str()].into_iter().zip(centroids) {
        source.root_mut().field_path_mut(&format!("{section}/parts[0]/type")).unwrap()
            .set_option("transparent").unwrap();
        set(&mut source, &format!("{section}/parts[0]/position"), TagFieldData::RealPoint3d(centroid));
    }
    let draft = analyze_schema_bsp(&source, &definitions).expect("port transparent parts");
    let reloaded = TagFile::read_from_bytes(&draft.tag.write_to_bytes().unwrap()).unwrap();
    let root = reloaded.root();
    assert_eq!(block(&root, "render geometry/part sorting position").len(), 2);
    let meshes = block(&root, "render geometry/meshes");
    let decoded = decode_structure(&reloaded);
    assert_eq!(decoded.len(), 2);
    for (index, (section, decoded)) in [rigid, world].into_iter().zip(&decoded).enumerate() {
        let mesh = meshes.element(index).unwrap();
        assert_eq!(number(&mesh.descend("parts[0]").unwrap(), "transparent sorting index"), index as i128);
        assert_eq!(decoded.parts[0].part_type, GeometryPartType::Transparent);
        assert_section(source.root().descend(&section).unwrap(), mesh, decoded, index == 0);
    }
}

#[test]
fn halo2_bsp_schema_rejects_nonfinite_vertex_attributes() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    let section = add_schema_section(&mut source, CLUSTER_DATA);
    for (name, invalid, reset) in [
        ("position", TagFieldData::RealPoint3d(RealPoint3d { x: f32::NAN, y: 0.0, z: 0.0 }), TagFieldData::RealPoint3d(RealPoint3d::ZERO)),
        ("normal", TagFieldData::RealVector3d(RealVector3d { i: 0.0, j: f32::INFINITY, k: 0.0 }), TagFieldData::RealVector3d(RealVector3d::ZERO)),
        ("primary lightmap texcoord", TagFieldData::RealPoint2d(RealPoint2d { x: 0.0, y: f32::NEG_INFINITY }), TagFieldData::RealPoint2d(RealPoint2d::ZERO)),
    ] {
        let field = format!("{section}/raw vertices[0]/{name}");
        set(&mut source, &field, invalid);
        let error = analyze_schema_bsp(&source, &definitions).err().expect("non-finite render data");
        assert!(error.contains(&format!("{field} contains a non-finite value")), "{error}");
        set(&mut source, &field, reset);
    }
}

#[test]
fn halo2_bsp_reports_each_distinct_author_stream_that_has_no_target() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    let section = add_schema_section(&mut source, CLUSTER_DATA);
    let flag_path = format!("{section}/parts[0]/flags");
    source.root_mut().field_path_mut(&flag_path).unwrap().flag_mut("decalable").unwrap().set(true).unwrap();
    for i in [1, 2] {
        set(&mut source, &format!("{section}/raw vertices[{i}]/secondary texcoord"),
            TagFieldData::RealPoint2d(RealPoint2d { x: 0.5, y: 0.25 }));
    }
    let direction = format!("{section}/raw vertices[0]/primary lightmap incident direction");
    set(&mut source, &direction, TagFieldData::RealVector3d(RealVector3d { i: 0.0, j: 0.0, k: 1.0 }));
    let draft = analyze_schema_bsp(&source, &definitions).expect("the unsupported streams do not stop conversion");
    let lost: Vec<_> = draft.report.issues.iter().filter(|i| i.kind == ConversionIssueKind::Unsupported).collect();
    assert!(lost.iter().any(|i| i.path == flag_path && i.message.contains("decalable")));
    assert!(lost.iter().any(|i| i.path == direction));
    assert_eq!(lost.iter().filter(|i| i.path.ends_with("/secondary texcoord")).count(), 1);
    assert!(lost.iter().any(|i| i.path == format!("{section}/raw vertices[1]/secondary texcoord")));
    assert!(!lost.iter().any(|i| i.path.ends_with("/anisotropic binormal")));
    assert_eq!(decode_structure(&draft.tag)[0].indices, [0, 1, 2]);
}

#[test]
fn halo2_bsp_reports_populated_unmapped_part_and_visibility_fields() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    let section = add_schema_section(&mut source, CLUSTER_DATA);
    let default = analyze_schema_bsp(&source, &definitions).expect("port the default part");
    assert!(!default.report.issues.iter().any(|issue| {
        issue.kind == ConversionIssueKind::Unsupported
            && issue.path == format!("{section}/parts[0]/lod mipmap magic number")
    }));

    set(&mut source, &format!("{section}/parts[0]/lod mipmap magic number"), TagFieldData::Real(1.0));
    set(&mut source, &format!("{section}/parts[0]/position"),
        TagFieldData::RealPoint3d(RealPoint3d { x: 0.5, y: 0.5, z: 0.0 }));
    source.root_mut().field_path_mut(&format!("{section}/parts")).unwrap()
        .as_block_mut().unwrap().element_mut(0).unwrap().field_mut("max nodes/vertex").unwrap()
        .set(TagFieldData::CharInteger(2)).unwrap();
    set(&mut source, &format!("{section}/raw vertices[1]/adjusted compound node index"), TagFieldData::LongInteger(2));
    resize(&mut source, &format!("{section}/subparts"), 1);
    set_short(&mut source, &format!("{section}/parts[0]/subpart count"), 1);
    set_short(&mut source, &format!("{section}/subparts[0]/indices_length"), 3);
    set_short(&mut source, &format!("{section}/subparts[0]/visibility_bounds_index"), 0);
    resize(&mut source, &format!("{section}/visibility bounds"), 1);
    resize(&mut source, &format!("{section}/mopp reorder table"), 1);

    let draft = analyze_schema_bsp(&source, &definitions).expect("port the triangle with the losses reported");
    for field in [
        "parts[0]/lod mipmap magic number",
        "parts[0]/position",
        "parts[0]/max nodes/vertex",
        "raw vertices[1]/adjusted compound node index",
        "subparts[0]/visibility_bounds_index",
        "visibility bounds",
        "mopp reorder table",
    ] {
        assert!(draft.report.issues.iter().any(|issue| {
            issue.kind == ConversionIssueKind::Unsupported && issue.path == format!("{section}/{field}")
        }), "missing loss report for {field}");
    }
    assert_eq!(decode_structure(&draft.tag)[0].indices, [0, 1, 2]);
}

#[test]
fn halo2_bsp_rejects_nonfinite_cluster_and_instance_bounds() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, "clusters", 1);
    let field = "clusters[0]/bounds x";
    set(&mut source, field, TagFieldData::RealBounds(crate::math::RealBounds { lower: 0.0, upper: f32::NAN }));
    let error = analyze_schema_bsp(&source, &definitions).err().expect("cluster bounds must be finite");
    assert!(error.contains(field), "{error}");
    set(&mut source, field, TagFieldData::RealBounds(Default::default()));
    resize(&mut source, DEFINITIONS, 1);
    let radius = format!("{DEFINITIONS}[0]/bounding sphere radius");
    set(&mut source, &radius, TagFieldData::Real(f32::INFINITY));
    let error = analyze_schema_bsp(&source, &definitions).err().expect("even unplaced definitions must have valid bounds");
    assert!(error.contains("non-finite bounding sphere"), "{error}");
    set(&mut source, &radius, TagFieldData::Real(2.0));
    resize(&mut source, INSTANCES, 1);
    set(&mut source, &format!("{INSTANCES}[0]/instance definition"), TagFieldData::ShortBlockIndex(0));
    let scale = format!("{INSTANCES}[0]/scale");
    set(&mut source, &scale, TagFieldData::Real(f32::MAX));
    let error = analyze_schema_bsp(&source, &definitions).err().expect("scale overflows the world radius");
    assert!(error.contains("non-finite world bounding sphere"), "{error}");
    set(&mut source, &scale, TagFieldData::Real(1.5));
    let draft = analyze_schema_bsp(&source, &definitions).expect("finite control");
    let placed = block(&draft.tag.root(), INSTANCES).element(0).unwrap();
    assert_eq!(placed.read_real("world bounding sphere radius"), Some(3.0));
}

#[test]
fn halo2_bsp_schema_rejects_overflowing_rigid_compression() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, DEFINITIONS, 1);
    let section = add_schema_section(&mut source, RIGID_DATA);
    for (index, x) in [-f32::MAX, f32::MAX].into_iter().enumerate() {
        set(&mut source, &format!("{section}/raw vertices[{index}]/position"), TagFieldData::RealPoint3d(RealPoint3d { x, y: 0.0, z: 0.0 }));
    }
    let error = analyze_schema_bsp(&source, &definitions).err().expect("positions overflow the compression span");
    assert!(error.contains(&format!("{section}/raw vertices[1]: position cannot be normalized")), "{error}");
}

#[test]
fn halo2_bsp_schema_rejects_triangles_collapsed_by_rigid_compression() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, DEFINITIONS, 1);
    let section = add_schema_section(&mut source, RIGID_DATA);
    resize(&mut source, &format!("{section}/raw vertices"), 4);
    resize(&mut source, &format!("{section}/strip indices"), 6);
    set_short(&mut source, &format!("{section}/parts[0]/strip length"), 6);
    set_short(&mut source, &format!("{DEFINITIONS}[0]/render info/section info/total vertex count"), 4);
    set_short(&mut source, &format!("{DEFINITIONS}[0]/render info/section info/total triangle count"), 2);
    for (index, vertex) in [3, 0, 2].into_iter().enumerate() {
        set_short(&mut source, &format!("{section}/strip indices[{}]/index", index + 3), vertex);
    }
    set(&mut source, &format!("{section}/raw vertices[3]/position"),
        TagFieldData::RealPoint3d(RealPoint3d { x: -33_554_432.0, y: 0.0, z: 0.0 }));
    for (middle_y, last_y) in [(0.0, 1.0), (1.0, 2.0)] {
        // The wide X bounds round both 0 and 1 to normalized X = 1.
        // First this makes two corners coincide, then all three remain
        // distinct but become collinear.
        for (index, x, y) in [(1, 1.0, middle_y), (2, 0.0, last_y)] {
            set(&mut source, &format!("{section}/raw vertices[{index}]/position"),
                TagFieldData::RealPoint3d(RealPoint3d { x, y, z: 0.0 }));
        }
        let error = analyze_schema_bsp(&source, &definitions).err().expect("newly degenerate triangle must be refused");
        assert!(error.contains(&format!("{section}/parts[0]: Halo 3 rigid compression collapses triangle 0 (strip index offset 0)")), "{error}");
    }
}

#[test]
fn halo2_bsp_schema_keeps_already_degenerate_and_very_small_rigid_triangles() {
    let definitions = locate_definitions_root();
    let mut source = schema_bsp(&definitions);
    resize(&mut source, DEFINITIONS, 1);
    let section = add_schema_section(&mut source, RIGID_DATA);
    resize(&mut source, &format!("{section}/raw vertices"), 4);
    resize(&mut source, &format!("{section}/strip indices"), 9);
    set_short(&mut source, &format!("{section}/parts[0]/strip length"), 9);
    set_short(&mut source, &format!("{DEFINITIONS}[0]/render info/section info/total vertex count"), 4);
    set_short(&mut source, &format!("{DEFINITIONS}[0]/render info/section info/total triangle count"), 3);
    let indices = [0, 1, 3, 0, 0, 1, 0, 1, 2];
    for (index, vertex) in indices.into_iter().enumerate() {
        set_short(&mut source, &format!("{section}/strip indices[{index}]/index"), vertex as i16);
    }
    set(&mut source, &format!("{section}/raw vertices[2]/position"),
        TagFieldData::RealPoint3d(RealPoint3d { x: 0.0, y: 1.0e-30, z: 0.0 }));
    set(&mut source, &format!("{section}/raw vertices[3]/position"),
        TagFieldData::RealPoint3d(RealPoint3d { x: 2.0, y: 0.0, z: 0.0 }));
    let draft = analyze_schema_bsp(&source, &definitions).expect("already degenerate triangles and nonzero small areas are allowed");
    let reloaded = TagFile::read_from_bytes(&draft.tag.write_to_bytes().unwrap()).unwrap();
    let meshes = decode_structure(&reloaded);
    assert_eq!(meshes[0].indices, indices);
    assert_eq!(meshes[0].vertices[0].position.y, 0.0);
    assert_eq!(meshes[0].vertices[1].position.y, 0.0);
    assert!(meshes[0].vertices[2].position.y > 0.0);
    assert_eq!(meshes[0].vertices[3].position.y, 0.0);
}
