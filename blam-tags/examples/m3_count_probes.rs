//! One-off readings that pin the expected values of existing tests, each
//! printed rather than asserted, so the test can then be pinned to what was
//! read instead of a guess.
//!
//!   cargo run --release -p blam-tags --example m3_count_probes [probe…]
//!
//! * `schema_compat_costed_structs` (E01-b-S5-03): the struct pairs the
//!   Reach→Campaign Evolved `model_animation_graph` comparison grades above
//!   `Identical`, for `the_animation_graph_reports_exactly_the_known_differences`.
//!   Definitions only.
//! * `scenario_first_wire_difference` (E01-b-S6-01): where the Halo 3→Reach
//!   `scenario` wire comparison stops, for
//!   `scenario_across_generations_is_refused_not_hung`. Definitions only.
//! * `banshee_imposter_mesh_extents` (E04-b-S7-07): each mesh's decoded extent
//!   in the Reach banshee imposter against the geometry's compression bounds,
//!   for `reach_imposter_geometry_reads_at_its_own_path`. `BLAM_TEST_HREK`.
//! * `engineer_eyes_version_update` (E11b-S2-02): every option and real
//!   parameter of the Reach `engineer_eyes` shader before and after
//!   `version_update`, for `the_oldest_shader_comes_up_to_date`.
//!   `BLAM_TEST_HREK`.
//!
//! A probe whose kit is unset prints `skipped:` and exits nonzero.

#[path = "../tests/common/mod.rs"]
mod common;

use blam_tags::tag_files::schema_compat::{compare_group_layouts, struct_trees_are_wire_identical, AliasIndex, CompatSeverity};
use blam_tags::TagFile;

fn definition_tag(game: &str, group: &str) -> TagFile {
    TagFile::new(common::definitions(game).join(format!("{group}.json")))
        .unwrap_or_else(|error| panic!("build {game}/{group}: {error}"))
}

/// The aliases the three games' schemas record for `group`, merged, as the
/// schema_compat tests merge them.
fn aliases(group: &str) -> AliasIndex {
    let mut index = AliasIndex::default();
    for game in ["haloreach_mcc", "haloce_evolved", "halo3_mcc"] {
        index.extend(AliasIndex::from_schema_json(&common::definitions(game).join(format!("{group}.json"))));
    }
    index
}

fn schema_compat_costed_structs() {
    let group = "model_animation_graph";
    let source = definition_tag("haloreach_mcc", group);
    let target = definition_tag("haloce_evolved", group);
    let comparison =
        compare_group_layouts(source.definitions().root_struct(), target.definitions().root_struct(), &aliases(group));
    println!("group severity {:?}; {} struct pairs", comparison.severity, comparison.structs.len());
    let mut costed = 0usize;
    for structure in &comparison.structs {
        if structure.severity > CompatSeverity::Identical {
            costed += 1;
            println!(
                "  {:?}\t{} -> {}\tsize {} -> {}",
                structure.severity, structure.source_name, structure.target_name, structure.source_size, structure.target_size
            );
        }
    }
    println!("{costed} struct pairs graded above Identical");
}

fn scenario_first_wire_difference() {
    let h3 = definition_tag("halo3_mcc", "scenario");
    let reach = definition_tag("haloreach_mcc", "scenario");
    match struct_trees_are_wire_identical(h3.definitions().root_struct(), reach.definitions().root_struct()) {
        Ok(map) => println!("UNEXPECTED: wire identical ({} structs)", map.struct_count()),
        Err(error) => {
            println!("path: {}", error.path());
            println!("error: {error}");
            println!("debug: {error:?}");
        }
    }
}

fn banshee_imposter_mesh_extents() {
    let Some(kit) = common::kit("BLAM_TEST_HREK") else { std::process::exit(1) };
    let path = kit.tags().join("objects/vehicles/covenant/banshee/banshee.imposter_model");
    let tag = TagFile::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let root = tag.root();
    let entries = root.field_path("geometry/compression info").and_then(|f| f.as_block()).map_or(0, |b| b.len());
    for index in 0..entries {
        let b = blam_tags::geometry::read_compression_bounds_at_path(&root, "geometry", index);
        println!(
            "compression info {index}: x [{}, {}] y [{}, {}] z [{}, {}] (pos compressed {})",
            b.px_min, b.px_max, b.py_min, b.py_max, b.pz_min, b.pz_max, b.pos_compressed
        );
    }
    let bounds = blam_tags::geometry::read_compression_bounds_at_path(&root, "geometry", 0);
    let width = [bounds.px_max - bounds.px_min, bounds.py_max - bounds.py_min, bounds.pz_max - bounds.pz_min];
    let meshes = blam_tags::render_model::extract_render_geometry_meshes_at(&root, "geometry").expect("derive meshes");
    println!("{} meshes", meshes.len());
    for (mi, mesh) in meshes.iter().enumerate() {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for v in &mesh.vertices {
            for (axis, value) in [v.position.x, v.position.y, v.position.z].into_iter().enumerate() {
                lo[axis] = lo[axis].min(value);
                hi[axis] = hi[axis].max(value);
            }
        }
        let extent = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
        println!(
            "  mesh {mi}: {} vertices, {} triangles; min ({:.4}, {:.4}, {:.4}) max ({:.4}, {:.4}, {:.4}) extent ({:.4}, {:.4}, {:.4}) = ({:.3}, {:.3}, {:.3}) of the bounds' width",
            mesh.vertices.len(),
            mesh.indices.len() / 3,
            lo[0],
            lo[1],
            lo[2],
            hi[0],
            hi[1],
            hi[2],
            extent[0],
            extent[1],
            extent[2],
            extent[0] / width[0],
            extent[1] / width[1],
            extent[2] / width[2]
        );
    }
}

fn engineer_eyes_version_update() {
    use blam_tags::render_method::{RenderMethod, RenderMethodDefinition, RenderMethodParameterType};
    let Some(kit) = common::kit("BLAM_TEST_HREK") else { std::process::exit(1) };
    let tags = kit.tags();
    let definition = RenderMethodDefinition::from_tag(
        &TagFile::read(tags.join("shaders/shader.render_method_definition")).expect("the shader definition reads"),
    )
    .expect("the shader definition decodes");
    let path = "objects/characters/engineer/shaders/engineer_eyes.shader";
    let mut shader = RenderMethod::from_tag(&TagFile::read(tags.join(path)).expect("engineer_eyes reads")).expect("decodes");
    let dump = |label: &str, shader: &RenderMethod| {
        println!("{label}: version {}", shader.version);
        for (category, &option) in definition.categories.iter().zip(&shader.options) {
            let name = usize::try_from(option)
                .ok()
                .and_then(|i| category.options.get(i))
                .map_or("(unset)".to_owned(), |o| o.option_name.clone());
            println!("  option {} = {option} ({name})", category.category_name);
        }
        for p in &shader.parameters {
            let kind = p.parameter_type.map(|t| t.get());
            let evaluated = p.animated_parameters.first().and_then(|a| a.function.as_ref()).map(|f| f.evaluate(0.0, 0.0));
            if kind == Some(RenderMethodParameterType::Real) {
                println!(
                    "  real {} = {} (functions {}, evaluated at 0: {evaluated:?})",
                    p.parameter_name,
                    p.real_parameter,
                    p.animated_parameters.len()
                );
            } else {
                println!("  {:?} {} (functions {})", kind, p.parameter_name, p.animated_parameters.len());
            }
        }
    };
    dump("before", &shader);
    shader.version_update(&definition);
    dump("after", &shader);
}

fn main() {
    common::run_probes(&[
        ("schema_compat_costed_structs", schema_compat_costed_structs),
        ("scenario_first_wire_difference", scenario_first_wire_difference),
        ("banshee_imposter_mesh_extents", banshee_imposter_mesh_extents),
        ("engineer_eyes_version_update", engineer_eyes_version_update),
    ]);
}
