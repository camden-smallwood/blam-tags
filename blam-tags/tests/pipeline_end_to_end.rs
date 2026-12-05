//! Every source file in the kit, through its importer, to a tag.
//!
//! The corpus tests elsewhere rebuild a shipped tag from the JMS baked
//! into its own `info` stream, which answers "does this match tool?".
//! This one answers a different and more basic question: given the files
//! an artist actually has on disk, does the pipeline run start to finish
//! without an error?
//!
//! The two are not the same. An importer can agree with tool on every
//! model it manages to build and still refuse half the kit. Everything
//! here is a real file: in `H3EK/data`, routed by the folder convention
//! the kit itself uses — `render/`, `collision/`, `physics/` for models
//! and `structure/` for a level — or, since the MCC kit ships no source
//! models there, the sources its tags carry in their import info, routed
//! by the tag's group ([`common::for_each_kit_source`]). Every stage has
//! to survive: parse, import, serialise, and read the tag back.

mod common;

use std::path::{Path, PathBuf};

use blam_tags::TagFile;

fn schema(name: &str) -> Option<PathBuf> {
    let p = common::definitions("halo3_mcc").join(format!("{name}.json"));
    p.exists().then_some(p)
}

/// Which importer a source file belongs to, by the folder it sits in under
/// `data`. Only folders inside the data tree count: a kit installed under a
/// folder named `render`, `physics` or `collision` would otherwise route every
/// source to that importer.
fn role(path: &Path, data: &Path) -> Option<&'static str> {
    for part in path.strip_prefix(data).unwrap_or(path).components() {
        let s = part.as_os_str().to_string_lossy().to_ascii_lowercase();
        match s.as_str() {
            "render" => return Some("render"),
            "collision" => return Some("collision"),
            "physics" => return Some("physics"),
            _ => {}
        }
    }
    None
}

/// Is the PRT this model carries well formed?
///
/// The importer writing something is not the same as it writing
/// something a reader can use. Measured off the shipped corpus, PRT
/// ambient is twelve bytes a vertex — three floats, one per channel —
/// and an ambient coefficient is a fraction of the sky, so it lies
/// between zero and Y00. A block that is the wrong length for its mesh,
/// or carries a value outside that, is data the engine would read as
/// nonsense while the tag still looks fine.
fn prt_is_well_formed(tag: &TagFile, report: &blam_tags::render_import::RenderReport) -> Result<usize, String> {
    const Y00: f32 = 0.282_094_79;
    let root = tag.root();
    let Some(prt) = root.field_path("render geometry/per_mesh_prt_data").and_then(|f| f.as_block())
    else {
        return Ok(0);
    };
    let meshes = root
        .field_path("render geometry/meshes")
        .and_then(|f| f.as_block())
        .map(|b| b.len())
        .unwrap_or(0);
    if prt.len() != meshes {
        return Err(format!("{} PRT blocks for {meshes} meshes", prt.len()));
    }

    let mut checked = 0usize;
    for i in 0..prt.len() {
        let Some(el) = prt.element(i) else { continue };
        let Some(bytes) = el.field("mesh pca data").and_then(|f| f.as_data()) else { continue };
        if bytes.is_empty() {
            // Nothing to read is fine only when no PRT was solved.
            if report.prt_vertices > 0 {
                return Err(format!("mesh {i}: no PRT, though {} vertices were solved", report.prt_vertices));
            }
            continue;
        }
        if bytes.len() % 12 != 0 {
            return Err(format!("mesh {i}: {} bytes of PRT, not a whole number of triples", bytes.len()));
        }
        // One triple per vertex of this mesh, in its own vertex order.
        if let Some(&(_, vertices, _)) = report.per_mesh.get(i)
            && bytes.len() / 12 != vertices
        {
            return Err(format!("mesh {i}: {} PRT triples for {vertices} vertices", bytes.len() / 12));
        }
        for c in bytes.as_chunks::<4>().0 {
            let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !v.is_finite() || !(-1e-4..=Y00 + 1e-4).contains(&v) {
                return Err(format!("mesh {i}: a PRT coefficient of {v}, outside 0..={Y00}"));
            }
        }
        checked += bytes.len() / 12;
    }
    Ok(checked)
}

/// A tag has to serialise and read back, or it is not a tag.
fn survives_a_round_trip(tag: &TagFile) -> Result<(), String> {
    let bytes = tag.write_to_bytes().map_err(|e| format!("will not serialise: {e}"))?;
    TagFile::read_from_bytes(&bytes).map_err(|e| format!("will not parse back: {e}"))?;
    Ok(())
}

#[test]
fn only_folders_inside_the_data_tree_choose_the_importer() {
    let data = Path::new("/kits/physics/h3ek/data");
    let model = data.join("objects/crate/render/crate.jms");
    assert_eq!(role(&model, data), Some("render"));
    assert_eq!(role(&data.join("objects/crate/crate.jms"), data), None);
}

/// The model groups whose tags carry JMS sources, for a kit with none under
/// `data/`.
const MODEL_GROUPS: [&str; 3] = ["render_model", "collision_model", "physics_model"];
/// How many tags of each model group lend their sources when `data/` has
/// none: the MCC kits carry thousands, and the corpus suites already rebuild
/// them against tool's tags; this one only asks that the pipeline runs.
const TAGS_PER_GROUP: usize = 100;
/// How many structure tags lend their ASS: a level's source is large.
const STRUCTURES: usize = 8;

#[test]
fn every_source_file_in_the_kit_imports() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };
    let (Some(mode), Some(coll), Some(phmo), Some(sbsp)) = (
        schema("render_model"),
        schema("collision_model"),
        schema("physics_model"),
        schema("scenario_structure_bsp"),
    ) else {
        eprintln!("skipping: need the four schemas");
        return;
    };

    let mut failures: Vec<String> = Vec::new();
    let (mut render, mut collision, mut physics, mut structure) = (0, 0, 0, 0);
    let (mut unparsed, mut unrouted) = (0usize, 0usize);
    let mut prt_meshes = 0usize;
    let mut walked = 0usize;
    let mut prt_checked = 0usize;

    let (_, mut walk_errors) = common::for_each_kit_source(&kit, "jms", &MODEL_GROUPS, TAGS_PER_GROUP, |source| {
        walked += 1;
        let role = match source.group {
            Some("render_model") => Some("render"),
            Some("collision_model") => Some("collision"),
            Some("physics_model") => Some("physics"),
            Some(_) => None,
            None => role(Path::new(&source.name), Path::new("")),
        };
        let Some(role) = role else {
            unrouted += 1;
            return;
        };
        let name = source.name;
        let text = source.text;
        let jms = match blam_tags::jms::JmsFile::parse(&text) {
            Ok((jms, _)) => jms,
            Err(e) => {
                // A source the parser cannot read is a real gap, but
                // report it apart from an importer that refuses: they
                // are different repairs.
                unparsed += 1;
                failures.push(format!("{name}: will not parse — {e}"));
                return;
            }
        };

        let built = match role {
            "render" => blam_tags::render_import::render_model_from_jms(
                &jms,
                &mode,
                &blam_tags::render_import::RenderOptions::default(),
            )
            .map_err(|e| e.to_string())
            .and_then(|(t, r)| {
                prt_meshes += r.prt_vertices;
                match prt_is_well_formed(&t, &r) {
                    Ok(n) => {
                        prt_checked += n;
                        Ok(t)
                    }
                    Err(e) => Err(format!("PRT is malformed: {e}")),
                }
            }),
            "collision" => {
                blam_tags::collision_import::collision_model_from_jms(&jms, &coll, &blam_tags::collision_import::CollisionOptions::default())
                    .map(|(t, _)| t)
                    .map_err(|e| e.to_string())
            }
            "physics" => blam_tags::physics_import::physics_model_from_jms(
                &jms,
                &phmo,
                &blam_tags::physics_import::PhysicsOptions::default(),
            )
            .map(|(t, _)| t)
            .map_err(|e| e.to_string()),
            _ => unreachable!(),
        };

        match built.and_then(|t| survives_a_round_trip(&t)) {
            Ok(()) => match role {
                "render" => render += 1,
                "collision" => collision += 1,
                _ => physics += 1,
            },
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    });

    let (_, ass_errors) =
        common::for_each_kit_source(&kit, "ass", &["scenario_structure_bsp"], STRUCTURES, |source| {
        let (name, text) = (source.name, source.text);
        let ass = match blam_tags::ass_parse::parse(&text) {
            Ok((ass, _)) => ass,
            Err(e) => {
                failures.push(format!("{name}: will not parse — {e}"));
                return;
            }
        };
        match blam_tags::sbsp_import::structure_bsp_from_ass(&ass, &sbsp) {
            Ok((tag, _)) => match survives_a_round_trip(&tag) {
                Ok(()) => structure += 1,
                Err(e) => failures.push(format!("{name}: {e}")),
            },
            // One cluster per object, so an object over tool's section cap
            // is refused as tool refuses such a section; reported, not a
            // pipeline failure.
            Err(
                e @ (blam_tags::sbsp_import::SbspError::TooManyIndices { .. }
                | blam_tags::sbsp_import::SbspError::TooManyVertices { .. }),
            ) => eprintln!("  {name}: refused — {e}"),
            Err(e) => failures.push(format!("{name}: {e}")),
        }
    });
    walk_errors.extend(ass_errors);

    eprintln!("from the kit's own source files ({walked} JMS walked):");
    eprintln!("  render_model     {render}");
    eprintln!("  collision_model  {collision}");
    eprintln!("  physics_model    {physics}");
    eprintln!("  structure bsp    {structure}");
    eprintln!("  vertices with PRT {prt_meshes} ({prt_checked} coefficient triples checked)");
    if unrouted > 0 {
        eprintln!("  {unrouted} JMS in no render/collision/physics folder, not routed");
    }
    if unparsed > 0 {
        eprintln!("  {unparsed} would not parse");
    }
    for f in failures.iter().take(20) {
        eprintln!("    {f}");
    }
    if failures.len() > 20 {
        eprintln!("    ... and {} more", failures.len() - 20);
    }

    for e in &walk_errors {
        eprintln!("    {e}");
    }
    assert!(
        render + collision + physics + structure > 0,
        "no source files were found to import"
    );
    assert!(walk_errors.is_empty(), "{} directories could not be listed", walk_errors.len());
    assert!(failures.is_empty(), "{} source files did not import", failures.len());
}
