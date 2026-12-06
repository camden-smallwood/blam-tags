//! Build `render_model` tags from shipped sources and compare against
//! what `tool.exe` produced from the same bytes.
//!
//! Every shipped `.render_model` carries its source JMS in the `info`
//! stream, so this is a matched comparison. The strongest check is the
//! **compression bounds**: the position bounds are the exact per-axis
//! min/max of the source vertices scaled by 0.01, so agreement there means
//! the scale landed; the texcoord bounds are the min/max of the texture
//! coordinates with V flipped, so agreement there means the flip landed.
//! Neither moves when vertices weld, so the weld is checked by vertex
//! count instead.
//!
//! The investigations that measure tool's welder, index counts and sources
//! rather than assert them are `examples/render_import_probes.rs`.

mod common;

use common::render::{block_len, position_bounds, schema, tag_vertex_count, texcoord_bounds};
use common::source_jms;

use blam_tags::render_import::{render_model_from_jms, RenderError, RenderOptions};
use blam_tags::TagFile;

/// How far a rebuilt position bound may sit from tool's: eight f32
/// epsilons of the model's largest coordinate magnitude, and never under
/// the 1e-4 the comparison used before.
///
/// A fixed 1e-4 is finer than f32 holds on a sky: one ulp at 8,192 units is
/// 9.8e-4, so two values of the same bound can differ by more than the bar
/// with nothing wrong. Measured on H3EK, eleven of the twelve models that
/// missed 1e-4 are skies, off by at most 4.9 epsilons of their largest
/// coordinate (construct: 0.0049 at 8,329), about 5 ulps; eight epsilons
/// is that with headroom, still a relative 9.5e-7. A real divergence is orders of
/// magnitude past it: the armory sky's dropped triangles moved a bound by
/// 1,816 units (0.17 of the coordinate), and a missed 0.01 scale is 99%.
/// The one outlier, `descent/sky/scarab_inc` at 12 epsilons of 128.7
/// units, stays a reported miss rather than widening the bar for it.
fn position_bound_tolerance(tool: &[f32; 6]) -> f32 {
    let largest = tool.iter().fold(0.0f32, |m, c| m.max(c.abs()));
    (8.0 * f32::EPSILON * largest).max(1e-4)
}

#[test]
fn we_rebuild_shipped_render_models_from_their_own_source() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };
    let schema = schema();

    let opts = RenderOptions::default();
    let mut compared = 0usize;
    let (mut meshes_ok, mut regions_ok, mut nodes_ok, mut mats_ok, mut bounds_ok) = (0, 0, 0, 0, 0);
    let mut uv_bounds_ok = 0usize;
    let mut refused: Vec<String> = Vec::new();
    let mut too_large = 0usize;
    let mut worst_bound = 0.0f32;
    let (mut weld_ok, mut weld_compared) = (0usize, 0usize);
    let mut weld_ratio_sum = 0.0f64;
    let mut weld_ratio_worst = 0.0f64;
    let mut weld_ratio_best = f64::MAX;
    let mut rows: Vec<String> = Vec::new();
    // Every model whose position bounds miss tool's, with the worst axis.
    let mut bound_misses: Vec<String> = Vec::new();
    // Every model's welded vertex count next to tool's.
    let mut weld_rows: Vec<String> = Vec::new();

    for tag_path in common::walk(&kit.tags(), "render_model").iter().take(120) {
        let Ok(tag) = TagFile::read(tag_path) else { continue };
        let Some(jms) = source_jms(&tag) else { continue };
        let want_meshes = block_len(&tag, "render geometry/meshes");
        if want_meshes == 0 {
            continue;
        }
        let want_regions = block_len(&tag, "regions");
        let want_nodes = block_len(&tag, "nodes");
        let want_mats = block_len(&tag, "materials");

        match render_model_from_jms(&jms, &schema, &opts) {
            Ok((built, report)) => {
                compared += 1;
                if report.meshes == want_meshes {
                    meshes_ok += 1;
                }
                if report.regions == want_regions {
                    regions_ok += 1;
                }
                if report.nodes == want_nodes {
                    nodes_ok += 1;
                }
                if report.materials == want_mats {
                    mats_ok += 1;
                }
                let want_verts = tag_vertex_count(&tag);
                let model = tag_path.strip_prefix(kit.tags()).unwrap_or(tag_path).display().to_string();
                weld_rows.push(format!(
                    "{model:<60} welded {:>6}  tool {want_verts:>6}{}",
                    report.welded_vertices,
                    if want_verts > 0 {
                        format!("  ({:.3}x)", report.welded_vertices as f64 / want_verts as f64)
                    } else {
                        String::new()
                    }
                ));
                if want_verts > 0 {
                    weld_compared += 1;
                    let r = report.welded_vertices as f64 / want_verts as f64;
                    weld_ratio_sum += r;
                    weld_ratio_worst = weld_ratio_worst.max(r);
                    weld_ratio_best = weld_ratio_best.min(r);
                    if (r - 1.0).abs() < 0.02 {
                        weld_ok += 1;
                    }
                }
                // The position bounds are the exact min/max of the source,
                // so this is the check that the scale landed. Welding does
                // not move them, and they hold no texture coordinates.
                if let (Some(a), Some(b)) = (position_bounds(&tag), position_bounds(&built)) {
                    let mut worst = 0.0f32;
                    for k in 0..6 {
                        worst = worst.max((a[k] - b[k]).abs());
                    }
                    worst_bound = worst_bound.max(worst);
                    let tolerance = position_bound_tolerance(&a);
                    if worst < tolerance {
                        bounds_ok += 1;
                    } else {
                        // `position_bounds` reads the three (min, max) pairs.
                        const AXES: [&str; 6] = ["min x", "max x", "min y", "max y", "min z", "max z"];
                        let misses: Vec<String> = (0..6)
                            .filter(|&k| (a[k] - b[k]).abs() >= tolerance)
                            .map(|k| format!("{} tool {} ours {}", AXES[k], a[k], b[k]))
                            .collect();
                        bound_misses.push(format!(
                            "{model}: off by {worst:.6}, tolerance {tolerance:.6} ({})",
                            misses.join(", ")
                        ));
                    }
                }
                // The texcoord bounds are where a missing or doubled V flip
                // shows.
                if let (Some(a), Some(b)) = (texcoord_bounds(&tag), texcoord_bounds(&built))
                    && (0..4).all(|k| (a[k] - b[k]).abs() < 1e-4)
                {
                    uv_bounds_ok += 1;
                }
                // It must survive a write and re-read.
                let bytes = built.write_to_bytes().expect("serialize");
                let back = TagFile::read_from_bytes(&bytes)
                    .unwrap_or_else(|e| panic!("{}: rebuilt tag does not parse: {e}",
                        tag_path.display()));
                assert_eq!(
                    block_len(&back, "render geometry/meshes"),
                    report.meshes,
                    "{}: meshes lost in the round trip",
                    tag_path.display()
                );
                if rows.len() < 10 {
                    rows.push(format!(
                        "{:<38} meshes {}/{}  regions {}/{}  nodes {}/{}  verts {}->{}",
                        tag_path.file_name().unwrap_or_default().to_string_lossy(),
                        report.meshes, want_meshes,
                        report.regions, want_regions,
                        report.nodes, want_nodes,
                        report.source_vertices, report.welded_vertices
                    ));
                }
            }
            Err(RenderError::MeshTooLarge { .. }) | Err(RenderError::TooManyIndices { .. }) => {
                too_large += 1;
            }
            Err(e) => refused.push(format!(
                "{}: {e}",
                tag_path.file_name().unwrap_or_default().to_string_lossy()
            )),
        }
    }

    eprintln!("rebuilt {compared} render_models from their own source");
    eprintln!("  refused as too large for one mesh: {too_large}");
    eprintln!("  refused for other reasons: {}", refused.len());
    for r in refused.iter().take(8) {
        eprintln!("    {r}");
    }
    if compared > 0 {
        let pc = |x: usize| 100.0 * x as f64 / compared as f64;
        eprintln!("  mesh count matches:     {meshes_ok}/{compared} ({:.0}%)", pc(meshes_ok));
        eprintln!("  region count matches:   {regions_ok}/{compared} ({:.0}%)", pc(regions_ok));
        eprintln!("  node count matches:     {nodes_ok}/{compared} ({:.0}%)", pc(nodes_ok));
        eprintln!("  material count matches: {mats_ok}/{compared} ({:.0}%)", pc(mats_ok));
        eprintln!("  position bounds match:  {bounds_ok}/{compared} ({:.0}%)", pc(bounds_ok));
        eprintln!("  texcoord bounds match:  {uv_bounds_ok}/{compared} ({:.0}%)", pc(uv_bounds_ok));
        eprintln!("  worst bound error: {worst_bound:.8}");
    }
    if weld_compared > 0 {
        eprintln!(
            "  welded vertices vs tool: {weld_ok}/{weld_compared} within 2% \
             (mean {:.3}x, best {:.3}x, worst {:.3}x)",
            weld_ratio_sum / weld_compared as f64,
            weld_ratio_best,
            weld_ratio_worst
        );
    }
    for r in &rows {
        eprintln!("  {r}");
    }
    if !bound_misses.is_empty() {
        eprintln!("  position bounds that miss tool's ({}):", bound_misses.len());
        for m in &bound_misses {
            eprintln!("    {m}");
        }
    }
    eprintln!("  welded vertices per model, ours against tool's:");
    for w in &weld_rows {
        eprintln!("    {w}");
    }

    assert!(compared > 0, "nothing was rebuilt — the harness is broken, not the writer");
    assert!(
        refused.is_empty(),
        "{} models failed for unexpected reasons:\n{}",
        refused.len(),
        refused.iter().take(5).cloned().collect::<Vec<_>>().join("\n")
    );
    assert!(
        meshes_ok * 10 >= compared * 9,
        "mesh counts should match on almost every model: {meshes_ok}/{compared}"
    );
    // An H3EK run matched regions and nodes on 39 of 39; the same bar as
    // the meshes, so a writer that drops a region or a node fails here.
    assert!(
        regions_ok * 10 >= compared * 9,
        "region counts should match on almost every model: {regions_ok}/{compared}"
    );
    assert!(
        nodes_ok * 10 >= compared * 9,
        "node counts should match on almost every model: {nodes_ok}/{compared}"
    );
    assert!(
        bounds_ok * 10 >= compared * 9,
        "compression bounds should match on almost every model: {bounds_ok}/{compared}; missing:\n{}",
        bound_misses.join("\n")
    );
    assert!(
        uv_bounds_ok * 10 >= compared * 9,
        "texcoord bounds should match on almost every model: {uv_bounds_ok}/{compared}"
    );
    // The bars above are over what was rebuilt, so a split-budget regression
    // that refused most models as too large would otherwise pass on the few
    // left. A refusal is allowed for at most one model in ten.
    assert!(
        too_large * 10 <= compared + too_large,
        "{too_large} of {} models were refused as too large for one mesh",
        compared + too_large
    );
}
