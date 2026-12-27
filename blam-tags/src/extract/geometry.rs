//! Scenario geometry extraction: walk a scenario's `structure_bsps[]`,
//! pair each entry with its lighting_info (`.stli`), and emit one source
//! file per BSP.
//!
//! - Halo 2 / Halo 3 → one ASS per BSP (`<out>/<stem>/structure/<bsp>.ASS`).
//!   H2 uses the section-format reader + ASS v2 and has no re-extractable
//!   structure lights; H3 uses the gen3 reader + ASS v7 and layers in the
//!   paired `.stli`'s `GENERIC_LIGHT`s.
//! - Halo CE → render + collision JMS per BSP (CE compiles levels from
//!   JMS, not ASS).
//!
//! Mirrors `blam-tag-shell`'s `extract-geometry` scenario path.

use std::path::{Path, PathBuf};

use crate::game::Game;
use crate::jms::generation::Halo1Permutation;
use crate::paths::tag_ref_path;
use crate::{AssFile, AssObjectPayload, JmsFile, TagFile};

use super::{ExtractError, TagResolver};

/// One emitted geometry source file.
#[derive(Debug)]
pub struct EmittedGeom {
    /// Index of the `structure_bsps[]` entry this file came from.
    pub bsp_index: usize,
    /// Path the file was written to.
    pub path: PathBuf,
    /// Human-readable content stats (e.g. "73 mats, 597 objects …").
    pub summary: String,
}

/// Outcome of a scenario geometry export.
#[derive(Debug, Default)]
pub struct GeomSummary {
    /// Files written, in `structure_bsps[]` order.
    pub emitted: Vec<EmittedGeom>,
    /// Non-fatal per-BSP notes (missing refs, unreadable lighting, …).
    pub warnings: Vec<String>,
}

/// Extract all structure-BSP geometry from `scenario` into the nested
/// source-tree layout `<out_dir>/<scenario_stem>/structure/`.
pub fn scenario_geometry_to_dir(
    scenario: &TagFile,
    resolver: &dyn TagResolver,
    out_dir: &Path,
    scenario_stem: &str,
) -> Result<GeomSummary, ExtractError> {
    scenario_geometry(scenario, resolver, out_dir, scenario_stem, false)
}

/// Extract all structure-BSP geometry from `scenario`.
///
/// `flat` mirrors the CLI's `--flat`: files land directly under
/// `out_root` as `<scenario_stem>.<bsp_stem>.{ass,…}` instead of the
/// nested `<scenario_stem>/structure/` layout.
pub fn scenario_geometry(
    scenario: &TagFile,
    resolver: &dyn TagResolver,
    out_root: &Path,
    scenario_stem: &str,
    flat: bool,
) -> Result<GeomSummary, ExtractError> {
    let game = Game::of(scenario);
    let is_ce = game == Game::Halo1;
    let is_h2 = game == Game::Halo2;

    let bsps_block = scenario
        .root()
        .field_path("structure bsps")
        .and_then(|f| f.as_block())
        .ok_or_else(|| ExtractError::msg("scenario has no `structure bsps` block"))?;
    if bsps_block.is_empty() {
        return Err(ExtractError::msg(
            "scenario has zero structure_bsps entries — nothing to extract",
        ));
    }

    let mut summary = GeomSummary::default();
    // Output stems already written, without case (NTFS and APFS ignore it):
    // two BSPs in different folders can share a leaf name, and the second
    // would otherwise overwrite the first while both are reported emitted.
    let mut used_stems: std::collections::HashSet<String> = std::collections::HashSet::new();

    for bi in 0..bsps_block.len() {
        let entry = bsps_block.element(bi).unwrap();
        let bsp_ref_path = tag_ref_path(&entry, "structure bsp");
        let lighting_ref_path = tag_ref_path(&entry, "structure lighting_info");

        let Some(bsp_rel) = bsp_ref_path else {
            summary
                .warnings
                .push(format!("structure_bsps[{bi}]: no structure_bsp ref — skipped"));
            continue;
        };

        let bsp_tag = match resolver.resolve(
            &bsp_rel,
            "scenario_structure_bsp",
            u32::from_be_bytes(*b"sbsp"),
        ) {
            Ok(t) => t,
            Err(e) => {
                summary
                    .warnings
                    .push(format!("structure_bsps[{bi}]: read `{bsp_rel}` failed — {e}"));
                continue;
            }
        };

        let leaf = bsp_rel.rsplit('\\').next().unwrap_or("bsp");
        let leaf = super::sanitize_file_stem(leaf).unwrap_or_else(|| format!("bsp_{bi}"));
        let bsp_stem = unique_bsp_stem(leaf, bi, &mut used_stems, &mut summary.warnings);

        // Halo CE: emit render + collision JMS per BSP (no ASS, no stli).
        if is_ce {
            let bsp_root = if flat {
                out_root.to_path_buf()
            } else {
                out_root.join(scenario_stem).join("structure")
            };
            let prefix = if flat {
                format!("{scenario_stem}.{bsp_stem}")
            } else {
                bsp_stem
            };
            match emit_ce_bsp_jms(&bsp_tag, &bsp_root, &prefix, flat) {
                Ok(items) => summary.emitted.extend(items.into_iter().map(|(path, s)| {
                    EmittedGeom {
                        bsp_index: bi,
                        path,
                        summary: s,
                    }
                })),
                Err(e) => summary
                    .warnings
                    .push(format!("structure_bsps[{bi}]: `{bsp_rel}` — {e}")),
            }
            continue;
        }

        // Halo 2 emits ASS v2 with no recoverable structure lights; Halo 3
        // emits v7 and layers in the paired stli's GENERIC_LIGHTs. The
        // version is the game's own (Halo CE, which has none, left above).
        let Some(ass_version) = game.ass_version().map(u32::from) else {
            unreachable!("Halo CE scenarios take the JMS path above");
        };
        // One BSP that cannot be built is a note like an unreadable one, not
        // the end of the export: earlier BSPs are already on disk, and the
        // summary is what reports them.
        let built = if is_h2 {
            AssFile::from_scenario_structure_bsp_h2(&bsp_tag).map_err(|e| format!("build H2 ASS from `{bsp_rel}`: {e}"))
        } else {
            AssFile::from_scenario_structure_bsp_naming(&bsp_tag, resolver.shaders()).map_err(|e| format!("build ASS from `{bsp_rel}`: {e}"))
        };
        let mut ass = match built {
            Ok(ass) => ass,
            Err(e) => {
                summary.warnings.push(format!("structure_bsps[{bi}]: {e}"));
                continue;
            }
        };

        if is_h2 {
            // H2 has no stli; nothing to layer in.
        } else if let Some(lighting_rel) = lighting_ref_path {
            match resolver.resolve(
                &lighting_rel,
                "scenario_structure_lighting_info",
                u32::from_be_bytes(*b"stli"),
            ) {
                Ok(stli) => {
                    if let Err(e) = ass.add_lights_from_stli(&stli) {
                        summary
                            .warnings
                            .push(format!("structure_bsps[{bi}]: lighting layer failed — {e}"));
                    }
                }
                Err(e) => summary.warnings.push(format!(
                    "structure_bsps[{bi}]: lighting tag `{lighting_rel}` unreadable — {e}"
                )),
            }
        } else {
            summary.warnings.push(format!(
                "structure_bsps[{bi}]: no lighting_info ref — emitting without lights"
            ));
        }

        let path = if flat {
            out_root.join(format!("{scenario_stem}.{bsp_stem}.ass"))
        } else {
            out_root
                .join(scenario_stem)
                .join("structure")
                .join(format!("{bsp_stem}.ASS"))
        };
        super::write_file(&path, |writer| Ok(ass.write_version(writer, ass_version)?))?;

        let total_verts: usize = ass.objects.iter().map(|o| o.vertices_len()).sum();
        let total_tris: usize = ass.objects.iter().map(|o| o.triangles_len()).sum();
        let light_count = ass
            .objects
            .iter()
            .filter(|o| matches!(&o.payload, AssObjectPayload::GenericLight(_)))
            .count();
        summary.emitted.push(EmittedGeom {
            bsp_index: bi,
            path,
            summary: format!(
                "{} mats, {} objects ({} lights), {} instances, {} verts, {} tris",
                ass.materials.len(),
                ass.objects.len(),
                light_count,
                ass.instances.len(),
                total_verts,
                total_tris,
            ),
        });
    }

    if summary.emitted.is_empty() {
        return Err(ExtractError::msg(no_geometry_message(&summary.warnings)));
    }
    Ok(summary)
}

/// Emit a Halo CE structure BSP as render + collision JMS. `stem` names
/// the output files; returns `(path, summary)` per file written.
pub fn emit_ce_bsp_jms(
    tag: &TagFile,
    out_root: &Path,
    stem: &str,
    flat: bool,
) -> Result<Vec<(PathBuf, String)>, ExtractError> {
    let version = Game::Halo1.jms_version();
    let mut items = Vec::new();

    // Both are built before either is written, so a collision build that
    // fails leaves no render file on disk that the summary does not list.
    let render = JmsFile::from_scenario_structure_bsp_ce(tag)?;
    let coll = JmsFile::from_scenario_structure_bsp_ce_collision(tag)?;

    let rpath = ce_output_path(out_root, stem, "render", flat, "jms");
    write_jms(&rpath, &render, version)?;
    items.push((rpath, format!("[render: JMS] {}", jms_summary(&render))));

    let cpath = ce_output_path(out_root, stem, "collision", flat, "jms");
    write_jms(&cpath, &coll, version)?;
    items.push((cpath, format!("[collision] {}", jms_summary(&coll))));

    Ok(items)
}

/// One of the files [`render_jms_files`] makes of a render model.
#[derive(Debug)]
pub struct RenderJms {
    /// The permutation the file is named for; `None` for one that labels them
    /// all inside.
    pub permutation: Option<String>,
    pub jms: JmsFile,
}

/// What [`render_jms_files`] makes of a render model.
#[derive(Debug, Default)]
pub struct RenderJmsFiles {
    pub files: Vec<RenderJms>,
    /// What did not carry over.
    pub warnings: Vec<String>,
}

impl RenderJmsFiles {
    fn one(jms: JmsFile, warnings: Vec<String>) -> Self {
        Self { files: vec![RenderJms { permutation: None, jms }], warnings }
    }
}

/// The JMS files that hold a render model at JMS `version`.
///
/// The versions up to 8200 take a permutation from the file's name, so there is
/// a file for each; from 8205 on one file, named for none, labels them all.
/// `tag` may be of either side: what it lacks is made from what it has
/// ([`crate::jms::generation`]).
pub fn render_jms_files(tag: &TagFile, version: u16) -> Result<RenderJmsFiles, ExtractError> {
    let by_file = version <= 8200;
    let game = Game::of(tag);
    let (files, mut warnings) = match game {
        Game::Halo1 => {
            let mut files = Vec::new();
            for name in JmsFile::gbxmodel_permutation_names(tag) {
                let jms = JmsFile::from_gbxmodel_permutation(tag, Some(&name))?;
                files.push(Halo1Permutation { name, jms });
            }
            if !by_file {
                let (jms, warnings) = JmsFile::merge_halo1_permutations(&files);
                return Ok(RenderJmsFiles::one(jms, warnings));
            }
            (files, Vec::new())
        }
        Game::Halo2 | Game::Halo3 => {
            let jms = match game {
                Game::Halo2 => JmsFile::from_h2_render_model(tag)?,
                _ => JmsFile::from_render_model(tag)?,
            };
            if !by_file {
                return Ok(RenderJmsFiles::one(jms, Vec::new()));
            }
            jms.split_for_halo1()
        }
    };
    let nodes = files.first().map_or(0, |file| file.jms.nodes.len());
    if version > 8198 && nodes > 64 {
        warnings.push(format!("{nodes} nodes: Halo CE's MCC tool takes 64"));
    }
    let named = |file: Halo1Permutation| {
        let stem = file.file_name().trim_end_matches(".jms").to_owned();
        RenderJms { permutation: Some(stem), jms: file.jms }
    };
    Ok(RenderJmsFiles { files: files.into_iter().map(named).collect(), warnings })
}

/// The JMS version `tag`'s own tools read: 8198 for a 1999 Speartest tag, else
/// its game's.
pub fn own_jms_version(tag: &TagFile) -> u16 {
    if tag.speartest_name().is_some() { 8198 } else { Game::of(tag).jms_version() }
}

/// An extracted model file's path: nested `<out_root>/<stem>/<kind>/<stem>.<EXT>`
/// (the layout Tool reads a source folder in) or flat
/// `<out_root>/<stem>.<kind>.<ext>`. `kind` is `render`, `collision`,
/// `physics` or `structure`.
pub fn ce_output_path(out_root: &Path, stem: &str, kind: &str, flat: bool, ext: &str) -> PathBuf {
    if flat {
        out_root.join(format!("{stem}.{kind}.{ext}"))
    } else {
        out_root
            .join(stem)
            .join(kind)
            .join(format!("{stem}.{}", ext.to_uppercase()))
    }
}

/// Write `jms` at `path` as JMS `version`, through [`write_file`](super::write_file).
pub fn write_jms(path: &Path, jms: &JmsFile, version: u16) -> Result<(), ExtractError> {
    super::write_file(path, |writer| Ok(jms.write(writer, version)?))
}

/// One line naming what a JMS holds: `12 nodes, 3 mats, 840 verts, ...`,
/// leaving out every empty list.
pub fn jms_summary(jms: &JmsFile) -> String {
    let mut parts = Vec::new();
    if !jms.nodes.is_empty() {
        parts.push(format!("{} nodes", jms.nodes.len()));
    }
    if !jms.materials.is_empty() {
        parts.push(format!("{} mats", jms.materials.len()));
    }
    if !jms.markers.is_empty() {
        parts.push(format!("{} markers", jms.markers.len()));
    }
    if !jms.vertices.is_empty() {
        parts.push(format!("{} verts", jms.vertices.len()));
    }
    if !jms.triangles.is_empty() {
        parts.push(format!("{} tris", jms.triangles.len()));
    }
    if !jms.spheres.is_empty() {
        parts.push(format!("{} spheres", jms.spheres.len()));
    }
    if !jms.boxes.is_empty() {
        parts.push(format!("{} boxes", jms.boxes.len()));
    }
    if !jms.capsules.is_empty() {
        parts.push(format!("{} capsules", jms.capsules.len()));
    }
    if !jms.convex_shapes.is_empty() {
        parts.push(format!("{} convex", jms.convex_shapes.len()));
    }
    if !jms.ragdolls.is_empty() {
        parts.push(format!("{} ragdolls", jms.ragdolls.len()));
    }
    if !jms.hinges.is_empty() {
        parts.push(format!("{} hinges", jms.hinges.len()));
    }
    parts.join(", ")
}

/// Why nothing was emitted: the per-BSP notes are the only record of the
/// causes (a missing reference, an unreadable tag, a build that failed), so
/// they go into the error rather than being dropped with the summary.
fn no_geometry_message(warnings: &[String]) -> String {
    if warnings.is_empty() {
        "no geometry emitted from any structure_bsps entry".to_owned()
    } else {
        format!("no geometry emitted from any structure_bsps entry:\n{}", warnings.join("\n"))
    }
}

/// `leaf` if no earlier BSP of this scenario wrote that stem (compared
/// without case), else `<leaf>_<index>` with a warning naming the clash.
fn unique_bsp_stem(
    leaf: String,
    index: usize,
    used: &mut std::collections::HashSet<String>,
    warnings: &mut Vec<String>,
) -> String {
    if used.insert(leaf.to_lowercase()) {
        return leaf;
    }
    let mut stem = format!("{leaf}_{index}");
    while !used.insert(stem.to_lowercase()) {
        stem.push('_');
    }
    warnings.push(format!(
        "structure_bsps[{index}]: another BSP is also named `{leaf}`; written as `{stem}`"
    ));
    stem
}

#[cfg(test)]
mod stem_tests {
    use super::{no_geometry_message, unique_bsp_stem};

    /// When every BSP fails, the error carries each one's cause.
    #[test]
    fn the_all_failed_error_names_each_bsps_cause() {
        let message = no_geometry_message(&[
            "structure_bsps[0]: read `a` failed — missing".to_owned(),
            "structure_bsps[1]: no lighting_info ref".to_owned(),
        ]);
        assert!(message.contains("structure_bsps[0]: read `a` failed"));
        assert!(message.contains("structure_bsps[1]"));
    }

    /// Two BSPs sharing a leaf name (in any case) get distinct stems, so the
    /// second does not overwrite the first.
    #[test]
    fn bsps_sharing_a_leaf_name_get_distinct_output_stems() {
        let mut used = std::collections::HashSet::new();
        let mut warnings = Vec::new();
        assert_eq!(unique_bsp_stem("level_a".to_owned(), 0, &mut used, &mut warnings), "level_a");
        assert_eq!(unique_bsp_stem("Level_A".to_owned(), 1, &mut used, &mut warnings), "Level_A_1");
        assert_eq!(unique_bsp_stem("level_b".to_owned(), 2, &mut used, &mut warnings), "level_b");
        assert_eq!(warnings.len(), 1);
    }
}
