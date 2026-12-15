//! `new <group>` — create a fresh tag from a schema JSON.
//!
//! Resolves the schema at `definitions/<game>/<group>.json` (game
//! comes from the global `--game` flag via [`CliContext::game`]) and
//! calls `TagFile::new`. Writes to `./<group>.<group>` in the cwd. No
//! optional streams attached by default — use `add-dependency-list` /
//! `add-import-info` / `add-asset-depot-storage` afterward if you
//! want them.

use std::path::PathBuf;

use anyhow::{anyhow, Context, Result};
use blam_tags::tag_files::tag_files_dx9::ClassicEngine;
use blam_tags::TagFile;

use crate::context::CliContext;

pub fn run(ctx: &CliContext, group: &str, output: Option<&str>) -> Result<()> {
    let game = ctx.require_game("new")?;
    let schema = crate::context::CliContext::definitions_path(game, &format!("{group}.json"));
    if !schema.exists() {
        return Err(anyhow!(
            "schema not found: {} (is the group name right and `definitions/{}/` present?)",
            schema.display(),
            game,
        ));
    }

    let out: PathBuf = output
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("{group}.{group}")));
    if out.exists() {
        return Err(anyhow!("refusing to overwrite existing file: {}", out.display()));
    }

    let tag = match classic_engine_for(game) {
        Some(engine) => TagFile::new_classic(&schema, engine)
            .map_err(|e| anyhow!("failed to build tag from {}: {e}", schema.display()))?,
        None => TagFile::new(&schema)
            .map_err(|e| anyhow!("failed to build tag from {}: {e}", schema.display()))?,
    };
    tag.write(&out)
        .with_context(|| format!("failed to write {}", out.display()))?;

    println!("created {} from {}", out.display(), schema.display());
    Ok(())
}

/// The classic engine whose file a new tag for `game` is written as. The
/// Halo: CE and Halo 2 kits read classic tag files, not the MCC container
/// `TagFile::new` builds, so a tag made for them with that could not be
/// opened by their tools.
fn classic_engine_for(game: &str) -> Option<ClassicEngine> {
    match game {
        "haloce_mcc" => Some(ClassicEngine::HaloCe),
        "halo2_mcc" => Some(ClassicEngine::Halo2V4),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_halo_ce_or_halo_2_tag_is_a_classic_file() {
        assert!(matches!(classic_engine_for("haloce_mcc"), Some(ClassicEngine::HaloCe)));
        assert!(matches!(classic_engine_for("halo2_mcc"), Some(ClassicEngine::Halo2V4)));
        assert!(classic_engine_for("halo3_mcc").is_none());

        let schema = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../definitions/haloce_mcc/biped.json");
        if !schema.exists() {
            eprintln!("skipping: {} not present", schema.display());
            return;
        }
        let tag = TagFile::new_classic(&schema, ClassicEngine::HaloCe).unwrap();
        assert!(matches!(tag.classic_engine(), Some(ClassicEngine::HaloCe)));
    }
}
