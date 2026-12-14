//! Halo CE MCC child scenarios, appended to the parent's blocks. No Ares
//! counterpart. Owned by package E-A.
//!
//! `scenario_merge_child_scenarios` (CE MCC `0x8733D0`, from
//! `scenario_postprocess` `0x872E60`): for each `child scenarios[i]` in
//! order, every block of the child's root is appended to the parent's, with
//! block indices rebased by the parent's count, except nine blocks
//! (`player starting locations`, `child scenarios`, `structure bsps`,
//! `skies`, `detail object collection palette`, `scripts`, `globals`,
//! `references`, `source files`). It is not recursive. The merge runs when
//! not in the editor, and Sapien never runs it: its scenario postprocess (CE
//! MCC Sapien `0x53F2B0`) fills object names, AI conversations and BSP switch
//! volumes with no merge call. So `scenario_load` leaves Halo CE's children
//! out (Sapien's level); this merge is kept for the game's level.

use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::scenario::scenario_definitions::ScenarioChildReferencesBlock;

use crate::scenario::scenario::{MergeLog, MergeSource, PlacementSource, tag_ref};
use crate::tag_files::{TagProvider, decode_block};

/// Each child scenario of `root`, read, in merge order, with the
/// [`PlacementSource`] its placements carry. Children that cannot be read are
/// logged in `merges.missing`.
pub(crate) fn load_children(p: &mut dyn TagProvider, root: TagStruct<'_>, merges: &mut MergeLog) -> Vec<(std::sync::Arc<TagFile>, PlacementSource)> {
    let game = p.game();
    let (children, _) = decode_block::<ScenarioChildReferencesBlock>(root, "child scenarios", game);
    let mut out = Vec::new();
    for c in &children {
        let Some(r) = c.child_scenario.as_ref().and_then(tag_ref).or_else(|| c.tag.as_ref().and_then(tag_ref)) else { continue };
        match p.read_tag_shared("scenario", &r.path) {
            Ok(tag) => {
                let source = PlacementSource::Merged(merges.sources.len() as u16);
                merges.sources.push(MergeSource { group: "scenario".into(), path: r.path.clone(), blocks: Vec::new() });
                out.push((tag, source));
            }
            Err(e) => merges.missing.push(("scenario".into(), r.path, e.to_string())),
        }
    }
    out
}
