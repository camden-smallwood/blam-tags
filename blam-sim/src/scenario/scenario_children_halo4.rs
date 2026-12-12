//! Halo 4 child scenarios, appended in pre-order with their indices
//! remapped. No Ares counterpart. Owned by package E-A.
//!
//! `ScenarioLayerTree::LoadAndMerge` (X `0x82CEF7D8`, M `0x1401B2440`) →
//! `MergeChildrenRecursive` (X `0x82CF1520`, M `0x1401B2A90`) →
//! `ScenarioTagMerger::Merge` (X `0x8311D130`, M `0x14056D260`): every
//! `child scenarios[].tag` is loaded recursively with no game-mode or layer
//! filter; the root is merged into a copy, then each child, then that
//! child's children (pre-order, depth-first, in `child scenarios[]` order).
//! Every block is appended except the script blocks and one-element blocks
//! (merged in place, the root's values winning); outside a cache build only
//! the object-type palettes, the character palette and the big-battle
//! creature palette de-duplicate. Block indices are then rewritten through
//! each block's old → new map (`FixupBlockReferencesRecursive` X
//! `0x8311C7B0`); an index into a block the child lacks (a BSP index) has no
//! map entry and stays in the root's space (1-h4 §10.5).
//!
//! Here a child's palette indices resolve inside the child (the same tag a
//! de-duplicated palette maps to), and its name, folder and device-group
//! indices are rebased by the merged counts before it.

use std::collections::HashSet;

use blam_tags::{TagFile, TagStruct};
use blam_tags_definitions::scenario::scenario_definitions::ScenarioChildReferencesBlock;

use crate::scenario::scenario::{MergeLog, MergeSource, PlacementSource, tag_ref};
use crate::tag_files::{TagProvider, decode_block};

/// Each scenario of `root`'s child tree, read, in pre-order (children before
/// grandchildren of later siblings), with the [`PlacementSource`] its
/// placements carry. A child already visited (a cycle, or a child listed
/// twice) is merged once.
pub(crate) fn load_children(p: &mut dyn TagProvider, root: TagStruct<'_>, merges: &mut MergeLog) -> Vec<(std::sync::Arc<TagFile>, PlacementSource)> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    visit(p, root, merges, &mut seen, &mut out);
    out
}

fn visit(
    p: &mut dyn TagProvider,
    parent: TagStruct<'_>,
    merges: &mut MergeLog,
    seen: &mut HashSet<String>,
    out: &mut Vec<(std::sync::Arc<TagFile>, PlacementSource)>,
) {
    let game = p.game();
    let (children, _) = decode_block::<ScenarioChildReferencesBlock>(parent, "child scenarios", game);
    for c in &children {
        let Some(r) = c.tag.as_ref().and_then(tag_ref).or_else(|| c.child_scenario.as_ref().and_then(tag_ref)) else { continue };
        if !seen.insert(r.path.to_ascii_lowercase()) {
            continue;
        }
        match p.read_tag_shared("scenario", &r.path) {
            Ok(tag) => {
                let source = PlacementSource::Merged(merges.sources.len() as u16);
                merges.sources.push(MergeSource { group: "scenario".into(), path: r.path.clone(), blocks: Vec::new() });
                // The child, then its own subtree.
                let mut subtree = Vec::new();
                visit(p, tag.root(), merges, seen, &mut subtree);
                out.push((tag, source));
                out.extend(subtree);
            }
            Err(e) => merges.missing.push(("scenario".into(), r.path, e.to_string())),
        }
    }
}
