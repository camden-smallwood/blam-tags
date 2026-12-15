//! `block` — structural edits to a tag's block fields.
//!
//! The `count` action is read-only; every other action mutates.
//! Actions are a strongly-typed enum ([`BlockAction`]) so clap rejects
//! misspellings at parse time with a proper help message rather than
//! bubbling them through to a runtime error.
//!
//! Two-pass design: we bounds-check + build a human-readable preview
//! via the *immutable* handle first, then (for non-dry-run) acquire
//! the mutable handle and execute. This keeps `--dry-run` genuinely
//! touch-free and gives the real-run path a clean, already-validated
//! slate to work against.

use std::path::Path;

use anyhow::{Context, Result};
use blam_tags::TagIndexError::OutOfRange;
use blam_tags::tag_files::tag_group_editing::block_references::{BlockElementRemap, Remapped};
use clap::ValueEnum;

use crate::context::CliContext;

/// One operation supported by the `block` subcommand. Clap parses
/// the kebab-case form (`count`, `add`, `insert`, …) into this enum;
/// the variant determines how many `[INDEX]` positionals are
/// required.
#[derive(ValueEnum, Clone, Copy, Debug)]
pub enum BlockAction {
    /// Print element count.
    Count,
    /// Append a default-initialized element.
    Add,
    /// Insert a default element at `[INDEX]`.
    Insert,
    /// Copy element `[INDEX]` to position `[INDEX] + 1`.
    Duplicate,
    /// Remove element at `[INDEX]`.
    Delete,
    /// Drop every element.
    Clear,
    /// Exchange elements at `[INDEX]` and `[INDEX2]`.
    Swap,
    /// Relocate element from `[INDEX]` to `[INDEX2]`.
    Move,
}

/// What `block` was asked to do: the block at `path`, the action, the
/// element indices it names, and how to write and report the result.
#[derive(Clone, Copy)]
pub struct BlockRequest<'a> {
    pub path: &'a str,
    pub action: BlockAction,
    pub index: Option<usize>,
    pub index2: Option<usize>,
    pub output: Option<&'a str>,
    pub dry_run: bool,
    pub json_output: bool,
}

/// An index an action doesn't use is refused rather than ignored: `add 2`
/// would otherwise append at the end, and `clear 3` clear everything.
fn refuse_unused_indices(action: BlockAction, index: Option<usize>, index2: Option<usize>) -> Result<()> {
    let takes = match action {
        BlockAction::Count | BlockAction::Add | BlockAction::Clear => 0,
        BlockAction::Insert | BlockAction::Duplicate | BlockAction::Delete => 1,
        BlockAction::Swap | BlockAction::Move => 2,
    };
    let given = usize::from(index.is_some()) + usize::from(index2.is_some());
    if given > takes {
        let hint = if matches!(action, BlockAction::Add) { " (did you mean `insert`?)" } else { "" };
        anyhow::bail!("`{action:?}` takes {takes} index argument(s), got {given}{hint}");
    }
    Ok(())
}

pub fn run(ctx: &mut CliContext, request: BlockRequest<'_>) -> Result<()> {
    let BlockRequest { path, action, index, index2, output, dry_run, json_output } = request;
    refuse_unused_indices(action, index, index2)?;
    let resolved = ctx.resolve_path(path);

    // Validate + compute the preview message via the immutable
    // handle. This also bounds-checks indices before any mutation.
    let (preview, len) = {
        let loaded = ctx.loaded("block")?;
        let block = loaded
            .tag
            .root()
            .field_path(&resolved)
            .with_context(|| format!("field '{}' not found", resolved))?
            .as_block()
            .with_context(|| format!("field '{}' is not a block", resolved))?;
        let len = block.len();
        // The schema's element cap (0 for none). The engine grows a block
        // without checking it, so the shell does, as Baboon's editor does:
        // a tag over its block limit is one the tools reject.
        let max_count = block.definition().max_count() as usize;
        let refuse_growth = || -> Result<()> {
            if !can_grow(len, max_count) {
                anyhow::bail!("{resolved} already holds its maximum of {max_count} elements");
            }
            Ok(())
        };

        match action {
            BlockAction::Count => {
                if json_output {
                    println!("{}", serde_json::json!({ "path": &resolved, "count": len }));
                } else {
                    println!("{len}");
                }
                return Ok(());
            }
            BlockAction::Add => {
                refuse_growth()?;
                (format!("add element at [{len}] to {resolved}"), len)
            }
            BlockAction::Insert => {
                refuse_growth()?;
                let idx = index.context("insert requires an index argument")?;
                if idx > len {
                    anyhow::bail!("index {} out of range (block has {} elements)", idx, len);
                }
                (format!("insert element at {resolved}[{idx}]"), len)
            }
            BlockAction::Duplicate => {
                refuse_growth()?;
                let idx = index.context("duplicate requires an index argument")?;
                if idx >= len {
                    anyhow::bail!("index {} out of range (block has {} elements)", idx, len);
                }
                (format!("duplicate {resolved}[{idx}] -> [{}]", idx + 1), len)
            }
            BlockAction::Delete => {
                let idx = index.context("delete requires an index argument")?;
                if idx >= len {
                    anyhow::bail!("index {} out of range (block has {} elements)", idx, len);
                }
                (format!("delete {resolved}[{idx}]"), len)
            }
            BlockAction::Clear => (format!("clear {resolved} ({len} elements)"), len),
            BlockAction::Swap => {
                let i = index.context("swap requires two index arguments")?;
                let j = index2.context("swap requires two index arguments")?;
                if i >= len {
                    anyhow::bail!("index {} out of range (block has {} elements)", i, len);
                }
                if j >= len {
                    anyhow::bail!("index {} out of range (block has {} elements)", j, len);
                }
                (format!("swap {resolved}[{i}] <-> [{j}]"), len)
            }
            BlockAction::Move => {
                let from = index.context("move requires from and to indices")?;
                let to = index2.context("move requires from and to indices")?;
                if from >= len {
                    anyhow::bail!("index {} out of range (block has {} elements)", from, len);
                }
                if to >= len {
                    anyhow::bail!("index {} out of range (block has {} elements)", to, len);
                }
                (format!("move {resolved}[{from}] -> [{to}]"), len)
            }
        }
    };

    if dry_run {
        println!("(dry run) would {preview}");
        return Ok(());
    }

    // Real path: re-resolve mutably and execute. Bounds-checks in the
    // immutable pass above mean these `.map_err` arms are defensive
    // (would fire if the tag mutated between passes — impossible here
    // since we hold the single context).
    let loaded = ctx.loaded_mut("block")?;

    let out_of_range = |OutOfRange { index, len }| {
        anyhow::anyhow!("index {} out of range (block has {} elements)", index, len)
    };

    {
        let mut root = loaded.tag.root_mut();
        let mut field = root
            .field_path_mut(&resolved)
            .with_context(|| format!("field '{}' not found", resolved))?;
        let mut block = field
            .as_block_mut()
            .with_context(|| format!("'{}' is not a block", resolved))?;

        match action {
            BlockAction::Count => unreachable!("returned early above"),
            BlockAction::Add => { block.add_element(); }
            BlockAction::Insert => { block.insert_element(index.unwrap()).map_err(out_of_range)?; }
            BlockAction::Duplicate => { block.duplicate_element(index.unwrap()).map_err(out_of_range)?; }
            BlockAction::Delete => { block.delete_element(index.unwrap()).map_err(out_of_range)?; }
            BlockAction::Clear => { block.clear(); }
            BlockAction::Swap => { block.swap_elements(index.unwrap(), index2.unwrap()).map_err(out_of_range)?; }
            BlockAction::Move => { block.move_element(index.unwrap(), index2.unwrap()).map_err(out_of_range)?; }
        }
    }
    // The element operations only move element data: block indices and
    // block flags that name this block's elements (elsewhere in the tag, or
    // inside the moved elements) still hold their old numbers. Rewrite them
    // as the editor does, or they name another element, or none. Without a
    // game's definitions only each field's declared target is known.
    let remap = element_remap(action, index, index2, len);
    let rewritten = match &remap {
        Some(remap) => blam_tags::tag_files::tag_group_editing::block_references::remap_block_index_references(
            &mut loaded.tag,
            &resolved,
            remap,
            &blam_tags::tag_files::tag_group_editing::block_index_targets::IndexTargets::default(),
        )
        .map_err(|error| anyhow::anyhow!("could not update block references: {error}"))?,
        None => 0,
    };
    let commit = loaded.persist(output.map(Path::new))?;
    println!("{preview}");
    if rewritten > 0 {
        println!("updated {rewritten} block reference(s) to match");
    }
    crate::context::report_saved_to(commit);
    // The REPL's nav may sit inside an element that just moved or went.
    if let Some(remap) = &remap
        && let Some(note) = follow_nav(&mut ctx.nav, &resolved, remap)
    {
        println!("{note}");
    }

    Ok(())
}

/// Keep a nav path that runs through an element of the block at
/// `block_path` on that element after it moved, or cut it back to the block
/// when the element is gone. Returns a note when the nav changed.
fn follow_nav(nav: &mut Vec<String>, block_path: &str, remap: &BlockElementRemap) -> Option<String> {
    for at in 0..nav.len() {
        let Some((name, index)) = nav[at]
            .strip_suffix(']')
            .and_then(|segment| segment.rsplit_once('['))
            .and_then(|(name, index)| Some((name.to_owned(), index.parse::<i64>().ok()?)))
        else {
            continue;
        };
        let mut here = nav[..at].to_vec();
        here.push(name.clone());
        if here.join("/") != block_path {
            continue;
        }
        return match remap.map(index) {
            Remapped::To(new) if new as i64 == index => None,
            Remapped::To(new) => {
                nav[at] = format!("{name}[{new}]");
                Some(format!("nav follows the element to /{}", nav.join("/")))
            }
            _ => {
                nav.truncate(at);
                Some(format!("the element nav was in is gone; nav is now /{}", nav.join("/")))
            }
        };
    }
    None
}

/// How `action` moves the elements of a block of `len`, for repairing the
/// fields that index it; `None` when no old element moves (an append).
fn element_remap(
    action: BlockAction,
    index: Option<usize>,
    index2: Option<usize>,
    len: usize,
) -> Option<blam_tags::tag_files::tag_group_editing::block_references::BlockElementRemap> {
    use blam_tags::tag_files::tag_group_editing::block_references::BlockElementRemap as Remap;
    Some(match action {
        BlockAction::Count | BlockAction::Add => return None,
        BlockAction::Insert => {
            let at = index?;
            Remap::inserted(len, at, 1).excluding_new_elements(at..at + 1)
        }
        BlockAction::Duplicate => Remap::inserted(len, index? + 1, 1),
        BlockAction::Delete => Remap::deleted(len, index?),
        BlockAction::Clear => Remap::removed_all(len),
        BlockAction::Swap => Remap::swapped(len, index?, index2?),
        BlockAction::Move => Remap::moved(len, index?, index2?),
    })
}

/// Whether a block of `len` elements may take one more under a schema cap of
/// `max_count`, where 0 means no cap.
fn can_grow(len: usize, max_count: usize) -> bool {
    max_count == 0 || len < max_count
}

#[cfg(test)]
mod tests {
    use super::{BlockAction, Remapped, can_grow, element_remap, refuse_unused_indices};

    #[test]
    fn nav_follows_an_element_that_moved_and_stops_at_one_that_went() {
        use blam_tags::tag_files::tag_group_editing::block_references::BlockElementRemap as Remap;
        let mut nav = vec!["materials[2]".to_owned(), "name".to_owned()];
        assert!(super::follow_nav(&mut nav, "materials", &Remap::deleted(4, 1)).is_some());
        assert_eq!(nav, ["materials[1]", "name"]);
        let mut nav = vec!["materials[1]".to_owned()];
        assert!(super::follow_nav(&mut nav, "materials", &Remap::deleted(4, 1)).is_some());
        assert!(nav.is_empty());
        let mut nav = vec!["materials[0]".to_owned()];
        assert!(super::follow_nav(&mut nav, "materials", &Remap::deleted(4, 1)).is_none());
    }

    #[test]
    fn an_index_an_action_does_not_use_is_refused() {
        assert!(refuse_unused_indices(BlockAction::Add, Some(2), None).is_err());
        assert!(refuse_unused_indices(BlockAction::Clear, Some(3), None).is_err());
        assert!(refuse_unused_indices(BlockAction::Delete, Some(1), Some(2)).is_err());
        assert!(refuse_unused_indices(BlockAction::Delete, Some(1), None).is_ok());
        assert!(refuse_unused_indices(BlockAction::Swap, Some(0), Some(1)).is_ok());
    }

    /// A delete moves the elements after it down one, so an index that named
    /// element 1 must come to name element 0.
    #[test]
    fn the_shell_remaps_indices_the_way_its_action_moved_the_elements() {
        let remap = element_remap(BlockAction::Delete, Some(0), None, 2).unwrap();
        assert_eq!(remap.map(1), Remapped::To(0));
        assert_eq!(remap.map(0), Remapped::Removed);
        let remap = element_remap(BlockAction::Move, Some(0), Some(2), 3).unwrap();
        assert_eq!(remap.map(0), Remapped::To(2));
        assert!(element_remap(BlockAction::Add, None, None, 3).is_none());
    }

    #[test]
    fn a_block_at_its_schema_maximum_cannot_grow() {
        assert!(!can_grow(1, 1));
        assert!(can_grow(0, 1));
        assert!(can_grow(500, 0), "0 means no cap");
    }
}
