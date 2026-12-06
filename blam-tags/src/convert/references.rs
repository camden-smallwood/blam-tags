//! Reference fidelity: every source reference arrives in the target, or the report says why not.

use super::*;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct ReferenceValue {
    pub field_path: String,
    pub group_tag: u32,
    pub tag_path: String,
}

pub fn collect_reference_values(
    structure: TagStruct<'_>,
    parent_path: &str,
    values: &mut Vec<ReferenceValue>,
) {
    for field in structure.fields() {
        // Only a reference or a container can hold one. Checking first skips
        // building a key and a path for every other field — and decoding it,
        // which copies a data field's whole payload.
        if !matches!(
            field.field_type(),
            TagFieldType::TagReference | TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array
        ) {
            continue;
        }
        let key = clean_field_key(field.name());
        let field_path = join_path(
            parent_path,
            if key.is_empty() {
                field.type_name()
            } else {
                &key
            },
        );
        if let Some(TagFieldData::TagReference(reference)) = field.value()
            && let Some((group_tag, path)) = reference.group_tag_and_name
            && !path.is_empty()
            && !path.eq_ignore_ascii_case("none")
        {
            values.push(ReferenceValue {
                field_path,
                group_tag,
                tag_path: path,
            });
            continue;
        }
        if let Some(nested) = field.as_struct() {
            collect_reference_values(nested, &field_path, values);
        } else if let Some(block) = field.as_block() {
            for (index, element) in block.iter().enumerate() {
                collect_reference_values(element, &format!("{field_path}[{index}]"), values);
            }
        } else if let Some(array) = field.as_array() {
            for (index, element) in array.iter().enumerate() {
                collect_reference_values(element, &format!("{field_path}[{index}]"), values);
            }
        }
    }
}

/// One side of a conversion as the reference check reads it: the tag, its game, and
/// that game's tag groups.
#[derive(Clone, Copy)]
pub(super) struct ReferenceSide<'a> {
    pub(super) tag: &'a TagFile,
    pub(super) game: &'a str,
    pub(super) groups: &'a GameTagIndex,
}

pub(super) fn validate_reference_fidelity(
    source: ReferenceSide<'_>,
    target: ReferenceSide<'_>,
    group_name: &str,
    mapping_catalog: &ConversionMappingCatalog,
    merged: &[String],
    report: &mut TagConversionReport,
) -> Result<(), String> {
    let ReferenceSide { tag: source, game: source_game, groups: source_groups } = source;
    let ReferenceSide { tag: target, game: target_game, groups: target_groups } = target;
    let mut source_values = Vec::new();
    collect_reference_values(source.root(), "", &mut source_values);
    // In the order the source walk found them, deduplicated: iterating a hash
    // set here put the warnings below in a different order on every run.
    let mut expected = Vec::<(u32, String, String)>::new();
    let mut seen = HashSet::<(u32, String, String)>::new();
    for reference in source_values {
        // Folded by a reshape into another field naming the same tag, which
        // is counted in its place; see `ConversionContext::references_merged`.
        if merged.contains(&reference.field_path) {
            continue;
        }
        if let Some(reason) = mapping_catalog.reference_drop_reason(
            group_name,
            source_game,
            target_game,
            &reference.field_path,
        ) {
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::Warning,
                path: reference.field_path,
                message: format!(
                    "Target schema has no safe slot for reference {}: {reason}",
                    reference.tag_path
                ),
            });
            continue;
        }
        // The source profile's `_meta.json` does not name this group, so there is
        // nothing to look the target up by. Nothing correct can be done with it,
        // and refusing the whole tag over one unnameable reference is worse than
        // reporting it — the same reasoning as a target that has no such class.
        let Some(source_group_name) = source_groups.by_tag.get(&reference.group_tag) else {
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::DroppedReference,
                path: reference.field_path.clone(),
                message: format!(
                    "{source_game} does not name group {}, so the reference to {} was left empty — reconnect it by hand",
                    format_group_tag(reference.group_tag),
                    reference.tag_path,
                ),
            });
            continue;
        };
        let Some((target_group, _)) = resolve_target_group(
            source_group_name,
            target_groups,
            mapping_catalog,
            source_game,
            target_game,
        ) else {
            // The target game has no such tag class at all. No correct
            // implementation could preserve this reference, so refusing the
            // whole tag over it says nothing about the conversion's quality —
            // it just makes the tag unconvertible.
            //
            // Halo Reach's `model` points at a `render_model`; Campaign Evolved
            // replaced Halo's render geometry with Unreal skeletal meshes and
            // defines no such group. Every Reach model refuses on that, and
            // will keep refusing however good the field matching gets.
            //
            // So report it, precisely enough to act on: the field to fill in
            // and the tag path that used to be there.
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::DroppedReference,
                path: reference.field_path,
                message: format!(
                    "{target_game} has no {source_group_name} group, so this reference to {} \
                     was left empty — reconnect it by hand if the target needs one",
                    reference.tag_path,
                ),
            });
            continue;
        };
        let entry = (target_group, reference.tag_path, reference.field_path);
        if seen.insert(entry.clone()) {
            expected.push(entry);
        }
    }

    let mut actual_values = Vec::new();
    collect_reference_values(target.root(), "", &mut actual_values);
    // How many times the target names each tag: a multiset, not a set. As a
    // set, a reference lost at `foo/sound` counted as arrived whenever
    // `bar/sound` named the same tag, which shared sounds, effects and damage
    // responses do all the time.
    let mut actual = HashMap::<(u32, String), usize>::new();
    for value in actual_values {
        *actual.entry((value.group_tag, value.tag_path)).or_default() += 1;
    }
    // The expected references grouped by the tag they name, in the order the
    // source walk first named each.
    let mut keys = Vec::<(u32, String)>::new();
    let mut by_key = HashMap::<(u32, String), Vec<String>>::new();
    for (group, tag_path, field_path) in expected {
        let key = (group, tag_path);
        by_key
            .entry(key.clone())
            .or_insert_with(|| {
                keys.push(key);
                Vec::new()
            })
            .push(field_path);
    }

    // A reference that did not arrive is one of two very different things, and
    // this check is only worth having if it can tell them apart.
    //
    // If the conversion already reported a problem at that field, the target
    // simply has no home for it -- Campaign Evolved's biped declares no
    // fireteam name, Reach's does. That is a fact about the games, and the
    // author reconnects what they need.
    //
    // If nothing was reported, the field matched and the value vanished
    // anyway. That is a bug in field matching, and it is what this check
    // exists to catch, so it stays fatal.
    //
    // Every issue's path is parsed once, not once per missing reference: a
    // scenario carries thousands of both. The list grows with each warning
    // pushed below, as `report.issues` does, so it answers what a scan of the
    // issues would.
    //
    // Element indices are kept: an issue at `attachments[0]/type` says nothing
    // about a loss at `attachments[5]/type`.
    let mut issue_paths: Vec<crate::TagFieldPath> = report
        .issues
        .iter()
        .map(|issue| reference_issue_path(&issue.path))
        .collect();
    //
    // A tag the source names at n fields and the target at fewer is short by
    // the difference. Which of the n fields lost it the target cannot say, so
    // the shortfall is laid first on the fields an issue explains (each gets
    // its dropped-reference line), and whatever is left over is the
    // unexplained loss.
    let mut unexplained = Vec::new();
    for (group, tag_path) in keys {
        let field_paths = by_key.remove(&(group, tag_path.clone())).unwrap_or_default();
        let arrived = actual.get(&(group, tag_path.clone())).copied().unwrap_or(0);
        let mut shortfall = field_paths.len().saturating_sub(arrived);
        if shortfall == 0 {
            continue;
        }
        let mut not_explained = Vec::new();
        for field_path in field_paths {
            let reference_path = reference_issue_path(&field_path);
            let explained = issue_paths.iter().any(|issue_path| issue_explains(issue_path, &reference_path));
            if !explained {
                not_explained.push(field_path);
                continue;
            }
            if shortfall == 0 {
                continue;
            }
            shortfall -= 1;
            issue_paths.push(reference_path);
            report.issues.push(ConversionIssue {
                kind: ConversionIssueKind::DroppedReference,
                path: field_path,
                message: format!(
                    "Reference to {}:{tag_path} was left empty — reconnect it by hand if the target needs one",
                    format_group_tag(group),
                ),
            });
        }
        if shortfall > 0 {
            // Short by more than the issues explain: the unexplained fields are
            // where the loss is, though not which of them when only some are.
            unexplained.push(format!(
                "{}:{tag_path} (at {}{})",
                format_group_tag(group),
                not_explained.join(", "),
                if shortfall < not_explained.len() {
                    format!("; {shortfall} of these {} did not arrive", not_explained.len())
                } else {
                    String::new()
                },
            ));
        }
    }

    if unexplained.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Conversion would lose {} tag reference(s) the target does have a field for, which means field matching went wrong rather than the games differing: {}",
            unexplained.len(),
            unexplained.join(", ")
        ))
    }
}

/// A report path parsed for the reference check, lowercased as
/// [`clean_field_key`] would but with its element indices kept.
pub(super) fn reference_issue_path(path: &str) -> crate::TagFieldPath {
    crate::TagFieldPath::parse(&path.to_ascii_lowercase())
}

/// Whether an issue at `issue` covers a lost reference at `reference`: an
/// ancestor (or the same field) in the same elements. A segment with no index
/// on either side stands for every element.
pub(super) fn issue_explains(issue: &crate::TagFieldPath, reference: &crate::TagFieldPath) -> bool {
    issue.is_ancestor_of(reference)
        && issue
            .segments
            .iter()
            .zip(&reference.segments)
            .all(|(a, b)| a.index.is_none() || b.index.is_none() || a.index == b.index)
}
