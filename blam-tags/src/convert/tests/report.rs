//! Tests of the conversion report: loss tallies and the loss policy.

use super::*;

/// A routed conversion's loss tallies cover every hop, while the tallies of
/// what arrived stay the last hop's own. The counts read off issues cover
/// every hop because the route carries every hop's issues.
#[test]
fn a_routes_loss_counters_include_its_earlier_hops() {
    let mut earlier = TagConversionReport::default();
    earlier.tally_n(Tally::CopiedExact, 10);
    earlier.tally_n(Tally::TransferredResource, 2);
    earlier.tally(Tally::DefaultedTarget);
    earlier.record_truncated("block".to_owned(), String::new(), 3);
    let mut last = TagConversionReport::default();
    last.tally_n(Tally::CopiedExact, 7);
    last.tally_n(Tally::TransferredResource, 2);
    last.absorb_losses(&earlier);
    assert_eq!((last.defaulted_target(), last.truncated()), (1, 3));
    assert_eq!((last.copied_exact(), last.transferred_resources()), (7, 2));
}

/// The loss counts are read off the issues, so a pass that withdraws an issue
/// or forgives it into a warning changes the count by doing so.
#[test]
fn the_loss_counts_follow_the_issues() {
    let mut report = TagConversionReport {
        issues: vec![
            issue(ConversionIssueKind::Unsupported, "a"),
            issue(ConversionIssueKind::Unsupported, "b"),
            issue(ConversionIssueKind::DroppedReference, "c"),
            issue(ConversionIssueKind::Warning, "d"),
        ],
        ..TagConversionReport::default()
    };
    assert_eq!((report.unsupported_source(), report.dropped_references()), (2, 1));
    report.issues[0].kind = ConversionIssueKind::Warning;
    report.issues.retain(|issue| issue.path != "c");
    assert_eq!((report.unsupported_source(), report.dropped_references()), (1, 0));
}

/// The audited-loss refusal can be overruled, and says what it cost.
///
/// The case the user hit: a Halo 3 light loses `percent spherical` going to
/// Reach, which is a real loss and not a reason the tag is worthless. The
/// default still refuses, because an unattended run has nobody to ask; asked
/// to accept, it converts and records exactly what went.
///
/// Self-skips without the kits — a schema-built light has no authored values
/// to lose, so only a real one exercises this.
#[test]
fn an_audited_loss_refuses_by_default_and_converts_when_accepted() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
        kit_tags("BLAM_TEST_HREK", "HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"ligh");
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);

    // A light the default policy actually refuses. Bounded, but wide enough
    // to actually reach one: measured across 400 H3EK lights, 69 are refused
    // and the first sits at index 95 — a scan of 60 found none and skipped,
    // which is the failure mode a bound this arbitrary invites.
    let refused = tags_with_extension(&h3, "light")
        .into_iter()
        .take(200)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("halo3_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            analyze(
                &tag,
                "halo3_mcc",
                "haloreach_mcc",
                &definitions,
                Some(&templates),
                &ConversionOptions::default(),
            )
            .err()
            .map(|error| (path, tag, error))
        });
    let Some((path, source, refusal)) = refused else {
        eprintln!("skipping: no H3EK light in the first 200 is refused for audited loss");
        return;
    };
    // Only the audited-loss refusal depends on the policy; the resource and
    // unreviewed-payload refusals also say "was not written".
    assert!(
        refusal.contains("conversion would lose"),
        "{}: refused for some other reason: {refusal}",
        path.display()
    );

    let draft = analyze(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions { loss: LossPolicy::Accept, ..ConversionOptions::default() },
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    // Allowed through, and the cost is on the record in both forms: a list
    // the caller can show, and prose a reader will see.
    assert!(
        !draft.report.fail_closed_losses.is_empty(),
        "{}: accepted without recording what was lost",
        path.display()
    );
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("audited field(s) lost")),
        "{}: no warning on the report",
        path.display()
    );
    // Prose a reader sees: no run of spaces left by a lost line break.
    assert!(
        draft
            .report
            .issues
            .iter()
            .filter(|issue| issue.message.contains("audited field(s) lost"))
            .all(|issue| !issue.message.contains("  ")),
        "{}: the accepted-loss warning has a run of spaces",
        path.display()
    );
    // And it is a tag, not a husk.
    let bytes = draft.tag.write_to_bytes().unwrap();
    assert_eq!(
        TagFile::read_from_bytes(&bytes).unwrap().header.group_tag,
        group_tag
    );
    eprintln!(
        "{}: accepted losing {:?}",
        path.display(),
        draft.report.fail_closed_losses
    );
}

/// Every value in a tag as `path = value`, in field order. Two tags with
/// the same list hold the same data, whatever layout GUID each build gave
/// them, which is what a byte comparison of two drafts cannot see past.
fn every_value(tag: &TagFile) -> Vec<String> {
    fn walk(value: &TagStruct<'_>, path: &str, out: &mut Vec<String>) {
        for field in value.fields() {
            let here = format!("{path}/{}#{}", field.name(), field.ordinal());
            if let Some(block) = field.as_block() {
                out.push(format!("{here}: {} element(s)", block.len()));
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(&element, &format!("{here}[{index}]"), out);
                    }
                }
            } else if let Some(array) = field.as_array() {
                for index in 0..array.len() {
                    if let Some(element) = array.element(index) {
                        walk(&element, &format!("{here}<{index}>"), out);
                    }
                }
            } else if let Some(nested) = field.as_struct() {
                walk(&nested, &here, out);
            } else {
                out.push(format!("{here} = {:?}", field.value()));
            }
        }
    }
    let mut out = Vec::new();
    walk(&tag.root(), "", &mut out);
    out
}

/// Accepting a loss changes nothing for a conversion that had none.
///
/// A Halo 3 light going to Reach is in the audited, fail-closed scope, so
/// the policy is really consulted; a fresh one has nothing to lose, so
/// both policies convert it, and the two drafts must be the same tag with
/// the same report.
#[test]
fn accepting_loss_does_not_change_a_clean_conversion() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/light.json")).unwrap();
    let draft = |policy| {
        analyze(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            None,
            &ConversionOptions { loss: policy, ..ConversionOptions::default() },
        )
        .unwrap_or_else(|error| panic!("{policy:?} refused a clean light: {error}"))
    };
    let (closed, accepted) = (draft(LossPolicy::FailClosed), draft(LossPolicy::Accept));
    assert!(accepted.report.fail_closed_losses.is_empty(), "Accept invented a loss that was not there");
    assert_eq!(every_value(&closed.tag), every_value(&accepted.tag));
    assert_eq!(format!("{:?}", closed.report.issues), format!("{:?}", accepted.report.issues));
}
