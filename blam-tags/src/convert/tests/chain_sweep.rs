use super::profile_kit_tags;
use crate::convert::*;

/// Source profile, target profile. Each kit is found by its profile's one
/// variable ([`super::profile_kit_tags`]): spelling them here once had ODST's
/// and H2A's legs read `BLAM_TEST_H3ODSTEK` and `BLAM_TEST_H2AMPEK`, which
/// nothing else sets, so both legs were skipped on every run.
pub const CHAIN: &[(&str, &str)] = &[
    ("haloce_mcc", "halo2_mcc"),
    ("halo2_mcc", "halo3_mcc"),
    ("halo3_mcc", "halo3odst_mcc"),
    ("halo3_mcc", "haloreach_mcc"),
    ("haloreach_mcc", "halo4_mcc"),
    ("halo4_mcc", "halo2amp_mcc"),
];

/// Every group the source profile defines, sorted so a run is repeatable.
///
/// Deliberately not a hand-picked list: checking that one tag of *each* type
/// carries its data is the whole point, and a shortlist hides the groups
/// nobody thought to name.
fn source_groups(index: &GameTagIndex) -> Vec<String> {
    let mut names: Vec<String> = index.by_name.keys().cloned().collect();
    names.sort();
    names
}

/// One walk of a kit, bucketed by extension — rescanning per group turned a
/// measurement into a nine-minute one.
pub fn first_tag_by_extension(root: &Path) -> HashMap<String, PathBuf> {
    let mut out: HashMap<String, PathBuf> = HashMap::new();
    for path in walk_files(root) {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else { continue };
        let ext = ext.to_ascii_lowercase();
        if super::is_generated_output(&path) {
            continue;
        }
        out.entry(ext)
            .and_modify(|best| {
                if stock_rank(root, &path) < stock_rank(root, best) {
                    *best = path.clone();
                }
            })
            .or_insert(path);
    }
    out
}

/// Sort key that prefers stock game content over editor scratch.
///
/// The picker used to take whatever sorted first, which in H2EK means
/// `digsite/...` — recovered work-in-progress rather than shipped content, and
/// a poor thing to judge a conversion by. Rank `objects/` first (the object
/// tags anyone would test), then `levels/`, then the rest, and push anything
/// that looks like scratch to the back. Ties break alphabetically so a run is
/// still repeatable.
///
/// Ranked on the path inside the kit, and on whole folder names: the kit's
/// own location (`~/test-kits/HREK`) must not mark every tag scratch, nor a
/// `template` folder pass for `temp`.
fn stock_rank(root: &Path, path: &Path) -> (u8, String) {
    let relative = path.strip_prefix(root).unwrap_or(path);
    let text = relative.to_string_lossy().to_ascii_lowercase();
    let names: Vec<String> = relative
        .components()
        .map(|component| component.as_os_str().to_string_lossy().to_ascii_lowercase())
        .collect();
    let folders = &names[..names.len().saturating_sub(1)];
    let scratch = ["digsite", "temp", "scratch", "_old", "unused"]
        .iter()
        .any(|needle| folders.iter().any(|folder| folder == needle))
        || names.iter().any(|name| name.starts_with("test"))
        || folders.iter().any(|folder| folder.ends_with("test"));
    let tier = if scratch {
        3
    } else if folders.iter().any(|folder| folder == "objects") {
        0
    } else if folders.iter().any(|folder| folder == "levels") {
        1
    } else {
        2
    };
    (tier, text)
}

/// A game's file extensions, lowercased, to its group tags: the game's
/// own group names, as `NativeTemplateIndex::build` keys them. Not the
/// merged cross-game table, which files Halo CE's `coll` under Halo 3's
/// `collision_model` where CE's extension is `model_collision_geometry`.
pub fn extension_to_group_tag(index: &GameTagIndex) -> HashMap<String, u32> {
    index.by_tag.iter().map(|(tag, name)| (name.to_ascii_lowercase(), *tag)).collect()
}

/// Halo CE's collision group is keyed by CE's own extension.
#[test]
fn a_games_extensions_are_its_own_group_names() {
    let index = GameTagIndex::load(&locate_definitions_root(), "haloce_mcc").expect("Halo CE tag index");
    let by_ext = extension_to_group_tag(&index);
    let coll = u32::from_be_bytes(*b"coll");
    assert_eq!(by_ext.get("model_collision_geometry"), Some(&coll));
    assert_eq!(by_ext.get("collision_model"), None);
}

/// Only the documented opt-in permits writing to an installed kit. CI
/// can export a variable with an empty value or `0` to disable a tool.
fn kit_writes_enabled(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

#[test]
fn installed_kit_writes_require_an_explicit_one() {
    assert!(!kit_writes_enabled(None));
    for value in ["", "0", "false", "true", "01", "1 "] {
        assert!(!kit_writes_enabled(Some(value.as_ref())), "{value:?}");
    }
    assert!(kit_writes_enabled(Some("1".as_ref())));
}

/// Convert one tag per group per pair and write it into the target kit, so
/// the result can be opened in that kit's own tools.
///
/// Everything lands under `<kit>/tags/baboon_converted/<source profile>/`, one
/// folder to inspect and one folder to delete. Nothing existing is
/// overwritten. Uses the same save path as the UI —
/// `prepare_conversion_outputs` then `write_atomic_from_bytes` — so companions are named,
/// their references resolved, dependency lists rebuilt, and every tag
/// round-trip verified before a byte is written.
///
/// `#[ignore]`d on purpose: this writes into an installed editing kit and
/// must never happen as a side effect of `cargo test`. `#[ignore]` alone did
/// not keep it from happening: a sweep run with `--include-ignored` ran it and
/// left 376 converted tags in four kits, which the suites that read those kits
/// then took for kit content. So it also asks for `BLAM_TEST_WRITE_INTO_KITS`.
#[test]
#[ignore = "writes converted tags into the installed editing kits; also set BLAM_TEST_WRITE_INTO_KITS=1"]
fn write_converted_samples_into_kits() {
    if !kit_writes_enabled(std::env::var_os("BLAM_TEST_WRITE_INTO_KITS").as_deref()) {
        eprintln!("skipped: set BLAM_TEST_WRITE_INTO_KITS=1 to write converted tags into the kits");
        return;
    }
    let definitions = locate_definitions_root();
    let mut written = 0usize;
    let mut failed = 0usize;
    // `BLAM_TEST_ONLY_PAIR=haloce_mcc` narrows the sweep to legs whose source
    // profile matches, so one leg can be re-run without paying for all six.
    let only_pair = std::env::var("BLAM_TEST_ONLY_PAIR").ok();
    for (source_game, target_game) in CHAIN {
        if only_pair.as_deref().is_some_and(|want| want != *source_game) {
            continue;
        }
        let (Some(source_tags), Some(target_tags)) = (
            profile_kit_tags(source_game),
            profile_kit_tags(target_game),
        ) else {
            eprintln!("== {source_game} -> {target_game}: kit missing, skipped");
            continue;
        };
        let source_index = GameTagIndex::load(&definitions, source_game).unwrap();
        let target_index = GameTagIndex::load(&definitions, target_game).unwrap();
        let by_ext = extension_to_group_tag(&source_index);
        let found = first_tag_by_extension(&source_tags);
        // Built once. `analyze_conversion` rebuilds this on every call,
        // which means walking the whole target kit per group.
        let templates = NativeTemplateIndex::build(&target_tags, &target_index);
        let dependency_schema = definitions.join(target_game).join("tag_dependency_list.json");
        let out_dir = target_tags.join(blam_tags_core::test_kits::CONVERTED_OUTPUT_FOLDER).join(source_game);
        eprintln!("== {source_game} -> {target_game}  ->  {}", out_dir.display());
        for group in source_groups(&source_index) {
            let lower = group.clone();
            if !source_index.by_name.contains_key(&lower)
                || !target_index.by_name.contains_key(&lower)
            {
                continue;
            }
            let (Some(&group_tag), Some(path)) = (by_ext.get(&lower), found.get(&lower)) else {
                continue;
            };
            let read = std::panic::catch_unwind(|| {
                read_tag_for_conversion(
                    path,
                    Some(source_game),
                    Some(definitions.as_path()),
                    group_tag,
                )
            });
            let Ok(Ok(source)) = read else {
                eprintln!("   {group:34} source unreadable");
                failed += 1;
                continue;
            };
            let analyzed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                analyze(
                    &source,
                    source_game,
                    target_game,
                    &definitions,
                    Some(&templates),
                    &ConversionOptions::default(),
                )
            }));
            let mut draft = match analyzed {
                Ok(Ok(draft)) => draft,
                Ok(Err(error)) => {
                    // Printed in full on purpose. The reason *is* the finding
                    // this sweep exists to produce; truncating it here made the
                    // per-group breakdown unrecoverable from the log.
                    eprintln!("   {group:34} refused: {error}");
                    failed += 1;
                    continue;
                }
                Err(_) => {
                    eprintln!("   {group:34} PANICKED");
                    failed += 1;
                    continue;
                }
            };
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or(&lower);
            let output =
                out_dir.join(format!("{stem}.{}", draft.target_extension));
            if output.exists() {
                eprintln!("   {group:34} already present, left alone");
                continue;
            }
            let saved = (|| -> Result<usize, String> {
                let prepared = prepare_conversion_outputs(
                    &mut draft,
                    &output,
                    &target_tags,
                    &dependency_schema,
                )?;
                for path in prepared.companions.iter().map(|(path, _)| path).chain(std::iter::once(&output)) {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent).map_err(|error| {
                            format!("Could not create {}: {error}", parent.display())
                        })?;
                    }
                }
                for (companion, (path, bytes)) in draft.companion_tags.iter().zip(&prepared.companions) {
                    companion.tag.write_atomic_from_bytes(path, bytes).map_err(|error| {
                        format!("Could not save {}: {error}", path.display())
                    })?;
                }
                draft.tag.write_atomic_from_bytes(&output, &prepared.main_bytes).map_err(|error| {
                    format!("Could not save {}: {error}", output.display())
                })?;
                Ok(prepared.companions.len())
            })();
            match saved {
                Ok(companions) => {
                    written += 1;
                    let extra = if companions == 0 {
                        String::new()
                    } else {
                        format!(" (+{companions} companion)")
                    };
                    eprintln!("   {group:34} wrote {}{extra}", output.display());
                }
                Err(error) => {
                    failed += 1;
                    eprintln!("   {group:34} SAVE FAILED {error}");
                }
            }
        }
    }
    eprintln!("
{written} tag(s) written, {failed} not converted");
    assert!(written > 0, "nothing was written; are the kits installed?");
}

/// Follow one tag all the way along the chain, feeding each conversion's
/// output in as the next hop's source.
///
/// The adjacent-pair sweep only ever converts kit-authored tags, so it cannot
/// see loss that compounds: a field dropped at H2 -> H3 is simply absent by
/// the time Reach is reached, and nothing reports it twice. This is also the
/// shape a user actually wants — carry a Halo 2 asset forward to Reach — and
/// it is where a double conversion showed up as a crash once already.
#[test]
#[ignore = "measurement; needs the editing kits"]
fn sweep_the_whole_chain_hop_by_hop() {
    const HOPS: &[(&str, &str)] = &[("halo2_mcc", "biped")];
    const CHAIN: &[&str] = &["halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc", "halo2amp_mcc"];
    let definitions = locate_definitions_root();
    for (start_game, group) in HOPS {
        let Some(start_tags) = profile_kit_tags(start_game) else {
            eprintln!("skipping: no {start_game} kit");
            continue;
        };
        let found = first_tag_by_extension(&start_tags);
        let Some(path) = found.get(*group) else {
            eprintln!("skipping: the {start_game} kit ships no .{group}");
            continue;
        };
        let index = GameTagIndex::load(&definitions, start_game).unwrap();
        let Some(&group_tag) = index.by_name.get(*group) else { continue };
        let Ok(mut carried) = read_tag_for_conversion(
            path,
            Some(start_game),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            eprintln!("skipping: {} is unreadable", path.display());
            continue;
        };
        eprintln!("== chain for .{group}, from {}", path.display());
        let mut game = *start_game;
        for next_game in CHAIN {
            let Some(tags) = profile_kit_tags(next_game) else {
                eprintln!("   {game} -> {next_game}: no {next_game} kit, chain stops");
                break;
            };
            let target_index = GameTagIndex::load(&definitions, next_game).unwrap();
            let templates = NativeTemplateIndex::build(&tags, &target_index);
            let converted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                analyze(
                    &carried,
                    game,
                    next_game,
                    &definitions,
                    Some(&templates),
                    &ConversionOptions::default(),
                )
            }));
            match converted {
                Ok(Ok(draft)) => {
                    eprintln!(
                        "   {game} -> {next_game}  exact={} semantic={} default={} unsupported={} dropped_refs={}",
                        draft.report.copied_exact(),
                        draft.report.converted_semantic(),
                        draft.report.defaulted_target(),
                        draft.report.unsupported_source(),
                        draft.report.dropped_references(),
                    );
                    carried = draft.tag;
                    game = next_game;
                }
                Ok(Err(error)) => {
                    let brief: String = error.chars().take(96).collect();
                    eprintln!("   {game} -> {next_game}  STOPPED {brief}");
                    break;
                }
                Err(_) => {
                    eprintln!("   {game} -> {next_game}  PANICKED");
                    break;
                }
            }
        }
    }
}

#[test]
#[ignore = "measurement sweep; needs the editing kits"]
fn sweep_adjacent_pair_conversions() {
    let definitions = locate_definitions_root();
    for (source_game, target_game) in CHAIN {
        let (Some(source_tags), Some(target_tags)) = (
            profile_kit_tags(source_game),
            profile_kit_tags(target_game),
        ) else {
            eprintln!("== {source_game} -> {target_game}: kit missing, skipped");
            continue;
        };
        let source_index = GameTagIndex::load(&definitions, source_game).unwrap();
        let target_index = GameTagIndex::load(&definitions, target_game).unwrap();
        let by_ext = extension_to_group_tag(&source_index);
        let found = first_tag_by_extension(&source_tags);
        // Built once. `analyze_conversion` rebuilds this on every call,
        // which means walking the whole target kit per group.
        let templates = NativeTemplateIndex::build(&target_tags, &target_index);
        eprintln!("== {source_game} -> {target_game}");
        for group in source_groups(&source_index) {
            let lower = group.clone();
            if !source_index.by_name.contains_key(&lower) {
                eprintln!("   {group:34} -  source has no such group");
                continue;
            }
            if !target_index.by_name.contains_key(&lower) {
                eprintln!("   {group:34} -  TARGET has no such group");
                continue;
            }
            let (Some(&group_tag), Some(path)) = (by_ext.get(&lower), found.get(&lower)) else {
                eprintln!("   {group:34} -  kit ships none");
                continue;
            };
            let read = std::panic::catch_unwind(|| {
                read_tag_for_conversion(
                    path,
                    Some(source_game),
                    Some(definitions.as_path()),
                    group_tag,
                )
            });
            let source = match read {
                Ok(Ok(tag)) => tag,
                Ok(Err(error)) => {
                    eprintln!("   {group:34} READ FAILED: {error}");
                    continue;
                }
                Err(_) => {
                    eprintln!("   {group:34} READ PANICKED");
                    continue;
                }
            };
            let converted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                analyze(
                    &source,
                    source_game,
                    target_game,
                    &definitions,
                    Some(&templates),
                    &ConversionOptions::default(),
                )
                .map(|draft| {
                    (
                        draft.report.copied_exact(),
                        draft.report.converted_semantic(),
                        draft.report.defaulted_target(),
                        draft.report.unsupported_source(),
                        draft.report.dropped_references(),
                    )
                })
            }));
            match converted {
                Ok(Ok((exact, semantic, default, unsupported, dropped))) => eprintln!(
                    "   {group:34} ok exact={exact} semantic={semantic} default={default} unsupported={unsupported} dropped_refs={dropped}"
                ),
                Ok(Err(error)) => {
                    let brief: String = error.chars().take(110).collect();
                    eprintln!("   {group:34} FAILED {brief}");
                }
                Err(_) => eprintln!("   {group:34} PANICKED in conversion"),
            }
        }
    }
}
