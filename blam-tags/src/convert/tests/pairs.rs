//! The pair gates: every group pair either converts or is rejected on purpose.

use super::*;

#[test]
fn every_covered_group_pair_is_compatible_or_explicitly_rejected() {
    let root = locate_definitions_root();
    let catalog = ConversionMappingCatalog::load().unwrap();
    let mut failures = Vec::new();
    for group in &catalog.covered_groups {
        for source_game in CONVERSION_GAMES {
            let source = match std::panic::catch_unwind(|| {
                TagFile::new(root.join(source_game).join(format!("{group}.json")))
            }) {
                Ok(Ok(source)) => source,
                Ok(Err(error)) => {
                    failures.push(format!("{source_game}/{group}: {error}"));
                    continue;
                }
                Err(_) => {
                    failures.push(format!(
                        "{source_game}/{group}: schema construction panicked"
                    ));
                    continue;
                }
            };
            for target_game in CONVERSION_GAMES {
                if source_game == target_game {
                    continue;
                }
                // This sweep runs with no kits on purpose, so a target whose
                // schema cannot start a conversion has nothing to test here.
                // Its own path is covered by the template tests below.
                if target_needs_kit_template(&root, target_game, group) {
                    continue;
                }
                let analysis = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    analyze_conversion(&source, source_game, target_game, &root, None)
                }));
                if analysis.is_err() {
                    failures.push(format!(
                        "{group}: {source_game} -> {target_game}: conversion panicked"
                    ));
                } else if let Ok(Err(error)) = analysis
                    && catalog
                        .incompatibility_reason(group, source_game, target_game)
                        .is_none()
                    {
                        failures
                            .push(format!("{group}: {source_game} -> {target_game}: {error}"));
                    }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_available_tag_group_pair_is_compatible_or_explicitly_rejected() {
    let root = locate_definitions_root();
    let catalog = ConversionMappingCatalog::load().unwrap();
    let indexes = CONVERSION_GAMES
        .iter()
        .map(|game| GameTagIndex::load(&root, game).unwrap())
        .collect::<Vec<_>>();
    let mut all_groups = indexes
        .iter()
        .flat_map(|index| index.by_name.keys().cloned())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    all_groups.sort();
    assert_eq!(all_groups.len(), 340, "supported tag-group union changed");

    let mut failures = Vec::new();
    for group in &all_groups {
        for (source_index, source_game) in CONVERSION_GAMES.iter().enumerate() {
            if !indexes[source_index].by_name.contains_key(group) {
                continue;
            }
            if catalog.unusable_schema_reason(group, source_game).is_some() {
                continue;
            }
            // Resolve the schema by its real (cased) filename via `by_tag`.
            // `group` is a lowercased `by_name` key, so `{group}.json` only
            // matches the file on case-insensitive filesystems (macOS/Windows)
            // — a few schema files are mixed-case (e.g.
            // `GameEngineFirefightVariantTag.json`) and would be missed on
            // Linux. The runtime loader uses the `by_tag` casing, so match it.
            let index = &indexes[source_index];
            let name = index
                .by_tag
                .get(&index.by_name[group])
                .map_or(group.as_str(), String::as_str);
            let source = TagFile::new(root.join(source_game).join(format!("{name}.json")))
                .unwrap_or_else(|error| panic!("{source_game}/{name}: {error}"));
            for (target_index, target_game) in CONVERSION_GAMES.iter().enumerate() {
                if source_game == target_game
                    || !indexes[target_index].by_name.contains_key(group)
                {
                    continue;
                }
                // Kitless sweep: a target whose schema cannot start a
                // conversion is covered by the template tests instead.
                if target_needs_kit_template(&root, target_game, group) {
                    continue;
                }
                if catalog.unusable_schema_reason(group, target_game).is_some() {
                    continue;
                }
                if let Err(error) =
                    analyze_conversion(&source, source_game, target_game, &root, None)
                    && catalog
                        .incompatibility_reason(group, source_game, target_game)
                        .is_none()
                    {
                        failures
                            .push(format!("{group}: {source_game} -> {target_game}: {error}"));
                    }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
