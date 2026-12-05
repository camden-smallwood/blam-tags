//! Which game pairs convert and by what route, and running a conversion along a route of intermediate games.

use super::*;

pub const CONVERSION_GAMES: &[&str] = &[
    "halo3_mcc",
    "halo3odst_mcc",
    "haloreach_mcc",
    "halo4_mcc",
    "halo2amp_mcc",
];

/// Every profile a tag may be recognized as, or converted to or from.
///
/// Campaign Evolved is here and deliberately not in [`CONVERSION_GAMES`].
/// That list is the reviewed *common base*, and the catalog's coverage
/// denominator is the intersection of its members: the five share 125 groups,
/// but adding Campaign Evolved drops the intersection to 68. Folding it in
/// would not add a profile — it would delete 57 reviewed groups from
/// `conversion_mappings.json`.
pub const CONVERSION_PROFILES: &[&str] = &[
    "haloce_mcc",
    "halo2_mcc",
    "halo3_mcc",
    "halo3odst_mcc",
    "haloreach_mcc",
    "halo4_mcc",
    "halo2amp_mcc",
    CAMPAIGN_EVOLVED_GAME,
];

/// The classic-container profiles: Halo CE and Halo 2.
///
/// Kept apart from [`CONVERSION_GAMES`] because that list is the *reviewed*
/// common base and its intersection is the catalog's coverage denominator —
/// folding these in would drop it from 125 groups to 51. These convert on the
/// strength of schema-derived matching plus whatever reviewed rules name them,
/// and their coverage is reported per pair rather than counted against the base.
///
/// They differ from the MCC profiles in ways the converter has to respect: Halo
/// CE bodies are big-endian, every struct GUID is all-zero (see
/// `schema_struct_key`), Halo 2 carries versioned structs, and neither has an
/// MCC generation header (see [`apply_editing_kit_mcc_header`]). A classic
/// *target* also cannot be built by `TagFile::new`, so it needs a kit-authored
/// template to start from.
pub const CLASSIC_CONVERSION_GAMES: &[&str] = &["haloce_mcc", "halo2_mcc"];

/// The profile Campaign Evolved's schemas descend from, and the only one it
/// converts with.
pub const CAMPAIGN_EVOLVED_PARENT: &str = "haloreach_mcc";

/// Whether the converter will attempt this ordered pair.
///
/// The five MCC profiles convert to each other in any direction: their mutual
/// surface is the reviewed common base the catalog covers. Campaign Evolved
/// pairs only with Halo Reach, both ways — a Campaign Evolved tag *is* a
/// Reach-format tag at a different schema revision, and no other profile has
/// that relationship. Refusing the rest by name beats converting a Halo 3 tag
/// into Campaign Evolved through a Reach-shaped hole nobody reviewed.
pub fn conversion_pair_supported(source_game: &str, target_game: &str) -> bool {
    if source_game == target_game {
        return false;
    }
    let mcc = |game: &str| CONVERSION_GAMES.contains(&game);
    let classic = |game: &str| CLASSIC_CONVERSION_GAMES.contains(&game);
    match (source_game, target_game) {
        (CAMPAIGN_EVOLVED_GAME, other) | (other, CAMPAIGN_EVOLVED_GAME) => {
            other == CAMPAIGN_EVOLVED_PARENT
        }
        // Halo CE and Halo 2 convert with each other and with the MCC base, in
        // both directions. They are deliberately not paired with Campaign
        // Evolved: it shares 28 groups with Halo CE and 62 with Halo 2, and its
        // schemas descend from Reach's, so there is nothing reviewed to lean on.
        (source, target) => {
            (classic(source) || mcc(source)) && (classic(target) || mcc(target))
        }
    }
}

/// The profiles a conversion from `source_game` may target, in menu order.
pub fn conversion_targets_for(source_game: &str) -> Vec<&'static str> {
    CONVERSION_PROFILES
        .iter()
        .copied()
        .filter(|target| conversion_pair_supported(source_game, target))
        .collect()
}

/// The engine generations in order, as the tag formats actually descend.
///
/// This is the order the reviewed rules were authored along: every mapping in the
/// catalog names an adjacent pair or a set of them, because that is where one
/// engine's designers were looking at the previous one's tags. A route between
/// distant profiles therefore walks this list rather than jumping, which is what
/// makes each hop a conversion somebody has checked.
///
/// Campaign Evolved is deliberately absent. It is not a generation — it is a UE5
/// remake whose schemas descend from Reach's, so it hangs off Reach and pairs
/// with nothing else (see [`conversion_pair_supported`]). Routing *through* it
/// would mean passing a tag through a game that has no such tag class.
pub const CONVERSION_CHAIN: &[&str] = &[
    "haloce_mcc",
    "halo2_mcc",
    "halo3_mcc",
    "halo3odst_mcc",
    "haloreach_mcc",
    "halo4_mcc",
    "halo2amp_mcc",
];

/// Routes from `source_game` to `target_game`, shortest first.
///
/// The first entry is always the direct pair, when it is allowed at all — a
/// caller tries these in order and stops at the first that carries the tag, so
/// routing never happens to a conversion that worked. Later entries add one
/// intermediate at a time, taken from [`CONVERSION_CHAIN`] *between* the two
/// endpoints: converting Halo 2 to Reach may pass through Halo 3 and ODST, but
/// never out to Halo 4 and back.
///
/// Campaign Evolved has exactly one partner, so it never routes: a Halo 3 tag
/// cannot reach it via Reach, because the reviewed relationship is between
/// Reach's schemas and its own, not between anything else's.
pub fn conversion_routes(source_game: &str, target_game: &str) -> Vec<Vec<String>> {
    let mut routes = Vec::new();
    if conversion_pair_supported(source_game, target_game) {
        routes.push(vec![source_game.to_owned(), target_game.to_owned()]);
    }
    if source_game == CAMPAIGN_EVOLVED_GAME || target_game == CAMPAIGN_EVOLVED_GAME {
        return routes;
    }
    // A profile has nothing between it and itself. Asked anyway by the
    // byte-order upgrade, which is a real conversion at a pair that is otherwise
    // meaningless — and by anything that enumerates pairs. Answering before the
    // slice below is what stops `CONVERSION_CHAIN[to + 1..from]` being asked for
    // a range that runs backwards.
    if source_game == target_game {
        return routes;
    }
    let position = |game: &str| CONVERSION_CHAIN.iter().position(|entry| *entry == game);
    let (Some(from), Some(to)) = (position(source_game), position(target_game)) else {
        return routes;
    };
    // Only the profiles strictly between the endpoints, in travel order. A route
    // that doubled back would be transcoding through a generation the tag has no
    // business visiting.
    let between: Vec<&str> = if from < to {
        CONVERSION_CHAIN[from + 1..to].to_vec()
    } else {
        CONVERSION_CHAIN[to + 1..from].iter().rev().copied().collect()
    };
    // Shortest first: one intermediate, then two, and so on. Subsets keep their
    // travel order, so a route is always a walk along the chain.
    for count in 1..=between.len() {
        for stops in subsequences(&between, count) {
            let mut route = vec![source_game.to_owned()];
            route.extend(stops.iter().map(|game| (*game).to_string()));
            route.push(target_game.to_owned());
            // Every hop still has to be a pair the converter will attempt.
            if route
                .windows(2)
                .all(|hop| conversion_pair_supported(&hop[0], &hop[1]))
            {
                routes.push(route);
            }
        }
    }
    routes
}

/// Order-preserving subsequences of `items` of exactly `count` elements.
pub(super) fn subsequences<'a>(items: &[&'a str], count: usize) -> Vec<Vec<&'a str>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    let mut out = Vec::new();
    for (index, item) in items.iter().enumerate() {
        if items.len() - index < count {
            break;
        }
        for mut rest in subsequences(&items[index + 1..], count - 1) {
            let mut one = vec![*item];
            one.append(&mut rest);
            out.push(one);
        }
    }
    out
}

/// Why a pair is refused, in a sentence that says what to do instead.
pub(super) fn unsupported_pair_message(source_game: &str, target_game: &str) -> String {
    if source_game == target_game {
        return "Choose a different target game profile".to_owned();
    }
    if source_game == CAMPAIGN_EVOLVED_GAME || target_game == CAMPAIGN_EVOLVED_GAME {
        // The second hop ends at the target either way: Campaign Evolved
        // itself when it is the target, or the profile asked for when it is
        // the source.
        let other = if target_game == CAMPAIGN_EVOLVED_GAME { "Campaign Evolved" } else { target_game };
        return format!(
            "Campaign Evolved converts only to and from {CAMPAIGN_EVOLVED_PARENT}, because its \
             schemas descend from Reach's and no other profile's do. Convert to \
             {CAMPAIGN_EVOLVED_PARENT} first, then to {other}."
        );
    }
    "The selected source or target profile is not supported by this converter".to_owned()
}

/// Convert `source` into `target_game`, routing through intermediate engines when
/// the direct pair cannot carry it.
///
/// Tries the direct conversion first and returns it untouched when it works, so
/// nothing that converts today starts taking a detour. Only on refusal does it
/// walk [`conversion_routes`], shortest first, hop by hop.
///
/// A hop hands the next one *serialized bytes*, not the draft's in-memory tag.
/// That is deliberate and it is the difference between this and a shortcut: the
/// intermediate is exactly the file the user would have got by saving into that
/// game and importing from it, so a draft that would not survive a save fails
/// here instead of two hops later. Nothing is written to disk, so there is no
/// intermediate file to clean up and no half-finished tag left in a kit if a
/// later hop fails.
///
/// Every hop's issues are kept, tagged with the hop that raised them. A routed
/// conversion loses more than a direct one and the report has to show where.
///
/// The options apply to every hop. A route exists to get a tag somewhere the
/// direct pair could not take it, and accepting a loss on the last hop while
/// refusing one on the first would mean the answer depended on which engine the
/// field happened to go missing in.
pub fn analyze_routed(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    let mut routes = conversion_routes(source_game, target_game);
    if routes.is_empty() && source_game == target_game && source.endian != Endian::Le {
        // A big-endian tag into its own profile is the byte-order upgrade the
        // direct conversion accepts; it has no route only because a profile
        // paired with itself normally has no work to do. Take it as a one-hop
        // identity route, as `converted_group` does.
        routes.push(vec![source_game.to_owned(), target_game.to_owned()]);
    }
    if routes.is_empty() {
        return Err(unsupported_pair_message(source_game, target_game));
    }
    let mut refusals = Vec::new();
    for route in &routes {
        match run_conversion_route(source, route, definitions_root, templates, options) {
            Ok(draft) => return Ok(draft),
            Err(error) => refusals.push(format!("{}: {error}", route.join(" \u{2192} "))),
        }
    }
    // Every route refused. The direct one's reason is the one that answers the
    // user's question, so it leads; the rest say what else was tried, because
    // "no route works" and "we did not look" are different answers.
    Err(format!(
        "Could not convert {source_game} to {target_game}. Tried {} route(s):\n  {}",
        refusals.len(),
        refusals.join("\n  ")
    ))
}

/// [`analyze_routed`] with the default options.
#[deprecated(note = "use `analyze_routed` with `ConversionOptions::default()`")]
pub fn analyze_conversion_routed(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
) -> Result<TagConversionDraft, String> {
    analyze_routed(
        source,
        source_game,
        target_game,
        definitions_root,
        templates,
        &ConversionOptions::default(),
    )
}

/// [`analyze_routed`] under an explicit loss policy.
#[deprecated(note = "use `analyze_routed` with `ConversionOptions { loss, .. }`")]
pub fn analyze_conversion_routed_with_policy(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    policy: LossPolicy,
) -> Result<TagConversionDraft, String> {
    analyze_routed(
        source,
        source_game,
        target_game,
        definitions_root,
        templates,
        &ConversionOptions { loss: policy, ..ConversionOptions::default() },
    )
}

/// Run one route end to end, or fail saying which hop broke.
pub(super) fn run_conversion_route(
    source: &TagFile,
    route: &[String],
    definitions_root: &Path,
    templates: &dyn TemplateSource,
    options: &ConversionOptions,
) -> Result<TagConversionDraft, String> {
    let mut carried: Option<TagFile> = None;
    let mut earlier_issues: Vec<ConversionIssue> = Vec::new();
    // A loss on an intermediate hop is still a loss from the tag, so the final
    // draft has to name it. Without this, routing would hide exactly what the
    // direct conversion refuses over.
    let mut earlier_losses: Vec<String> = Vec::new();
    let mut earlier_counts = TagConversionReport::default();
    for (index, hop) in route.windows(2).enumerate() {
        let (from, to) = (hop[0].as_str(), hop[1].as_str());
        let input = carried.as_ref().unwrap_or(source);
        let mut draft = analyze(input, from, to, definitions_root, templates.templates_for(to), options)
        .map_err(|error| format!("{from} \u{2192} {to} failed: {error}"))?;

        let final_hop = index + 2 == route.len();
        if final_hop {
            // The route's loss, oldest first, ahead of this hop's own.
            earlier_issues.append(&mut draft.report.issues);
            draft.report.issues = earlier_issues;
            earlier_losses.append(&mut draft.report.fail_closed_losses);
            draft.report.fail_closed_losses = earlier_losses;
            draft.report.absorb_losses(&earlier_counts);
            draft.route = if route.len() > 2 {
                route.to_vec()
            } else {
                Vec::new()
            };
            return Ok(draft);
        }

        // A companion tag synthesized mid-route has nowhere reviewed to go: the
        // rules that would carry it onward are written for the group it was
        // extracted from, not for a tag that only exists because of an earlier
        // hop. Refusing the route beats inventing a path for it, and the next
        // route may not need one.
        if !draft.companion_tags.is_empty() {
            return Err(format!(
                "{from} \u{2192} {to} produced {} companion tag(s), which cannot be carried \
                 through a further conversion",
                draft.companion_tags.len()
            ));
        }
        earlier_counts.absorb_losses(&draft.report);
        for hop_loss in draft.report.fail_closed_losses.drain(..) {
            earlier_losses.push(format!("[{from} \u{2192} {to}] {hop_loss}"));
        }
        for issue in draft.report.issues.drain(..) {
            earlier_issues.push(ConversionIssue {
                kind: issue.kind,
                path: issue.path,
                message: format!("[{from} \u{2192} {to}] {}", issue.message),
            });
        }
        // Serialize and reparse, so the next hop reads what a saved tag would be.
        let bytes = draft
            .tag
            .write_to_bytes()
            .map_err(|error| format!("{from} \u{2192} {to} produced an unwritable tag: {error}"))?;
        carried = Some(reparse_intermediate(&bytes, to, definitions_root).map_err(|error| {
            format!("{from} \u{2192} {to} produced a tag that will not reopen: {error}")
        })?);
    }
    Err("A conversion route needs at least two profiles".to_owned())
}

/// Reparse a hop's output from its own bytes.
///
/// Classic containers take the JSON-layout path for the same reason
/// [`read_tag_for_conversion`] does: they carry no embedded layout, so
/// `read_from_bytes` cannot parse them and fails in a way that points anywhere
/// but at the reader.
pub(super) fn reparse_intermediate(
    bytes: &[u8],
    game: &str,
    definitions_root: &Path,
) -> Result<TagFile, String> {
    if ClassicHeader::parse(bytes).is_some() {
        let (header, _) = ClassicHeader::parse(bytes).expect("checked above");
        let group_tag = u32::from_be_bytes(header.group_tag);
        let group_name = game_group_name(definitions_root, game, group_tag)?;
        let definition = definitions_root.join(game).join(format!("{group_name}.json"));
        let layout = TagLayout::from_json(&definition)
            .map_err(|error| format!("failed to load {}: {error}", definition.display()))?;
        return read_classic_tag_file(bytes, layout).map_err(|error| error.to_string());
    }
    TagFile::read_from_bytes(bytes).map_err(|error| error.to_string())
}
