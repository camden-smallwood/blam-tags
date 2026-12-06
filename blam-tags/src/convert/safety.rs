//! Runtime safety: stripping compiled scripts another engine cannot run, and the checks a converted tag must pass.

use super::*;

/// A scenario's compiled HaloScript, which never survives an engine change.
///
/// The string table, the syntax datums that index into it, and the script and
/// global declarations that index those. All or nothing: they are one artefact
/// spread across five fields.
pub(super) const COMPILED_SCRIPT_FIELDS: &[&str] = &[
    "script string data",
    "script syntax data",
    "hs syntax datums",
    "scripts",
    "globals",
];

/// Empty a converted scenario's compiled scripts, and say why.
///
/// A compiled script node stores an *index* into its own game's function table,
/// and those tables are renumbered at every engine boundary. Measured against
/// Baboon's own per-game script documentation: Halo 2 declares 887 functions and
/// Halo 3 1,377; the two agree position-for-position for the first 20 entries and
/// then diverge, and of the 628 names both games have, **608 sit at a different
/// index**. Even the closest pair, Halo 3 and ODST, moves 1,113 of 1,293.
///
/// So carrying the bytecode across is not a lossy copy, it is a wrong one: the
/// scenario would load and then call whatever function now occupies each slot.
/// That is worse than arriving with no scripts, because it looks like it worked.
///
/// The `.hsc` **source** is a different matter and is deliberately left alone —
/// it is text, it carries fine, and 47 of the 68 scenarios Halo 2's kit ships
/// bring it along. Recompiling from it in the destination game's tools is the
/// route that produces correct bytecode, and the warning says so.
pub(super) fn strip_cross_engine_scripts(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    if !context.group_name.eq_ignore_ascii_case("scenario")
        || context.source_game == context.target_game
    {
        return;
    }
    let mut emptied = Vec::new();
    {
        let mut root = target.root_mut();
        let ordinals: Vec<(usize, String)> = root
            .as_ref()
            .fields()
            .enumerate()
            .filter(|(_, field)| {
                let key = clean_field_key(field.name());
                COMPILED_SCRIPT_FIELDS.iter().any(|name| key == *name)
            })
            .map(|(ordinal, field)| (ordinal, field.name().to_owned()))
            .collect();
        for (ordinal, name) in ordinals {
            let Some(mut field) = root.field_at_mut(ordinal) else {
                continue;
            };
            if let Some(mut block) = field.as_block_mut() {
                if !block.is_empty() {
                    block.clear();
                    emptied.push(name);
                }
                continue;
            }
            let filled = matches!(field.as_ref().value(), Some(TagFieldData::Data(bytes)) if !bytes.is_empty());
            if filled && field.set(TagFieldData::Data(Vec::new())).is_ok() {
                emptied.push(name);
            }
        }
    }
    // The payload check must stop treating the string table as lost data: it was
    // not dropped for want of a home, it was removed on purpose.
    context
        .payloads_left_behind
        .retain(|path| !COMPILED_SCRIPT_FIELDS.iter().any(|name| path == name));
    // Nor is a script blob the field copy could not carry (a different syntax
    // struct on each side) unsupported: it is cleared on purpose, and the
    // warning below covers it.
    let mut withdrawn = Vec::new();
    context.report.issues.retain(|issue| {
        let script = matches!(issue.kind, ConversionIssueKind::Unsupported)
            && COMPILED_SCRIPT_FIELDS.contains(&clean_field_key(&issue.path).as_str());
        if script {
            withdrawn.push(issue.path.clone());
        }
        !script
    });
    for path in withdrawn {
        if !emptied.contains(&path) {
            emptied.push(path);
        }
    }
    if emptied.is_empty() {
        return;
    }
    let sources = field_by_key(target.root(), "source files")
        .and_then(|field| field.as_block())
        .map(|block| block.len())
        .unwrap_or(0);
    let advice = if sources > 0 {
        format!(
            "The {sources} .hsc source file(s) came across with the tag \u{2014} recompile them \
             with {}'s tools to get working scripts.",
            context.target_game.as_str()
        )
    } else {
        "This scenario carried no .hsc source, so the scripts have to be reauthored.".to_owned()
    };
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Warning,
        path: emptied.join(", "),
        message: format!(
            "Compiled scripts were cleared rather than carried. A script node indexes its own \
             game's function table, and {} renumbers {}'s \u{2014} the two tables diverge within \
             the first two dozen entries, so carried bytecode would call the wrong functions. {advice}",
            context.target_game.as_str(), context.source_game.as_str()
        ),
    });
}

/// Groups whose payload is compiled GPU code rather than data.
///
/// Named rather than detected, because the thing that makes them different
/// is not visible in the schema: the field is a `data` blob either way, and
/// both sides call it a shader. What differs is the instruction set inside.
pub(super) fn is_compiled_shader_group(group_name: &str) -> bool {
    matches!(
        group_name,
        "pixel_shader"
            | "vertex_shader"
            | "global_pixel_shader"
            | "global_vertex_shader"
            // The same compiled-shader struct, `xenon compiled shader`
            // included, under three more names.
            | "compute_shader"
            | "global_cache_file_pixel_shaders"
            | "material_shader_bank"
            // Not code itself, but the thing that names it: a
            // template points at the pixel and vertex shaders and
            // declares which entry points they were built with. The
            // kit ships its own set, paired with its own DX9
            // shaders, and the build's declares different entry
            // points -- 1 where the kit has 0 -- so importing one
            // pairs the kit's shaders with the build's idea of them.
            | "render_method_template"
    )
}

/// Refuse, or record, a conversion that loses audited data.
///
/// Returns the lost field paths when `policy` lets them through, so the caller
/// can put them on the report; an empty list means nothing was at stake.
pub(super) fn validate_critical_runtime_safety(
    context: &ConversionContext<'_>,
    policy: LossPolicy,
) -> Result<Vec<String>, String> {
    // Not "does the source have resources?" but "did any resource fail to
    // cross?". The old question refused every animation graph, because an
    // animation graph's payload *is* a pageable resource — it is why a loose
    // HREK jmad runs to a hundred megabytes and more.
    if !context.resources_left_behind.is_empty() {
        // A pass that gave up will usually have said why on its way past. That
        // reason is the whole answer and it was being dropped here, leaving a
        // refusal that names the resource and not one thing a reader could do
        // about it.
        // The reasons recorded at the resources' own paths, when there are
        // any: every unsupported issue in a large tag is mostly unrelated
        // field messages, which do not explain the resource.
        let unsupported = || {
            context.report.issues.iter().filter(|issue| issue.kind == ConversionIssueKind::Unsupported)
        };
        let mut reasons: Vec<&str> = unsupported()
            .filter(|issue| context.resources_left_behind.contains(&issue.path))
            .map(|issue| issue.message.as_str())
            .collect();
        if reasons.is_empty() {
            reasons = unsupported().map(|issue| issue.message.as_str()).collect();
        }
        // Every repeat, not only neighbours: two passes can give the same
        // reason with other issues between them. First occurrence keeps its
        // place.
        let mut seen = HashSet::new();
        reasons.retain(|reason| seen.insert(*reason));
        const SHOWN_REASONS: usize = 3;
        let because = match reasons.len() {
            0 => String::new(),
            count if count > SHOWN_REASONS => format!(
                " — {}; and {} more",
                reasons[..SHOWN_REASONS].join("; "),
                count - SHOWN_REASONS
            ),
            _ => format!(" — {}", reasons.join("; ")),
        };
        return Err(format!(
            "{} carries {} pageable resource(s) that could not be translated from {} to {} ({}); \
             the tag was not written{because}",
            context.group_name,
            context.resources_left_behind.len(),
            context.source_game.as_str(),
            context.target_game.as_str(),
            context
                .resources_left_behind
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    // Same question as the resource check, for inline `data` blobs. A reviewed
    // `accepted_field_drops` rule can still say a particular blob is fine to
    // lose; anything else refuses, because the alternative is a tag that opens
    // to nothing or takes the kit down with it.
    let unreviewed_payloads: Vec<&String> = context
        .payloads_left_behind
        .iter()
        .filter(|path| {
            context
                .mapping_catalog
                .accepted_drop_reason(
                    context.group_name,
                    context.source_game.as_str(),
                    context.target_game.as_str(),
                    path,
                )
                .is_none()
                && context
                    .mapping_catalog
                    .accepted_payload_drop_reason(
                        context.group_name,
                        context.source_game.as_str(),
                        context.target_game.as_str(),
                        path,
                    )
                    .is_none()
        })
        .collect();
    if !unreviewed_payloads.is_empty() {
        return Err(format!(
            "{} carries {} data blob(s) that {} stores differently from {} ({}); the bytes are \
             the substance of the tag, so it was not written rather than written empty",
            context.group_name,
            unreviewed_payloads.len(),
            context.source_game.as_str(),
            context.target_game.as_str(),
            unreviewed_payloads
                .iter()
                .take(3)
                .map(|path| path.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    // A render-method parameter the target's material does not declare, in a
    // target with nowhere else to keep it. Its animated functions refuse above
    // as data blobs; a static value is the same loss and refuses the same way,
    // so nothing is dropped with only an unsupported line to show for it. A
    // reviewed drop covering the parameter's path still exempts it.
    let unreviewed_parameters: Vec<&(String, String)> = context
        .parameters_left_behind
        .iter()
        .filter(|(path, _)| {
            context
                .mapping_catalog
                .accepted_drop_reason(
                    context.group_name,
                    context.source_game.as_str(),
                    context.target_game.as_str(),
                    path,
                )
                .is_none()
        })
        .collect();
    if !unreviewed_parameters.is_empty() {
        return Err(format!(
            "{} carries {} render-method parameter(s) that {}'s material does not declare and \
             that have nowhere else to go ({}); their values would be lost, so it was not \
             written rather than written without them",
            context.group_name,
            unreviewed_parameters.len(),
            context.target_game.as_str(),
            unreviewed_parameters
                .iter()
                .take(3)
                .map(|(path, name)| format!("{name} at {path}"))
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    const FAIL_CLOSED_GROUPS: &[&str] = &[
        "model_animation_graph",
        "damage_effect",
        "effect",
        "lens_flare",
        "light",
        "particle",
    ];
    let critical_issues = context
        .report
        .issues
        .iter()
        .filter(|issue| issue.kind == ConversionIssueKind::Unsupported)
        .filter(|issue| {
            context
                .mapping_catalog
                .accepted_drop_reason(
                    context.group_name,
                    context.source_game.as_str(),
                    context.target_game.as_str(),
                    &issue.path,
                )
                .is_none()
        })
        .filter(|issue| {
            !(context
                .group_name
                .eq_ignore_ascii_case("model_animation_graph")
                && ["desired compression", "current compression"]
                    .iter()
                    .any(|field| clean_field_key(&issue.path).ends_with(field)))
        })
        .collect::<Vec<_>>();
    let animation_graph = context
        .group_name
        .eq_ignore_ascii_case("model_animation_graph");
    let audited_h3_to_reach = [GameId::Halo3, GameId::Halo3Odst].contains(&context.source_game)
        && context.target_game == GameId::HaloReach;
    if (animation_graph
        || (audited_h3_to_reach
            && FAIL_CLOSED_GROUPS
                .iter()
                .any(|group| context.group_name.eq_ignore_ascii_case(group))))
        && !critical_issues.is_empty()
    {
        let lost: Vec<String> = critical_issues
            .iter()
            .map(|issue| issue.path.clone())
            .collect();
        let examples = lost.iter().take(4).cloned().collect::<Vec<_>>().join(", ");
        if policy == LossPolicy::FailClosed {
            return Err(format!(
                "{} conversion would lose {} meaningful runtime or authored field(s) ({examples}); the tag was not written",
                context.group_name,
                lost.len()
            ));
        }
        // Allowed through, but never quietly. The caller asked for this tag
        // knowing the cost, and the report is where that cost stays on record —
        // both as prose for a reader and as a list for whatever writes it.
        return Ok(lost);
    }
    Ok(Vec::new())
}

pub(super) fn struct_at_path<'a>(mut structure: TagStruct<'a>, path: &str) -> Option<TagStruct<'a>> {
    for component in path.split('/').filter(|component| !component.is_empty()) {
        structure = field_by_key(structure, component)?.as_struct()?;
    }
    Some(structure)
}
