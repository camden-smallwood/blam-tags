//! Layout reshapes between engines: weapon melee, flat and nested structs, legacy functions, vehicle physics, looping sounds and local animation payloads.

use super::*;

/// The engines whose weapon melee and effect looping-sound layouts are the
/// legacy shape (Halo 3 and ODST), shared by both reshapes.
const LEGACY_GAMES: &[GameId] = &[GameId::Halo3, GameId::Halo3Odst];

/// The engines whose same two layouts are the block shape (Reach and later).
const BLOCK_GAMES: &[GameId] = &[GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

pub(super) fn convert_weapon_melee_layout(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let legacy_to_block =
        LEGACY_GAMES.contains(&context.source_game) && BLOCK_GAMES.contains(&context.target_game);
    let block_to_legacy =
        BLOCK_GAMES.contains(&context.source_game) && LEGACY_GAMES.contains(&context.target_game);
    if !legacy_to_block && !block_to_legacy {
        return HashSet::new();
    }

    if legacy_to_block {
        convert_legacy_melee_to_block(source, target, context)
    } else {
        convert_block_melee_to_legacy(source, target, context)
    }
}

pub(super) type ReferencePair = (Option<(u32, String)>, Option<(u32, String)>);

/// The ordinal of `structure`'s first field whose [`clean_field_key`] is
/// `key`'s, as `TagStructMut::field_at_mut` takes it.
pub(super) fn field_ordinal_by_key(structure: TagStruct<'_>, key: &str) -> Option<usize> {
    let key = clean_field_key(key);
    structure.fields().position(|field| clean_field_key(field.name()) == key)
}

pub(super) fn struct_field_by_key<'a>(structure: TagStruct<'a>, key: &str) -> Option<TagStruct<'a>> {
    field_by_key(structure, key)?.as_struct()
}

pub(super) fn reference_by_key(structure: TagStruct<'_>, key: &str) -> Option<(u32, String)> {
    let field = field_by_key(structure, key)?;
    let TagFieldData::TagReference(reference) = field.value()? else {
        return None;
    };
    reference
        .group_tag_and_name
        .filter(|(_, path)| !path.is_empty() && !path.eq_ignore_ascii_case("none"))
}

/// Push `pair` unless it is empty or already there. Returns whether it was
/// already there: a repeat the block keeps once, in the earlier entry.
pub(super) fn push_unique_reference_pair(pairs: &mut Vec<ReferencePair>, pair: ReferencePair) -> bool {
    if pair.0.is_none() && pair.1.is_none() {
        return false;
    }
    if pairs.contains(&pair) {
        return true;
    }
    pairs.push(pair);
    false
}

pub(super) fn set_mapped_reference(
    target: &mut TagStructMut<'_>,
    target_key: &str,
    value: Option<(u32, String)>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let Some((source_group, name)) = value else {
        return;
    };
    let Some(group_name) = context.source_groups.by_tag.get(&source_group) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!(
                "Source reference group {} is unknown",
                format_group_tag(source_group)
            ),
        );
        return;
    };
    let Some((target_group, _)) = resolve_target_group(
        group_name,
        context.target_groups,
        context.mapping_catalog,
        context.source_game.as_str(),
        context.target_game.as_str(),
    ) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target profile has no {group_name} reference group"),
        );
        return;
    };
    let Some(ordinal) = field_ordinal_by_key(target.as_ref(), target_key) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target melee layout has no {target_key} field"),
        );
        return;
    };
    let Some(mut field) = target.field_at_mut(ordinal) else {
        return;
    };
    set_converted(
        &mut field,
        TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((target_group, name)),
        }),
        path,
        source_group == target_group,
        context,
    );
}

pub(super) fn convert_legacy_melee_to_block(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_melee) = struct_field_by_key(source, "melee damage parameters") else {
        return HashSet::new();
    };
    let Some(target_ordinal) = field_ordinal_by_key(target.as_ref(), "melee damage parameters")
    else {
        return HashSet::new();
    };
    let mut pairs = Vec::new();
    // The block holds each damage/response pair once, so a hit repeating an
    // earlier pair lands in that pair's entry, and the target names its tags
    // once for both fields. The reference check is told which source fields
    // those are, at the paths its own walk builds, so it does not count the
    // fold as a loss.
    let mut merge = |pair: ReferencePair, damage_path: String, response_path: String| {
        let (damage, response) = (pair.0.is_some(), pair.1.is_some());
        if push_unique_reference_pair(&mut pairs, pair) {
            context.references_merged.extend(
                [(damage, damage_path), (response, response_path)]
                    .into_iter()
                    .filter_map(|(named, path)| named.then_some(path)),
            );
        }
    };
    merge(
        (
            reference_by_key(source, "player melee damage"),
            reference_by_key(source, "player melee response"),
        ),
        "player melee damage".to_owned(),
        "player melee response".to_owned(),
    );
    for prefix in ["1st hit", "2nd hit", "3rd hit"] {
        merge(
            (
                reference_by_key(source_melee, &format!("{prefix} melee damage")),
                reference_by_key(source_melee, &format!("{prefix} melee response")),
            ),
            format!("melee damage parameters/{prefix} melee damage"),
            format!("melee damage parameters/{prefix} melee response"),
        );
    }
    let unique_pair_count = pairs.len();
    if pairs.is_empty() && struct_has_meaningful_value(source_melee) {
        pairs.push((None, None));
    }

    let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
        return HashSet::new();
    };
    let Some(mut target_block) = target_field.as_block_mut() else {
        return HashSet::new();
    };
    target_block.clear();
    let maximum = target_block.definition().max_count() as usize;
    let count = pairs.len().min(maximum);
    for (index, pair) in pairs.iter().take(count).cloned().enumerate() {
        let target_index = target_block.add_element();
        if let Some(element) = target_block.element_mut(target_index) {
            convert_struct(
                source_melee,
                element,
                &format!("melee damage parameters[{index}]"),
                false,
                context,
            );
        }
        // With the separator, so element 1 does not also claim element 10.
        let element_prefix = format!("melee damage parameters[{index}]/");
        context.report.issues.retain(|issue| {
            let transferred_hit = issue.path.starts_with(&element_prefix)
                && ["1st hit melee", "2nd hit melee", "3rd hit melee"]
                    .iter()
                    .any(|name| issue.path.contains(name));
            !transferred_hit
        });
        let Some(mut element) = target_block.element_mut(target_index) else {
            continue;
        };
        set_mapped_reference(
            &mut element,
            "melee damage",
            pair.0,
            &format!("melee damage parameters[{index}]/melee damage"),
            context,
        );
        set_mapped_reference(
            &mut element,
            "melee response",
            pair.1,
            &format!("melee damage parameters[{index}]/melee response"),
            context,
        );
    }
    if unique_pair_count > maximum {
        let omitted = unique_pair_count - maximum;
        context.report.record_truncated(
            "melee damage parameters".to_owned(),
            format!("Target melee block limit omitted {omitted} unique damage pair(s)"),
            omitted,
        );
    }
    HashSet::from([
        "player melee damage".to_owned(),
        "player melee response".to_owned(),
        "melee damage parameters".to_owned(),
    ])
}

pub(super) fn convert_block_melee_to_legacy(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_field) = field_by_key(source, "melee damage parameters") else {
        return HashSet::new();
    };
    let Some(source_block) = source_field.as_block() else {
        return HashSet::new();
    };
    let pairs = source_block
        .iter()
        .map(|element| {
            (
                reference_by_key(element, "melee damage"),
                reference_by_key(element, "melee response"),
            )
        })
        .collect::<Vec<_>>();
    let Some(target_ordinal) = field_ordinal_by_key(target.as_ref(), "melee damage parameters")
    else {
        return HashSet::new();
    };
    // The legacy struct has three hit slots; pairs past them have nowhere to
    // go, and the block is claimed as consumed below, so say so here.
    const LEGACY_HITS: usize = 3;
    if pairs.len() > LEGACY_HITS {
        let omitted = pairs.len() - LEGACY_HITS;
        context.report.record_truncated(
            "melee damage parameters".to_owned(),
            format!(
                "The target keeps {LEGACY_HITS} melee hits; omitted {omitted} damage/response pair(s)"
            ),
            omitted,
        );
    }
    if let Some(first) = source_block.element(0) {
        let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
            return HashSet::new();
        };
        let Some(target_melee) = target_field.as_struct_mut() else {
            return HashSet::new();
        };
        convert_struct(
            first,
            target_melee,
            "melee damage parameters",
            false,
            context,
        );
        // The first element's two references have no same-named home in the
        // legacy struct, so the walk reported them lost; the loop below carries
        // them into `1st hit …`, so the report must not claim the loss.
        let carried = ["melee damage parameters/melee damage", "melee damage parameters/melee response"];
        context.report.issues.retain(|issue| {
            let transferred = issue.kind == ConversionIssueKind::Unsupported
                && carried.contains(&issue.path.as_str());
            !transferred
        });
    }
    for (index, pair) in pairs.into_iter().take(LEGACY_HITS).enumerate() {
        let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
            continue;
        };
        let Some(mut target_melee) = target_field.as_struct_mut() else {
            continue;
        };
        let prefix = ["1st hit", "2nd hit", "3rd hit"][index];
        set_mapped_reference(
            &mut target_melee,
            &format!("{prefix} melee damage"),
            pair.0,
            &format!("melee damage parameters/{prefix} melee damage"),
            context,
        );
        set_mapped_reference(
            &mut target_melee,
            &format!("{prefix} melee response"),
            pair.1,
            &format!("melee damage parameters/{prefix} melee response"),
            context,
        );
    }
    HashSet::from(["melee damage parameters".to_owned()])
}

/// `structure`'s first field whose [`clean_field_key`] is `key`'s.
pub(super) fn field_by_key<'a>(structure: TagStruct<'a>, key: &str) -> Option<TagField<'a>> {
    let key = clean_field_key(key);
    structure.fields().find(|field| clean_field_key(field.name()) == key)
}

/// Copy every value `target` can hold from a *flat* `source` struct, descending
/// into the target's nested structs.
///
/// The ordinary matcher pairs fields within one struct level. This is for the case
/// where the target has grouped into sub-structs what the source keeps flat — Halo
/// 3 files `overdampen cusp angle` under `steering control` and `turn rate` under
/// `turning control`, both of which sit bare on a Halo 2 vehicle root. Matching is
/// still strictly by cleaned field name, so nothing is paired positionally.
///
/// Every key it consumes is recorded, so the caller can tell the main matcher not
/// to report those source fields as unmatched.
/// Fill `target`, nested in a block the flat source has no counterpart for,
/// from the source root's same-named fields, except those in `at_root`, which
/// the target root already takes.
pub(super) fn fill_nested_target_from_flat_source(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    path: &str,
    at_root: &HashSet<String>,
    consumed: &mut HashSet<String>,
    context: &mut ConversionContext<'_>,
) {
    let targets = target
        .as_ref()
        .fields()
        .enumerate()
        .map(|(ordinal, field)| (ordinal, clean_field_key(field.name()), field.field_type()))
        .collect::<Vec<_>>();
    for (ordinal, key, field_type) in targets {
        if field_type == TagFieldType::Struct {
            let child_path = join_path(path, &key);
            let Some(mut field) = target.field_at_mut(ordinal) else {
                continue;
            };
            let Some(mut child) = field.as_struct_mut() else {
                continue;
            };
            fill_nested_target_from_flat_source(source, &mut child, &child_path, at_root, consumed, context);
            continue;
        }
        if key.is_empty() || at_root.contains(&key) {
            continue;
        }
        let Some(source_field) = field_by_key(source, &key) else {
            continue;
        };
        if !compatible_field_shapes(source_field.field_type(), field_type) {
            continue;
        }
        let field_path = join_path(path, &key);
        if let Some(target_field) = target.field_at_mut(ordinal) {
            convert_field(source_field, target_field, &field_path, false, context);
            consumed.insert(key);
        }
    }
}

/// Report a Halo 2 version-0 `mapping_function` that the target can only hold as a
/// serialized blob, and say so instead of guessing at one.
///
/// H2's `mapping_function` is a versioned struct: v1 holds the serialized
/// `c_function_definition` (which [`convert_function_mapping`] carries across, and
/// which is 9,193 of the 10,027 mappings in the H2EK corpus), while **v0 spells the
/// curve out as explicit fields** — `function type`, `flags`, four colours and a
/// `values` block of reals. Halo 3 onward have only the blob form, so a v0 curve
/// would have to be synthesized.
///
/// Deliberately not synthesized. Surveying the 834 v0 mappings the kit ships, the
/// `function type` byte takes values of **40 and 24**, which are not valid
/// `FunctionType` discriminants at all (the enum runs 0..=10) — so v0's type byte
/// cannot be assumed to be the modern enum, and the flat `values` list does not
/// have a derivable mapping onto the per-type compact structures either (a
/// `Constant` appears with 0, 2 and 12 values). Anything built from that would be a
/// guess, and a curve that parses but describes the wrong shape silently changes
/// how a particle looks — worse than one the user is told to reauthor.
///
/// Returns the source keys it consumed so the ordinary matcher does not also report
/// each field individually; one issue per curve is the useful granularity.
pub(super) fn report_legacy_explicit_function(
    source: TagStruct<'_>,
    target: &TagStructMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let mut consumed = HashSet::new();
    let Some(function_type) = field_by_key(source, "function type") else {
        return consumed;
    };
    let Some(values) = field_by_key(source, "values").and_then(|field| field.as_block()) else {
        return consumed;
    };
    // The target must be the blob form, i.e. hold function data and nothing the
    // explicit fields could match.
    let wants_blob = target
        .as_ref()
        .fields()
        .any(|field| field.is_function_data() || clean_field_key(field.name()) == "data");
    if !wants_blob || field_ordinal_by_key(target.as_ref(), "function type").is_some() {
        return consumed;
    }
    let kind = function_type.value().and_then(|v| v.integer()).unwrap_or(-1);
    record_unsupported(
        context,
        path.to_owned(),
        format!(
            "This curve is stored in {}'s older explicit form (function type {kind}, \
             {} value(s)); {} stores curves only as a serialized function definition, \
             and the older form's type byte does not map onto the modern function \
             types, so the curve was left unset rather than guessed at. Reauthor it \
             in the target editor.",
            context.source_game.as_str(),
            values.len(),
            context.target_game.as_str(),
        ),
    );
    for field in source.fields() {
        let key = clean_field_key(field.name());
        if matches!(
            key.as_str(),
            "function type" | "flags" | "function 1" | "function 2" | "values"
        ) || key.starts_with("color ")
        {
            consumed.insert(key);
        }
    }
    consumed
}

/// Route a legacy vehicle's flat physics fields into the per-type block the modern
/// layout expects.
///
/// Halo 2 keeps one flat set of physics values on the vehicle root and a `type`
/// enum saying which of them the engine reads. Halo 3 replaced that with
/// `physics types`, a struct of ten blocks — `type-human_tank`, `type-human_jeep`,
/// `type-human_plane`, … — whose own schema comment says "define one of the
/// following blocks for the type of physics you wish this vehicle to have". So the
/// values did not change name or meaning; they moved into a block chosen by the
/// enum. Until this ran, every one of them was dropped: a Halo 2 warthog arrived
/// in Halo 3 with its speeds, slides, turn rates and thrust all at zero.
///
/// Driven by the shapes present rather than by a game list, so it applies to any
/// pair where the source is flat and the target has `physics types`.
///
/// `human boat` is deliberately unhandled — Halo 3 ships no boat block, and there
/// is no honest destination for those values, so it is reported.
pub(super) fn convert_vehicle_physics_types(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let mut consumed = HashSet::new();
    let Some(types_ordinal) = field_ordinal_by_key(target.as_ref(), "physics types") else {
        return consumed;
    };
    // A source that already has `physics types` is the modern layout; the ordinary
    // struct match handles it.
    if field_by_key(source, "physics types").is_some() {
        return consumed;
    }
    let Some(type_field) = field_by_key(source, "type") else {
        return consumed;
    };
    let type_name = match type_field.value() {
        Some(TagFieldData::CharEnum { name, .. })
        | Some(TagFieldData::ShortEnum { name, .. })
        | Some(TagFieldData::LongEnum { name, .. }) => name,
        _ => None,
    };
    let Some(type_name) = type_name else {
        record_unsupported(
            context,
            "physics types".to_owned(),
            "Source vehicle type has no name, so its physics block could not be chosen".to_owned(),
        );
        return consumed;
    };
    // `human plane` -> `type-human_plane`. The enum option names and the block
    // names are the same words, so no lookup table is needed — and a type the
    // target dropped simply finds no block.
    let block_key = format!("type-{}", type_name.trim().to_ascii_lowercase().replace(' ', "_"));
    // Fields the target root has under the same name already take the
    // source's value through the main match. Filling a physics block's
    // namesake too converts the wrong field: H2's vehicle `flags` would land in
    // the ghost's one-bit `flags` and report every vehicle bit as lost.
    let at_root: HashSet<String> = target
        .as_ref()
        .fields()
        .map(|field| clean_field_key(field.name()))
        .filter(|key| key != "physics types")
        .collect();

    let Some(mut types_field) = target.field_at_mut(types_ordinal) else {
        return consumed;
    };
    let Some(mut types_struct) = types_field.as_struct_mut() else {
        return consumed;
    };
    let Some(block_ordinal) = field_ordinal_by_key(types_struct.as_ref(), &block_key) else {
        record_unsupported(
            context,
            format!("physics types/{block_key}"),
            format!(
                "{} has no {block_key} physics block, so this vehicle's physics \
                 values have no destination and need reauthoring",
                context.target_game.as_str()
            ),
        );
        return consumed;
    };
    let Some(mut block_field) = types_struct.field_at_mut(block_ordinal) else {
        return consumed;
    };
    let Some(mut block) = block_field.as_block_mut() else {
        return consumed;
    };
    // Exactly one element: the schema's instruction is to define one block.
    if block.is_empty() {
        block.add_element();
    }
    let Some(mut element) = block.element_mut(0) else {
        return consumed;
    };
    let path = format!("physics types/{block_key}[0]");
    fill_nested_target_from_flat_source(source, &mut element, &path, &at_root, &mut consumed, context);
    // `type` itself is spent selecting the block, not copied.
    consumed.insert("type".to_owned());
    consumed
}

pub(super) fn convert_effect_looping_sound_layout(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    if LEGACY_GAMES.contains(&context.source_game) && BLOCK_GAMES.contains(&context.target_game) {
        convert_legacy_effect_looping_sound_to_block(source, target, context)
    } else if BLOCK_GAMES.contains(&context.source_game)
        && LEGACY_GAMES.contains(&context.target_game)
    {
        convert_effect_looping_sound_block_to_legacy(source, target, context)
    } else {
        HashSet::new()
    }
}

pub(super) fn convert_legacy_effect_looping_sound_to_block(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_sound) = field_by_key(source, "looping sound") else {
        return HashSet::new();
    };
    let Some(target_ordinal) = field_ordinal_by_key(target.as_ref(), "looping sounds") else {
        return HashSet::new();
    };
    let has_sound = matches!(
        source_sound.value(),
        Some(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((_, ref path)),
        })) if !path.is_empty() && !path.eq_ignore_ascii_case("none")
    );
    let Some(mut target_field) = target.field_at_mut(target_ordinal) else {
        return HashSet::new();
    };
    let Some(mut target_block) = target_field.as_block_mut() else {
        return HashSet::new();
    };
    target_block.clear();
    if has_sound {
        let index = target_block.add_element();
        if let Some(mut element) = target_block.element_mut(index) {
            for key in ["looping sound", "location", "bind scale to event"] {
                let (Some(source_field), Some(target_ordinal)) = (
                    field_by_key(source, key),
                    field_ordinal_by_key(element.as_ref(), key),
                ) else {
                    continue;
                };
                if let Some(target_field) = element.field_at_mut(target_ordinal) {
                    // The flat source's own path: issue paths are source paths.
                    convert_field(source_field, target_field, key, false, context);
                }
            }
        }
    }
    HashSet::from([
        "looping sound".to_owned(),
        "location".to_owned(),
        "bind scale to event".to_owned(),
    ])
}

pub(super) fn convert_effect_looping_sound_block_to_legacy(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let Some(source_block) =
        field_by_key(source, "looping sounds").and_then(|field| field.as_block())
    else {
        return HashSet::new();
    };
    if let Some(element) = source_block.element(0) {
        for key in ["looping sound", "location", "bind scale to event"] {
            let (Some(source_field), Some(target_ordinal)) = (
                field_by_key(element, key),
                field_ordinal_by_key(target.as_ref(), key),
            ) else {
                continue;
            };
            if let Some(target_field) = target.field_at_mut(target_ordinal) {
                // Where the value sat in the source's block: issue paths are
                // source paths.
                convert_field(
                    source_field,
                    target_field,
                    &format!("looping sounds[0]/{key}"),
                    false,
                    context,
                );
            }
        }
    }
    if source_block.len() > 1 {
        record_unsupported(
            context,
            "looping sounds".to_owned(),
            format!(
                "Legacy target supports one looping sound but source has {}",
                source_block.len()
            ),
        );
    }
    HashSet::from(["looping sounds".to_owned()])
}

/// Reach-family animation entries moved the H3 inline payload into a
/// single-element `shared animation data` block. This is a structural move,
/// not a rename, so map the compatible source fields into that nested element
/// without reporting the already-copied entry metadata as unmatched.
pub(super) fn convert_local_animation_payload(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> HashSet<String> {
    let mut transferred = HashSet::new();
    let payload_ordinal = target
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| {
            field.field_type() == TagFieldType::Block
                && clean_field_key(field.name()).starts_with("shared animation data")
        })
        .map(|(ordinal, _)| ordinal);
    let Some(payload_ordinal) = payload_ordinal else {
        return transferred;
    };
    let Some(mut payload_field) = target.field_at_mut(payload_ordinal) else {
        return transferred;
    };
    let Some(mut payload_block) = payload_field.as_block_mut() else {
        return transferred;
    };
    payload_block.clear();
    let payload_index = payload_block.add_element();
    let Some(mut payload) = payload_block.element_mut(payload_index) else {
        return transferred;
    };
    let target_guid = payload.as_ref().definition().guid();
    let target_struct_name = payload.as_ref().definition().name().to_owned();
    let target_fields = payload
        .as_ref()
        .fields()
        .enumerate()
        .map(|(ordinal, field)| TargetFieldInfo {
            ordinal,
            name: field.name().to_owned(),
            key: clean_field_key(field.name()),
            field_type: field.field_type(),
        })
        .collect::<Vec<_>>();
    let mut used = vec![false; target_fields.len()];
    let source_guid = source.definition().guid();
    let source_struct_name = source.definition().name().to_owned();
    let pair = StructPair {
        source_guid,
        target_guid,
        source_name: &source_struct_name,
        target_name: &target_struct_name,
        same_guid: source_guid == target_guid && source_guid != [0u8; 16],
    };
    for source_field in source.fields() {
        let key = clean_field_key(source_field.name());
        let matched = target_fields.iter().enumerate().find(|(index, candidate)| {
            !used[*index] && fields_pair(context, &pair, source_field, &key, candidate)
        });
        let Some((target_index, target_info)) = matched else {
            continue;
        };
        used[target_index] = true;
        transferred.insert(key.clone());
        if key != target_info.key {
            context.report.tally(Tally::MappedAlias);
        }
        if let Some(target_field) = payload.field_at_mut(target_info.ordinal) {
            // Reported at the source's own path (issue paths are source
            // paths), and two all-zero classic GUIDs are no proof of one
            // struct, as `convert_struct` holds too.
            convert_field(source_field, target_field, &join_path(path, &key), pair.same_guid, context);
        }
    }
    transferred
}

/// Rewrite a converted multilingual string list's text through its languages,
/// matched by name.
///
/// The walk copies the text blob whole and each `<language> offset` field
/// whose name the target shares, so every language only one side has is
/// wrong: a target language the source lacks (Halo 3's Mexican Spanish,
/// both Chinese scripts and Polish, from Halo 2) is a new field holding 0,
/// which is the offset of the *first* entry's first text, so every entry
/// showed that one English line in those languages. A Halo 3 tool never
/// writes that: a language with no text is -1. Rebuilding the list from the
/// source's texts writes the shared languages with their own text, the rest
/// as -1, and the blob in the tools' order.
pub(super) fn rebuild_converted_string_list(
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) -> Result<(), String> {
    use blam_tags_core::string_list::{Storage, read_string_list, write_string_list};
    let (Some(from), Some(mut list)) = (read_string_list(source), read_string_list(target)) else {
        return Ok(());
    };
    if from.storage != Storage::Multilingual || list.storage != Storage::Multilingual {
        return Ok(());
    }
    // Where each target language's text comes from in the source, if anywhere.
    let carried: Vec<Option<usize>> = list
        .languages
        .iter()
        .map(|language| from.languages.iter().position(|source| source.name == language.name))
        .collect();
    // The walk keeps the source's elements in order, cutting only at the
    // target's maximum, so element i is the same entry on both sides.
    for (entry, source) in list.entries.iter_mut().zip(&from.entries) {
        entry.texts = carried
            .iter()
            .map(|at| at.and_then(|at| source.texts.get(at).cloned().flatten()))
            .collect();
    }
    for (at, language) in from.languages.iter().enumerate() {
        if carried.contains(&Some(at)) {
            continue;
        }
        let texts = from.entries.iter().filter(|entry| entry.texts.get(at).is_some_and(Option::is_some)).count();
        if texts > 0 {
            record_unsupported(
                context,
                "string references".to_owned(),
                format!("The target has no {} language; {texts} texts in it were not carried", language.name),
            );
        }
    }
    write_string_list(target, &list)
}
