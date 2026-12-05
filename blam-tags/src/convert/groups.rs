//! Which group a tag lands on in the target game, and how source and target struct fields pair up.

use super::*;

/// The group tag `group_name` lands on in `target_groups`, by canonical name and
/// then by reviewed alias.
///
/// The one place group identity is decided. Three call sites used to do this
/// lookup independently — the conversion root, reference-fidelity validation, and
/// the per-field reference remap — which is how a renamed class could be resolved
/// in one and dropped in another.
pub(super) fn resolve_target_group(
    group_name: &str,
    target_groups: &GameTagIndex,
    catalog: &ConversionMappingCatalog,
    source_game: &str,
    target_game: &str,
) -> Option<(u32, String)> {
    // A reviewed alias outranks a same-name group, because the case that needs an
    // alias most is the one where the target *has* the name and never uses it.
    // Halo 4 and H2A still declare `shader` — and ship zero `.shader` tags, against
    // 7,140 and 1,917 `.material` — so resolving `shader` to `shader` produced a
    // class the game does not load, and the alias saying "use `material` here" was
    // dead code behind the direct lookup.
    //
    // Safe for the renames already in the catalog: measured across every profile,
    // no game declares both halves of a pair (`contrail` exists only in H1/H2,
    // `contrail_system` only in H3 onward, and likewise for `decal`/`decal_system`,
    // `light_volume`/`light_volume_system`, `model_animations`/
    // `model_animation_graph`). `shader`/`material` is the sole overlap, which is
    // exactly what this ordering exists to resolve.
    if let Some(aliased) = catalog.group_alias(group_name, source_game, target_game)
        && let Some(tag) = target_groups
            .by_name
            .get(&aliased.to_ascii_lowercase())
            .copied()
    {
        let name = target_groups
            .by_tag
            .get(&tag)
            .cloned()
            .unwrap_or_else(|| aliased.to_owned());
        return Some((tag, name));
    }
    let tag = target_groups
        .by_name
        .get(&group_name.to_ascii_lowercase())
        .copied()?;
    let name = target_groups.by_tag.get(&tag).cloned();
    Some((tag, name.unwrap_or_else(|| group_name.to_owned())))
}

/// A game's group table, loaded once per game and kept for the rest of a walk.
pub(super) fn game_groups<'a>(
    game: &str,
    definitions_root: &Path,
    cache: &'a mut HashMap<String, GameTagIndex>,
) -> Result<&'a GameTagIndex, String> {
    if !cache.contains_key(game) {
        let groups = GameTagIndex::load(definitions_root, game)?;
        cache.insert(game.to_owned(), groups);
    }
    Ok(&cache[game])
}

/// The group a `group_name` tag ends up as in `target_game`, following the same
/// reviewed renames and the same routing a conversion would.
///
/// Public because naming a converted file is not the converter's job, but has to
/// agree with it exactly. Deciding by canonical name alone gets it wrong in two
/// opposite ways, and both are live: a renamed class the target does not declare
/// looks unconvertible — `contrail_system` into Halo 4 — while one it *does*
/// still declare gets a name that contradicts its contents, because Halo 4 keeps
/// a vestigial `shader` group it ships no tags of and every Reach shader converts
/// to `material`.
///
/// Routes are followed because a rename can take two hops. Halo 4 has no
/// `contrail` at all, so a Halo 2 one reaches it only through Halo 3, arriving as
/// `contrail` -> `contrail_system` -> `tracer_system`.
///
/// This is a prediction, and the honest limit is worth stating: the converter
/// tries the direct pair first and routes only if that is refused, so a group
/// that resolves directly is answered directly even where a route would have
/// renamed it further. A caller holding a finished draft should prefer its
/// `target_extension`, which is what actually happened rather than what was
/// expected to.
pub fn converted_group(
    group_name: &str,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
) -> Result<Option<(u32, String)>, String> {
    let catalog = ConversionMappingCatalog::load()?;
    let mut cache = HashMap::new();
    let mut routes = conversion_routes(source_game, target_game);
    if routes.is_empty() && source_game == target_game {
        // A profile-to-itself pair has no route, because normally it has no work
        // to do. A big-endian source is the exception (see
        // `analyze_conversion_inner`), and the class it lands in is still a real
        // question: an alias rule can rename a group inside one profile. Ask it
        // the way every other hop is asked, over a one-hop identity route.
        routes.push(vec![source_game.to_owned(), target_game.to_owned()]);
    }
    for route in routes {
        let mut name = group_name.to_owned();
        let mut landed = None;
        for hop in route.windows(2) {
            let groups = game_groups(&hop[1], definitions_root, &mut cache)?;
            let Some((group_tag, hop_name)) =
                resolve_target_group(&name, groups, catalog, &hop[0], &hop[1])
            else {
                // This route has no answer for the class, so it is not the route
                // the tag would take either. Try the next.
                landed = None;
                break;
            };
            name.clone_from(&hop_name);
            landed = Some((group_tag, hop_name));
        }
        if let Some(found) = landed {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

pub(super) fn parse_schema_guid(value: &str) -> Option<[u8; 16]> {
    crate::io::parse_guid_hex(value)
}

#[derive(Clone)]
pub(super) struct TargetFieldInfo {
    pub(super) ordinal: usize,
    pub(super) name: String,
    pub(super) key: String,
    pub(super) field_type: TagFieldType,
}

/// The two structs a field match is decided between.
pub(super) struct StructPair<'a> {
    pub(super) source_guid: [u8; 16],
    pub(super) target_guid: [u8; 16],
    pub(super) source_name: &'a str,
    pub(super) target_name: &'a str,
    /// Whether the two are provably one struct: equal GUIDs that are not the
    /// all-zero GUID every classic struct carries.
    pub(super) same_guid: bool,
}

/// Whether `source_field` (cleaned to `key`) and `candidate` are the same
/// field: their names agree, directly or through a schema alias or a catalog
/// rule, their shapes can carry the value, and an unnamed field pairs only
/// within one struct. The single predicate for every place fields are paired,
/// so a structural move cannot match by looser rules than the main walk.
pub(super) fn fields_pair(
    context: &ConversionContext<'_>,
    pair: &StructPair<'_>,
    source_field: TagField<'_>,
    key: &str,
    candidate: &TargetFieldInfo,
) -> bool {
    (field_names_match(source_field.name(), &candidate.name)
        || context
            .target_field_aliases
            .matches(pair.target_guid, pair.target_name, &candidate.key, key)
        || context
            .source_field_aliases
            .matches(pair.source_guid, pair.source_name, key, &candidate.key)
        || context.mapping_catalog.field_names_match(&FieldMappingRequest {
            group: context.group_name,
            source_game: context.source_game.as_str(),
            target_game: context.target_game.as_str(),
            source_guid: pair.source_guid,
            target_guid: pair.target_guid,
            source_name: key,
            target_name: &candidate.key,
        }))
        && (compatible_field_shapes(source_field.field_type(), candidate.field_type)
            || compatible_semantic_field(
                context.group_name,
                key,
                source_field.field_type(),
                candidate.field_type,
            )
            || compatible_function_curve_field(
                key,
                &candidate.key,
                source_field.field_type(),
                candidate.field_type,
            ))
        && (!key.is_empty() || pair.same_guid)
}
