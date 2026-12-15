//! The reviewed conversion-mapping catalog: its embedded JSON, rule types, scope validation and rule lookups.

use super::*;

pub(super) const CONVERSION_MAPPING_CATALOG: &str = include_str!("conversion_mappings.json");

/// The conversion mapping catalog compiled into the converter, as the JSON
/// text it parses: reviewed group aliases, struct and field mappings, and
/// accepted field drops, keyed by game profile.
///
/// For tools that report on the same judgement the converter applies (such
/// as a tag-compatibility database) and must not read a copy that can drift
/// from it.
pub fn conversion_mapping_catalog() -> &'static str {
    CONVERSION_MAPPING_CATALOG
}

#[derive(serde::Deserialize)]
pub(super) struct ConversionMappingCatalog {
    version: u32,
    coverage: String,
    /// Canonical groups whose five-game mapping surface has been reviewed.
    /// Most fields in these groups deliberately remain schema-derived; this
    /// list makes that coverage explicit and machine-checkable without
    /// duplicating thousands of identical field names in the JSON catalog.
    #[serde(default)]
    pub(super) covered_groups: Vec<String>,
    #[serde(default)]
    struct_mappings: Vec<StructMappingRule>,
    #[serde(default)]
    incompatible_pairs: Vec<IncompatiblePairRule>,
    #[serde(default)]
    unusable_schemas: Vec<UnusableSchemaRule>,
    #[serde(default)]
    pub(super) reference_drops: Vec<ReferenceDropRule>,
    /// Source fields the target profile does not define at all, reviewed and
    /// accepted as dropped.
    ///
    /// `reference_drops` answers the same question for tag references only.
    /// This covers everything else, and exists because the fail-closed groups
    /// cannot otherwise distinguish "the destination has no such field, and we
    /// have checked that is fine" from "something went wrong". Without it every
    /// Halo Reach animation graph refuses on the two node-flag bytes Campaign
    /// Evolved does not carry.
    #[serde(default)]
    pub(super) accepted_field_drops: Vec<ReferenceDropRule>,
    /// Inline `data` blobs both profiles declare but neither can hand to the
    /// other, reviewed and accepted as lost.
    ///
    /// Distinct from `accepted_field_drops`, which is for fields the target does
    /// not declare *at all*. Here both sides have the field and the blob still
    /// cannot cross, because the opaque copy path pairs on the data definition's
    /// name and the two disagree. Keeping the two apart is what lets each be
    /// checked for the invariant that actually applies to it — an accepted field
    /// drop must be absent on the far side, and one of these must be present.
    #[serde(default)]
    pub(super) accepted_payload_drops: Vec<ReferenceDropRule>,
    #[serde(default)]
    field_aliases: Vec<FieldAliasRule>,
    #[serde(default)]
    option_aliases: Vec<OptionAliasRule>,
    /// Groups the same tag class is called by in different profiles.
    ///
    /// Every other rule kind maps *within* a group; this one decides which group
    /// a conversion even lands in. Without it a renamed class is simply absent:
    /// an H2 projectile's attachment points at a `contrail`, Halo 3 calls that
    /// class `contrail_system`, so the canonical-name lookup finds nothing and
    /// the reference is dropped. Measured on
    /// `battle_rifle_bullet.projectile` — one lost reference, reported as
    /// `dropped_refs=1`.
    #[serde(default)]
    group_aliases: Vec<GroupAliasRule>,
    #[serde(default)]
    payload_aliases: Vec<PayloadAliasRule>,
    /// Source structs whose fields the target keeps one level up, reviewed and
    /// declared. See [`lift_unmatched_source_structs`].
    #[serde(default)]
    pub(super) flattened_structs: Vec<FlattenedStructRule>,
}

/// A source struct the target flattened into its parent, keeping the
/// struct's fields one level up under the same names. No pair needs one at
/// present: the Halo 1 bitmap sub-structs that did (`processing`, `color
/// plate`, `more processing`) were an artifact of the HABT-derived Halo 1
/// definitions, and the tool.exe-derived ones keep those fields on the root
/// exactly as Halo 2 does.
///
/// Declared rather than derived. Lifting *every* unmatched struct's children by
/// name was tried and measured: across a Halo 1 -> Halo 2 sweep it placed 108
/// fields in six groups, and some of those were guesses — three `hud_globals`
/// colour structs competing for one root `default color`, a damage effect's
/// `screen flash/duration` and `low frequency vibrate/duration` for one root
/// `duration`. A wrong value in the right-typed field is invisible in any
/// report, so each flattening is reviewed and listed here.
#[derive(serde::Deserialize)]
pub(super) struct FlattenedStructRule {
    pub(super) group: String,
    #[serde(default)]
    pub(super) source_games: Vec<String>,
    #[serde(default)]
    pub(super) target_games: Vec<String>,
    /// The source struct's path from the root, as the converter reports it.
    pub(super) source_path: String,
    reason: String,
}

#[derive(serde::Deserialize)]
pub(super) struct GroupAliasRule {
    source: String,
    target: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    reason: String,
}

#[derive(serde::Deserialize)]
pub(super) struct FieldAliasRule {
    group: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    /// Parsed when the catalog loads, so matching compares bytes rather than
    /// re-reading hex for every candidate pair; a malformed one fails the load.
    #[serde(default, deserialize_with = "deserialize_struct_guid")]
    pub(super) source_struct_guid: Option<[u8; 16]>,
    #[serde(default, deserialize_with = "deserialize_struct_guid")]
    pub(super) target_struct_guid: Option<[u8; 16]>,
    source: String,
    target: String,
}

pub(super) fn deserialize_struct_guid<'de, D>(deserializer: D) -> Result<Option<[u8; 16]>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let Some(text) = <Option<String> as serde::Deserialize>::deserialize(deserializer)? else {
        return Ok(None);
    };
    parse_schema_guid(&text)
        .map(Some)
        .ok_or_else(|| serde::de::Error::custom(format!("invalid struct GUID {text:?}")))
}

/// A reviewed pair of `data` definition names that hold the same kind of payload.
///
/// The derived rule — carry a blob when both sides declare the *same* data
/// definition name — covers pairs whose schemas agree on the name. It cannot cover
/// a rename: Halo 3 calls the bitmap pixels `bitmap_group_pixel_data_def`, and
/// Halo 2's definitions, recovered from tool.exe, call them `bitmap_pixel_data`
/// where Halo 1 says `processed_pixel_data_data` — the same field name and the
/// same bytes in all three. Renames are judgement, so they are declared here.
#[derive(serde::Deserialize)]
pub(super) struct PayloadAliasRule {
    group: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    source_definition: String,
    target_definition: String,
    /// Why the two definitions carry the same payload. Required, like every
    /// other reviewed rule's.
    #[serde(default)]
    reason: String,
}

#[derive(serde::Deserialize)]
pub(super) struct StructMappingRule {
    group: String,
    source_games: Vec<String>,
    target_games: Vec<String>,
    source_path: String,
    target_path: String,
    /// Whether swapping the two paths is also a valid reparent.
    ///
    /// True for a pair that merely nests the same body at different depths, which
    /// is every rule here except one. It is *false* for `shader` -> `material`,
    /// because the reparent is only correct when the target group is `material`:
    /// going the other way the source is Halo 4's vestigial `shader`, whose root
    /// has the same shape as Reach's, so reparenting it into Reach's
    /// `render_method` finds nothing while plain root-to-root matches both
    /// `render_method` and `material name`.
    #[serde(default = "yes")]
    bidirectional: bool,
}

pub(super) fn yes() -> bool {
    true
}

#[derive(serde::Deserialize)]
pub(super) struct IncompatiblePairRule {
    group: String,
    source_games: Vec<String>,
    target_games: Vec<String>,
    reason: String,
}

#[derive(serde::Deserialize)]
pub(super) struct UnusableSchemaRule {
    group: String,
    games: Vec<String>,
    reason: String,
}

#[derive(serde::Deserialize)]
pub(super) struct ReferenceDropRule {
    pub(super) group: String,
    pub(super) source_games: Vec<String>,
    pub(super) target_games: Vec<String>,
    pub(super) source_path: String,
    reason: String,
}

#[derive(serde::Deserialize)]
pub(super) struct OptionAliasRule {
    group: String,
    field: String,
    #[serde(default)]
    source_games: Vec<String>,
    #[serde(default)]
    target_games: Vec<String>,
    source: String,
    target: String,
}

impl ConversionMappingCatalog {
    /// The embedded catalog, parsed and validated once per process — every
    /// conversion consults it, and parsing it is not free.
    pub(super) fn load() -> Result<&'static Self, String> {
        static CATALOG: std::sync::LazyLock<Result<ConversionMappingCatalog, String>> =
            std::sync::LazyLock::new(ConversionMappingCatalog::parse);
        CATALOG.as_ref().map_err(Clone::clone)
    }

    pub(super) fn parse() -> Result<Self, String> {
        let catalog: Self = serde_json::from_str(CONVERSION_MAPPING_CATALOG)
            .map_err(|error| format!("Could not parse conversion_mappings.json: {error}"))?;
        if catalog.version != 1 {
            return Err(format!(
                "Unsupported conversion mapping catalog version {}",
                catalog.version
            ));
        }
        if catalog.coverage != "all_supported_groups" {
            return Err(format!(
                "Unsupported conversion mapping coverage policy {}",
                catalog.coverage
            ));
        }
        let mut covered_groups = HashSet::new();
        for (index, group) in catalog.covered_groups.iter().enumerate() {
            let normalized = group.trim().to_ascii_lowercase();
            if normalized.is_empty() {
                return Err(format!(
                    "conversion_mappings.json covered_groups[{index}] is empty"
                ));
            }
            if !covered_groups.insert(normalized) {
                return Err(format!(
                    "conversion_mappings.json covered_groups[{index}] duplicates {group}"
                ));
            }
        }
        for (index, rule) in catalog.field_aliases.iter().enumerate() {
            validate_mapping_rule_scope(
                "field_aliases",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
                &rule.source,
                &rule.target,
            )?;
        }
        for (index, rule) in catalog.group_aliases.iter().enumerate() {
            validate_mapping_rule_scope(
                "group_aliases",
                index,
                &rule.source,
                &rule.source_games,
                &rule.target_games,
                &rule.source,
                &rule.target,
            )?;
            // A group alias decides which tag class a conversion lands in, so an
            // unscoped one would rename a class in every direction at once.
            if rule.source_games.is_empty() || rule.target_games.is_empty() {
                return Err(format!(
                    "conversion_mappings.json group_aliases[{index}] must name both \
                     source_games and target_games"
                ));
            }
            if normalized_names_equal(&rule.source, &rule.target) {
                return Err(format!(
                    "conversion_mappings.json group_aliases[{index}] renames a group to itself"
                ));
            }
            if rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json group_aliases[{index}] needs a reason"
                ));
            }
        }
        for (index, rule) in catalog.struct_mappings.iter().enumerate() {
            validate_game_scopes(
                "struct_mappings",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if rule.source_path.split('/').any(str::is_empty) && !rule.source_path.is_empty()
                || rule.target_path.split('/').any(str::is_empty) && !rule.target_path.is_empty()
            {
                return Err(format!(
                    "conversion_mappings.json struct_mappings[{index}] has an invalid path"
                ));
            }
        }
        for (index, rule) in catalog.incompatible_pairs.iter().enumerate() {
            validate_game_scopes(
                "incompatible_pairs",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json incompatible_pairs[{index}] has no reason"
                ));
            }
        }
        for (index, rule) in catalog.unusable_schemas.iter().enumerate() {
            validate_game_scopes(
                "unusable_schemas",
                index,
                &rule.group,
                &rule.games,
                &rule.games,
            )?;
            if rule.reason.trim().is_empty() {
                return Err(format!(
                    "conversion_mappings.json unusable_schemas[{index}] has no reason"
                ));
            }
        }
        for (index, rule) in catalog.reference_drops.iter().enumerate() {
            let scope = (rule.group.as_str(), &rule.source_games[..], &rule.target_games[..]);
            validate_path_rule("reference_drops", index, scope, &rule.source_path, &rule.reason)?;
        }
        for (index, rule) in catalog.accepted_field_drops.iter().enumerate() {
            let scope = (rule.group.as_str(), &rule.source_games[..], &rule.target_games[..]);
            validate_path_rule("accepted_field_drops", index, scope, &rule.source_path, &rule.reason)?;
        }
        for (index, rule) in catalog.flattened_structs.iter().enumerate() {
            let scope = (rule.group.as_str(), &rule.source_games[..], &rule.target_games[..]);
            validate_path_rule("flattened_structs", index, scope, &rule.source_path, &rule.reason)?;
        }
        for (index, rule) in catalog.accepted_payload_drops.iter().enumerate() {
            let scope = (rule.group.as_str(), &rule.source_games[..], &rule.target_games[..]);
            validate_path_rule("accepted_payload_drops", index, scope, &rule.source_path, &rule.reason)?;
        }
        for (index, rule) in catalog.payload_aliases.iter().enumerate() {
            validate_game_scopes(
                "payload_aliases",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
            )?;
            if rule.source_definition.trim().is_empty()
                || rule.target_definition.trim().is_empty()
                || rule.reason.trim().is_empty()
            {
                return Err(format!(
                    "conversion_mappings.json payload_aliases[{index}] has an empty definition or reason"
                ));
            }
        }
        for (index, rule) in catalog.option_aliases.iter().enumerate() {
            validate_mapping_rule_scope(
                "option_aliases",
                index,
                &rule.group,
                &rule.source_games,
                &rule.target_games,
                &rule.source,
                &rule.target,
            )?;
            if normalize_option_name(&rule.field).is_empty() {
                return Err(format!(
                    "conversion_mappings.json option_aliases[{index}] has an empty field"
                ));
            }
        }
        Ok(catalog)
    }

    /// The field alias rules filed under `group`, or under the name
    /// [`Self::group_alias`] gives it on the other side of the pair.
    fn field_rules_for<'s>(
        &'s self,
        group: &str,
        source_game: &str,
        target_game: &str,
    ) -> impl Iterator<Item = &'s FieldAliasRule> {
        let other_name = self.group_alias(group, source_game, target_game).map(str::to_owned);
        let group = group.to_owned();
        self.field_aliases.iter().filter(move |rule| {
            rule.group.eq_ignore_ascii_case(&group)
                || other_name.as_deref().is_some_and(|name| rule.group.eq_ignore_ascii_case(name))
        })
    }

    /// What a field the source calls `source_name` is called on the target,
    /// by a reviewed rule that names no struct GUIDs, read in whichever
    /// direction the pair runs. `None` when no rule renames it.
    pub(super) fn renamed_field(&self, group: &str, source_game: &str, target_game: &str, source_name: &str) -> Option<&str> {
        self.field_rules_for(group, source_game, target_game)
            .filter(|rule| rule.source_struct_guid.is_none() && rule.target_struct_guid.is_none())
            .find_map(|rule| {
                let games = RuleGames {
                    source_games: &rule.source_games,
                    target_games: &rule.target_games,
                    source_game,
                    target_game,
                };
                if games.forward() && normalized_names_equal(&rule.source, source_name) {
                    Some(rule.target.as_str())
                } else if games.reverse() && normalized_names_equal(&rule.target, source_name) {
                    Some(rule.source.as_str())
                } else {
                    None
                }
            })
    }

    pub(super) fn field_names_match(&self, request: &FieldMappingRequest<'_>) -> bool {
        // A field rule is filed under one spelling of a renamed group. Read in
        // reverse (Halo 4's `tracer_system` back to `contrail_system`) the
        // request names the source group, so the rule is found under the name
        // the group takes on the other side too.
        self.field_rules_for(request.group, request.source_game, request.target_game).any(|rule| {
            let games = RuleGames {
                source_games: &rule.source_games,
                target_games: &rule.target_games,
                source_game: request.source_game,
                target_game: request.target_game,
            };
            mapping_rule_direction_matches(games, &rule.source, &rule.target, request.source_name, request.target_name)
                && guid_rule_matches(
                    games,
                    rule.source_struct_guid,
                    rule.target_struct_guid,
                    request.source_guid,
                    request.target_guid,
                )
        })
    }

    pub(super) fn option_names_match(
        &self,
        group: &str,
        field_path: &str,
        source_game: &str,
        target_game: &str,
        source_name: &str,
        target_name: &str,
    ) -> bool {
        let field = field_path
            .rsplit('/')
            .next()
            .unwrap_or(field_path)
            .split('[')
            .next()
            .unwrap_or(field_path);
        self.option_aliases.iter().any(|rule| {
            rule.group.eq_ignore_ascii_case(group)
                && normalized_names_equal(&rule.field, field)
                && mapping_rule_direction_matches(
                    RuleGames {
                        source_games: &rule.source_games,
                        target_games: &rule.target_games,
                        source_game,
                        target_game,
                    },
                    &rule.source,
                    &rule.target,
                    source_name,
                    target_name,
                )
        })
    }

    /// Whether a reviewed rule says these two `data` definitions hold the same kind
    /// of payload, so the bytes may be carried verbatim. Bidirectional, like every
    /// other section.
    pub(super) fn payload_alias_allows(
        &self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_definition: &str,
        target_definition: &str,
    ) -> bool {
        self.payload_aliases.iter().any(|rule| {
            if !rule.group.eq_ignore_ascii_case(group) {
                return false;
            }
            let forward = game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && rule.source_definition == source_definition
                && rule.target_definition == target_definition;
            let reverse = game_scope_matches(&rule.source_games, target_game)
                && game_scope_matches(&rule.target_games, source_game)
                && rule.source_definition == target_definition
                && rule.target_definition == source_definition;
            forward || reverse
        })
    }

    /// Whether the struct at `source_path` is declared flattened for this pair.
    pub(super) fn flattens_struct(
        &self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> bool {
        let path = clean_field_key_round_trip(source_path);
        self.flattened_structs.iter().any(|rule| {
            rule.group.eq_ignore_ascii_case(group)
                && game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && clean_field_key_round_trip(&rule.source_path) == path
        })
    }

    pub(super) fn struct_mapping<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
    ) -> Option<(&'a str, &'a str)> {
        self.struct_mappings.iter().find_map(|rule| {
            if !rule.group.eq_ignore_ascii_case(group) {
                return None;
            }
            if game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
            {
                Some((rule.source_path.as_str(), rule.target_path.as_str()))
            } else if rule.bidirectional
                && game_scope_matches(&rule.source_games, target_game)
                && game_scope_matches(&rule.target_games, source_game)
            {
                Some((rule.target_path.as_str(), rule.source_path.as_str()))
            } else {
                None
            }
        })
    }

    pub(super) fn incompatibility_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
    ) -> Option<&'a str> {
        self.incompatible_pairs.iter().find_map(|rule| {
            (rule.group.eq_ignore_ascii_case(group)
                && ((game_scope_matches(&rule.source_games, source_game)
                    && game_scope_matches(&rule.target_games, target_game))
                    || (game_scope_matches(&rule.source_games, target_game)
                        && game_scope_matches(&rule.target_games, source_game))))
            .then_some(rule.reason.as_str())
        })
    }

    pub(super) fn unusable_schema_reason<'a>(&'a self, group: &str, game: &str) -> Option<&'a str> {
        self.unusable_schemas.iter().find_map(|rule| {
            (rule.group.eq_ignore_ascii_case(group) && game_scope_matches(&rule.games, game))
                .then_some(rule.reason.as_str())
        })
    }

    pub(super) fn reference_drop_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> Option<&'a str> {
        let reported = clean_field_key(source_path);
        self.reference_drops.iter().find_map(|rule| {
            (rule.group.eq_ignore_ascii_case(group)
                && game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && clean_field_key(&rule.source_path) == reported)
            .then_some(rule.reason.as_str())
        })
    }

    /// Why a source field with no target counterpart is an accepted loss.
    ///
    /// Checks both sections: a reference and an ordinary field are the same
    /// question to a caller asking "was this drop reviewed?", and splitting the
    /// lookup would let a rule filed in the wrong one silently stop working.
    pub(super) fn accepted_drop_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> Option<&'a str> {
        accepted_drop_reason_in(
            &self.accepted_field_drops,
            &self.reference_drops,
            (group, source_game, target_game),
            source_path,
        )
    }

    /// Why an inline `data` blob is reviewed as safe to lose.
    ///
    /// Only consulted by the payload check. A blob the target declares but
    /// cannot be handed is a different situation from a field it does not have,
    /// and answering both from one list would mean neither could be validated.
    pub(super) fn accepted_payload_drop_reason<'a>(
        &'a self,
        group: &str,
        source_game: &str,
        target_game: &str,
        source_path: &str,
    ) -> Option<&'a str> {
        let reported = crate::TagFieldPath::parse(&clean_field_key(source_path));
        covering_drop_reason(&self.accepted_payload_drops, group, source_game, target_game, &reported)
    }
}

/// [`ConversionMappingCatalog::accepted_drop_reason`] over the two sections
/// it reads, shared with [`AcceptedDrops`] so a draft catalog is judged by
/// the same matcher as the embedded one.
fn accepted_drop_reason_in<'a>(
    accepted_field_drops: &'a [ReferenceDropRule],
    reference_drops: &'a [ReferenceDropRule],
    (group, source_game, target_game): (&str, &str, &str),
    source_path: &str,
) -> Option<&'a str> {
    // A rule covers its own path *and* everything beneath it. When the
    // target has no `facial wrinkle events` block at all, it has none of
    // the fields inside one either, and the converter reports those
    // children individually — 85 of HREK's cinematic head graphs refused on
    // `.../facial wrinkle events[0]/wrinkle name` while the rule named the
    // block. Matching by ancestry is what a dropped container means.
    //
    // `is_ancestor_of` compares segment by segment and ignores element
    // indices, so this cannot match a differently-named sibling and one
    // rule covers every element of a repeated block.
    let reported = crate::TagFieldPath::parse(&clean_field_key(source_path));
    covering_drop_reason(accepted_field_drops, group, source_game, target_game, &reported)
        .or_else(|| covering_drop_reason(reference_drops, group, source_game, target_game, &reported))
}

/// The reviewed drops of a conversion-mapping catalog (its
/// `accepted_field_drops` and `reference_drops`), for a tool that reports on
/// the same judgement the converter applies: whether a source field the
/// target lacks is a loss someone signed off.
///
/// Parsed from catalog JSON text, so a draft given to a tool is judged as the
/// embedded catalog ([`conversion_mapping_catalog`]) is; the two sections are
/// validated as the converter validates them, and the rest of the catalog is
/// not read.
pub struct AcceptedDrops {
    accepted_field_drops: Vec<ReferenceDropRule>,
    reference_drops: Vec<ReferenceDropRule>,
}

impl AcceptedDrops {
    /// The two sections of `catalog_json`. A rule the converter would refuse
    /// (a game that is not a conversion profile, an empty path or reason) is
    /// an error here too.
    pub fn parse(catalog_json: &str) -> Result<Self, String> {
        #[derive(serde::Deserialize)]
        struct Sections {
            #[serde(default)]
            reference_drops: Vec<ReferenceDropRule>,
            #[serde(default)]
            accepted_field_drops: Vec<ReferenceDropRule>,
        }
        let sections: Sections = serde_json::from_str(catalog_json)
            .map_err(|error| format!("Could not parse the conversion mapping catalog: {error}"))?;
        for (section, rules) in [
            ("reference_drops", &sections.reference_drops),
            ("accepted_field_drops", &sections.accepted_field_drops),
        ] {
            for (index, rule) in rules.iter().enumerate() {
                let scope = (rule.group.as_str(), &rule.source_games[..], &rule.target_games[..]);
                validate_path_rule(section, index, scope, &rule.source_path, &rule.reason)?;
            }
        }
        Ok(Self {
            accepted_field_drops: sections.accepted_field_drops,
            reference_drops: sections.reference_drops,
        })
    }

    /// Why dropping `source_path` (a field path from the tag root) of a
    /// `group` tag converted from `source_game` to `target_game` was
    /// accepted, matched as the converter matches it: a rule covers its own
    /// path and everything beneath it, element indices ignored. `None` when
    /// no rule covers it.
    pub fn reason(&self, group: &str, source_game: &str, target_game: &str, source_path: &str) -> Option<&str> {
        accepted_drop_reason_in(
            &self.accepted_field_drops,
            &self.reference_drops,
            (group, source_game, target_game),
            source_path,
        )
    }
}

/// The reason of the first rule in `rules` scoped to this group and game pair
/// whose path is `reported` or one of its ancestors.
fn covering_drop_reason<'a>(
    rules: &'a [ReferenceDropRule],
    group: &str,
    source_game: &str,
    target_game: &str,
    reported: &crate::TagFieldPath,
) -> Option<&'a str> {
    rules.iter().find_map(|rule| {
        if !rule.group.eq_ignore_ascii_case(group)
            || !game_scope_matches(&rule.source_games, source_game)
            || !game_scope_matches(&rule.target_games, target_game)
        {
            return None;
        }
        let covered = crate::TagFieldPath::parse(&clean_field_key(&rule.source_path));
        covered.is_ancestor_of(reported).then_some(rule.reason.as_str())
    })
}

pub(super) fn validate_game_scopes(
    section: &str,
    index: usize,
    group: &str,
    source_games: &[String],
    target_games: &[String],
) -> Result<(), String> {
    if group.trim().is_empty() || source_games.is_empty() || target_games.is_empty() {
        return Err(format!(
            "conversion_mappings.json {section}[{index}] has an empty group or game scope"
        ));
    }
    validate_profiles(section, index, source_games, target_games)
}

/// A rule keyed by a source field path: its group and game scope, then a
/// non-empty path and reason. The four path-rule sections share this.
fn validate_path_rule(
    section: &str,
    index: usize,
    (group, source_games, target_games): (&str, &[String], &[String]),
    source_path: &str,
    reason: &str,
) -> Result<(), String> {
    validate_game_scopes(section, index, group, source_games, target_games)?;
    if clean_field_key(source_path).is_empty() || reason.trim().is_empty() {
        return Err(format!(
            "conversion_mappings.json {section}[{index}] has an empty path or reason"
        ));
    }
    Ok(())
}

/// Every game a rule names must be a conversion profile.
fn validate_profiles(
    section: &str,
    index: usize,
    source_games: &[String],
    target_games: &[String],
) -> Result<(), String> {
    for game in source_games.iter().chain(target_games) {
        if !CONVERSION_PROFILES.contains(&game.as_str()) {
            return Err(format!(
                "conversion_mappings.json {section}[{index}] uses unsupported game {game}"
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_mapping_rule_scope(
    section: &str,
    index: usize,
    group: &str,
    source_games: &[String],
    target_games: &[String],
    source: &str,
    target: &str,
) -> Result<(), String> {
    if group.trim().is_empty()
        || normalize_option_name(source).is_empty()
        || normalize_option_name(target).is_empty()
    {
        return Err(format!(
            "conversion_mappings.json {section}[{index}] has an empty group or name"
        ));
    }
    validate_profiles(section, index, source_games, target_games)
}

#[derive(Clone, Copy)]
pub(super) struct FieldMappingRequest<'a> {
    pub(super) group: &'a str,
    pub(super) source_game: &'a str,
    pub(super) target_game: &'a str,
    pub(super) source_guid: [u8; 16],
    pub(super) target_guid: [u8; 16],
    pub(super) source_name: &'a str,
    pub(super) target_name: &'a str,
}

/// A rule's game scopes beside the conversion's games. Every mapping rule reads both
/// ways: forward when its source and target scopes hold the conversion's source and
/// target games, in reverse when they hold them the other way round.
#[derive(Clone, Copy)]
pub(super) struct RuleGames<'a> {
    source_games: &'a [String],
    target_games: &'a [String],
    source_game: &'a str,
    target_game: &'a str,
}

impl RuleGames<'_> {
    fn forward(self) -> bool {
        game_scope_matches(self.source_games, self.source_game)
            && game_scope_matches(self.target_games, self.target_game)
    }

    fn reverse(self) -> bool {
        game_scope_matches(self.source_games, self.target_game)
            && game_scope_matches(self.target_games, self.source_game)
    }
}

pub(super) fn mapping_rule_direction_matches(
    games: RuleGames<'_>,
    rule_source: &str,
    rule_target: &str,
    source_name: &str,
    target_name: &str,
) -> bool {
    let forward = games.forward()
        && normalized_names_equal(rule_source, source_name)
        && normalized_names_equal(rule_target, target_name);
    let reverse = games.reverse()
        && normalized_names_equal(rule_source, target_name)
        && normalized_names_equal(rule_target, source_name);
    forward || reverse
}

pub(super) fn game_scope_matches(games: &[String], game: &str) -> bool {
    games.is_empty() || games.iter().any(|candidate| candidate == game)
}

/// Whether a reviewed rule's name and a schema's name are the same name
/// ([`NameTier::Loose`]).
pub(super) fn normalized_names_equal(left: &str, right: &str) -> bool {
    names_match(left, right, NameTier::Loose)
}

/// A rule's name as [`NameTier::Loose`] keys it, for the empty-name checks.
pub(super) fn normalize_option_name(name: &str) -> std::borrow::Cow<'_, str> {
    crate::tag_files::tag_field_names::option_key(name, NameTier::Loose)
}

pub(super) fn guid_rule_matches(
    games: RuleGames<'_>,
    source_rule: Option<[u8; 16]>,
    target_rule: Option<[u8; 16]>,
    source_guid: [u8; 16],
    target_guid: [u8; 16],
) -> bool {
    let forward = games.forward()
        && source_rule.is_none_or(|guid| guid == source_guid)
        && target_rule.is_none_or(|guid| guid == target_guid);
    let reverse = games.reverse()
        && source_rule.is_none_or(|guid| guid == target_guid)
        && target_rule.is_none_or(|guid| guid == source_guid);
    forward || reverse
}

impl ConversionMappingCatalog {
    /// What `group` is called in `target_game`, if a reviewed rule renames it.
    ///
    /// Reversible like every other rule: a rule written `contrail` ->
    /// `contrail_system` also answers `contrail_system` -> `contrail` when the
    /// direction is reversed.
    ///
    /// Except where several rules fold into one target: every Reach `shader*`
    /// group becomes Halo 4's `material`, so a `material` going back could be
    /// any of them, and picking the first rule's would send every material to
    /// `shader` whatever its family. An ambiguous reversal answers nothing.
    pub(super) fn group_alias(&self, group: &str, source_game: &str, target_game: &str) -> Option<&str> {
        let forward = self.group_aliases.iter().find(|rule| {
            game_scope_matches(&rule.source_games, source_game)
                && game_scope_matches(&rule.target_games, target_game)
                && normalized_names_equal(&rule.source, group)
        });
        if let Some(rule) = forward {
            return Some(rule.target.as_str());
        }
        let mut reversed = self.group_aliases.iter().filter(|rule| {
            game_scope_matches(&rule.source_games, target_game)
                && game_scope_matches(&rule.target_games, source_game)
                && normalized_names_equal(&rule.target, group)
        });
        let rule = reversed.next()?;
        if reversed.any(|other| !normalized_names_equal(&other.source, &rule.source)) {
            return None;
        }
        Some(rule.source.as_str())
    }
}
