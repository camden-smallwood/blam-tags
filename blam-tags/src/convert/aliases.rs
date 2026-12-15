//! Schema field aliases: the former names a schema records for its fields, and group lineage.

use super::*;

/// A schema field name and its `{former name}` aliases, each as the key
/// [`clean_field_key`] gives it, so they meet the lookups made with it.
pub(super) fn field_name_aliases(name: &str) -> Vec<String> {
    let mut keys: Vec<String> = Vec::new();
    for part in name.split(['{', '}', '|']) {
        let key = clean_field_key(part.trim());
        if !key.is_empty() && !keys.contains(&key) {
            keys.push(key);
        }
    }
    keys
}

/// How a struct is addressed in an alias table.
///
/// A GUID is the right key where there is one: it survives a struct rename, so
/// `weapon_group` and `weapon_block_struct` share an entry. But **every struct in
/// `haloce_mcc` (752) and `halo2_mcc` (2,323) has an all-zero GUID** — they were
/// dumped from HABT classic XML layouts — so keying on it alone collapses a whole
/// classic game onto one bucket and leaks aliases between unrelated structs. Fall
/// back to the struct's own name there, which is a JSON object key and therefore
/// unique within the group.
pub(super) fn schema_struct_key(guid: [u8; 16], struct_name: &str) -> StructKey {
    if guid == [0u8; 16] {
        StructKey::Name(struct_name.to_ascii_lowercase())
    } else {
        StructKey::Guid(guid)
    }
}

/// A struct's key in the alias tables: [`schema_struct_key`]. A GUID key costs
/// no allocation, which matters because the field matcher builds one for every
/// candidate pair it tries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum StructKey {
    Guid([u8; 16]),
    /// The lowercased struct name, for the all-zero GUID of the classic profiles.
    Name(String),
}

#[derive(Default)]
pub(super) struct SchemaFieldAliases {
    pub(super) by_struct: HashMap<StructKey, HashMap<String, HashSet<String>>>,
    /// Cleaned field key -> the `:units` annotation the *schema* gives it.
    ///
    /// A tag's own layout stores the display name only — `crate::tag_files::tag_field_names::blay_field_name`
    /// cuts at `:` and `#` — so by the time the converter sees a field, its unit
    /// is gone. The schema is the only place left that says whether `grenade
    /// angle` is degrees, and that is what decides an `angle`/`real` rescale.
    /// Keyed group-wide rather than per struct because the answer is a property
    /// of the field's name, and a struct GUID is unavailable for the classic
    /// profiles anyway.
    units: HashMap<String, String>,
    /// Cleaned keys whose *schema* name carries `*` — the editor-owned marker —
    /// by [`schema_struct_key`] of the struct declaring them.
    ///
    /// Stripped from a tag's own layout just like `:units`, so it has to be read
    /// off the definition. Used to tell an opaque blob the author wrote from one
    /// the toolchain wrote and will overwrite.
    ///
    /// Per struct, unlike `units`: the marker belongs to one struct's field, and
    /// a group reuses plain names for unrelated fields. Keyed group-wide, a
    /// scenario's split-resource `effect scenery*` reference marked the root's
    /// `effect scenery` placement block as well.
    editor_owned: HashMap<StructKey, HashSet<String>>,
    /// Cleaned keys whose *schema* name carries `!` — engine-managed / not in
    /// cache — by struct, as `editor_owned` is. Stripped from a tag's own
    /// layout, so it too must come from here.
    engine_managed: HashMap<StructKey, HashSet<String>>,
    /// Each tag reference's `allowed` groups, by struct and then cleaned field
    /// key. A layout drops the list from its field records, so the schema is
    /// the only place that says which classes a reference field may hold.
    reference_groups: HashMap<StructKey, HashMap<String, Vec<u32>>>,
}

/// [`schema_struct_key`] for a struct definition, as the per-struct tables
/// are looked up with.
pub(super) fn struct_definition_key(definition: crate::TagStructDefinition<'_>) -> StructKey {
    schema_struct_key(definition.guid(), definition.name())
}

pub(super) type CachedAliases = (crate::tag_files::tag_group_table::DefinitionStamp, std::sync::Arc<SchemaFieldAliases>);

/// Alias tables already built, by canonical definition path — see
/// [`SchemaFieldAliases::load_cached`].
pub(super) static SCHEMA_FIELD_ALIASES: std::sync::LazyLock<std::sync::Mutex<HashMap<PathBuf, CachedAliases>>> =
    std::sync::LazyLock::new(Default::default);

impl SchemaFieldAliases {
    /// [`Self::load`], once per definition for the life of the process —
    /// checked against the size and modification time of the definition,
    /// `_meta.json` and every ancestor definition `load` absorbs, as
    /// `TagLayout::from_json` checks its cache. Every
    /// conversion loads the tables for both its groups, and building them
    /// re-parses the group and every ancestor schema.
    pub(super) fn load_cached(path: &Path) -> Result<std::sync::Arc<Self>, String> {
        let key = fs::canonicalize(path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        let lock = || SCHEMA_FIELD_ALIASES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((cached_stamp, aliases)) = lock().get(&key)
            && cached_stamp.is_current()
        {
            return Ok(aliases.clone());
        }
        let stamp = crate::tag_files::tag_group_table::definition_stamp(&key);
        let aliases = std::sync::Arc::new(Self::load(path)?);
        lock().insert(key, (stamp, aliases.clone()));
        Ok(aliases)
    }

    pub(super) fn load(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path)
            .map_err(|error| format!("Could not read {}: {error}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|error| format!("Could not parse {}: {error}", path.display()))?;
        let mut result = Self::default();
        // A group's JSON carries only its *own* registry. Anything it inherits
        // — `biped` -> `unit` -> `object`, which is where `grenade angle:degrees`
        // actually lives — sits in the ancestor files, so a lookup that reads one
        // file sees neither their aliases nor their units. Walk the chain the way
        // the engine's `merge_parent_schemas` does, tolerating a missing
        // `_meta.json` or parent file as "no parent".
        for value in std::iter::once(value)
            .chain(ancestor_schemas(path))
            .collect::<Vec<_>>()
        {
            result.absorb(&value);
        }
        Ok(result)
    }

    pub(super) fn absorb(&mut self, value: &Value) {
        let result = self;
        let Some(structs) = value.get("structs").and_then(Value::as_object) else {
            return;
        };
        for (struct_name, structure) in structs {
            let (Some(guid), Some(fields)) = (
                structure
                    .get("guid")
                    .and_then(Value::as_str)
                    .and_then(parse_schema_guid),
                structure.get("fields").and_then(Value::as_array),
            ) else {
                continue;
            };
            let struct_key = schema_struct_key(guid, struct_name);
            let aliases = result.by_struct.entry(struct_key.clone()).or_default();
            for field in fields {
                let Some(name) = field.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let base = name.split(['#', ':']).next().unwrap_or(name);
                // The markers are presence-tested over the whole name, as the
                // engine's own parse does: a `*` or `!` after a `:units`
                // annotation (`mass:kg*!`) marks the field just the same.
                let markup = crate::tag_files::tag_field_names::parse_field_name(name);
                if markup.read_only {
                    result
                        .editor_owned
                        .entry(struct_key.clone())
                        .or_default()
                        .insert(clean_field_key(base));
                }
                if markup.hidden || base.trim_start().starts_with("runtime ") {
                    result
                        .engine_managed
                        .entry(struct_key.clone())
                        .or_default()
                        .insert(clean_field_key(base));
                }
                if field.get("type").and_then(Value::as_str) == Some("tag_reference")
                    && let Some(allowed) = field
                        .get("definition")
                        .and_then(|definition| definition.get("allowed"))
                        .and_then(Value::as_array)
                {
                    let groups: Vec<u32> = allowed
                        .iter()
                        .filter_map(Value::as_str)
                        .filter_map(parse_group_tag)
                        .collect();
                    result
                        .reference_groups
                        .entry(struct_key.clone())
                        .or_default()
                        .insert(clean_field_key(base), groups);
                }
                if let Some(unit) = field_unit_annotation(name) {
                    // Keyed by the base name, because that is all a tag's own
                    // layout keeps and so all the converter can look up with.
                    result.units.insert(clean_field_key(base), unit);
                }
                // Keyed with `clean_field_key`, the same function every lookup uses.
                //
                // Not through `NameTier::Alias`, which normalizes for *enum
                // option* comparison: it turns `_`/`-` into spaces, while `matches`
                // is called with `clean_field_key`, which keeps them. Keying with
                // one and looking up with the other silently lost every `{former
                // name}` alias whose name carries an underscore or a hyphen, as
                // Reach's `bloom_highlight{bloom_point}` against Halo 3's
                // `bloom_point`.
                let names = field_name_aliases(base);
                for name in &names {
                    aliases
                        .entry(name.clone())
                        .or_default()
                        .extend(names.iter().filter(|alias| *alias != name).cloned());
                }
            }
        }
    }

    pub(super) fn matches(&self, guid: [u8; 16], struct_name: &str, left: &str, right: &str) -> bool {
        self.by_struct
            .get(&schema_struct_key(guid, struct_name))
            .and_then(|fields| fields.get(left))
            .is_some_and(|aliases| aliases.contains(right))
    }

    pub(super) fn unit_of(&self, key: &str) -> Option<&str> {
        self.units.get(key).map(String::as_str)
    }

    /// Whether the struct `struct_key` names marks its field `key` with `*`.
    pub(super) fn is_editor_owned(&self, struct_key: &StructKey, key: &str) -> bool {
        self.marked(&self.editor_owned, struct_key, key)
    }

    /// Whether the struct `struct_key` names marks its field `key` with `!`
    /// or `runtime `.
    pub(super) fn is_engine_managed(&self, struct_key: &StructKey, key: &str) -> bool {
        self.marked(&self.engine_managed, struct_key, key)
    }

    /// The groups the reference field `key` of the struct `struct_key` names
    /// may hold, or `None` when the schema does not say.
    pub(super) fn allowed_reference_groups(&self, struct_key: &StructKey, key: &str) -> Option<&[u32]> {
        self.reference_groups.get(struct_key)?.get(key).map(Vec::as_slice)
    }

    /// Look `key` up in the marks of the struct `struct_key` names. A struct
    /// these schemas do not declare at all (a template saved under an older
    /// layout, whose struct GUID has since changed) has nothing per struct to
    /// go on, so for it a mark on that name anywhere in the group still counts.
    fn marked(&self, table: &HashMap<StructKey, HashSet<String>>, struct_key: &StructKey, key: &str) -> bool {
        match table.get(struct_key) {
            Some(keys) => keys.contains(key),
            None if self.by_struct.contains_key(struct_key) => false,
            None => table.values().any(|keys| keys.contains(key)),
        }
    }
}

/// `group` and every group it inherits from in `game`, nearest first.
///
/// Read off the schemas' `parent_tag` chain, once per group per process: a
/// conversion asks this for every reference it carries.
pub(super) fn group_lineage(definitions_root: &Path, game: &str, groups: &GameTagIndex, group: u32) -> Vec<u32> {
    static LINEAGES: std::sync::LazyLock<std::sync::Mutex<HashMap<PathBuf, Vec<u32>>>> =
        std::sync::LazyLock::new(Default::default);
    let Some(name) = groups.by_tag.get(&group) else {
        return vec![group];
    };
    let path = definitions_root.join(game).join(format!("{name}.json"));
    let lock = || LINEAGES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(lineage) = lock().get(&path) {
        return lineage.clone();
    }
    let mut lineage = vec![group];
    lineage.extend(
        ancestor_schemas(&path)
            .iter()
            .filter_map(|value| value.get("tag").and_then(Value::as_str))
            .filter_map(parse_group_tag),
    );
    lock().insert(path, lineage.clone());
    lineage
}

/// Every ancestor group's schema JSON for `path`, nearest parent first.
///
/// `parent_tag` names a four-CC that `_meta.json`'s `tag_index` maps to the
/// sibling file name. Anything unresolvable is treated as "no parent", matching
/// the engine's `merge_parent_schemas`.
pub(super) fn ancestor_schemas(path: &Path) -> Vec<Value> {
    crate::tag_files::tag_group_table::ancestor_definitions(path)
        .into_iter()
        .map(|(_, value)| value)
        .collect()
}
