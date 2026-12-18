//! Thin accessors over rustdoc's JSON output.
//!
//! Deliberately built on [`serde_json::Value`] rather than a mirrored set of
//! `#[derive(Deserialize)]` structs. The rustdoc JSON schema is explicitly
//! unstable (this generator targets `format_version` 60) and gains fields
//! every few releases; a strict struct mirror turns every additive schema
//! change into a hard deserialization failure, whereas key lookups simply
//! keep working. The version is asserted once, up front, so a *breaking*
//! change still fails loudly instead of silently generating nothing.

use serde_json::Value;
use std::collections::HashMap;

/// The rustdoc JSON schema version this generator was written against.
pub const EXPECTED_FORMAT_VERSION: u64 = 60;

/// One or more parsed rustdoc JSON dumps, merged and indexed for lookup by
/// item id.
///
/// The engine re-exports `blam-tags-core` with a glob, which rustdoc does not
/// inline: the core's items are only external paths in the engine's dump. So
/// each crate is documented on its own and the dumps are merged here. Ids
/// number from small integers in every dump and would collide, so every dump
/// after the first has its ids prefixed (see [`prefix_ids`]); the first
/// dump's ids stay as rustdoc wrote them.
///
/// Nothing links the dumps to each other: a core type the engine names is an
/// external `paths` entry under an engine-local id. That needs no linking,
/// since the emitter resolves type references by bare name, and follows
/// impls and fields only inside the dump that defines the type.
pub struct Crate {
    /// `index`: every documented item, keyed by id.
    pub index: HashMap<String, Value>,
    /// `paths`: id → module path + item kind, for nameable items.
    pub paths: HashMap<String, Value>,
    /// Ids of each dump's root module, in load order.
    pub roots: Vec<String>,
    /// [`Crate::module_ids`], built on first use.
    pub module_ids: std::sync::OnceLock<HashMap<String, String>>,
}

/// The keys whose value is an item id, in rustdoc JSON format 60: an item's
/// own `id`, the `id` of a `resolved_path`, a trait or a `use`, and
/// `visibility.restricted.parent`.
const ID_KEYS: [&str; 2] = ["id", "parent"];

/// The keys whose value is an array of item ids (`struct.kind.tuple` and
/// `variant.kind.tuple` hold an id or `null` per field; a tuple *type* holds
/// type objects, which are walked instead).
const ID_ARRAY_KEYS: [&str; 6] = ["items", "impls", "fields", "variants", "implementations", "tuple"];

impl Crate {
    /// Parse and merge several rustdoc JSON dumps, asserting each one's
    /// schema version; see [`Crate::from_dumps`].
    pub fn load_many(dumps: &[String]) -> Result<Self, String> {
        let mut parsed = Vec::with_capacity(dumps.len());
        for path in dumps {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("reading {path}: {e}"))?;
            let value: Value = serde_json::from_str(&text)
                .map_err(|e| format!("parsing {path}: {e}"))?;
            parsed.push((path.clone(), value));
        }
        Self::from_dumps(parsed)
    }

    /// Merge parsed dumps, each named by where it came from: the first
    /// unprefixed, the `n`th (from 1) with every id prefixed by `c{n}_`.
    pub fn from_dumps(dumps: Vec<(String, Value)>) -> Result<Self, String> {
        let mut merged = Self { index: HashMap::new(), paths: HashMap::new(), roots: Vec::new(), module_ids: std::sync::OnceLock::new() };
        for (n, (origin, dump)) in dumps.into_iter().enumerate() {
            let prefix = if n == 0 { String::new() } else { format!("c{n}_") };
            let dump = Self::from_dump(&origin, dump, &prefix)?;
            for (map, into) in [(dump.index, &mut merged.index), (dump.paths, &mut merged.paths)] {
                for (id, value) in map {
                    if into.insert(id.clone(), value).is_some() {
                        return Err(format!("{origin}: id {id} is already taken by an earlier dump"));
                    }
                }
            }
            merged.roots.extend(dump.roots);
        }
        if merged.roots.is_empty() {
            return Err("no rustdoc JSON to read".to_owned());
        }
        Ok(merged)
    }

    /// Index one dump, prefixing every id in it with `prefix`.
    fn from_dump(origin: &str, mut root: Value, prefix: &str) -> Result<Self, String> {
        let found = root.get("format_version").and_then(Value::as_u64).unwrap_or(0);
        if found != EXPECTED_FORMAT_VERSION {
            return Err(format!(
                "{origin}: rustdoc JSON format_version is {found}, generator targets \
                 {EXPECTED_FORMAT_VERSION}. Re-check the schema before trusting output."
            ));
        }

        let root_id = root.get("root").and_then(id_key).ok_or_else(|| format!("{origin}: no `root` module id"))?;

        let mut obj_map = |key: &str| -> HashMap<String, Value> {
            root.get_mut(key)
                .and_then(Value::as_object_mut)
                .map(|m| {
                    std::mem::take(m)
                        .into_iter()
                        .map(|(k, mut v)| {
                            if !prefix.is_empty() {
                                prefix_ids(&mut v, prefix);
                            }
                            (format!("{prefix}{k}"), v)
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let index = obj_map("index");
        let paths = obj_map("paths");

        Ok(Self { index, paths, roots: vec![format!("{prefix}{root_id}")], module_ids: std::sync::OnceLock::new() })
    }

    /// Look up an item in the index by id.
    pub fn item(&self, id: &str) -> Option<&Value> {
        self.index.get(id)
    }

    /// The single key of an item's `inner` object — its kind
    /// (`"struct"`, `"enum"`, `"function"`, `"impl"`, …).
    pub fn kind(item: &Value) -> Option<&str> {
        item.get("inner")?.as_object()?.keys().next().map(String::as_str)
    }

    /// An item's name, if it has one.
    pub fn name(item: &Value) -> Option<&str> {
        item.get("name").and_then(Value::as_str)
    }

    /// An item's doc comment, as rustdoc recorded it (untrimmed).
    pub fn docs(item: &Value) -> Option<&str> {
        item.get("docs").and_then(Value::as_str)
    }

    /// `true` if the item is reachable from outside the crate.
    ///
    /// Trait-impl members are marked `"default"` rather than `"public"` —
    /// they inherit the visibility of the trait being implemented, and for a
    /// public trait on a public type that means public. Treating `"default"`
    /// as private silently drops every operator overload and associated type.
    pub fn is_public(item: &Value) -> bool {
        match item.get("visibility") {
            None => true,
            Some(Value::String(s)) => s == "public" || s == "default",
            // `{"restricted": {...}}` — crate- or module-private.
            Some(_) => false,
        }
    }

    /// The public modules a module declares directly: `(name, id)`.
    fn public_submodules(&self, module: &str) -> Vec<(String, String)> {
        let Some(items) = self
            .item(module)
            .and_then(|m| m.get("inner")?.get("module")?.get("items")?.as_array())
        else {
            return Vec::new();
        };
        items
            .iter()
            .filter_map(|id| {
                let id = id_key(id)?;
                let item = self.item(&id)?;
                (Self::kind(item) == Some("module") && Self::is_public(item))
                    .then(|| Some((Self::name(item)?.to_owned(), id)))
                    .flatten()
            })
            .collect()
    }

    /// Names of the public modules declared directly in a crate root, over
    /// every dump: the units `bindings.toml` must decide on.
    pub fn public_top_modules(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .roots
            .iter()
            .flat_map(|root| self.public_submodules(root))
            .map(|(name, _)| name)
            .collect();
        out.sort();
        out
    }

    /// Every public module at any depth, over every dump, as a `::` path
    /// without the crate name (`math`, `tag_files::tag_fields`): the keys
    /// `bindings.toml` may use.
    pub fn public_modules(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut pending: Vec<(String, String)> = self
            .roots
            .iter()
            .flat_map(|root| self.public_submodules(root))
            .collect();
        while let Some((path, id)) = pending.pop() {
            pending.extend(
                self.public_submodules(&id)
                    .into_iter()
                    .map(|(name, id)| (format!("{path}::{name}"), id)),
            );
            out.push(path);
        }
        out.sort();
        out
    }

    /// The module a nameable item is defined in, as a `::` path without the
    /// crate name (`math`, `tag_files::tag_fields`). Empty for an item in a
    /// crate root. It can name a private module: rustdoc records where an
    /// item is defined, not where it is re-exported.
    pub fn module_path(&self, id: &str) -> Option<String> {
        let path = self.paths.get(id)?.get("path")?.as_array()?;
        let segments: Vec<&str> = path.iter().map(Value::as_str).collect::<Option<_>>()?;
        Some(segments.get(1..segments.len().saturating_sub(1)).unwrap_or_default().join("::"))
    }

    /// Where each item can be named from outside its crate: item id → the
    /// public module paths (`::`-joined, without the crate name; empty for
    /// a crate root) that hold it. A module holds an item it defines, one
    /// rustdoc inlined into it (a re-export from a private module), one a
    /// `pub use` names, or one a `pub use child::*` reaches in `child`.
    pub fn public_locations(&self) -> HashMap<String, Vec<String>> {
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        let mut pending: Vec<(String, String)> = self.roots.iter().map(|root| (String::new(), root.clone())).collect();
        let mut seen = std::collections::HashSet::new();
        let join = |path: &str, name: &str| if path.is_empty() { name.to_owned() } else { format!("{path}::{name}") };
        while let Some((path, module)) = pending.pop() {
            if !seen.insert(module.clone()) {
                continue;
            }
            for id in self.module_items(&module) {
                let Some(item) = self.item(&id) else { continue };
                if !Self::is_public(item) {
                    continue;
                }
                match Self::kind(item) {
                    Some("module") => {
                        if let Some(name) = Self::name(item) {
                            pending.push((join(&path, name), id));
                        }
                    }
                    Some("use") => {
                        let use_ = &item["inner"]["use"];
                        let Some(target) = use_.get("id").and_then(id_key) else { continue };
                        if use_.get("is_glob").and_then(Value::as_bool) == Some(true) {
                            for inner in self.module_items(&target) {
                                if self.item(&inner).is_some_and(|i| !matches!(Self::kind(i), Some("module" | "use"))) {
                                    out.entry(inner).or_default().push(path.clone());
                                }
                            }
                        } else if self.item(&target).and_then(Self::name) == use_.get("name").and_then(Value::as_str) {
                            // A renamed re-export (`pub use x as y`) is left out:
                            // its Python name would not be the item's.
                            out.entry(target).or_default().push(path.clone());
                        }
                    }
                    _ => out.entry(id).or_default().push(path.clone()),
                }
            }
        }
        out
    }

    /// The ids a module lists as its items.
    fn module_items(&self, module: &str) -> Vec<String> {
        self.item(module)
            .and_then(|m| m.get("inner")?.get("module")?.get("items")?.as_array())
            .map(|items| items.iter().filter_map(id_key).collect())
            .unwrap_or_default()
    }

    /// The crate features an item is compiled under: those of its own
    /// `#[cfg]` and of every module it is defined in, as `(crate, feature)`
    /// with the crate as rustdoc names it (`blam_tags_core`). A `cfg` that is
    /// not a plain `feature = "…"` (an `any`, a `not`, a `target_os`) is an
    /// error naming it, since the generated code could not repeat it.
    pub fn cfg_features(&self, id: &str) -> Result<Vec<(String, String)>, String> {
        let mut out = Vec::new();
        let path: Vec<&str> = self
            .paths
            .get(id)
            .and_then(|p| p.get("path"))
            .and_then(Value::as_array)
            .map(|segments| segments.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        // A method or field has no path of its own; the caller pairs its
        // own attributes ([`item_cfg_features`]) with its type's crate.
        let Some(krate) = path.first() else { return Ok(out) };
        for depth in 2..path.len() {
            let module = path[..depth].join("::");
            if let Some(item) = self.module_ids().get(&module).and_then(|m| self.item(m)) {
                out.extend(item_cfg_features(item)?.into_iter().map(|f| (krate.to_string(), f)));
            }
        }
        if let Some(item) = self.item(id) {
            out.extend(item_cfg_features(item)?.into_iter().map(|f| (krate.to_string(), f)));
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Every local module's id, by its full `::` path with the crate name.
    fn module_ids(&self) -> &HashMap<String, String> {
        self.module_ids.get_or_init(|| {
            self.paths
                .iter()
                .filter(|(_, p)| p.get("kind").and_then(Value::as_str) == Some("module") && p.get("crate_id").and_then(Value::as_u64) == Some(0))
                .filter_map(|(id, p)| {
                    let segments: Vec<&str> = p.get("path")?.as_array()?.iter().map(Value::as_str).collect::<Option<_>>()?;
                    Some((segments.join("::"), id.clone()))
                })
                .collect()
        })
    }

    /// Every id in `paths` whose item kind matches `kind`.
    pub fn ids_of_kind<'a>(&'a self, kind: &'a str) -> impl Iterator<Item = &'a String> + 'a {
        self.paths.iter().filter_map(move |(id, p)| {
            (p.get("kind").and_then(Value::as_str) == Some(kind)
                && p.get("crate_id").and_then(Value::as_u64) == Some(0))
            .then_some(id)
        })
    }

    /// All `impl` blocks in the crate, paired with the id of the type they
    /// are implemented *for*.
    /// Each type's impls are in id order, numerically: the index is a hash
    /// map, and a type with several impls must emit its methods in the same
    /// order every run or the regenerate-and-diff check flakes.
    pub fn impls_by_type(&self) -> HashMap<String, Vec<&Value>> {
        let mut found: Vec<(&String, &Value)> = self.index.iter().collect();
        found.sort_by(|(a, _), (b, _)| (a.len(), a.as_str()).cmp(&(b.len(), b.as_str())));
        let mut out: HashMap<String, Vec<&Value>> = HashMap::new();
        for (_, item) in found {
            if Self::kind(item) != Some("impl") {
                continue;
            }
            let imp = &item["inner"]["impl"];
            let Some(id) = imp
                .get("for")
                .and_then(|f| f.get("resolved_path"))
                .and_then(|r| r.get("id"))
                .and_then(id_key)
            else {
                continue;
            };
            out.entry(id).or_default().push(item);
        }
        out
    }
}

/// Prefix every item id inside a dump's `index` or `paths` value with
/// `prefix`, turning it into a string id. The id-bearing places are
/// [`ID_KEYS`], [`ID_ARRAY_KEYS`] and the values of `links`; `span` and
/// `crate_id` integers are not ids. A numeric id becomes the string
/// `{prefix}{n}`, which is how [`id_key`] then keys it.
fn prefix_ids(value: &mut Value, prefix: &str) {
    let prefixed = |id: &mut Value| {
        if let Some(key) = id_key(id) {
            *id = Value::String(format!("{prefix}{key}"));
        }
    };
    match value {
        Value::Object(map) => {
            for (key, child) in map.iter_mut() {
                match (key.as_str(), child) {
                    ("links", Value::Object(links)) => links.values_mut().for_each(prefixed),
                    (key, id @ (Value::Number(_) | Value::String(_))) if ID_KEYS.contains(&key) => prefixed(id),
                    (key, Value::Array(items)) if ID_ARRAY_KEYS.contains(&key) => {
                        for item in items {
                            if matches!(item, Value::Number(_) | Value::String(_)) {
                                prefixed(item);
                            } else {
                                prefix_ids(item, prefix);
                            }
                        }
                    }
                    (_, child) => prefix_ids(child, prefix),
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| prefix_ids(item, prefix)),
        _ => {}
    }
}

/// The features an item's own `#[cfg]` attributes require. rustdoc writes
/// each as `#[attr = CfgTrace([NameValue { name: "feature", value:
/// Some("iostore"), span: … }])]`; a list of them is their conjunction.
pub fn item_cfg_features(item: &Value) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for attr in item.get("attrs").and_then(Value::as_array).into_iter().flatten() {
        let Some(text) = attr.get("other").and_then(Value::as_str).or_else(|| attr.as_str()) else { continue };
        let Some(body) = text.strip_prefix("#[attr = CfgTrace([").and_then(|t| t.strip_suffix("])]")) else {
            if text.starts_with("#[cfg(") {
                return Err(format!("unrecognised cfg `{text}`"));
            }
            continue;
        };
        let before = out.len();
        // Each entry is `NameValue { name: "feature", value: Some("x"), span: … }`.
        let mut rest = body;
        while let Some(start) = rest.find("NameValue {") {
            let entry_end = rest[start..].find('}').map(|e| start + e).ok_or_else(|| format!("unparsed cfg `{text}`"))?;
            let entry = &rest[start..entry_end];
            let feature = entry
                .strip_prefix("NameValue { name: \"feature\", value: Some(\"")
                .and_then(|v| v.split('"').next())
                .ok_or_else(|| format!("a cfg other than `feature = \"…\"`: `{text}`"))?;
            out.push(feature.to_owned());
            rest = &rest[entry_end..];
        }
        if out.len() == before || body.contains("Any(") || body.contains("Not(") || body.contains("All(") {
            return Err(format!("a cfg other than `feature = \"…\"`: `{text}`"));
        }
    }
    Ok(out)
}

/// An item id as the index keys it. Rustdoc has written ids as JSON numbers
/// and as strings in different format versions; `Value::to_string` would
/// quote a string id and every lookup would silently miss.
pub fn id_key(id: &Value) -> Option<String> {
    match id {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// The trait an `impl` block implements, or `None` for an inherent impl.
pub fn impl_trait_name(imp: &Value) -> Option<&str> {
    imp.get("trait")?.get("path")?.as_str()
}

/// The public members of an `impl` block, split by kind.
pub fn impl_members<'a>(
    krate: &'a Crate,
    imp: &Value,
    want: &str,
) -> Vec<&'a Value> {
    let Some(items) = imp.get("items").and_then(Value::as_array) else {
        return Vec::new();
    };
    items
        .iter()
        .filter_map(|id| krate.item(&id_key(id)?))
        .filter(|it| Crate::kind(it) == Some(want) && Crate::is_public(it))
        .collect()
}
