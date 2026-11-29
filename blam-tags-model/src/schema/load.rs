//! Reading a game's group files into a [`GameSchema`].

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde_json::Value;

use super::*;
use crate::markup;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Kind {
    Struct,
    Block,
    Array,
    List,
    Data,
    Resource,
    Interop,
}

impl Kind {
    fn section(self) -> &'static str {
        match self {
            Kind::Struct => "structs",
            Kind::Block => "blocks",
            Kind::Array => "arrays",
            Kind::List => "enums_flags",
            Kind::Data => "datas",
            Kind::Resource => "resources",
            Kind::Interop => "interops",
        }
    }
}

/// One definition as found in one file, before identical ones are merged.
struct RawItem {
    kind: Kind,
    name: String,
    file: usize,
    value: Value,
    /// What the definition references, positionally (`None` where a field
    /// references nothing or the name didn't resolve).
    refs: Vec<Option<usize>>,
    /// Halo 3 on: the struct's guid, which decides identity by itself.
    guid: Option<String>,
}

struct GroupFile {
    name: String,
    json: Value,
    parent: Option<usize>,
}

struct Loader {
    files: Vec<GroupFile>,
    items: Vec<RawItem>,
    by_key: HashMap<(usize, Kind, String), usize>,
    report: Vec<String>,
    unresolved: BTreeMap<String, usize>,
}

fn str_of(v: &Value, key: &str) -> Option<String> {
    v.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn u64_of(v: &Value, key: &str) -> Option<u64> {
    v.get(key).and_then(Value::as_u64)
}

fn is_zero_guid(g: &str) -> bool {
    g.bytes().all(|b| b == b'0')
}

/// The kind of definition a field of `ty` names.
fn referenced_kind(ty: FieldType) -> Option<Kind> {
    use FieldType as F;
    Some(match ty {
        F::Struct => Kind::Struct,
        F::Block => Kind::Block,
        F::Array => Kind::Array,
        t if t.is_enum() || t.is_flags() => Kind::List,
        F::CharBlockIndex | F::ShortBlockIndex | F::LongBlockIndex => Kind::Block,
        t if t.is_block_flags() => Kind::Block,
        F::Data => Kind::Data,
        F::TagResource => Kind::Resource,
        F::TagInterop => Kind::Interop,
        _ => return None,
    })
}

impl Loader {
    /// The file in `file`'s parent chain that defines `name`, first match.
    fn defining_file(&self, file: usize, kind: Kind, name: &str) -> Option<usize> {
        let mut at = Some(file);
        let mut guard = 0;
        while let Some(f) = at {
            if self.files[f].json.get(kind.section()).and_then(|s| s.get(name)).is_some() {
                return Some(f);
            }
            at = self.files[f].parent;
            guard += 1;
            if guard > 16 {
                break;
            }
        }
        None
    }

    fn resolve(&mut self, file: usize, kind: Kind, name: &str) -> Option<usize> {
        let defining = self.defining_file(file, kind, name)?;
        let key = (defining, kind, name.to_owned());
        if let Some(&i) = self.by_key.get(&key) {
            return Some(i);
        }
        let value = self.files[defining].json[kind.section()][name].clone();
        let guid = match kind {
            Kind::Struct => str_of(&value, "guid").filter(|g| !is_zero_guid(g)),
            _ => None,
        };
        let index = self.items.len();
        self.items.push(RawItem { kind, name: name.to_owned(), file: defining, value: value.clone(), refs: Vec::new(), guid });
        self.by_key.insert(key, index);
        let mut refs = Vec::new();
        match kind {
            Kind::Struct => {
                for field in value.get("fields").and_then(Value::as_array).into_iter().flatten() {
                    let ty = str_of(field, "type").and_then(|t| FieldType::from_name(&t));
                    let target = field.get("definition").and_then(Value::as_str);
                    let r = match (ty.and_then(referenced_kind), target) {
                        (Some(k), Some(t)) => {
                            let r = self.resolve(defining, k, t);
                            // Block indices may name a block another group owns.
                            if r.is_none() && !matches!(ty, Some(t) if t.is_block_index() || t.is_block_flags()) {
                                *self.unresolved.entry(format!("{} {t}", k.section())).or_default() += 1;
                            }
                            r
                        }
                        _ => None,
                    };
                    refs.push(r);
                }
            }
            Kind::Block | Kind::Array | Kind::Resource | Kind::Interop => {
                let target = str_of(&value, "struct").or_else(|| str_of(&value, "definition"));
                let r = target.and_then(|t| self.resolve(defining, Kind::Struct, &t));
                if r.is_none() {
                    self.report.push(format!("{} {name}: element struct doesn't resolve", kind.section()));
                }
                refs.push(r);
            }
            Kind::List | Kind::Data => {}
        }
        self.items[index].refs = refs;
        Some(index)
    }
}

/// Merge raw items that are the same definition: same kind, name and
/// contents, referencing items that are themselves the same — refined until
/// nothing splits. Structs with a guid are one class per guid regardless.
fn merge_identical(items: &[RawItem]) -> Vec<usize> {
    let mut class: Vec<usize> = Vec::with_capacity(items.len());
    let mut ids: HashMap<String, usize> = HashMap::new();
    for item in items {
        let key = match &item.guid {
            Some(g) => format!("g {g}"),
            None => format!("{:?} {} {}", item.kind, item.name, item.value),
        };
        let n = ids.len();
        class.push(*ids.entry(key).or_insert(n));
    }
    loop {
        let mut next_ids: HashMap<(usize, Vec<Option<usize>>), usize> = HashMap::new();
        let next: Vec<usize> = items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let refs = if item.guid.is_some() { Vec::new() } else { item.refs.iter().map(|r| r.map(|r| class[r])).collect() };
                let n = next_ids.len();
                *next_ids.entry((class[i], refs)).or_insert(n)
            })
            .collect();
        let before = class.iter().collect::<HashSet<_>>().len();
        let after = next_ids.len();
        class = next;
        if after == before {
            return class;
        }
    }
}

pub(super) fn load(definitions: &Path, game: Game) -> Result<GameSchema, String> {
    let dir = definitions.join(game.dir());
    let tag_index: HashMap<String, String> = std::fs::read_to_string(dir.join("_meta.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|j| j.get("tag_index").and_then(Value::as_object).cloned())
        .map(|m| m.into_iter().filter_map(|(k, v)| Some((k, v.as_str()?.to_owned()))).collect())
        .unwrap_or_default();
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with('_'))
        .collect();
    paths.sort();
    let mut files = Vec::new();
    for path in &paths {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        files.push(GroupFile { name, json, parent: None });
    }
    let by_name: HashMap<String, usize> = files.iter().enumerate().map(|(i, f)| (f.name.clone(), i)).collect();
    let parent_names: Vec<Option<String>> = files
        .iter()
        .map(|f| {
            let p = str_of(&f.json, "parent_tag").filter(|p| !p.is_empty())?;
            Some(tag_index.get(&p).cloned().unwrap_or(p))
        })
        .collect();
    for (f, p) in files.iter_mut().zip(&parent_names) {
        f.parent = p.as_ref().and_then(|p| by_name.get(p).copied());
    }
    let mut loader = Loader { files, items: Vec::new(), by_key: HashMap::new(), report: Vec::new(), unresolved: BTreeMap::new() };

    // Every group's root, then everything each file defines (some structs —
    // old H2 versions, unreferenced helpers — hang off nothing).
    let mut roots = Vec::new();
    for f in 0..loader.files.len() {
        let block = str_of(&loader.files[f].json, "block");
        let root = block.as_deref().and_then(|b| loader.resolve(f, Kind::Block, b));
        if root.is_none() {
            loader.report.push(format!("group {}: root block doesn't resolve", loader.files[f].name));
        }
        roots.push(root);
    }
    for f in 0..loader.files.len() {
        for kind in [Kind::Struct, Kind::Block, Kind::Array, Kind::List, Kind::Data, Kind::Resource, Kind::Interop] {
            let names: Vec<String> = loader.files[f]
                .json
                .get(kind.section())
                .and_then(Value::as_object)
                .map(|m| m.keys().cloned().collect())
                .unwrap_or_default();
            for name in names {
                loader.resolve(f, kind, &name);
            }
        }
    }

    let class = merge_identical(&loader.items);
    // A guid's representative: the copy in the file it is the root of, else
    // the first.
    let mut root_guid_owner: HashMap<String, usize> = HashMap::new();
    for root in roots.iter().flatten() {
        if let Some(Some(s)) = loader.items[*root].refs.first() {
            if let Some(g) = &loader.items[*s].guid {
                root_guid_owner.entry(g.clone()).or_insert(loader.items[*root].file);
            }
        }
    }
    let mut representative: BTreeMap<usize, usize> = BTreeMap::new();
    for (i, item) in loader.items.iter().enumerate() {
        let c = class[i];
        match representative.get(&c) {
            None => {
                representative.insert(c, i);
            }
            Some(&r) => {
                if let Some(g) = &item.guid {
                    if root_guid_owner.get(g) == Some(&item.file) && loader.items[r].file != item.file {
                        representative.insert(c, i);
                    }
                }
            }
        }
    }
    // Guid conflicts worth knowing about.
    let mut seen_content: HashMap<usize, String> = HashMap::new();
    let mut conflicts = BTreeMap::new();
    for (i, item) in loader.items.iter().enumerate() {
        if item.guid.is_none() {
            continue;
        }
        let fields = item.value.get("fields").map(Value::to_string).unwrap_or_default();
        match seen_content.get(&class[i]) {
            Some(f) if *f != fields => {
                conflicts.insert(item.name.clone(), loader.files[item.file].name.clone());
            }
            Some(_) => {}
            None => {
                seen_content.insert(class[i], fields);
            }
        }
    }
    for (name, file) in conflicts {
        loader.report.push(format!("struct {name}: same guid, different fields in {file}.json; kept the owning group's"));
    }

    // Final ids, per kind, in order of first appearance.
    let mut final_id: HashMap<usize, u32> = HashMap::new();
    let mut counts: HashMap<Kind, u32> = HashMap::new();
    let mut order: Vec<usize> = Vec::new();
    for i in 0..loader.items.len() {
        let c = class[i];
        if final_id.contains_key(&c) {
            continue;
        }
        let kind = loader.items[i].kind;
        let n = counts.entry(kind).or_insert(0);
        final_id.insert(c, *n);
        *n += 1;
        order.push(representative[&c]);
    }
    let id_of = |raw: usize| final_id[&class[raw]];

    let mut schema = GameSchema {
        game,
        groups: Vec::new(),
        structs: Vec::new(),
        blocks: Vec::new(),
        arrays: Vec::new(),
        lists: Vec::new(),
        datas: Vec::new(),
        resources: Vec::new(),
        interops: Vec::new(),
        report: std::mem::take(&mut loader.report),
    };
    for &raw in &order {
        let item = &loader.items[raw];
        let v = &item.value;
        let struct_ref = || item.refs.first().copied().flatten().map(id_of).unwrap_or(u32::MAX);
        match item.kind {
            Kind::Struct => {
                let mut fields = Vec::new();
                for (k, f) in v.get("fields").and_then(Value::as_array).into_iter().flatten().enumerate() {
                    let ty_name = str_of(f, "type").unwrap_or_default();
                    let Some(ty) = FieldType::from_name(&ty_name) else {
                        schema.report.push(format!("struct {}: unknown field type {ty_name}", item.name));
                        continue;
                    };
                    let raw_name = str_of(f, "name");
                    let name = markup::parse(raw_name.as_deref().unwrap_or(""));
                    let definition = f.get("definition").cloned().unwrap_or(Value::Null);
                    let target = item.refs.get(k).copied().flatten().map(id_of);
                    let def = field_def(ty, &definition, target);
                    fields.push(GameField {
                        ty,
                        raw_name,
                        name,
                        def,
                        offset: 0,
                        size: 0,
                        group_tag: str_of(f, "group_tag"),
                        string_editor: str_of(f, "string_editor"),
                        index_target: f.get("index_target").cloned(),
                    });
                }
                schema.structs.push(GameStruct {
                    name: item.name.clone(),
                    guid: item.guid.clone(),
                    size: 0,
                    declared_size: u64_of(v, "size").unwrap_or(0) as u32,
                    size_string: str_of(v, "size_string"),
                    source_file: str_of(v, "source_file"),
                    flags: u64_of(v, "flags"),
                    fields,
                    versions: Vec::new(),
                    version_of: None,
                    groups: Vec::new(),
                });
            }
            Kind::Block => schema.blocks.push(GameBlock {
                name: item.name.clone(),
                structure: struct_ref(),
                max_count: u64_of(v, "max_count").unwrap_or(0) as u32,
                max_count_string: str_of(v, "max_count_string"),
            }),
            Kind::Array => schema.arrays.push(GameArray {
                name: item.name.clone(),
                structure: struct_ref(),
                count: u64_of(v, "count").unwrap_or(0) as u32,
                count_string: str_of(v, "count_string"),
            }),
            Kind::List => {
                let raw: Vec<String> = v
                    .get("options")
                    .and_then(Value::as_array)
                    .map(|o| o.iter().map(|x| x.as_str().unwrap_or("").to_owned()).collect())
                    .unwrap_or_default();
                schema.lists.push(GameList {
                    name: item.name.clone(),
                    options: raw.iter().map(|o| markup::parse(o)).collect(),
                    raw,
                    source_file: str_of(v, "source_file"),
                });
            }
            Kind::Data => schema.datas.push(GameData {
                name: item.name.clone(),
                flags: u64_of(v, "flags").unwrap_or(0) as u32,
                alignment_bits: u64_of(v, "alignment_bits").unwrap_or(0) as u32,
                max_size: u64_of(v, "max_size").unwrap_or(0),
            }),
            Kind::Resource => schema.resources.push(GameResource {
                name: item.name.clone(),
                flags: u64_of(v, "flags").unwrap_or(0) as u32,
                structure: struct_ref(),
            }),
            Kind::Interop => schema.interops.push(GameInterop {
                name: item.name.clone(),
                guid: str_of(v, "guid").filter(|g| !is_zero_guid(g)),
                structure: struct_ref(),
            }),
        }
    }

    for (f, root) in roots.iter().enumerate() {
        let Some(root) = root else { continue };
        let json = &loader.files[f].json;
        schema.groups.push(GameGroup {
            name: loader.files[f].name.clone(),
            tag: str_of(json, "tag").unwrap_or_default(),
            parent: parent_names[f].clone(),
            version: u64_of(json, "version").unwrap_or(0) as u32,
            flags: u64_of(json, "flags").unwrap_or(0) as u32,
            root: id_of(*root),
        });
    }

    // Halo 2's versioned structs.
    for f in 0..loader.files.len() {
        let Some(versions) = loader.files[f].json.get("struct_versions").and_then(Value::as_object).cloned() else { continue };
        for (base, table) in versions {
            let Some(base_raw) = loader.by_key.get(&(loader.defining_file(f, Kind::Struct, &base).unwrap_or(f), Kind::Struct, base.clone())).copied() else {
                continue;
            };
            let base_id = id_of(base_raw);
            let mut list: Vec<(u32, String)> = table
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(k, v)| Some((k.parse().ok()?, v.as_str()?.to_owned())))
                .collect();
            list.sort();
            let mut olds = Vec::new();
            for (number, name) in list {
                if name == base {
                    continue;
                }
                let Some(raw) = loader.defining_file(f, Kind::Struct, &name).and_then(|d| loader.by_key.get(&(d, Kind::Struct, name.clone())).copied()) else {
                    schema.report.push(format!("struct {base}: version {number} ({name}) doesn't resolve"));
                    continue;
                };
                let id = id_of(raw);
                schema.structs[id as usize].version_of = Some((base_id, number));
                olds.push(id);
            }
            let s = &mut schema.structs[base_id as usize];
            if s.versions.is_empty() {
                s.versions = olds;
            }
        }
    }

    for (name, n) in &loader.unresolved {
        schema.report.push(format!("unresolved {name} (×{n})"));
    }
    compute_sizes(&mut schema);
    mark_groups(&mut schema);
    Ok(schema)
}

fn field_def(ty: FieldType, definition: &Value, target: Option<u32>) -> FieldDef {
    use FieldType as F;
    let name = definition.as_str().map(str::to_owned);
    match ty {
        F::Struct => target.map(FieldDef::Struct).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        F::Block => target.map(FieldDef::Block).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        F::Array => target.map(FieldDef::Array).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        F::Data => target.map(FieldDef::Data).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        F::TagResource => target.map(FieldDef::Resource).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        F::TagInterop => target.map(FieldDef::Interop).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        t if t.is_enum() || t.is_flags() => target.map(FieldDef::List).unwrap_or_else(|| FieldDef::Unresolved(name.unwrap_or_default())),
        F::CharBlockIndex | F::ShortBlockIndex | F::LongBlockIndex => FieldDef::IndexedBlock { block: target, name: name.unwrap_or_default() },
        t if t.is_block_flags() => FieldDef::IndexedBlock { block: target, name: name.unwrap_or_default() },
        F::CustomCharBlockIndex | F::CustomShortBlockIndex | F::CustomLongBlockIndex => match name {
            Some(n) => FieldDef::CustomSearch(n),
            None => FieldDef::None,
        },
        F::Pad | F::UselessPad | F::Skip => FieldDef::Bytes(definition.as_u64().unwrap_or(0) as u32),
        F::Explanation => name.map(FieldDef::Text).unwrap_or(FieldDef::None),
        F::TagReference => FieldDef::Reference {
            flags: definition.get("flags").and_then(Value::as_u64).unwrap_or(0) as u32,
            allowed: definition
                .get("allowed")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).map(str::to_owned).collect())
                .unwrap_or_default(),
        },
        _ if definition.get("min").is_some() && definition.get("max").is_some() => FieldDef::Slider {
            min: definition["min"].as_f64().unwrap_or(0.0),
            max: definition["max"].as_f64().unwrap_or(0.0),
            step: definition.get("step").and_then(Value::as_f64).unwrap_or(0.0),
        },
        _ if definition.is_null() => FieldDef::None,
        _ => FieldDef::Other(definition.clone()),
    }
}

/// Field sizes and offsets, and each struct's size checked against the
/// declared one.
fn compute_sizes(schema: &mut GameSchema) {
    fn size_of(schema: &mut GameSchema, s: StructId, visiting: &mut HashSet<StructId>, done: &mut HashSet<StructId>) -> u32 {
        if done.contains(&s) || !visiting.insert(s) {
            return schema.structs[s as usize].size;
        }
        let mut offset = 0;
        for k in 0..schema.structs[s as usize].fields.len() {
            let (ty, def) = {
                let f = &schema.structs[s as usize].fields[k];
                (f.ty, f.def.clone())
            };
            let size = match (ty.fixed_size(), &def) {
                (Some(n), _) => n,
                (None, FieldDef::Bytes(n)) => *n,
                (None, FieldDef::Struct(inner)) => size_of(schema, *inner, visiting, done),
                (None, FieldDef::Array(a)) => {
                    let (inner, count) = (schema.arrays[*a as usize].structure, schema.arrays[*a as usize].count);
                    if inner == u32::MAX { 0 } else { size_of(schema, inner, visiting, done) * count }
                }
                _ => 0,
            };
            let f = &mut schema.structs[s as usize].fields[k];
            f.offset = offset;
            f.size = size;
            offset += size;
        }
        schema.structs[s as usize].size = offset;
        visiting.remove(&s);
        done.insert(s);
        offset
    }
    let (mut visiting, mut done) = (HashSet::new(), HashSet::new());
    for s in 0..schema.structs.len() as u32 {
        size_of(schema, s, &mut visiting, &mut done);
    }
    let wrong: Vec<String> = schema
        .structs
        .iter()
        .filter(|s| s.size != s.declared_size)
        .map(|s| format!("struct {}: fields sum to {} bytes, declared {}", s.name, s.size, s.declared_size))
        .collect();
    schema.report.extend(wrong);
}

/// Which groups reach each struct.
fn mark_groups(schema: &mut GameSchema) {
    for g in 0..schema.groups.len() {
        let root = schema.root_struct(&schema.groups[g]);
        let name = schema.groups[g].name.clone();
        let mut stack = vec![root];
        let mut seen = HashSet::new();
        while let Some(s) = stack.pop() {
            if s == u32::MAX || !seen.insert(s) {
                continue;
            }
            schema.structs[s as usize].groups.push(name.clone());
            for f in &schema.structs[s as usize].fields {
                if let Some(inner) = schema.element_struct(f) {
                    stack.push(inner);
                }
            }
            stack.extend(schema.structs[s as usize].versions.iter().copied());
        }
    }
}
