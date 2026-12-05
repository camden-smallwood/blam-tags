use super::*;
use crate::monolithic::MonolithicCache;

mod analyze;
mod resources;
mod templates;
mod fields;
mod walk;
mod reshape;
mod references;
mod materials;
mod safety;
mod groups;
mod aliases;
mod values;
mod pairs;
mod catalog;
mod routing;
mod report;
mod chain_sweep;
mod group_alias;
mod per_game_group_names;
mod embedded_catalog;
mod compiled_shader_groups;
mod schema_markup_scope;
mod x360_shared;

/// A tag out of an Xbox 360 monolithic build, converted into the PC kit of the
/// same engine.
///
/// This is the pair `conversion_pair_supported` refuses on purpose everywhere
/// else: a profile to itself. It is legal here only because the source is
/// big-endian, which is the one case where "Reach to Reach" is real work. See
/// `analyze_conversion_inner`.
mod x360;

/// [`analyze`] with the default options, the target's templates indexed
/// from `target_tags_root` when one is given. The tests' stand-in for the
/// deprecated `analyze_conversion`, which built the index the same way.
fn analyze_with_kit(
    source: &TagFile,
    source_game: &str,
    target_game: &str,
    definitions_root: &Path,
    target_tags_root: Option<&Path>,
) -> Result<TagConversionDraft, String> {
    let native_templates = match target_tags_root {
        Some(root) => {
            let target_groups = GameTagIndex::load_cached(definitions_root, target_game)?;
            Some(NativeTemplateIndex::build(root, &target_groups))
        }
        None => None,
    };
    analyze(
        source,
        source_game,
        target_game,
        definitions_root,
        native_templates.as_ref(),
        &ConversionOptions::default(),
    )
}

/// Where a scratch kit for a test lives. Named by process and clock so
/// parallel test threads cannot collide.
fn scratch(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "blam_convert_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

/// Runs `body` against a context with nothing loaded but the catalog:
/// enough for passes that read only the group, the games and the report.
pub(super) fn with_bare_context(
    group: &str,
    source_game: &str,
    target_game: &str,
    body: impl FnOnce(&mut ConversionContext<'_>),
) {
    let catalog = ConversionMappingCatalog::load().expect("the shipped catalog");
    with_bare_context_and_catalog(group, source_game, target_game, catalog, body);
}

/// [`with_bare_context`] with a catalog of the test's own, such as the
/// shipped one with a rule taken out.
fn with_bare_context_and_catalog(
    group: &str,
    source_game: &str,
    target_game: &str,
    catalog: &ConversionMappingCatalog,
    body: impl FnOnce(&mut ConversionContext<'_>),
) {
    let groups = GameTagIndex::default();
    let aliases = SchemaFieldAliases::default();
    let root = locate_definitions_root();
    let mut context = ConversionContext {
        source_groups: &groups,
        target_groups: &groups,
        source_field_aliases: &aliases,
        target_field_aliases: &aliases,
        mapping_catalog: catalog,
        definitions_root: &root,
        native_templates: None,
        source_game,
        target_game,
        group_name: group,
        report: TagConversionReport::default(),
        companion_tags: Vec::new(),
        fatal_error: None,
        root_matches: 0,
        wire_identical: HashMap::new(),
        match_plans: HashMap::new(),
        payloads_left_behind: Vec::new(),
        resources_left_behind: Vec::new(),
        trace_field: None,
    };
    body(&mut context);
}

#[derive(Clone)]
struct LeafSeed {
    ordinal: usize,
    field_type: TagFieldType,
    option: Option<String>,
}

fn first_direct_leaf(tag: &TagFile, wanted: impl Fn(TagFieldType) -> bool) -> LeafSeed {
    tag.root()
        .fields()
        .enumerate()
        .find_map(|(ordinal, field)| {
            wanted(field.field_type()).then(|| {
                let option = match field.options() {
                    Some(TagOptions::Enum { names, .. }) => {
                        names.get(1).or(names.first()).map(|s| (*s).to_owned())
                    }
                    Some(TagOptions::Flags(options)) => {
                        options.first().map(|option| option.name.to_owned())
                    }
                    None => None,
                };
                LeafSeed {
                    ordinal,
                    field_type: field.field_type(),
                    option,
                }
            })
        })
        .expect("expected direct field type")
}

fn seed_weapon_fields(tag: &mut TagFile) {
    let reference =
        first_direct_leaf(tag, |field_type| field_type == TagFieldType::TagReference);
    tag.root_mut()
        .field_at_mut(reference.ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((
                u32::from_be_bytes(*b"effe"),
                "objects\\test\\icon".to_owned(),
            )),
        }))
        .unwrap();

    let real = first_direct_leaf(tag, is_real_scalar);
    tag.root_mut()
        .field_at_mut(real.ordinal)
        .unwrap()
        .set(real_field_value(real.field_type, 0.625))
        .unwrap();

    let enumeration = first_direct_leaf(tag, is_enum_type);
    let enum_name = enumeration.option.unwrap();
    let enum_value = match enumeration.field_type {
        TagFieldType::CharEnum => TagFieldData::CharEnum {
            value: 1,
            name: Some(enum_name),
        },
        TagFieldType::ShortEnum => TagFieldData::ShortEnum {
            value: 1,
            name: Some(enum_name),
        },
        TagFieldType::LongEnum => TagFieldData::LongEnum {
            value: 1,
            name: Some(enum_name),
        },
        _ => unreachable!(),
    };
    tag.root_mut()
        .field_at_mut(enumeration.ordinal)
        .unwrap()
        .set(enum_value)
        .unwrap();

    let flags = first_direct_leaf(tag, is_flags_type);
    let flag_name = flags.option.unwrap();
    let flag_value = match flags.field_type {
        TagFieldType::ByteFlags => TagFieldData::ByteFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        TagFieldType::WordFlags => TagFieldData::WordFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        TagFieldType::LongFlags => TagFieldData::LongFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        _ => unreachable!(),
    };
    tag.root_mut()
        .field_at_mut(flags.ordinal)
        .unwrap()
        .set(flag_value)
        .unwrap();

    let string_id = first_direct_leaf(tag, is_string_id_type);
    let string_value = if string_id.field_type == TagFieldType::StringId {
        TagFieldData::StringId(StringIdData {
            string: "converted-label".to_owned(),
        })
    } else {
        TagFieldData::OldStringId(StringIdData {
            string: "converted-label".to_owned(),
        })
    };
    tag.root_mut()
        .field_at_mut(string_id.ordinal)
        .unwrap()
        .set(string_value)
        .unwrap();

    let magazines = tag
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| {
            field.field_type() == TagFieldType::Block
                && clean_field_key(field.name()) == "magazines"
        })
        .map(|(ordinal, _)| ordinal)
        .expect("weapon has magazines block");
    let mut root = tag.root_mut();
    let mut field = root.field_at_mut(magazines).unwrap();
    let mut block = field.as_block_mut().unwrap();
    block.add_element();
}

/// Total bytes across every `data` blob in a tag.
///
/// A bitmap's pixels live in one of these, so this is "is the image still
/// here?" reduced to a number that survives the field being renamed between
/// engines.
pub fn blob_bytes(tag: &TagFile) -> usize {
    fn walk(value: TagStruct<'_>, total: &mut usize) {
        for field in value.fields() {
            if let Some(TagFieldData::Data(bytes)) = field.value() { *total += bytes.len() }
            if let Some(nested) = field.as_struct() {
                walk(nested, total);
            }
            if let Some(block) = field.as_block() {
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(element, total);
                    }
                }
            }
        }
    }
    let mut total = 0;
    walk(tag.root(), &mut total);
    total
}

/// An editing kit's `tags` directory, from `env_var` naming the kit root.
/// `_kit` is the kit's name, kept so call sites read as they did when this
/// also searched Steam libraries for it; kits come from the environment
/// only now.
pub fn kit_tags(env_var: &str, _kit: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os(env_var) else {
        eprintln!("skipped: no {env_var}");
        return None;
    };
    let tags = PathBuf::from(root).join("tags");
    assert!(tags.is_dir(), "{env_var} names no kit root with a tags folder: {}", tags.display());
    Some(tags)
}

/// Tags this harness wrote itself.
///
/// `baboon_converted` lives inside the kit's own `tags` tree and sorts early,
/// so an unfiltered alphabetical scan picks a *converted* tag as the "stock"
/// source and silently measures a double conversion. That is exactly what
/// happened: scanning H3EK for `.particle` returned
/// `baboon_converted/halo2_mcc/burst_large.particle`.
pub fn is_generated_output(path: &Path) -> bool {
    path.components()
        .any(|component| component.as_os_str().eq_ignore_ascii_case("baboon_converted"))
}

/// Every file with `extension` under `root`, sorted so a scan is repeatable.
pub fn tags_with_extension(root: &Path, extension: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = walk_files(root)
        .into_iter()
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some(extension))
        .filter(|path| !is_generated_output(path))
        .collect();
    out.sort();
    out
}

/// Every scalar number under `value`, keyed by cleaned field name, as
/// `(rendered value, comparable number, type name)`.
///
/// Keyed by name rather than path on purpose. Source and target paths differ
/// wherever a struct was renamed or reparented, so a path-keyed diff reports
/// the whole tag as changed and tells us nothing. A name that occurs exactly
/// once on each side is unambiguous, and that subset is large enough to catch
/// a value landing in the wrong place.
fn collect_numbers(value: TagStruct<'_>, into: &mut Vec<(String, f64, &'static str)>) {
    collect_numbers_at(value, "", into);
}

/// Walk every number under `value`, keyed by an index-qualified path of
/// cleaned field names.
///
/// Struct *names* are deliberately not part of the key — only field names —
/// because a reparented or renamed struct changes the name chain without
/// changing where the value belongs. Block indices *are* part of it, since a
/// value landing in the wrong element is exactly the failure being hunted.
fn collect_numbers_at(
    value: TagStruct<'_>,
    prefix: &str,
    into: &mut Vec<(String, f64, &'static str)>,
) {
    for field in value.fields() {
        let key = clean_field_key(field.name());
        let path = if key.is_empty() {
            prefix.to_owned()
        } else if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}/{key}")
        };
        if let Some(data) = field.value() {
            let number = match &data {
                TagFieldData::Real(v) | TagFieldData::Angle(v) => Some((*v as f64, "real")),
                _ => data.integer().map(|v| (v as f64, "integer")),
            };
            if let Some((number, kind)) = number
                && !key.is_empty()
            {
                into.push((path.clone(), number, kind));
            }
        }
        if let Some(child) = field.as_struct() {
            collect_numbers_at(child, &path, into);
        }
        if let Some(block) = field.as_block() {
            // A curve held as a block of bytes is measured by `curves_carried`,
            // not here. Counting its bytes as numbers makes a perfect curve
            // transfer look like total loss, because the target holds the same
            // bytes in one opaque blob with no numeric fields at all.
            if key == "data" && block.definition().struct_definition().size() == 1 {
                continue;
            }
            for (index, element) in block.iter().enumerate() {
                collect_numbers_at(element, &format!("{path}[{index}]"), into);
            }
        }
        if let Some(array) = field.as_array() {
            for (index, element) in array.iter().enumerate() {
                collect_numbers_at(element, &format!("{path}[{index}]"), into);
            }
        }
    }
}

/// Total bytes of `mapping_function` curve under `value`, counting both
/// spellings: a `data` blob declared as function data, and a block of
/// one-byte elements named `data`.
///
/// Needed because [`collect_numbers`] cannot see across the two spellings —
/// Halo 2's curve is 1,180 individually-numbered bytes and Halo 3's is one
/// opaque blob, so a number-count diff reports a *perfect* curve transfer as
/// total loss. Counting bytes is the comparison that means something.
fn curve_blobs(value: TagStruct<'_>, into: &mut Vec<Vec<u8>>) {
    for field in value.fields() {
        if field.is_function_data()
            && let Some(bytes) = field.as_data()
            && !bytes.is_empty()
        {
            into.push(bytes.to_vec());
        }
        if let Some(child) = field.as_struct() {
            curve_blobs(child, into);
        }
        if let Some(block) = field.as_block() {
            if clean_field_key(field.name()) == "data"
                && block.definition().struct_definition().size() == 1
            {
                let mut bytes = Vec::with_capacity(block.len());
                for element in block.iter() {
                    let byte = element
                        .fields()
                        .find_map(|f| f.value())
                        .and_then(|v| v.integer())
                        .unwrap_or(0);
                    bytes.push(byte as u8);
                }
                if !bytes.is_empty() {
                    into.push(bytes);
                }
                continue;
            }
            for element in block.iter() {
                curve_blobs(element, into);
            }
        }
        if let Some(array) = field.as_array() {
            for element in array.iter() {
                curve_blobs(element, into);
            }
        }
    }
}

/// `(source curves, of those that arrived verbatim in the target)`.
///
/// A byte count alone cannot answer this: the engine seeds every empty
/// `function_definition_data` field with a 32-byte default curve, so a tag
/// that transferred nothing still reports plenty of curve bytes. Matching the
/// blobs is what distinguishes a carried curve from a default one.
fn curves_carried(source: TagStruct<'_>, target: TagStruct<'_>) -> (usize, usize) {
    let mut before = Vec::new();
    curve_blobs(source, &mut before);
    let mut after = Vec::new();
    curve_blobs(target, &mut after);
    // A curve that crossed a header-layout boundary is 4 bytes longer or
    // shorter than it started, so match against both spellings.
    let carried = before
        .iter()
        .filter(|bytes| {
            let promoted = retarget_function_bytes(bytes, false, true);
            let demoted = retarget_function_bytes(bytes, true, false);
            after.iter().any(|candidate| {
                candidate == *bytes
                    || Some(candidate.clone()) == promoted
                    || Some(candidate.clone()) == demoted
            })
        })
        .count();
    (before.len(), carried)
}

/// Names that occur exactly once in `numbers`, so a diff against them is
/// unambiguous.
fn unique_numbers(
    numbers: &[(String, f64, &'static str)],
) -> HashMap<String, (f64, &'static str)> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (key, _, _) in numbers {
        *counts.entry(key.as_str()).or_default() += 1;
    }
    numbers
        .iter()
        .filter(|(key, _, _)| counts.get(key.as_str()) == Some(&1))
        .map(|(key, number, kind)| (key.clone(), (*number, *kind)))
        .collect()
}

fn issue(kind: ConversionIssueKind, path: &str) -> ConversionIssue {
    ConversionIssue { kind, path: path.to_owned(), message: String::new() }
}

/// The first real-scalar field anywhere under `value` whose cleaned name is
/// `key`, as `(f32, TagFieldType)`.
fn find_real_by_key(value: TagStruct<'_>, key: &str) -> Option<(f32, TagFieldType)> {
    for field in value.fields() {
        if clean_field_key(field.name()) == key
            && is_real_scalar(field.field_type())
            && let Some(number) = field.value().as_ref().and_then(real_value)
        {
            return Some((number, field.field_type()));
        }
        if let Some(child) = field.as_struct()
            && let Some(found) = find_real_by_key(child, key)
        {
            return Some(found);
        }
        if let Some(block) = field.as_block() {
            for element in block.iter() {
                if let Some(found) = find_real_by_key(element, key) {
                    return Some(found);
                }
            }
        }
        if let Some(array) = field.as_array() {
            for element in array.iter() {
                if let Some(found) = find_real_by_key(element, key) {
                    return Some(found);
                }
            }
        }
    }
    None
}
