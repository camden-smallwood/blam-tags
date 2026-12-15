//! Kit corpus counts that decide audit rows, one mode per question.
//!
//!   cargo run --release -p blam-tags --example corpus_census -- <mode> <kit root>...
//!
//! A census, not a test: it counts and prints, and asserts nothing. A mode
//! that finds no input at all prints `skipped:` and exits nonzero, so a run
//! with a wrong kit path cannot pass for a run that found nothing.
//!
//! Modes:
//!
//! - `simple-bit <kit root>` (E01-a-S6-01). For every MCC tag in the kit,
//!   walks the `tgbl` chunks the way the reader does and compares each
//!   block's stored flags bit 0 (simple shape) with
//!   [`TagLayout::get_struct_expected_children`]`== 0` for the block's element
//!   struct, per block definition, split into empty and non-empty blocks.
//!   The walk reads the file's own `blay` layout and mirrors
//!   `TagStructData::read`/`read_sub_chunks`, because the stored bit is not
//!   exposed through the tag API.
//! - `conversion-counts <source kit root> <target kit root>` (E02-b-S3-02,
//!   E02-b-S3-05, E02-b-S8-06). Converts every Halo 3 `particle` in the
//!   source kit to Halo Reach, starting from the target kit's template as the
//!   app does, and counts: render methods whose converted `definition`
//!   differs from the template's at the same path (and how many of those were
//!   padded to the template's option count); `(group, tag)` references whose
//!   target count falls below the source count while the set check passes
//!   (the many-to-one merges a per-path multiset would turn into refusals);
//!   and unmatched non-empty `data` blobs, the ones that would reach
//!   `payloads_left_behind` if the unmatched-field fallback recorded them.
//! - `mirror-instances <kit root>...` (WP13b-S1-06). Structure BSP
//!   `instanced geometry instances` with `scale < 0` or a basis determinant
//!   `< 0`, over each kit given.
//! - `material-shader-registers <kit root>` (WP06-a-S9-01). Halo 4
//!   `material_shader` parameters of type `real` with `register count >= 2`.

use std::collections::{BTreeMap, HashMap};
use std::io::{BufReader, Cursor, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use blam_tags::convert::{
    analyze, clean_field_key, collect_reference_values, read_tag_for_conversion, ConversionIssueKind,
    ConversionOptions, GameTagIndex, LossPolicy, NativeTemplateIndex, ReferenceValue,
};
use blam_tags::tag_files::tag_fields::{TagFieldData, TagFieldType};
use blam_tags::tag_files::files::{walk_files, WalkOptions};
use blam_tags::material::{MaterialParameterType, MaterialShader};
use blam_tags::{Endian, TagFieldPath, TagFile, TagLayout, TagStruct};

fn usage() -> ! {
    eprintln!(
        "usage: corpus_census <mode> <kit root>...\n  modes: simple-bit <kit>, conversion-counts <h3 kit> <reach kit>,\n         mirror-instances <kit>..., material-shader-registers <h4 kit>"
    );
    std::process::exit(2);
}

/// Every file under `<kit>/tags` with one of `extensions` (empty: every file).
fn kit_files(kit: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    walk_files(&kit.join("tags"), &WalkOptions { extensions })
}

fn skipped(reason: &str) -> ! {
    println!("skipped: {reason}");
    std::process::exit(1);
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(mode) = args.first() else { usage() };
    let kits: Vec<PathBuf> = args[1..].iter().map(PathBuf::from).collect();
    if kits.is_empty() {
        usage();
    }
    for kit in &kits {
        if !kit.join("tags").is_dir() {
            skipped(&format!("{} has no tags folder (a kit root is wanted)", kit.display()));
        }
    }
    match mode.as_str() {
        "simple-bit" => simple_bit(&kits[0]),
        "conversion-counts" => {
            let Some(target) = kits.get(1) else { usage() };
            conversion_counts(&kits[0], target);
        }
        "mirror-instances" => mirror_instances(&kits),
        "material-shader-registers" => material_shader_registers(&kits[0]),
        _ => usage(),
    }
}

// ---------------------------------------------------------------------------
// simple-bit
// ---------------------------------------------------------------------------

/// What one block definition's blocks stored, across the corpus.
#[derive(Default)]
struct BlockBits {
    /// `get_struct_expected_children == 0`, as each tag's layout said.
    predicate_simple: u64,
    predicate_complex: u64,
    empty_simple: u64,
    empty_complex: u64,
    filled_simple: u64,
    filled_complex: u64,
}

impl BlockBits {
    /// Blocks whose stored bit disagrees with the predicate. The predicate
    /// is per layout; a definition whose layouts disagree is reported apart.
    fn disagreeing(&self) -> u64 {
        if self.predicate_complex == 0 {
            self.empty_complex + self.filled_complex
        } else if self.predicate_simple == 0 {
            self.empty_simple + self.filled_simple
        } else {
            0
        }
    }
}

struct ChunkWalk<'a> {
    bytes: &'a [u8],
    endian: Endian,
    layout: &'a TagLayout,
    bits: &'a mut BTreeMap<String, BlockBits>,
}

const TGST: [u8; 4] = *b"tgst";
const TGBL: [u8; 4] = *b"tgbl";

impl ChunkWalk<'_> {
    fn u32_at(&self, offset: u64) -> Result<u32, String> {
        let start = usize::try_from(offset).map_err(|_| "offset past usize".to_owned())?;
        let slice = self.bytes.get(start..start + 4).ok_or_else(|| format!("read past the end at {offset}"))?;
        let word = [slice[0], slice[1], slice[2], slice[3]];
        Ok(match self.endian {
            Endian::Le => u32::from_le_bytes(word),
            Endian::Be => u32::from_be_bytes(word),
        })
    }

    /// `(signature, version, size)` of the chunk at `offset`, the signature
    /// spelled as the reader compares it (`u32::from_be_bytes(*b"tgst")`).
    fn header(&self, offset: u64) -> Result<([u8; 4], u32, u64), String> {
        Ok((self.u32_at(offset)?.to_be_bytes(), self.u32_at(offset + 4)?, u64::from(self.u32_at(offset + 8)?)))
    }

    /// `absorb_empty_tgsts`: skip size-0 `tgst` placeholders.
    fn skip_empty_tgsts(&self, mut offset: u64, end: u64) -> Result<u64, String> {
        while offset + 12 <= end {
            let (signature, _, size) = self.header(offset)?;
            if signature != TGST || size != 0 {
                break;
            }
            offset += 12;
        }
        Ok(offset)
    }

    /// One `tgbl` chunk of block definition `block`; returns where it ends.
    fn block(&mut self, block: usize, offset: u64, end: u64) -> Result<u64, String> {
        let (signature, _, size) = self.header(offset)?;
        if signature != TGBL {
            return Err(format!("expected tgbl at {offset}, found {:?}", String::from_utf8_lossy(&signature)));
        }
        let content = offset + 12;
        let block_end = content + size;
        if block_end > end {
            return Err(format!("tgbl at {offset} runs past its parent"));
        }
        let count = self.u32_at(content)?;
        let flags = self.u32_at(content + 4)?;
        let layout = self.layout;
        let block_layout = &layout.block_layouts[block];
        let struct_index = block_layout.struct_index as usize;
        let predicate_simple = layout.get_struct_expected_children(struct_index) == 0;
        let name = layout.get_string(block_layout.name_offset).unwrap_or("?").to_owned();
        let entry = self.bits.entry(name).or_default();
        if predicate_simple {
            entry.predicate_simple += 1;
        } else {
            entry.predicate_complex += 1;
        }
        let simple = flags & 1 != 0;
        match (count == 0, simple) {
            (true, true) => entry.empty_simple += 1,
            (true, false) => entry.empty_complex += 1,
            (false, true) => entry.filled_simple += 1,
            (false, false) => entry.filled_complex += 1,
        }
        if !simple {
            let element_size = layout.struct_layouts[struct_index].size as u64;
            let mut cursor = content + 8 + element_size * u64::from(count);
            for _ in 0..count {
                let (signature, _, size) = self.header(cursor)?;
                if signature != TGST {
                    return Err(format!("expected an element tgst at {cursor}"));
                }
                if size != 0 {
                    self.fields(struct_index, cursor + 12, cursor + 12 + size)?;
                }
                cursor += 12 + size;
            }
        }
        Ok(block_end)
    }

    /// The sub-chunks of one struct's fields, as `read_sub_chunks` reads them.
    fn fields(&mut self, struct_index: usize, mut offset: u64, end: u64) -> Result<u64, String> {
        let layout = self.layout;
        let mut field_index = layout.struct_layouts[struct_index].first_field_index as usize;
        loop {
            let field = &layout.fields[field_index];
            let definition = field.definition as usize;
            match field.field_type {
                TagFieldType::Terminator => break,
                TagFieldType::Struct => {
                    if layout.get_struct_expected_children(definition) > 0 {
                        offset = self.skip_empty_tgsts(offset, end)?;
                    }
                    let (signature, _, size) = self.header(offset)?;
                    if signature != TGST {
                        return Err(format!("expected a struct tgst at {offset}"));
                    }
                    if size != 0 {
                        self.fields(definition, offset + 12, offset + 12 + size)?;
                    }
                    offset += 12 + size;
                }
                TagFieldType::Array => {
                    let array = &layout.array_layouts[definition];
                    for _ in 0..array.count {
                        offset = self.fields(array.struct_index as usize, offset, end)?;
                    }
                }
                TagFieldType::Block => {
                    offset = self.skip_empty_tgsts(offset, end)?;
                    offset = self.block(definition, offset, end)?;
                }
                TagFieldType::TagReference
                | TagFieldType::StringId
                | TagFieldType::OldStringId
                | TagFieldType::Data
                | TagFieldType::ApiInterop => {
                    offset = self.skip_empty_tgsts(offset, end)?;
                    let (_, _, size) = self.header(offset)?;
                    offset += 12 + size;
                }
                TagFieldType::PageableResource => {
                    offset = self.skip_empty_tgsts(offset, end)?;
                    let (signature, _, size) = self.header(offset)?;
                    let outer_end = offset + 12 + size;
                    if &signature == b"tgrc" {
                        let data = offset + 12;
                        let (_, _, data_size) = self.header(data)?;
                        let tgst = data + 12 + data_size;
                        let (_, _, struct_size) = self.header(tgst)?;
                        let resource = layout.resource_layouts[definition].struct_index as usize;
                        if struct_size != 0 {
                            self.fields(resource, tgst + 12, tgst + 12 + struct_size)?;
                        }
                    }
                    offset = outer_end;
                }
                _ => {}
            }
            field_index += 1;
        }
        Ok(offset)
    }
}

/// Census one tag file. `Ok(false)` for a file that is not an MCC tag.
fn census_tag(bytes: &[u8], bits: &mut BTreeMap<String, BlockBits>) -> Result<bool, String> {
    let endian = match bytes.get(64..68) {
        Some(b"tag!") => Endian::Be,
        Some(b"!gat") => Endian::Le,
        _ => return Ok(false),
    };
    let blay = 76u64;
    let mut reader = BufReader::new(Cursor::new(bytes));
    reader.seek(SeekFrom::Start(blay)).map_err(|error| format!("seek: {error}"))?;
    let layout = TagLayout::read(&mut reader, endian).map_err(|error| format!("layout: {error}"))?;
    let mut walk = ChunkWalk { bytes, endian, layout: &layout, bits };
    let (signature, _, blay_size) = walk.header(blay)?;
    if &signature != b"blay" {
        return Err("no blay after tag!".to_owned());
    }
    let bdat = blay + 12 + blay_size;
    let (signature, _, bdat_size) = walk.header(bdat)?;
    if &signature != b"bdat" {
        return Err("no bdat after blay".to_owned());
    }
    let root = layout.header.tag_group_block_index as usize;
    walk.block(root, bdat + 12, bdat + 12 + bdat_size)?;
    Ok(true)
}

fn simple_bit(kit: &Path) {
    let files = kit_files(kit, &[]);
    let mut bits = BTreeMap::new();
    let (mut tags, mut not_tags, mut failed) = (0u64, 0u64, 0u64);
    for path in &files {
        let Ok(bytes) = std::fs::read(path) else {
            failed += 1;
            continue;
        };
        match census_tag(&bytes, &mut bits) {
            Ok(true) => tags += 1,
            Ok(false) => not_tags += 1,
            Err(error) => {
                failed += 1;
                if failed <= 20 {
                    eprintln!("{}: {error}", path.display());
                }
            }
        }
    }
    if tags == 0 {
        skipped(&format!("no MCC tags under {}", kit.join("tags").display()));
    }
    let mut totals = BlockBits::default();
    let mut split_definitions = Vec::new();
    let mut disagreeing: Vec<(&String, &BlockBits)> = Vec::new();
    for (name, entry) in &bits {
        totals.predicate_simple += entry.predicate_simple;
        totals.predicate_complex += entry.predicate_complex;
        totals.empty_simple += entry.empty_simple;
        totals.empty_complex += entry.empty_complex;
        totals.filled_simple += entry.filled_simple;
        totals.filled_complex += entry.filled_complex;
        if entry.predicate_simple > 0 && entry.predicate_complex > 0 {
            split_definitions.push(name);
        }
        if entry.disagreeing() > 0 {
            disagreeing.push((name, entry));
        }
    }
    disagreeing.sort_by(|a, b| b.1.disagreeing().cmp(&a.1.disagreeing()).then(a.0.cmp(b.0)));
    // Blocks, split by what the predicate says and what was stored.
    let mut matrix = [[0u64; 2]; 2]; // [predicate simple?][stored simple?]
    for entry in bits.values() {
        let predicate = usize::from(entry.predicate_complex == 0);
        if entry.predicate_simple > 0 && entry.predicate_complex > 0 {
            continue;
        }
        matrix[predicate][1] += entry.empty_simple + entry.filled_simple;
        matrix[predicate][0] += entry.empty_complex + entry.filled_complex;
    }
    println!("kit: {}", kit.display());
    println!("tags: {tags} read, {not_tags} files not MCC tags, {failed} failed");
    println!("block definitions: {}", bits.len());
    println!(
        "blocks: {} (empty simple {}, empty complex {}, filled simple {}, filled complex {})",
        totals.empty_simple + totals.empty_complex + totals.filled_simple + totals.filled_complex,
        totals.empty_simple,
        totals.empty_complex,
        totals.filled_simple,
        totals.filled_complex
    );
    println!("predicate simple, stored simple:   {}", matrix[1][1]);
    println!("predicate simple, stored complex:  {}", matrix[1][0]);
    println!("predicate complex, stored simple:  {}", matrix[0][1]);
    println!("predicate complex, stored complex: {}", matrix[0][0]);
    println!("definitions whose layouts disagree on the predicate: {}", split_definitions.len());
    for name in &split_definitions {
        println!("  split: {name}");
    }
    println!("definitions with blocks whose stored bit disagrees with the predicate: {}", disagreeing.len());
    println!("| definition | predicate | empty simple | empty complex | filled simple | filled complex |");
    for (name, entry) in &disagreeing {
        let predicate = if entry.predicate_complex == 0 { "simple" } else { "complex" };
        println!(
            "| {name} | {predicate} | {} | {} | {} | {} |",
            entry.empty_simple, entry.empty_complex, entry.filled_simple, entry.filled_complex
        );
    }
}

// ---------------------------------------------------------------------------
// conversion-counts
// ---------------------------------------------------------------------------

const SOURCE_GAME: &str = "halo3_mcc";
const TARGET_GAME: &str = "haloreach_mcc";

fn definitions_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions")
}

/// `templates::is_render_method_struct`: a struct with `options`,
/// `parameters` and a postprocess field.
fn is_render_method_struct(value: TagStruct<'_>) -> bool {
    let (mut options, mut parameters, mut postprocess) = (false, false, false);
    for field in value.fields() {
        match clean_field_key(field.name()).as_str() {
            "options" => options = true,
            "parameters" => parameters = true,
            "postprocess" | "postprocess definition" => postprocess = true,
            _ => {}
        }
    }
    options && parameters && postprocess
}

/// Each render method's option count and `definition` path, keyed by the
/// struct path `materials::render_method_option_counts` keys its counts by.
fn render_methods(tag: &TagFile) -> HashMap<String, (usize, String)> {
    fn walk(value: TagStruct<'_>, prefix: &str, out: &mut HashMap<String, (usize, String)>) {
        if is_render_method_struct(value) {
            let field = |key: &str| value.fields().find(|field| clean_field_key(field.name()) == key);
            let options = field("options").and_then(|field| field.as_block()).map_or(0, |block| block.len());
            let definition = match field("definition").and_then(|field| field.value()) {
                Some(TagFieldData::TagReference(reference)) => reference
                    .group_tag_and_name
                    .map(|(_, path)| path.to_ascii_lowercase())
                    .unwrap_or_default(),
                _ => String::new(),
            };
            out.insert(prefix.to_owned(), (options, definition));
        }
        for field in value.fields() {
            if let Some(nested) = field.as_struct() {
                let path = if prefix.is_empty() { field.name().to_owned() } else { format!("{prefix}/{}", field.name()) };
                walk(nested, &path, out);
            }
        }
    }
    let mut out = HashMap::new();
    walk(tag.root(), "", &mut out);
    out
}

/// `references::issue_explains`.
fn issue_explains(issue: &TagFieldPath, reference: &TagFieldPath) -> bool {
    issue.is_ancestor_of(reference)
        && issue
            .segments
            .iter()
            .zip(&reference.segments)
            .all(|(a, b)| a.index.is_none() || b.index.is_none() || a.index == b.index)
}

/// A field path with its element indices removed, for grouping.
fn without_indices(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut depth = 0;
    for c in path.chars() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

fn conversion_counts(source_kit: &Path, target_kit: &Path) {
    let definitions = definitions_root();
    let source_index = GameTagIndex::load(&definitions, SOURCE_GAME).expect("Halo 3 tag index");
    let target_index = GameTagIndex::load(&definitions, TARGET_GAME).expect("Reach tag index");
    let source_group = source_index.by_name["particle"];
    let target_group = target_index.by_name["particle"];
    let files = kit_files(source_kit, &["particle"]);
    if files.is_empty() {
        skipped(&format!("no .particle under {}", source_kit.join("tags").display()));
    }
    let templates = NativeTemplateIndex::build(&target_kit.join("tags"), &target_index);
    let options = ConversionOptions { loss: LossPolicy::Accept, ..ConversionOptions::default() };
    let mut template_methods: HashMap<PathBuf, HashMap<String, (usize, String)>> = HashMap::new();

    let (mut read_failed, mut refused, mut converted) = (0u64, 0u64, 0u64);
    let mut refusal_reasons: BTreeMap<String, u64> = BTreeMap::new();
    // E02-b-S3-02
    let (mut no_template, mut methods_compared, mut methods_differ) = (0u64, 0u64, 0u64);
    let (mut padded, mut padded_and_differ) = (0u64, 0u64);
    let mut differing_pairs: BTreeMap<(String, String), u64> = BTreeMap::new();
    // What each side named, so a run where nothing differs shows what it compared.
    let mut definition_triples: BTreeMap<(String, String, String), u64> = BTreeMap::new();
    let (mut issues_total, mut unsupported_total) = (0u64, 0u64);
    let mut unsupported_messages: BTreeMap<String, u64> = BTreeMap::new();
    // E02-b-S3-05
    let (mut merge_keys, mut merge_tags, mut refusing_keys, mut refusing_tags) = (0u64, 0u64, 0u64, 0u64);
    let mut merge_examples: Vec<String> = Vec::new();
    // E02-b-S8-06
    let (mut blob_issues, mut blob_tags) = (0u64, 0u64);
    let mut blob_paths: BTreeMap<String, u64> = BTreeMap::new();

    for path in &files {
        let Ok(source) = read_tag_for_conversion(path, Some(SOURCE_GAME), Some(&definitions), source_group) else {
            read_failed += 1;
            continue;
        };
        let draft = match analyze(&source, SOURCE_GAME, TARGET_GAME, &definitions, Some(&templates), &options) {
            Ok(draft) => draft,
            Err(error) => {
                refused += 1;
                let reason: String = error.chars().take(120).collect();
                *refusal_reasons.entry(reason).or_default() += 1;
                continue;
            }
        };
        converted += 1;
        let name = path.strip_prefix(source_kit.join("tags")).unwrap_or(path).display().to_string();
        let report = &draft.report;
        issues_total += report.issues.len() as u64;
        unsupported_total += report.unsupported_source() as u64;
        for issue in report.issues.iter().filter(|issue| issue.kind == ConversionIssueKind::Unsupported) {
            *unsupported_messages.entry(issue.message.clone()).or_default() += 1;
        }
        let source_methods = render_methods(&source);

        // E02-b-S3-02: converted rmdf against the template's, at each path
        // the template gave a count for.
        match &draft.native_layout_template {
            None => no_template += 1,
            Some(template_path) => {
                let template = template_methods.entry(template_path.clone()).or_insert_with(|| {
                    read_tag_for_conversion(template_path, Some(TARGET_GAME), Some(&definitions), target_group)
                        .map(|tag| render_methods(&tag))
                        .unwrap_or_default()
                });
                let converted_methods = render_methods(&draft.tag);
                for (method_path, (_, template_definition)) in template.iter() {
                    let Some((_, converted_definition)) = converted_methods.get(method_path) else { continue };
                    methods_compared += 1;
                    let differs = converted_definition != template_definition;
                    let source_definition =
                        source_methods.get(method_path).map(|(_, definition)| definition.clone()).unwrap_or_default();
                    *definition_triples
                        .entry((source_definition, converted_definition.clone(), template_definition.clone()))
                        .or_default() += 1;
                    let options_path = if method_path.is_empty() { "options".to_owned() } else { format!("{method_path}/options") };
                    let was_padded = report.issues.iter().any(|issue| {
                        issue.path == options_path && issue.message.contains("declares fewer render-method options")
                    });
                    if differs {
                        methods_differ += 1;
                        *differing_pairs
                            .entry((converted_definition.clone(), template_definition.clone()))
                            .or_default() += 1;
                    }
                    if was_padded {
                        padded += 1;
                        if differs {
                            padded_and_differ += 1;
                        }
                    }
                }
            }
        }

        // E02-b-S3-05: (group, tag) multiset shortfalls the set check passes.
        let mut source_refs: Vec<ReferenceValue> = Vec::new();
        collect_reference_values(source.root(), "", &mut source_refs);
        let mut target_refs: Vec<ReferenceValue> = Vec::new();
        collect_reference_values(draft.tag.root(), "", &mut target_refs);
        let mut source_by_key: HashMap<(u32, String), Vec<String>> = HashMap::new();
        for reference in source_refs {
            let Some(group) = source_index
                .by_tag
                .get(&reference.group_tag)
                .and_then(|group_name| target_index.by_name.get(group_name))
            else {
                continue;
            };
            source_by_key.entry((*group, reference.tag_path)).or_default().push(reference.field_path);
        }
        let mut target_count: HashMap<(u32, String), usize> = HashMap::new();
        for reference in target_refs {
            *target_count.entry((reference.group_tag, reference.tag_path)).or_default() += 1;
        }
        let issue_paths: Vec<TagFieldPath> =
            report.issues.iter().map(|issue| TagFieldPath::parse(&issue.path.to_ascii_lowercase())).collect();
        let (mut tag_merges, mut tag_refusals) = (0u64, 0u64);
        for (key, field_paths) in &source_by_key {
            let arrived = target_count.get(key).copied().unwrap_or(0);
            if arrived == 0 || arrived >= field_paths.len() {
                continue;
            }
            tag_merges += 1;
            let shortfall = field_paths.len() - arrived;
            let explained = field_paths
                .iter()
                .filter(|field_path| {
                    let reference = TagFieldPath::parse(&field_path.to_ascii_lowercase());
                    issue_paths.iter().any(|issue| issue_explains(issue, &reference))
                })
                .count();
            if merge_examples.len() < 40 {
                merge_examples.push(format!(
                    "{name}: {} x{} in source, {arrived} in target, {explained} explained ({})",
                    key.1,
                    field_paths.len(),
                    field_paths.join(", ")
                ));
            }
            if shortfall > explained {
                tag_refusals += 1;
            }
        }
        merge_keys += tag_merges;
        refusing_keys += tag_refusals;
        merge_tags += u64::from(tag_merges > 0);
        refusing_tags += u64::from(tag_refusals > 0);

        // E02-b-S8-06: unmatched non-empty data blobs.
        let blobs: Vec<&String> = report
            .issues
            .iter()
            .filter(|issue| {
                issue.kind == ConversionIssueKind::Unsupported && issue.message == "No compatible target field for data"
            })
            .map(|issue| &issue.path)
            .collect();
        blob_issues += blobs.len() as u64;
        blob_tags += u64::from(!blobs.is_empty());
        for blob in blobs {
            *blob_paths.entry(without_indices(blob)).or_default() += 1;
        }
    }

    println!("{SOURCE_GAME} particle -> {TARGET_GAME}, LossPolicy::Accept, kit templates");
    println!("source: {}  target: {}", source_kit.display(), target_kit.display());
    println!("particles: {} found, {read_failed} unreadable, {refused} refused, {converted} converted", files.len());
    println!("report issues: {issues_total} ({unsupported_total} unsupported)");
    for (message, count) in &unsupported_messages {
        println!("  unsupported x{count}: {message}");
    }
    for (reason, count) in &refusal_reasons {
        println!("  refused x{count}: {reason}");
    }
    println!();
    println!("E02-b-S3-02 render method definition vs template");
    println!("  converted without a template: {no_template}");
    println!("  render methods compared: {methods_compared}");
    println!("  converted definition differs from the template's: {methods_differ}");
    println!("  padded to the template's option count: {padded}");
    println!("  padded although the definitions differ: {padded_and_differ}");
    for ((source_definition, converted_definition, template_definition), count) in &definition_triples {
        println!("  x{count}: source '{source_definition}' converted '{converted_definition}' template '{template_definition}'");
    }
    for ((converted_definition, template_definition), count) in &differing_pairs {
        println!("  x{count}: converted '{converted_definition}' vs template '{template_definition}'");
    }
    println!();
    println!("E02-b-S3-05 many-to-one reference merges (set check passes, multiset short)");
    println!("  (group, tag) keys short in the target: {merge_keys} in {merge_tags} tags");
    println!("  of those, unexplained by an issue (would refuse under a multiset): {refusing_keys} in {refusing_tags} tags");
    for example in &merge_examples {
        println!("  {example}");
    }
    println!();
    println!("E02-b-S8-06 unmatched non-empty data blobs (not in payloads_left_behind today)");
    println!("  issues: {blob_issues} in {blob_tags} tags");
    for (path, count) in &blob_paths {
        println!("  x{count}: {path}");
    }
}

// ---------------------------------------------------------------------------
// mirror-instances
// ---------------------------------------------------------------------------

fn mirror_instances(kits: &[PathBuf]) {
    let mut any = false;
    for kit in kits {
        let files = kit_files(kit, &["scenario_structure_bsp"]);
        if files.is_empty() {
            skipped(&format!("no .scenario_structure_bsp under {}", kit.join("tags").display()));
        }
        any = true;
        let (mut tags, mut failed, mut placements) = (0u64, 0u64, 0u64);
        let (mut negative_scale, mut negative_det, mut mirrored, mut degenerate) = (0u64, 0u64, 0u64, 0u64);
        let mut examples = Vec::new();
        for path in &files {
            let Ok(tag) = TagFile::read(path) else {
                failed += 1;
                continue;
            };
            tags += 1;
            let Some(block) = tag.root().field_path("instanced geometry instances").and_then(|field| field.as_block())
            else {
                continue;
            };
            for (index, instance) in block.iter().enumerate() {
                placements += 1;
                let scale = instance.read_real("scale").unwrap_or(1.0);
                let f = instance.read_vec3("forward");
                let l = instance.read_vec3("left");
                let u = instance.read_vec3("up");
                // forward . (left x up)
                let det = f.i * (l.j * u.k - l.k * u.j) - f.j * (l.i * u.k - l.k * u.i) + f.k * (l.i * u.j - l.j * u.i);
                let scale_negative = scale < 0.0;
                let det_negative = det < 0.0;
                if !scale.is_finite() || scale == 0.0 || !det.is_finite() || det.abs() < 1e-6 {
                    degenerate += 1;
                }
                negative_scale += u64::from(scale_negative);
                negative_det += u64::from(det_negative);
                if scale_negative != det_negative {
                    mirrored += 1;
                }
                if (scale_negative || det_negative) && examples.len() < 20 {
                    let name = path.strip_prefix(kit.join("tags")).unwrap_or(path).display().to_string();
                    examples.push(format!("{name} [{index}] scale {scale} det {det}"));
                }
            }
        }
        println!("kit: {}", kit.display());
        println!("  sbsp: {} found, {tags} read, {failed} unreadable", files.len());
        println!("  instanced placements: {placements}");
        println!("  scale < 0: {negative_scale}");
        println!("  basis det < 0: {negative_det}");
        println!("  mirrored (scale sign x det sign < 0): {mirrored}");
        println!("  degenerate (scale 0/non-finite or |det| < 1e-6): {degenerate}");
        for example in &examples {
            println!("  {example}");
        }
    }
    if !any {
        skipped("no kit");
    }
}

// ---------------------------------------------------------------------------
// material-shader-registers
// ---------------------------------------------------------------------------

fn material_shader_registers(kit: &Path) {
    let files = kit_files(kit, &["material_shader"]);
    if files.is_empty() {
        skipped(&format!("no .material_shader under {}", kit.join("tags").display()));
    }
    let (mut tags, mut failed, mut elements, mut parsed) = (0u64, 0u64, 0u64, 0u64);
    let (mut reals, mut multi_register_reals, mut shaders_with_one, mut nonzero_lanes) = (0u64, 0u64, 0u64, 0u64);
    let mut by_count: BTreeMap<u8, u64> = BTreeMap::new();
    let mut by_name: BTreeMap<String, u64> = BTreeMap::new();
    // Every parameter by type and register count: the check that the field
    // reads at all, since a census of reals alone could only ever say 1.
    let mut by_kind: BTreeMap<(&'static str, u8), u64> = BTreeMap::new();
    for path in &files {
        let Ok(tag) = TagFile::read(path) else {
            failed += 1;
            continue;
        };
        tags += 1;
        elements += tag
            .root()
            .field("material parameters")
            .and_then(|field| field.as_block())
            .map_or(0, |block| block.len() as u64);
        let shader = MaterialShader::from_tag(&tag);
        parsed += shader.parameters.len() as u64;
        for parameter in &shader.parameters {
            let kind: &'static str = parameter.kind.into();
            *by_kind.entry((kind, parameter.register_count)).or_default() += 1;
        }
        let mut has_one = false;
        for parameter in shader.parameters.iter().filter(|parameter| parameter.kind == MaterialParameterType::Real) {
            reals += 1;
            *by_count.entry(parameter.register_count).or_default() += 1;
            if parameter.register_count >= 2 {
                multi_register_reals += 1;
                has_one = true;
                *by_name.entry(parameter.name.clone()).or_default() += 1;
                if parameter.vector.iter().any(|lane| *lane != 0.0) {
                    nonzero_lanes += 1;
                }
            }
        }
        shaders_with_one += u64::from(has_one);
    }
    println!("kit: {}", kit.display());
    println!("material_shader: {} found, {tags} read, {failed} unreadable", files.len());
    println!("parameters: {elements} elements, {parsed} with a known type");
    for ((kind, count), n) in &by_kind {
        println!("  {kind} register count {count}: {n}");
    }
    println!("real parameters: {reals}");
    for (count, n) in &by_count {
        println!("  register count {count}: {n}");
    }
    println!("real with register count >= 2: {multi_register_reals} in {shaders_with_one} shaders");
    println!("  of those, with a nonzero default vector lane: {nonzero_lanes}");
    let mut names: Vec<(&String, &u64)> = by_name.iter().collect();
    names.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    for (name, count) in names.iter().take(40) {
        println!("  x{count}: {name}");
    }
}
