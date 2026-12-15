//! What tool keeps per layout rather than per tag.
//!
//! Tool parses a tag file's `blay` chunk once per distinct layout and reuses
//! what it built from it for every later tag with that layout
//! (`c_cached_tag_file_layout_reader::read_layout_and_fixupper_from_stream`,
//! Reach tool `0x140E0CD50`; the same class is in the Halo 3 and Halo 4 MCC
//! tools). Then nothing looks a field up by name at run time: tags load into
//! the engine's own structs.
//!
//! Here, two things follow that:
//!
//! - [`read_layout_shared`]: a tag whose `blay` chunk is byte-identical to one
//!   read before shares that tag's parsed [`TagLayout`]. Parsing the layout
//!   was 30–52 % of reading a level's smaller tags. A level's 600–1800 such
//!   tags carry 200–600 distinct layouts. The shared layouts are held up to
//!   [`SHARED_LAYOUT_BYTES`] of chunk bytes, the oldest let go first; a tag
//!   keeps its own until it is dropped.
//! - [`NameIndex`]: per layout and struct, each field's clean name mapped to
//!   the first field with that name, built on the struct's first lookup. A
//!   name lookup was a walk over the struct's fields, comparing names (5–14 %
//!   of a level load, ten lookups per vertex in a render model).
//!
//! Both can be turned off ([`set_layout_sharing`], [`set_field_name_index`]),
//! which is how the tests compare them with the walk they replace.

use std::collections::{HashMap, VecDeque};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::error::TagReadError;
use crate::tag_files::tag_fields::TagFieldType;
use crate::io::{Endian, read_chunk_header};
use crate::tag_files::tag_group_layout::TagLayout;

/// The `blay` chunk bytes the shared layouts may hold, all told.
pub const SHARED_LAYOUT_BYTES: usize = 24 << 20;

/// A `blay` chunk larger than this is parsed for its tag alone.
const LARGEST_SHARED_LAYOUT: usize = 4 << 20;

static SHARING: AtomicBool = AtomicBool::new(true);
static INDEXING: AtomicBool = AtomicBool::new(true);
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Share parsed layouts between tags with identical `blay` chunks (on by
/// default). Off, every tag parses its own, as before; the layouts already
/// held are let go.
pub fn set_layout_sharing(enabled: bool) {
    SHARING.store(enabled, Ordering::Relaxed);
    if !enabled {
        shared().lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }
}

/// Look field names up through each layout's [`NameIndex`] (on by default).
/// Off, a lookup walks the struct's fields comparing names, as before.
pub fn set_field_name_index(enabled: bool) {
    INDEXING.store(enabled, Ordering::Relaxed);
}

pub(crate) fn field_name_index_enabled() -> bool {
    INDEXING.load(Ordering::Relaxed)
}

/// How the layout sharing has gone in this process.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SharedLayoutStats {
    /// Tags that took a layout already parsed.
    pub hits: u64,
    /// Tags whose layout was parsed.
    pub misses: u64,
    /// Layouts held now.
    pub held: usize,
    /// Their `blay` chunk bytes.
    pub held_bytes: usize,
}

pub fn shared_layout_stats() -> SharedLayoutStats {
    let held = shared().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    SharedLayoutStats {
        hits: HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        held: held.order.len(),
        held_bytes: held.bytes,
    }
}

struct Entry {
    endian: Endian,
    chunk: Box<[u8]>,
    layout: Arc<TagLayout>,
}

#[derive(Default)]
struct Shared {
    by_hash: HashMap<u64, Vec<Arc<Entry>>>,
    /// Insertion order, oldest first: what goes when over budget.
    order: VecDeque<(u64, Arc<Entry>)>,
    bytes: usize,
}

impl Shared {
    fn find(&self, hash: u64, endian: Endian, chunk: &[u8]) -> Option<Arc<TagLayout>> {
        self.by_hash
            .get(&hash)?
            .iter()
            .find(|entry| entry.endian == endian && *entry.chunk == *chunk)
            .map(|entry| Arc::clone(&entry.layout))
    }

    fn insert(&mut self, hash: u64, entry: Entry) {
        let entry = Arc::new(entry);
        self.bytes += entry.chunk.len();
        self.by_hash.entry(hash).or_default().push(Arc::clone(&entry));
        self.order.push_back((hash, entry));
        while self.bytes > SHARED_LAYOUT_BYTES {
            let Some((hash, gone)) = self.order.pop_front() else { break };
            self.bytes -= gone.chunk.len();
            if let Some(same) = self.by_hash.get_mut(&hash) {
                same.retain(|entry| !Arc::ptr_eq(entry, &gone));
                if same.is_empty() {
                    self.by_hash.remove(&hash);
                }
            }
        }
    }

    fn clear(&mut self) {
        *self = Shared::default();
    }
}

fn shared() -> &'static Mutex<Shared> {
    static SHARED: OnceLock<Mutex<Shared>> = OnceLock::new();
    SHARED.get_or_init(Default::default)
}

/// A fast hash of a chunk's bytes; a match is confirmed by comparing them.
fn chunk_hash(bytes: &[u8]) -> u64 {
    let mut hash = bytes.len() as u64;
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        let value = u64::from_le_bytes(*word);
        hash = (hash.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    for &byte in rest {
        hash = (hash.rotate_left(5) ^ byte as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    hash
}

/// The `blay` chunk at the reader's position as a layout ([`TagLayout::read`]'s
/// result), the one already parsed from identical bytes if there is one.
/// The reader ends where [`TagLayout::read`] leaves it; an error is the one
/// that read gives.
pub(crate) fn read_layout_shared<R: Seek + Read>(
    reader: &mut BufReader<R>,
    endian: Endian,
    end: u64,
) -> Result<Arc<TagLayout>, TagReadError> {
    let parse_here = |reader: &mut BufReader<R>, start: u64| -> Result<Arc<TagLayout>, TagReadError> {
        reader.seek(SeekFrom::Start(start))?;
        TagLayout::read_within(reader, endian, end).map(Arc::new)
    };
    let start = reader.stream_position()?;
    if !SHARING.load(Ordering::Relaxed) {
        return parse_here(reader, start);
    }
    let Ok(header) = read_chunk_header(reader, endian) else {
        return parse_here(reader, start);
    };
    let total = 12 + header.size as u64;
    if header.signature != u32::from_be_bytes(*b"blay") || start + total > end || total as usize > LARGEST_SHARED_LAYOUT {
        return parse_here(reader, start);
    }
    reader.seek(SeekFrom::Start(start))?;
    let mut chunk = vec![0u8; total as usize];
    reader.read_exact(&mut chunk)?;
    let hash = chunk_hash(&chunk);
    if let Some(layout) = shared().lock().unwrap_or_else(std::sync::PoisonError::into_inner).find(hash, endian, &chunk) {
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(layout);
    }
    let mut own = BufReader::new(std::io::Cursor::new(&chunk[..]));
    let layout = match TagLayout::read_within(&mut own, endian, total) {
        Ok(layout) if own.stream_position()? == total => Arc::new(layout),
        // Read again in place, so an error (or a layout that does not end
        // where its chunk says) is exactly what the tag's own read gives.
        _ => return parse_here(reader, start),
    };
    MISSES.fetch_add(1, Ordering::Relaxed);
    shared()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .insert(hash, Entry { endian, chunk: chunk.into_boxed_slice(), layout: Arc::clone(&layout) });
    Ok(layout)
}

/// Per struct of a layout, each field's clean name
/// ([`crate::tag_files::tag_field_names::clean_field_name`]) to the first field of the struct
/// with that name: what a lookup by name walking the struct finds. Built for
/// a struct on its first lookup and kept with the layout. A copy of the
/// layout starts with none, since a copy may be changed.
#[derive(Default)]
pub struct NameIndex {
    structs: OnceLock<Box<[OnceLock<Names>]>>,
}

/// One struct's names: short keys the crate makes itself, so a word-at-a-time
/// hash rather than SipHash (which was most of a lookup's cost).
type Names = HashMap<Box<str>, u32, std::hash::BuildHasherDefault<WordHasher>>;

/// Multiply-rotate over 8-byte words (the `fast_hash` mix, by words).
#[derive(Default)]
pub(crate) struct WordHasher(u64);

impl std::hash::Hasher for WordHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (words, rest) = bytes.as_chunks::<8>();
        for word in words {
            self.write_u64(u64::from_le_bytes(*word));
        }
        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        self.write_u64(u64::from_le_bytes(tail) ^ ((rest.len() as u64) << 56));
    }

    fn write_u8(&mut self, value: u8) {
        self.write_u64(value as u64);
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

impl Clone for NameIndex {
    fn clone(&self) -> Self {
        NameIndex::default()
    }
}

impl std::fmt::Debug for NameIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NameIndex")
    }
}

impl NameIndex {
    /// The first field of struct `struct_index` whose clean name is `clean`.
    pub(crate) fn find(&self, layout: &TagLayout, struct_index: usize, clean: &str) -> Option<usize> {
        let structs = self.structs.get_or_init(|| (0..layout.struct_layouts.len()).map(|_| OnceLock::new()).collect());
        let names = structs.get(struct_index)?.get_or_init(|| struct_names(layout, struct_index));
        names.get(clean).map(|&index| index as usize)
    }
}

fn struct_names(layout: &TagLayout, struct_index: usize) -> Names {
    let mut names = Names::default();
    let mut field_index = layout.struct_layouts[struct_index].first_field_index as usize;
    loop {
        let field = &layout.fields[field_index];
        if field.field_type == TagFieldType::Terminator {
            return names;
        }
        if let Some(name) = layout.get_string(field.name_offset) {
            names.entry(Box::from(&*crate::tag_files::tag_field_names::clean_field_name(name))).or_insert(field_index as u32);
        }
        field_index += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TagFile;
    use std::path::{Path, PathBuf};

    /// The switches are process-wide: the tests that turn them hold this.
    static SWITCHES: Mutex<()> = Mutex::new(());

    /// The walk [`NameIndex`] replaces: the first field of the struct whose
    /// name matches, as `TagStructData::find_field_by_name` walked.
    fn walk(layout: &TagLayout, struct_index: usize, clean: &str) -> Option<usize> {
        let mut field_index = layout.struct_layouts[struct_index].first_field_index as usize;
        loop {
            let field = &layout.fields[field_index];
            if field.field_type == TagFieldType::Terminator {
                return None;
            }
            if crate::tag_files::tag_data::layout_field_name_matches(layout, field.name_offset, clean) {
                return Some(field_index);
            }
            field_index += 1;
        }
    }

    /// Every struct of `layout` asked for each of its own field names, the
    /// names of a few other structs' fields, the empty name and a junk one:
    /// the index answers as the walk does. How many questions were asked.
    fn index_agrees(layout: &TagLayout, what: &str) -> usize {
        let names: Vec<String> = layout
            .fields
            .iter()
            .filter_map(|field| layout.get_string(field.name_offset))
            .map(|name| crate::tag_files::tag_field_names::clean_field_name(name).into_owned())
            .collect();
        let index = NameIndex::default();
        let mut asked = 0;
        for struct_index in 0..layout.struct_layouts.len() {
            let mut own = Vec::new();
            let mut field_index = layout.struct_layouts[struct_index].first_field_index as usize;
            while layout.fields[field_index].field_type != TagFieldType::Terminator {
                if let Some(name) = layout.get_string(layout.fields[field_index].name_offset) {
                    own.push(crate::tag_files::tag_field_names::clean_field_name(name).into_owned());
                }
                field_index += 1;
            }
            let others = names.iter().skip(struct_index * 7 % names.len().max(1)).take(12);
            for query in own.iter().chain(others).map(String::as_str).chain(["", "no such field \u{1}"]) {
                assert_eq!(index.find(layout, struct_index, query), walk(layout, struct_index, query), "{what}: struct {struct_index}, {query:?}");
                asked += 1;
            }
        }
        asked
    }

    /// Every MCC game's every definition, and up to 400 tags' own layouts
    /// from each kit set in the environment: the index finds what the walk
    /// finds (the control) for every name of every struct.
    #[test]
    fn the_name_index_finds_what_the_walk_finds() {
        let root = crate::test_kits::definitions_root();
        let mut asked = 0;
        let mut layouts = 0;
        for game in ["haloce_mcc", "halo2_mcc", "halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc", "halo2amp_mcc"] {
            let Ok(entries) = std::fs::read_dir(root.join(game)) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_none_or(|e| e != "json") || path.file_name().is_some_and(|n| n == "_meta.json") {
                    continue;
                }
                if let Ok((layout, _)) = TagLayout::from_json_shared(&path) {
                    asked += index_agrees(&layout, &path.display().to_string());
                    layouts += 1;
                }
            }
        }
        for var in ["BLAM_TEST_H3EK", "BLAM_TEST_ODSTEK", "BLAM_TEST_HREK", "BLAM_TEST_H4EK"] {
            let Some(tags) = crate::test_kits::kit_tags(var) else { continue };
            for path in kit_files(&tags, 400) {
                let Ok(tag) = TagFile::read(&path) else { continue };
                asked += index_agrees(&tag.tag_stream.layout, &path.display().to_string());
                layouts += 1;
            }
        }
        println!("{layouts} layouts, {asked} lookups agree");
        assert!(layouts > 1000, "the definitions were not found under {}", root.display());
    }

    /// Up to `limit` tag files under `root`, in a stable order.
    fn kit_files(root: &Path, limit: usize) -> Vec<PathBuf> {
        let mut found = Vec::new();
        let mut folders = vec![root.to_path_buf()];
        while let Some(folder) = folders.pop() {
            let Ok(entries) = std::fs::read_dir(&folder) else { continue };
            let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            entries.sort();
            for path in entries {
                if path.is_dir() {
                    folders.push(path);
                } else if std::fs::metadata(&path).is_ok_and(|m| m.len() < 4 << 20) {
                    found.push(path);
                    if found.len() == limit {
                        return found;
                    }
                }
            }
        }
        found
    }

    /// Tags read with layout sharing on take the layout already parsed from
    /// identical bytes (the same `Arc`), and write the same bytes as tags
    /// read with it off (the control: each its own layout). Prints the time
    /// of reading the files both ways, and of a render model's meshes with
    /// lookups by index and by walk (the same meshes).
    #[test]
    fn shared_layouts_write_the_same_tags_and_read_faster() {
        let _held = SWITCHES.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let files: Vec<(PathBuf, Vec<u8>)> = kit_files(&tags.join("shaders"), 600)
            .into_iter()
            .chain(kit_files(&tags.join("objects").join("vehicles"), 600))
            .filter_map(|path| std::fs::read(&path).ok().map(|bytes| (path, bytes)))
            .collect();
        let read_all = |files: &[(PathBuf, Vec<u8>)]| -> (std::time::Duration, Vec<TagFile>) {
            let start = std::time::Instant::now();
            let read: Vec<TagFile> = files.iter().filter_map(|(_, bytes)| TagFile::read_from_bytes(bytes).ok()).collect();
            (start.elapsed(), read)
        };
        set_layout_sharing(false);
        let (alone, own) = read_all(&files);
        set_layout_sharing(true);
        let before = shared_layout_stats();
        let (together, shared_tags) = read_all(&files);
        let stats = shared_layout_stats();
        let (again, _) = read_all(&files);
        assert_eq!(own.len(), shared_tags.len());
        let mut distinct = std::collections::HashSet::new();
        for (a, b) in own.iter().zip(&shared_tags) {
            assert_eq!(a.write_to_bytes().unwrap(), b.write_to_bytes().unwrap(), "a shared layout writes the tag as its own does");
            distinct.insert(Arc::as_ptr(&b.tag_stream.layout));
        }
        println!(
            "{} tags: own layouts {alone:?}, shared {together:?} (then {again:?} with every layout held); {} distinct layouts, {} parsed, {} shared, {} KB held",
            files.len(),
            distinct.len(),
            stats.misses - before.misses,
            stats.hits - before.hits,
            stats.held_bytes >> 10
        );
        assert!(distinct.len() < shared_tags.len(), "tags of one group share a layout");
        let first = TagFile::read_from_bytes(&files[0].1).unwrap();
        let second = TagFile::read_from_bytes(&files[0].1).unwrap();
        assert!(Arc::ptr_eq(&first.tag_stream.layout, &second.tag_stream.layout), "the same bytes, the same layout");
        set_layout_sharing(false);
        let third = TagFile::read_from_bytes(&files[0].1).unwrap();
        assert!(!Arc::ptr_eq(&first.tag_stream.layout, &third.tag_stream.layout), "control: sharing off, a layout of its own");
        set_layout_sharing(true);

        let Some(h4) = crate::test_kits::kit_tags("BLAM_TEST_H4EK") else { return };
        let model = TagFile::read(h4.join("objects/vehicles/human/storm_warthog/storm_warthog.render_model")).expect("the warthog reads");
        // Every field of the model looked up by its own name, the lookup a
        // concept reader makes for each field it reads.
        fn by_name(s: &crate::TagStruct<'_>, out: &mut String) {
            use std::fmt::Write as _;
            for field in s.fields() {
                let named = s.field(field.name()).expect("a field found by its own name");
                writeln!(out, "{:?}", named.value()).expect("a String takes the write");
                if let Some(child) = named.as_struct() {
                    by_name(&child, out);
                }
                if let Some(block) = named.as_block() {
                    for element in block.iter() {
                        by_name(&element, out);
                    }
                }
            }
        }
        let lookups = |indexed: bool| {
            set_field_name_index(indexed);
            let start = std::time::Instant::now();
            let mut out = String::new();
            by_name(&model.root(), &mut out);
            (start.elapsed(), out)
        };
        let (walked, by_walk) = lookups(false);
        let (indexed, by_index) = lookups(true);
        assert_eq!(by_walk, by_index, "the same fields");
        println!("storm_warthog by-name lookups: by walk {walked:?}, by index {indexed:?}");
    }
}

#[cfg(test)]
mod lookup_cost {
    use super::*;

    /// Per struct size, the cost of a lookup of each of the struct's field
    /// names by walk and by index (manual measurement).
    #[test]
    #[ignore = "measurement"]
    fn lookup_cost_by_struct_size() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let tag = crate::TagFile::read(tags.join("levels/multi/30_settlement/30_settlement.scenario")).unwrap();
        let mut buckets: std::collections::BTreeMap<usize, (u64, f64, f64)> = Default::default();
        let mut visit = |s: crate::TagStruct<'_>| {
            let names: Vec<String> = s.fields().map(|f| crate::tag_files::tag_field_names::clean_field_name(f.name()).into_owned()).filter(|n| !n.is_empty()).collect();
            if names.is_empty() { return; }
            let bucket = match names.len() { 0..=8 => 8, 9..=16 => 16, 17..=32 => 32, 33..=64 => 64, _ => 1000 };
            let time = |indexed: bool| {
                set_field_name_index(indexed);
                let start = std::time::Instant::now();
                for _ in 0..50 { for n in &names { std::hint::black_box(s.field(n)); } }
                start.elapsed().as_secs_f64() * 1e9 / (50 * names.len()) as f64
            };
            let (w, i) = (time(false), time(true));
            let e = buckets.entry(bucket).or_default();
            e.0 += 1; e.1 += w; e.2 += i;
        };
        fn walk_structs<'a>(s: crate::TagStruct<'a>, out: &mut Vec<crate::TagStruct<'a>>) {
            out.push(s);
            for f in s.fields() {
                if let Some(b) = f.as_block() { for e in b.iter().take(2) { walk_structs(e, out); } }
                if let Some(n) = f.as_struct() { walk_structs(n, out); }
            }
        }
        let mut all = Vec::new();
        walk_structs(tag.root(), &mut all);
        for s in all { visit(s); }
        set_field_name_index(true);
        for (b, (n, w, i)) in buckets { println!("structs up to {b} fields: {n}, walk {:.0} ns, index {:.0} ns per lookup", w / n as f64, i / n as f64); }
    }
}
