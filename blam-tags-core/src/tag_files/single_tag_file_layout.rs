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
//! - `read_layout_shared`: a tag whose `blay` chunk is the same as one read
//!   before shares that tag's parsed [`TagLayout`]. The chunk's first 20 bytes,
//!   the [`SingleTagFileLayoutIdentifier`], are not part of the question: they
//!   say which build wrote the layout or are a new guid, so most tags of one
//!   layout differ in them alone, and each tag keeps its own. A Reach kit's
//!   tags have 921 layouts and a Halo 4 kit's 1,277. The shared ones are held
//!   up to [`SHARED_LAYOUT_BYTES`] of chunk bytes, the one asked for longest
//!   ago let go first; a tag keeps its own until it is dropped.
//! - `LayoutTables`: what is worked out from a layout and asked for once per
//!   tag, element or field: names, child slots, plans, the forms of an older
//!   engine.

use std::any::TypeId;
use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};

use crate::error::TagReadError;
use crate::io::Endian;
use crate::io::slice::Cursor;
use crate::tag_files::old_names::OldNames;
use crate::tag_files::read_plan::{ReadPlan, Want};
use crate::tag_files::tag_field_names::clean_field_name;
use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::tag_group_layout::{AdjustKey, TagLayout};

/// The `blay` chunk bytes the shared layouts may hold, all told.
pub const SHARED_LAYOUT_BYTES: usize = 24 << 20;

/// A `blay` chunk larger than this is parsed for its tag alone.
const LARGEST_SHARED_LAYOUT: usize = 4 << 20;

/// The 20 bytes in front of a layout that differ per tag: tool's
/// `s_single_tag_file_layout_identifier`. Kept beside the shared layout on
/// [`TagStream`](crate::tag_files::tag_group_stream_runtime::TagStream) and
/// written back per tag.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SingleTagFileLayoutIdentifier {
    /// The number of the build that wrote the layout; `u32::MAX` for one that
    /// is not tracked, whose guid tells it apart.
    pub build_number: u32,
    /// A guid made when the layout was written, zero beside a build number.
    pub unique_identifier: [u8; 16],
}

/// `mutex`, whatever happened to a thread that held it: what it guards here is
/// whole between any two steps.
pub(in crate::tag_files) fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

//================================================================================
// The shared layouts
//================================================================================

/// One layout and the bytes it was parsed from.
struct Entry {
    endian: Endian,
    /// The `blay` payload behind the identifier.
    bytes: Box<[u8]>,
    layout: Arc<TagLayout>,
}

impl Entry {
    fn is_of(&self, endian: Endian, bytes: &[u8]) -> bool {
        self.endian == endian && *self.bytes == *bytes
    }
}

struct Bucket {
    entries: Arc<Vec<Arc<Entry>>>,
    /// [`SharedLayouts::clock`] when this hash was last asked for.
    asked: u64,
}

struct SharedLayouts {
    by_hash: HashMap<u64, Bucket>,
    /// Bytes held, and how many may be.
    held: usize,
    budget: usize,
    /// Goes up by one per question, so a bucket's last one orders them.
    clock: u64,
    parsed: u64,
}

impl SharedLayouts {
    fn new(budget: usize) -> Self {
        Self { by_hash: HashMap::new(), held: 0, budget, clock: 0, parsed: 0 }
    }

    /// The entries that may be of the hashed bytes, to be compared by the
    /// caller, who then need not hold the lock.
    fn candidates(&mut self, hash: u64) -> Option<Arc<Vec<Arc<Entry>>>> {
        self.clock += 1;
        let bucket = self.by_hash.get_mut(&hash)?;
        bucket.asked = self.clock;
        Some(Arc::clone(&bucket.entries))
    }

    /// Keep a newly parsed entry after the caller's recheck under the parse
    /// stripe. Return the evicted buckets to drop once the locks are free.
    fn keep(&mut self, hash: u64, entry: Arc<Entry>) -> Vec<Bucket> {
        self.clock += 1;
        self.parsed += 1;
        self.held += entry.bytes.len();
        let bucket = self.by_hash.entry(hash).or_insert_with(|| Bucket { entries: Arc::default(), asked: 0 });
        bucket.asked = self.clock;
        Arc::make_mut(&mut bucket.entries).push(entry);

        let mut gone = Vec::new();
        while self.held > self.budget {
            // Entries of one hash are asked for together, so they go together.
            let oldest = self
                .by_hash
                .iter()
                .map(|(&hash, bucket)| (bucket.asked, hash))
                .min();
            let Some(bucket) = oldest.and_then(|(_, hash)| self.by_hash.remove(&hash)) else {
                break;
            };
            self.held -= bucket.entries.iter().map(|entry| entry.bytes.len()).sum::<usize>();
            gone.push(bucket);
        }
        gone
    }
}

const PARSE_STRIPES: usize = 64;

struct SharedLayoutCache {
    layouts: Mutex<SharedLayouts>,
    parse_locks: [Mutex<()>; PARSE_STRIPES],
    direct_hits: AtomicU64,
    raced_hits: AtomicU64,
}

impl SharedLayoutCache {
    fn new(budget: usize) -> Self {
        Self {
            layouts: Mutex::new(SharedLayouts::new(budget)),
            parse_locks: [const { Mutex::new(()) }; PARSE_STRIPES],
            direct_hits: AtomicU64::new(0),
            raced_hits: AtomicU64::new(0),
        }
    }

    fn find(&self, hash: u64, endian: Endian, bytes: &[u8], raced: bool) -> Option<Arc<TagLayout>> {
        let candidates = locked(&self.layouts).candidates(hash)?;
        let entry = candidates.iter().find(|entry| entry.is_of(endian, bytes))?;
        let hits = if raced { &self.raced_hits } else { &self.direct_hits };
        hits.fetch_add(1, Ordering::Relaxed);
        Some(Arc::clone(&entry.layout))
    }

    fn read(&self, input: &mut Cursor<'_>) -> Result<(Arc<TagLayout>, SingleTagFileLayoutIdentifier), TagReadError> {
        let Some((identifier, bytes, end)) = split_layout_chunk(input) else {
            return parse_layout(input);
        };
        let endian = input.endian();
        let hash = chunk_hash(bytes);
        if let Some(layout) = self.find(hash, endian, bytes, false) {
            input.seek(end)?;
            return Ok((layout, identifier));
        }

        // The parser only reads and validates this chunk; it cannot re-enter
        // the cache. A hash's stripe serializes insertion, including collisions.
        let stripe = locked(&self.parse_locks[hash as usize % PARSE_STRIPES]);
        if let Some(layout) = self.find(hash, endian, bytes, true) {
            input.seek(end)?;
            return Ok((layout, identifier));
        }

        let (layout, identifier) = parse_layout(input)?;
        let entry = Arc::new(Entry { endian, bytes: Box::from(bytes), layout: Arc::clone(&layout) });
        let gone = locked(&self.layouts).keep(hash, entry);
        drop(stripe);
        drop(gone);
        Ok((layout, identifier))
    }

    fn stats(&self) -> [u64; 4] {
        let layouts = locked(&self.layouts);
        let raced = self.raced_hits.load(Ordering::Relaxed);
        [self.direct_hits.load(Ordering::Relaxed) + raced, layouts.parsed, raced, layouts.held as u64]
    }
}

fn shared_layouts() -> &'static SharedLayoutCache {
    static SHARED: OnceLock<SharedLayoutCache> = OnceLock::new();
    SHARED.get_or_init(|| SharedLayoutCache::new(SHARED_LAYOUT_BYTES))
}

/// Process-wide cache counters: `[hits, parsed, raced_hits, held_serialized_bytes]`.
/// Hits include those found on recheck after an initial miss. `parsed` counts
/// successful cache-eligible parses, and held bytes exclude the per-tag identifiers.
#[doc(hidden)]
pub fn shared_layout_stats() -> [u64; 4] {
    shared_layouts().stats()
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

/// The `blay` chunk at the cursor's place taken apart: its identifier, the
/// bytes that make the layout, and where the chunk ends. `None` for one that is
/// not whole or too large to be kept, which is left to [`TagLayout::read`].
fn split_layout_chunk<'a>(input: &Cursor<'a>) -> Option<(SingleTagFileLayoutIdentifier, &'a [u8], usize)> {
    let mut ahead = input.clone();
    let header = ahead.expect_chunk(u32::from_be_bytes(*b"blay"), 2, "blay").ok()?;
    if header.size as usize > LARGEST_SHARED_LAYOUT {
        return None;
    }
    let mut payload = ahead.within(header.size, "blay").ok()?;
    let identifier =
        SingleTagFileLayoutIdentifier { build_number: payload.u32().ok()?, unique_identifier: payload.guid().ok()? };
    let bytes = payload.take(payload.remaining()).ok()?;
    Some((identifier, bytes, ahead.position()))
}

/// The `blay` chunk at the cursor's place as a layout, the one already parsed
/// from the same bytes if there is one, and the identifier in front of it,
/// which the layout itself does not have. The cursor is left behind the chunk;
/// an error is the one [`TagLayout::read`] gives.
pub(crate) fn read_layout_shared(
    input: &mut Cursor<'_>,
) -> Result<(Arc<TagLayout>, SingleTagFileLayoutIdentifier), TagReadError> {
    shared_layouts().read(input)
}

fn parse_layout(input: &mut Cursor<'_>) -> Result<(Arc<TagLayout>, SingleTagFileLayoutIdentifier), TagReadError> {
    let mut layout = TagLayout::read(input)?;
    let identifier = layout.identifier();
    layout.root_data_size = 0;
    layout.guid = [0; 16];
    Ok((Arc::new(layout), identifier))
}

//================================================================================
// What is worked out once per layout
//================================================================================

/// What was worked out from a layout, per struct and as it was asked for. A
/// copy of the layout starts with none of it, since a copy may be changed; only
/// the old names it answers to stay with it.
pub(crate) struct LayoutTables {
    /// Tells this layout from every other, for a plan that is asked about a
    /// row of another one. An address would not do: it is used again.
    id: u64,
    structs: OnceLock<Box<[StructTables]>>,
    adjusted: Mutex<Vec<Arc<AdjustedForm>>>,
    old_names: Option<Arc<OldNames>>,
}

#[derive(Default)]
struct StructTables {
    names: OnceLock<Names>,
    shape: OnceLock<StructShape>,
    plans: RwLock<Vec<Arc<ReadPlan>>>,
}

/// A changed form of the layout. Its own lock is held while it is made, so two
/// threads that ask for one form make it once, and other forms do not wait.
struct AdjustedForm {
    key: AdjustKey,
    /// Keeps the address in [`AdjustKey::OldNames`] taken.
    _names: Option<Arc<OldNames>>,
    /// `None`: this form is the layout as it is.
    layout: OnceLock<Option<Arc<TagLayout>>>,
}

/// What a clean name finds in one struct.
#[derive(Clone, Copy)]
pub(crate) struct NamedField {
    first: u32,
    enterable: u32,
}

/// No field, in a [`NamedField`] and a [`StructShape`].
const NONE: u32 = u32::MAX;

fn some_index(index: u32) -> Option<usize> {
    (index != NONE).then_some(index as usize)
}

impl NamedField {
    /// The first field of the name.
    pub(crate) fn first(self) -> Option<usize> {
        some_index(self.first)
    }

    /// The first field of the name that holds structs.
    pub(crate) fn enterable(self) -> Option<usize> {
        some_index(self.enterable)
    }
}

/// How a struct's elements are made up.
pub(crate) struct StructShape {
    /// Per field from the struct's first, where its entry is among the
    /// `sub_chunks` of an element that has all of them.
    slots: Box<[u32]>,
    /// See [`TagLayout::get_struct_expected_children`].
    pub(crate) expected_children: u32,
    /// See [`TagLayout::has_trailing`].
    pub(crate) trailing: bool,
    /// Whether an inline struct in it can be of another size in a tag; see
    /// [`TagLayout::field_can_change_size`].
    pub(crate) changes_size: bool,
}

impl StructShape {
    /// The slot of the struct's field number `field`.
    pub(crate) fn slot(&self, field: usize) -> Option<usize> {
        some_index(*self.slots.get(field)?)
    }

    fn of(layout: &TagLayout, struct_index: usize) -> Self {
        let mut slots = Vec::new();
        let mut next_slot = 0;
        let mut expected_children = 0;
        let mut trailing = false;
        let mut changes_size = false;
        for (_, field) in struct_fields(layout, struct_index) {
            let field_type = layout.field_types.get(field.type_index as usize);
            if field_type.is_some_and(|field_type| field_type.needs_sub_chunk != 0) {
                expected_children += 1;
            }
            let (has_entry, follows) = match field.field_type {
                TagFieldType::Block | TagFieldType::Data | TagFieldType::TagReference | TagFieldType::StringId => {
                    (true, true)
                }
                // Of 32 bytes it is a Halo 2 beta's name, inline in the element.
                TagFieldType::OldStringId => {
                    let stored_apart = field_type.is_none_or(|field_type| field_type.size != 32);
                    (stored_apart, stored_apart)
                }
                TagFieldType::Struct => (
                    true,
                    layout.struct_is_tagged(field.definition)
                        || layout.has_trailing(unversioned_struct(layout, field.definition)),
                ),
                TagFieldType::Array => {
                    let inner = layout.array_layouts.get(field.definition as usize);
                    let follows = inner.is_some_and(|array| {
                        array.count != 0 && layout.has_trailing(unversioned_struct(layout, array.struct_index))
                    });
                    (true, follows)
                }
                TagFieldType::ApiInterop | TagFieldType::PageableResource => (true, false),
                _ => (false, false),
            };
            slots.push(if has_entry { next_slot } else { NONE });
            next_slot += u32::from(has_entry);
            trailing |= follows;
            changes_size |= layout.field_can_change_size(field);
        }
        Self { slots: slots.into_boxed_slice(), expected_children, trailing, changes_size }
    }
}

/// The struct an inline struct or array element without a header is stored as:
/// version 0 of the one its field names.
pub(crate) fn unversioned_struct(layout: &TagLayout, base: u32) -> usize {
    match layout.struct_version_table.get(base as usize) {
        Some(Some(versions)) => versions.first().copied().unwrap_or(base) as usize,
        Some(None) | None => base as usize,
    }
}

/// The fields of a struct with their index in the layout, terminator excluded.
/// None for a struct the layout does not have.
pub(crate) fn struct_fields(
    layout: &TagLayout,
    struct_index: usize,
) -> impl Iterator<Item = (usize, &crate::tag_files::tag_group_layout::TagFieldLayout)> {
    let first = layout.struct_layouts.get(struct_index).map_or(layout.fields.len(), |s| s.first_field_index as usize);
    layout
        .fields
        .iter()
        .enumerate()
        .skip(first)
        .take_while(|(_, field)| field.field_type != TagFieldType::Terminator)
}

impl Default for LayoutTables {
    fn default() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            structs: OnceLock::new(),
            adjusted: Mutex::default(),
            old_names: None,
        }
    }
}

impl Clone for LayoutTables {
    fn clone(&self) -> Self {
        Self { old_names: self.old_names.clone(), ..Self::default() }
    }
}

impl std::fmt::Debug for LayoutTables {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutTables").field("id", &self.id).finish_non_exhaustive()
    }
}

impl LayoutTables {
    /// Empty tables of a layout that answers to `names` as well.
    pub(crate) fn with_old_names(names: Arc<OldNames>) -> Self {
        Self { old_names: Some(names), ..Self::default() }
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn old_names(&self) -> Option<&Arc<OldNames>> {
        self.old_names.as_ref()
    }

    fn of(&self, layout: &TagLayout, struct_index: usize) -> Option<&StructTables> {
        self.structs
            .get_or_init(|| layout.struct_layouts.iter().map(|_| StructTables::default()).collect())
            .get(struct_index)
    }

    /// What `clean` finds in struct `struct_index`.
    pub(crate) fn named(&self, layout: &TagLayout, struct_index: usize, clean: &str) -> Option<NamedField> {
        self.of(layout, struct_index)?
            .names
            .get_or_init(|| struct_names(layout, struct_index, self.old_names.as_deref()))
            .get(clean)
            .copied()
    }

    pub(crate) fn shape(&self, layout: &TagLayout, struct_index: usize) -> Option<&StructShape> {
        Some(self.of(layout, struct_index)?.shape.get_or_init(|| StructShape::of(layout, struct_index)))
    }

    /// The plan of `reader` for struct `struct_index`. A layout has a handful
    /// of readers per struct, so they are searched one by one.
    pub(crate) fn plan(
        &self,
        layout: &TagLayout,
        struct_index: usize,
        reader: TypeId,
        fields: &'static [Want],
    ) -> Arc<ReadPlan> {
        let Some(tables) = self.of(layout, struct_index) else {
            return Arc::new(ReadPlan::new(layout, struct_index, reader, fields));
        };
        let of_reader = |plans: &[Arc<ReadPlan>]| plans.iter().find(|plan| plan.reader() == reader).cloned();
        if let Some(plan) = of_reader(&tables.plans.read().unwrap_or_else(PoisonError::into_inner)) {
            return plan;
        }
        let made = Arc::new(ReadPlan::new(layout, struct_index, reader, fields));
        let mut plans = tables.plans.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(plan) = of_reader(&plans) {
            return plan;
        }
        plans.push(Arc::clone(&made));
        made
    }

    /// The form of the layout under `key`, made by `make` for the first who
    /// asks; `None` if `make` said that the layout stays as it is.
    pub(crate) fn adjusted(
        &self,
        key: AdjustKey,
        names: Option<&Arc<OldNames>>,
        make: impl FnOnce() -> Option<TagLayout>,
    ) -> Option<Arc<TagLayout>> {
        let form = {
            let mut forms = locked(&self.adjusted);
            match forms.iter().find(|form| form.key == key) {
                Some(form) => Arc::clone(form),
                None => {
                    let form = Arc::new(AdjustedForm { key, _names: names.cloned(), layout: OnceLock::new() });
                    forms.push(Arc::clone(&form));
                    form
                }
            }
        };
        form.layout.get_or_init(|| make().map(Arc::new)).clone()
    }
}

/// One struct's names: short keys the crate makes itself, so a word-at-a-time
/// hash rather than SipHash (which was most of a lookup's cost).
type Names = HashMap<Box<str>, NamedField, BuildHasherDefault<WordHasher>>;

/// Multiply-rotate over 8-byte words (the `fast_hash` mix, by words).
#[derive(Default)]
struct WordHasher(u64);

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

/// Each field's clean name to what a walk over the struct's fields finds for
/// it, and today's names of the fields stored under old ones.
fn struct_names(layout: &TagLayout, struct_index: usize, old_names: Option<&OldNames>) -> Names {
    let mut names = Names::default();
    for (index, field) in struct_fields(layout, struct_index) {
        let Some(name) = layout.get_string(field.name_offset) else { continue };
        let index = index as u32;
        let enterable = if field.field_type.is_container() { index } else { NONE };
        names
            .entry(Box::from(&*clean_field_name(name)))
            .and_modify(|found| {
                if found.enterable == NONE {
                    found.enterable = enterable;
                }
            })
            .or_insert(NamedField { first: index, enterable });
    }
    let renamed = old_names.map(|old_names| old_names.renamed_fields(layout, struct_index)).unwrap_or_default();
    for (name, index) in renamed {
        let found = names.entry(Box::from(name)).or_insert(NamedField { first: NONE, enterable: NONE });
        found.first = index as u32;
        if layout.fields[index].field_type.is_container() {
            found.enterable = index as u32;
        }
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TagFile;
    use std::path::{Path, PathBuf};

    /// A walk over the struct's fields: the first whose name matches, and that
    /// holds structs if `enterable`.
    fn walk(layout: &TagLayout, struct_index: usize, clean: &str, enterable: bool) -> Option<usize> {
        struct_fields(layout, struct_index)
            .find(|(_, field)| {
                crate::tag_files::tag_data::layout_field_name_matches(layout, field.name_offset, clean)
                    && (!enterable || field.field_type.is_container())
            })
            .map(|(index, _)| index)
    }

    /// Every struct of `layout` asked for each of its own field names, the
    /// names of a few other structs' fields, the empty name and a junk one:
    /// the index answers as the walk does. How many questions were asked.
    fn index_agrees(layout: &TagLayout, what: &str) -> usize {
        let clean = |field: &crate::tag_files::tag_group_layout::TagFieldLayout| {
            layout.get_string(field.name_offset).map(|name| clean_field_name(name).into_owned())
        };
        let names: Vec<String> = layout.fields.iter().filter_map(clean).collect();
        let mut asked = 0;
        for struct_index in 0..layout.struct_layouts.len() {
            let own: Vec<String> = struct_fields(layout, struct_index).filter_map(|(_, field)| clean(field)).collect();
            let others = names.iter().skip(struct_index * 7 % names.len().max(1)).take(12);
            for query in own.iter().chain(others).map(String::as_str).chain(["", "no such field \u{1}"]) {
                let first = walk(layout, struct_index, query, false);
                assert_eq!(layout.find_field(struct_index, query), first, "{what}: struct {struct_index}, {query:?}");
                let enterable = walk(layout, struct_index, query, true);
                assert_eq!(layout.find_enterable(struct_index, query), enterable, "{what}: struct {struct_index}, {query:?}");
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
                asked += index_agrees(&tag.main_stream().layout, &path.display().to_string());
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

    /// Two layouts whose chunks differ in the identifier only are one layout,
    /// and each comes with its own identifier. A difference behind the
    /// identifier makes another layout.
    #[test]
    fn chunks_that_differ_in_the_identifier_share_a_layout() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/camera_track.json")).expect("the H3 layout");
        let written = |layout: &TagLayout| {
            let mut bytes = Vec::new();
            layout.write(&mut bytes).expect("write to memory");
            bytes
        };
        let first = written(&layout);
        layout.root_data_size = 12;
        layout.guid = [0; 16];
        let second = written(&layout);
        assert_ne!(first, second);

        let read = |bytes: &[u8]| {
            let mut input = Cursor::new(bytes, 0, Endian::Le);
            let read = read_layout_shared(&mut input).expect("the layout reads");
            assert_eq!(input.remaining(), 0, "the cursor is left behind the chunk");
            read
        };
        let (a, of_a) = read(&first);
        let (b, of_b) = read(&second);
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(of_b, SingleTagFileLayoutIdentifier { build_number: 12, unique_identifier: [0; 16] });
        for (layout, identifier, bytes) in [(&a, of_a, &first), (&b, of_b, &second)] {
            let mut again = Vec::new();
            layout.write_as(&identifier, &mut again).expect("write to memory");
            assert_eq!(again, *bytes, "each is written with its own identifier");
        }

        layout.struct_layouts.last_mut().expect("a layout has structs").guid = [7; 16];
        let (c, _) = read(&written(&layout));
        assert!(!Arc::ptr_eq(&a, &c));
    }

    #[test]
    fn concurrent_reads_of_one_layout_parse_once() {
        const READERS: usize = 8;
        let layout = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/camera_track.json")).expect("the H3 layout");
        let mut bytes = Vec::new();
        layout.write(&mut bytes).expect("write to memory");
        let input = Cursor::new(&bytes, 0, Endian::Le);
        let (identifier, payload, _) = split_layout_chunk(&input).expect("an eligible layout chunk");
        let cache = SharedLayoutCache::new(SHARED_LAYOUT_BYTES);
        let start = std::sync::Barrier::new(READERS);

        std::thread::scope(|scope| {
            let readers: Vec<_> = (0..READERS)
                .map(|_| scope.spawn(|| {
                    let mut input = Cursor::new(&bytes, 0, Endian::Le);
                    start.wait();
                    let (layout, read_identifier) = cache.read(&mut input).expect("the layout reads");
                    assert_eq!(input.remaining(), 0);
                    assert_eq!(read_identifier, identifier);
                    layout
                }))
                .collect();
            let mut layouts = readers.into_iter().map(|reader| reader.join().expect("the reader finishes"));
            let first = layouts.next().expect("at least one reader");
            assert!(layouts.all(|layout| Arc::ptr_eq(&first, &layout)));
        });

        let [hits, parsed, raced, held] = cache.stats();
        assert_eq!((hits, parsed, held), ((READERS - 1) as u64, 1, payload.len() as u64));
        assert!(raced <= hits);
    }

    #[test]
    fn collision_bucket_snapshots_share_storage_and_hits_match_bytes_and_endian() {
        let layout = TagLayout::from_json(crate::test_kits::definition("halo3_mcc/camera_track.json")).expect("the H3 layout");
        let cache = SharedLayoutCache::new(20);
        let little = Arc::new(layout.clone());
        let big = Arc::new(layout);

        let snapshot = {
            let mut shared = locked(&cache.layouts);
            let entry = Arc::new(Entry { endian: Endian::Le, bytes: Box::from([1, 2]), layout: Arc::clone(&little) });
            assert!(shared.keep(1, entry).is_empty());
            let snapshot = shared.candidates(1).expect("the first entry");
            assert!(Arc::ptr_eq(&snapshot, &shared.candidates(1).expect("the same bucket")));

            let collision = Arc::new(Entry { endian: Endian::Be, bytes: Box::from([1, 2]), layout: Arc::clone(&big) });
            assert!(shared.keep(1, collision).is_empty());
            snapshot
        };

        assert_eq!(snapshot.len(), 1, "inserting a collision leaves the old snapshot intact");
        assert!(cache.find(1, Endian::Le, &[1, 3], false).is_none());
        assert!(Arc::ptr_eq(&cache.find(1, Endian::Le, &[1, 2], false).expect("little endian"), &little));
        assert!(Arc::ptr_eq(&cache.find(1, Endian::Be, &[1, 2], true).expect("big endian"), &big));
        assert_eq!(cache.stats(), [2, 2, 1, 4]);
    }

    /// Over budget, the layout that was asked for longest ago goes, not the one
    /// that was read first.
    #[test]
    fn the_layout_asked_for_longest_ago_is_let_go_first() {
        let layout = Arc::new(
            TagLayout::from_json(crate::test_kits::definition("halo3_mcc/camera_track.json")).expect("the H3 layout"),
        );
        let entry = |byte: u8| Arc::new(Entry {
            endian: Endian::Le,
            bytes: Box::from([byte; 10]),
            layout: Arc::clone(&layout),
        });
        let mut shared = SharedLayouts::new(20);
        assert!(shared.keep(1, entry(1)).is_empty());
        assert!(shared.keep(2, entry(2)).is_empty());
        assert!(shared.candidates(1).is_some());
        let gone = shared.keep(3, entry(3));
        assert_eq!(gone.len(), 1);
        assert_eq!(gone[0].entries[0].bytes[0], 2);
        assert!(shared.candidates(1).is_some());
        assert!(shared.candidates(2).is_none());
        assert_eq!(shared.held, 20);
    }
}
