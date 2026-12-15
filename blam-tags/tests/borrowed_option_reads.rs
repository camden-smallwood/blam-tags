//! Enum and flags reads that borrow their names from the layout.
//!
//! [`TagField::value`] hands back an owned value, so an enum read copies its
//! option name and a flags read a `Vec` of set-bit names. The predicates
//! (`enum_is`, `TagFlag::is_set`) and the typed readers threw those copies
//! away; they now read the stored integer and borrow names, and this suite
//! counts allocations to pin that, with `value()` itself as the case that
//! does allocate (so the counter is seen to count).

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use blam_tags::tag_files::tag_groups::TagField;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags::tag_files::single_tag_file::TagFile;

/// The system allocator, counting this thread's allocations, so tests on
/// other threads do not disturb a count.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: every call forwards to `System` unchanged; the count is a
// thread-local `Cell` with a const initializer, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller's contract is `System`'s.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` above, which is `System`'s.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: as for `dealloc`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// How many allocations `f` makes on this thread, and what it returned.
fn allocations<R>(f: impl FnOnce() -> R) -> (usize, R) {
    let before = ALLOCATIONS.with(Cell::get);
    let result = std::hint::black_box(f());
    (ALLOCATIONS.with(Cell::get) - before, result)
}

/// A Reach bitmap with `curve mode` on its third option and three `Flags`
/// bits set, built from the definitions so the suite needs no kit.
fn bitmap() -> TagFile {
    let mut tag = TagFile::new(common::definitions("haloreach_mcc").join("bitmap.json")).expect("a Reach bitmap");
    let mut root = tag.root_mut();
    root.field_mut("curve mode").expect("curve mode").set_option("force PRETTY").expect("an option it has");
    root.field_mut("Flags")
        .expect("Flags")
        .set(TagFieldData::WordFlags { value: 0b1_0011, names: Vec::new() })
        .expect("a word flags value");
    tag
}

#[test]
fn enum_and_flag_reads_borrow_instead_of_allocating() {
    let tag = bitmap();
    let root = tag.root();
    let curve = root.field("curve mode").expect("curve mode");
    let flags = root.field("Flags").expect("Flags");

    // The disagreeing case: an owned read copies the names.
    let (owned, _) = allocations(|| curve.value());
    assert!(owned >= 1, "value() on an enum copies its option name ({owned} allocations)");
    let (owned, _) = allocations(|| flags.value());
    assert!(owned >= 1, "value() on flags copies the set-bit names ({owned} allocations)");

    let (count, index) = allocations(|| curve.enum_index());
    assert_eq!((count, index), (0, Some(2)));
    let (count, option) = allocations(|| curve.enum_option());
    assert_eq!(count, 0);
    assert!(option.is_some_and(|name| name.starts_with("force PRETTY")), "{option:?}");
    let (count, is) = allocations(|| curve.enum_is("force PRETTY"));
    assert_eq!((count, is), (0, true));

    let (count, bits) = allocations(|| flags.flag_bits());
    assert_eq!((count, bits), (0, Some(0b1_0011)));
    let (count, set) = allocations(|| flags.flag_names().map(|(bit, _)| bit).sum::<u32>());
    assert_eq!((count, set), (0, 1 + 4));
    let first = flags.flag_names().next().expect("bit 0 is set").1;
    let (count, is_set) = allocations(|| flags.flag(first).map(|flag| flag.is_set()));
    assert_eq!((count, is_set), (0, Some(true)));
}

/// What `value()` says an enum or flags field holds, as the borrowed
/// accessors say it.
fn borrowed(field: &TagField<'_>) -> Option<TagFieldData> {
    let index = field.enum_index();
    let name = field.enum_option().map(str::to_owned);
    let names = || field.flag_names().map(|(bit, name)| (bit, name.to_owned())).collect();
    Some(match field.value()? {
        TagFieldData::CharEnum { .. } => TagFieldData::CharEnum { value: index? as i8, name },
        TagFieldData::ShortEnum { .. } => TagFieldData::ShortEnum { value: index? as i16, name },
        TagFieldData::LongEnum { .. } => TagFieldData::LongEnum { value: index? as i32, name },
        TagFieldData::ByteFlags { .. } => TagFieldData::ByteFlags { value: field.flag_bits()? as u8, names: names() },
        TagFieldData::WordFlags { .. } => TagFieldData::WordFlags { value: field.flag_bits()? as u16, names: names() },
        TagFieldData::LongFlags { .. } => TagFieldData::LongFlags { value: field.flag_bits()? as u32, names: names() },
        other => {
            assert_eq!((index, field.flag_bits()), (None, None), "{other:?} is not an enum or flags");
            return None;
        }
    })
}

/// Every enum and flags field under `root`, the borrowed read compared with
/// `value()`; returns how many were compared.
fn compare_struct(root: blam_tags::tag_files::tag_groups::TagStruct<'_>, path: &str) -> usize {
    let mut compared = 0;
    for field in root.fields() {
        if let Some(read) = borrowed(&field) {
            assert_eq!(Some(read), field.value(), "{path}: {}", field.name());
            compared += 1;
        }
        if let Some(nested) = field.as_struct() {
            compared += compare_struct(nested, path);
        }
        if let Some(block) = field.as_block() {
            compared += block.iter().map(|element| compare_struct(element, path)).sum::<usize>();
        }
        if let Some(array) = field.as_array() {
            compared += array.iter().map(|element| compare_struct(element, path)).sum::<usize>();
        }
    }
    compared
}

/// The borrowed reads agree with `value()` on real tags: a Reach biped (an
/// MCC layout, which skips measuring inline structs) and Halo 2 damage
/// effects, whose tagged `MAPP` structs move the fields after them.
#[test]
fn borrowed_reads_agree_with_value_on_kit_tags() {
    if let Some(tag) = common::kit_tag("BLAM_TEST_HREK", "objects/characters/marine/marine.biped") {
        let compared = compare_struct(tag.root(), "marine.biped");
        assert!(compared >= 30, "marine.biped: only {compared} enum and flags fields");
    }
    for rel in ["globals/collision.damage_effect", "globals/flaming_death.damage_effect"] {
        let Some(tag) = common::kit_classic_tag("BLAM_TEST_H2EK", "halo2_mcc", "damage_effect", rel) else {
            continue;
        };
        let compared = compare_struct(tag.root(), rel);
        assert!(compared > 0, "{rel}: no enum or flags fields");
    }
}
