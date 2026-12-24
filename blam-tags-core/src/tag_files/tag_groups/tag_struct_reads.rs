//! The small readers of [`TagStruct`]: one field by its name, as the value a
//! reader wants, with what Sapien's fixup gives a field that is not there: 0
//! for a number, NONE for an index or a reference, no name, no elements.
//!
//! A field of another type is converted as Sapien converts a file's field when
//! it loads the tag (Reach 0x1409E0AC0): a stored short is read as a real, a
//! stored real as an integer. A type that converts into nothing the reader
//! wants reads as a field that is not there.
//!
//! The `read_*` methods beside these give an `Option` or a math type: they are
//! for a reader to which "not there" matters.

use std::borrow::Cow;

use super::{TagField, TagStruct};
use crate::math::{ArgbColor, RgbColor};
use crate::tag_files::tag_field_names::{clean_field_name, option_display_name};
use crate::tag_files::tag_field_resolve::lookup_container_from_struct;
use crate::tag_files::tag_fields::{read_reference, read_text, FieldNumber, TagFieldData, TagFieldType};

/// A tag reference as it stands in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagReferenceAt<'a> {
    /// The referenced tag's group, a four-character code as a number.
    pub group: u32,
    /// The tag's path without its extension, `\` between folders, in the
    /// file's own spelling.
    pub name: &'a str,
}

impl<'a> TagStruct<'a> {
    /// A real, slider, fraction or angle (in radians), or an integer as a
    /// real. 0 for a missing field and for a value that is not finite.
    pub fn real(&self, name: &str) -> f32 {
        let value = self.real_or(name, 0.0);
        if value.is_finite() { value } else { 0.0 }
    }

    /// [`Self::real`] with another value for a *missing* field: a stored 0
    /// stays 0, and a stored value is given as it is.
    pub fn real_or(&self, name: &str, when_missing: f32) -> f32 {
        self.stored_number(name).and_then(FieldNumber::as_real).unwrap_or(when_missing)
    }

    /// An integer, the stored number of an enum, the bits of a flags field, a
    /// block index (NONE is -1), or a real cut toward 0. 0 for a missing field.
    pub fn int(&self, name: &str) -> i64 {
        self.int_or(name, 0)
    }

    /// [`Self::int`] with another value for a *missing* field.
    pub fn int_or(&self, name: &str, when_missing: i64) -> i64 {
        self.stored_number(name).and_then(FieldNumber::as_integer).unwrap_or(when_missing)
    }

    /// A block index of any width, custom or not, or an integer used as one.
    /// `None` for NONE and for a missing field.
    pub fn index(&self, name: &str) -> Option<usize> {
        usize::try_from(self.stored_number(name)?.as_block_index()?).ok()
    }

    /// Real, angle, fraction or short bounds as `[lower, upper]`. Zeros for a
    /// missing field.
    pub fn bounds(&self, name: &str) -> [f32; 2] {
        match self.stored_value(name) {
            Some(
                TagFieldData::RealBounds(bounds)
                | TagFieldData::AngleBounds(bounds)
                | TagFieldData::FractionBounds(bounds),
            ) => [bounds.lower, bounds.upper],
            Some(TagFieldData::ShortIntegerBounds(bounds)) => [f32::from(bounds.lower), f32::from(bounds.upper)],
            _ => [0.0; 2],
        }
    }

    /// A color as `[red, green, blue]`: a real rgb, a real argb without its
    /// alpha, or a color of bytes, each over 255. Black for a missing field.
    pub fn rgb(&self, name: &str) -> [f32; 3] {
        match self.stored_value(name) {
            Some(TagFieldData::RealRgbColor(color)) => [color.red, color.green, color.blue],
            Some(TagFieldData::RealArgbColor(color)) => [color.red, color.green, color.blue],
            Some(TagFieldData::RgbColor(RgbColor(packed)) | TagFieldData::ArgbColor(ArgbColor(packed))) => {
                let [_, red, green, blue] = unpacked_color(packed);
                [red, green, blue]
            }
            _ => [0.0; 3],
        }
    }

    /// A color with alpha as `[red, green, blue, alpha]`, though the tag
    /// stores alpha first: a real argb, or one of bytes, each over 255. Zeros
    /// for a missing field.
    pub fn argb(&self, name: &str) -> [f32; 4] {
        match self.stored_value(name) {
            Some(TagFieldData::RealArgbColor(color)) => [color.red, color.green, color.blue, color.alpha],
            Some(TagFieldData::ArgbColor(ArgbColor(packed))) => {
                let [alpha, red, green, blue] = unpacked_color(packed);
                [red, green, blue, alpha]
            }
            _ => [0.0; 4],
        }
    }

    /// The text of a string id, old string id, string or long string, borrowed
    /// from the tag. `""` for a missing field.
    pub fn string_id(&self, name: &str) -> &'a str {
        self.field(name)
            .and_then(|field| read_text(field.layout, &field.placed(), field.struct_raw, field.sub_chunk()))
            .unwrap_or("")
    }

    /// The tag a reference field names. `None` for a missing field and for an
    /// empty reference: one without a path, whatever group it was saved with.
    pub fn reference(&self, name: &str) -> Option<TagReferenceAt<'a>> {
        let field = self.field(name)?;
        let (group, name) =
            read_reference(field.layout, &field.placed(), field.struct_raw, field.sub_chunk(), field.endian)?;
        Some(TagReferenceAt { group, name })
    }

    /// The elements of the block or array at a field path (see
    /// [`Self::field_path`]), in order. Empty where there is none.
    pub fn elements(&self, path: &str) -> Vec<TagStruct<'a>> {
        let Some(cursor) = lookup_container_from_struct(self.layout, self.struct_data, self.struct_raw, path) else {
            return Vec::new();
        };
        let field = self.field_at_cursor(&cursor);
        if let Some(block) = field.as_block() {
            return block.iter().collect();
        }
        field.as_array().map(|array| array.iter().collect()).unwrap_or_default()
    }

    /// Whether the option `option` of a flags field is set, the option named
    /// as the editors show it and matched as [`TagField::flag`] matches.
    /// False for a missing field. False too for a field without that option,
    /// which a debug build notes: a misspelt name would otherwise read as
    /// unset forever.
    pub fn has_flag(&self, name: &str, option: &str) -> bool {
        let Some(field) = self.field(name) else {
            return false;
        };
        let flag = field.flag(option);
        #[cfg(any(test, feature = "test-kits"))]
        flag_reads::note(&field.clean_name(), option, flag.is_some());
        let Some(flag) = flag else {
            note_missing_option(field, option);
            return false;
        };
        flag.is_set()
    }

    /// The option an enum field holds, named as the editors show it. `""` for
    /// a missing field and for a value past the end of its options.
    pub fn option(&self, name: &str) -> Cow<'a, str> {
        self.field(name).and_then(|field| field.enum_option()).map_or(Cow::Borrowed(""), option_display_name)
    }

    /// The struct that holds the field `name`: this one, or the first inline
    /// struct under it, depth first, that does. A tag of a child group opens
    /// with its parent group's struct, so this finds the parent's fields
    /// wherever the group's own struct leaves them.
    pub fn holder_of(&self, name: &str) -> Option<TagStruct<'a>> {
        if self.field(name).is_some() {
            return Some(*self);
        }
        self.fields_all().filter_map(|field| field.as_struct()).find_map(|inner| inner.holder_of(name))
    }

    fn stored_number(&self, name: &str) -> Option<FieldNumber> {
        let field = self.field(name)?;
        if !matches!(field.field_type(), TagFieldType::Custom | TagFieldType::Explanation) {
            return field.number();
        }
        // An editor marker can name a stored value without occupying its
        // bytes, as in Reach's low-pass settings.
        let name = clean_field_name(name);
        self.fields()
            .filter(|candidate| candidate.clean_name() == name)
            .find_map(|candidate| candidate.number())
    }

    fn stored_value(&self, name: &str) -> Option<TagFieldData> {
        self.field(name)?.value()
    }
}

/// The four bytes of a packed color over 255, highest first: alpha, red,
/// green, blue. An rgb color leaves the first unused.
fn unpacked_color(packed: u32) -> [f32; 4] {
    packed.to_be_bytes().map(|channel| f32::from(channel) / 255.0)
}

/// For tests: a record of every option [`TagStruct::has_flag`] was asked for
/// on a field that exists, and whether the field's list held it. A misspelt
/// or stale name reads unset forever without an error, so a test loads real
/// tags and asserts every name it asked for resolved in one of them.
#[cfg(any(test, feature = "test-kits"))]
pub mod flag_reads {
    use std::cell::RefCell;

    /// One read: the field's clean name, the option as asked, and whether
    /// the field has it.
    pub type FlagRead = (String, String, bool);

    thread_local! {
        static READS: RefCell<Option<Vec<FlagRead>>> = const { RefCell::new(None) };
    }

    /// Notes one read, when a recording is under way on this thread.
    pub(super) fn note(field: &str, option: &str, resolved: bool) {
        READS.with(|reads| {
            if let Some(reads) = reads.borrow_mut().as_mut() {
                reads.push((field.to_owned(), option.to_owned(), resolved));
            }
        });
    }

    /// Runs `body` and returns, beside its result, what it asked
    /// [`TagStruct::has_flag`](super::TagStruct::has_flag) for on this
    /// thread. Reads on other threads are not seen.
    pub fn recording<R>(body: impl FnOnce() -> R) -> (R, Vec<FlagRead>) {
        let outer = READS.with(|reads| reads.replace(Some(Vec::new())));
        let result = body();
        let read = READS.with(|reads| reads.replace(outer)).unwrap_or_default();
        (result, read)
    }
}

/// Says, once per struct, field and option, that a reader asked for an option
/// the field does not have.
#[cfg(debug_assertions)]
fn note_missing_option(field: TagField<'_>, option: &str) {
    use std::collections::BTreeSet;
    use std::sync::{Mutex, PoisonError};

    static NOTED: Mutex<BTreeSet<[String; 3]>> = Mutex::new(BTreeSet::new());
    let owner = field.parent_definition().name().to_owned();
    let name = field.clean_name().into_owned();
    let text = format!("`{owner}`: the field `{name}` has no option `{option}`");
    let first = NOTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert([owner, name, option.to_owned()]);
    if first {
        eprintln!("{text}");
    }
}

#[cfg(not(debug_assertions))]
fn note_missing_option(_field: TagField<'_>, _option: &str) {}

#[cfg(test)]
mod tests {
    use super::TagReferenceAt;
    use crate::tag_files::tag_fields::{StringIdData, TagFieldData, TagReferenceData};
    use crate::TagFile;

    fn halo3(group: &str) -> TagFile {
        TagFile::new(crate::test_kits::definition(&format!("halo3_mcc/{group}.json"))).expect("a Halo 3 definition")
    }

    /// The recorder notes each option asked of a field that exists, and
    /// whether the field has it: a misspelt name is noted as unresolved, and
    /// a field the struct lacks is no read at all. Outside a recording
    /// nothing is kept.
    #[test]
    fn a_misspelt_flag_name_is_recorded_as_resolving_to_no_option() {
        use super::flag_reads::recording;
        let particle = halo3("particle");
        let root = particle.root();
        let holder = root.holder_of("appearance flags").expect("a particle has appearance flags");
        holder.has_flag("appearance flags", "random u mirorr");
        let ((), read) = recording(|| {
            holder.has_flag("appearance flags", "random u mirror");
            holder.has_flag("appearance flags", "random u mirorr");
            holder.has_flag("no field has this name", "random u mirror");
        });
        assert_eq!(
            read,
            [
                ("appearance flags".to_owned(), "random u mirror".to_owned(), true),
                ("appearance flags".to_owned(), "random u mirorr".to_owned(), false),
            ]
        );
        let ((), after) = recording(|| ());
        assert!(after.is_empty(), "the read before the recording is not kept: {after:?}");
    }

    /// A stored 0 is a value: only a field that is not there takes the
    /// reader's own default, and a field of a type that does not convert is
    /// not there.
    #[test]
    fn only_a_missing_field_takes_the_default() {
        let mut bitmap = halo3("bitmap");
        let root = bitmap.root();
        assert_eq!(root.real_or("no such field", 1.0), 1.0);
        assert_eq!(root.int_or("no such field", 7), 7);
        assert_eq!(root.int_or("processed pixel data", 7), 7, "data is no number");
        assert_eq!(root.index("no such field"), None);
        assert_eq!(root.string_id("no such field"), "");
        assert_eq!(root.reference("no such field"), None);
        assert!(root.elements("no such field").is_empty());
        assert!(!root.has_flag("no such field", "x"));
        assert_eq!(root.option("no such field"), "");

        let mut edit = bitmap.root_mut();
        let mut field = edit.field_path_mut("bitmaps").expect("bitmaps");
        field.as_block_mut().expect("a block").add_element();
        let images = bitmap.root().elements("bitmaps");
        assert_eq!(images.len(), 1);
        assert_eq!(images[0].int_or("width", 7), 0, "a stored 0 stays 0");
        assert_eq!(images[0].real_or("width", 7.0), 0.0, "a short is read as a real");
    }

    #[test]
    fn a_numeric_reader_skips_the_reach_lowpass_editor_marker() {
        let mut tag = TagFile::new(crate::test_kits::definition("haloreach_mcc/sound_environment.json")).unwrap();
        tag.root_mut()
            .field_path_mut("lowpass settings/real:cutoff frequency")
            .unwrap()
            .set(TagFieldData::Real(1200.0))
            .unwrap();
        let lowpass = tag.root().field("lowpass settings").unwrap().as_struct().unwrap();
        assert_eq!(lowpass.real("cutoff frequency"), 1200.0);
        assert_eq!(lowpass.int("cutoff frequency"), 1200);
    }

    /// A value that is not finite reads as 0, and `real_or` still gives it.
    #[test]
    fn a_real_that_is_not_finite_reads_as_zero() {
        let mut model = halo3("model");
        let set = |model: &mut TagFile, value: f32| {
            let mut root = model.root_mut();
            let mut field = root.field_mut("disappear distance").expect("disappear distance");
            field.set(TagFieldData::Real(value)).expect("a real");
        };
        set(&mut model, f32::NAN);
        assert_eq!(model.root().real("disappear distance"), 0.0);
        assert!(model.root().real_or("disappear distance", 1.0).is_nan());
        set(&mut model, 2.5);
        assert_eq!(model.root().real("disappear distance"), 2.5);
        assert_eq!(model.root().int("disappear distance"), 2, "a real is cut");
    }

    /// A reference is given as the file spells it, and one without a path is
    /// no reference, whatever group it kept.
    #[test]
    fn a_reference_without_a_path_is_none() {
        let mode = u32::from_be_bytes(*b"mode");
        let mut model = halo3("model");
        let set = |model: &mut TagFile, name: &str| {
            let mut root = model.root_mut();
            let mut field = root.field_mut("render model").expect("render model");
            let group_tag_and_name = Some((mode, name.to_owned()));
            field.set(TagFieldData::TagReference(TagReferenceData { group_tag_and_name })).expect("a reference");
        };
        set(&mut model, "objects\\Crate\\crate");
        assert_eq!(
            model.root().reference("render model"),
            Some(TagReferenceAt { group: mode, name: "objects\\Crate\\crate" })
        );
        set(&mut model, "");
        assert_eq!(model.root().reference("render model"), None);
    }

    /// A child group's tag finds its parent's fields through the opening
    /// structs, and reads a string id there without copying it.
    #[test]
    fn holder_of_goes_down_to_the_parent_groups_struct() {
        let mut biped = halo3("biped");
        assert!(biped.root().field("default model variant").is_none(), "the field is the object's");
        let mut root = biped.root_mut();
        let mut field = root.field_path_mut("unit/object/default model variant").expect("the object's field");
        field.set(TagFieldData::StringId(StringIdData { string: "default".to_owned() })).expect("a string id");
        let holder = biped.root().holder_of("default model variant").expect("the object struct");
        assert_eq!(holder.string_id("default model variant"), "default");
        assert!(biped.root().holder_of("no such field").is_none());
    }
}
