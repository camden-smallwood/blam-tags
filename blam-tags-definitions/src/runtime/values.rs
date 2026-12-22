//! The value types generated fields hold.

use std::fmt;
use std::marker::PhantomData;
use std::sync::OnceLock;

use blam_tags_core::TagField;
use blam_tags_core::tag_files::tag_fields::TagFieldData;

use super::{DecodeContext, Path, TagDecode, absent, integer, mismatched, unknown_option};
use super::fold;

/// A string id, by its text (string id numbers differ between builds).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct StringId(pub String);

impl TagDecode for StringId {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        use TagFieldData as D;
        match field.value() {
            Some(D::StringId(s) | D::OldStringId(s)) => StringId(s.string),
            Some(D::String(s) | D::LongString(s)) => StringId(s),
            Some(_) => mismatched(&field, path, cx),
            None => absent(&field, path, cx),
        }
    }
}

/// A reference to another tag: its group tag and path, or none.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct TagReference {
    pub group: Option<u32>,
    pub path: String,
}

impl TagReference {
    pub fn is_none(&self) -> bool {
        self.group.is_none() && self.path.is_empty()
    }
}

impl TagDecode for TagReference {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        match field.value() {
            Some(TagFieldData::TagReference(r)) => match r.group_tag_and_name {
                // A reference with no path points at nothing, whatever group
                // it was saved with (classic tags keep `phys` on an empty
                // reference; written back it is NONE).
                Some((_, p)) if p.is_empty() => TagReference::default(),
                Some((group, p)) => TagReference { group: Some(group), path: p },
                None => TagReference::default(),
            },
            Some(_) => mismatched(&field, path, cx),
            None => absent(&field, path, cx),
        }
    }
}

/// A `data` field's bytes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TagData(pub Vec<u8>);

impl TagDecode for TagData {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        // Halo 2 keeps blobs as a block of one-byte elements.
        if let Some(block) = field.as_block() {
            let byte = |e: blam_tags_core::TagStruct<'_>| e.fields().next().and_then(|f| f.value()).as_ref().and_then(integer).map(|v| v as u8);
            return TagData((0..block.len()).filter_map(|i| block.element(i)).map(|e| byte(e).unwrap_or(0)).collect());
        }
        match field.value() {
            Some(TagFieldData::Data(d) | TagFieldData::Custom(d)) => TagData(d),
            Some(_) => mismatched(&field, path, cx),
            None => absent(&field, path, cx),
        }
    }
}

/// A field not decoded yet (resources, interops, vertex buffers).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Opaque;

impl TagDecode for Opaque {
    fn decode(_: TagField<'_>, _member: u32, _: &Path<'_>, _: &mut DecodeContext) -> Self {
        Opaque
    }
}

/// An index into a block of `T`; `None` for NONE (-1). `T` is `()` where the
/// games don't agree on one block.
pub struct TagBlockIndex<T> {
    pub index: Option<u32>,
    target: PhantomData<fn() -> T>,
}

impl<T> TagBlockIndex<T> {
    pub fn new(index: Option<u32>) -> Self {
        TagBlockIndex { index, target: PhantomData }
    }
}

impl<T> Default for TagBlockIndex<T> {
    /// NONE, as tool leaves a block index the tag doesn't have.
    fn default() -> Self {
        Self::new(None)
    }
}

impl<T> Clone for TagBlockIndex<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for TagBlockIndex<T> {}

impl<T> PartialEq for TagBlockIndex<T> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}
impl<T> Eq for TagBlockIndex<T> {}

impl<T> fmt::Debug for TagBlockIndex<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.index {
            Some(i) => write!(f, "TagBlockIndex({i})"),
            None => write!(f, "TagBlockIndex(NONE)"),
        }
    }
}

impl<T> TagDecode for TagBlockIndex<T> {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        match field.value() {
            Some(v) => match integer(&v) {
                Some(v) if v >= 0 => Self::new(Some(v as u32)),
                Some(_) => Self::new(None),
                None => mismatched(&field, path, cx),
            },
            None => absent(&field, path, cx),
        }
    }
}

/// A tag's block of `T` read through its typed indices (Ares
/// `c_typed_tag_block`): the elements a generated struct decoded, looked up
/// by the [`TagBlockIndex<T>`] fields that point into them, so a block index
/// cannot reach into a block of another type.
pub struct TypedTagBlock<'a, T> {
    elements: &'a [T],
}

impl<'a, T> TypedTagBlock<'a, T> {
    pub fn new(elements: &'a [T]) -> Self {
        TypedTagBlock { elements }
    }

    pub fn len(&self) -> usize {
        self.elements.len()
    }

    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// The element `index` names; `None` for NONE or past the end.
    pub fn get(&self, index: TagBlockIndex<T>) -> Option<&'a T> {
        self.elements.get(usize::try_from(index.index?).ok()?)
    }

    pub fn iter(&self) -> std::slice::Iter<'a, T> {
        self.elements.iter()
    }
}

impl<T> Clone for TypedTagBlock<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for TypedTagBlock<'_, T> {}

impl<'a, T> From<&'a [T]> for TypedTagBlock<'a, T> {
    fn from(elements: &'a [T]) -> Self {
        Self::new(elements)
    }
}

impl<'a, T> From<&'a Vec<T>> for TypedTagBlock<'a, T> {
    fn from(elements: &'a Vec<T>) -> Self {
        Self::new(elements)
    }
}

impl<'a, T> IntoIterator for TypedTagBlock<'a, T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.elements.iter()
    }
}

/// What `#[tag_enum]` / `#[tag_flags]` implement: a merged option list, its
/// variants in definition order, and each game's names and values for them.
pub trait TagOptionList: Copy + 'static {
    /// The variants, in order: a variant's index is its discriminant.
    const VARIANTS: &'static [Self];
    /// Display names, by variant.
    const NAMES: &'static [&'static str];
    /// Per member (a game's list): folded option names and old names → variant.
    const MEMBER_NAMES: &'static [&'static [(&'static str, u32)]];
    /// Per member: the game's value (index or bit) → variant.
    const MEMBER_VALUES: &'static [&'static [u32]];

    fn index(self) -> u32;

    /// The option's display name, as the definitions spell it: what a
    /// concept enum converts it by.
    fn name(self) -> &'static str {
        Self::NAMES[self.index() as usize]
    }

    /// The variant a game's option resolves to. A tag that names its options
    /// is remapped by name, and a name the game's list doesn't have resolves
    /// to nothing — tool drops such a bit and zeroes such an enum
    /// (`tag_field_fixup.cpp`); only an unnamed value goes by position.
    fn resolve(member: u32, name: Option<&str>, value: i64) -> Option<u32> {
        if let Some(name) = name.filter(|n| !n.is_empty()) {
            let key = fold(name);
            let names = Self::MEMBER_NAMES.get(member as usize)?;
            return names.iter().find(|(n, _)| *n == key).map(|(_, v)| *v);
        }
        let values = Self::MEMBER_VALUES.get(member as usize)?;
        usize::try_from(value).ok().and_then(|i| values.get(i)).copied()
    }
}

/// Which variant each option of a tag's own list is, matched by name on the
/// first question and kept with the plan of the field's struct.
#[derive(Debug, Default)]
pub struct OptionPlan(OnceLock<Box<[Option<u32>]>>);

impl OptionPlan {
    /// The variant option (or bit) `value` of `field` is. A value past the
    /// tag's list, or in a field without one, goes by position.
    fn variant<E: TagOptionList>(&self, field: &TagField<'_>, member: u32, value: i64) -> Option<u32> {
        let named = self.0.get_or_init(|| {
            field.definition().option_names().enumerate().map(|(i, name)| E::resolve(member, Some(name), i as i64)).collect()
        });
        match usize::try_from(value).ok().and_then(|i| named.get(i)) {
            Some(variant) => *variant,
            None => E::resolve(member, None, value),
        }
    }
}

/// A generated option the concept enum it converts to has no variant for, by
/// its display name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnmappedOption(pub &'static str);

impl fmt::Display for UnmappedOption {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "option `{}` has no variant", self.0)
    }
}

impl std::error::Error for UnmappedOption {}

/// Storage for a [`TagEnum`]: the engine's `c_enum` type parameter.
pub trait EnumStorage: Copy + Default + fmt::Debug + PartialEq {
    fn from_index(i: i64) -> Self;
    fn to_index(self) -> i64;
}

macro_rules! enum_storage {
    ($($t:ty),*) => {$(
        impl EnumStorage for $t {
            fn from_index(i: i64) -> Self { i as $t }
            fn to_index(self) -> i64 { self as i64 }
        }
    )*};
}
enum_storage!(i8, i16, i32);

/// An enum field: the variant's index in `S` (the engine's `c_enum<E, S>`),
/// the same whichever game it came from; −1 for an option no variant matches.
pub struct TagEnum<E, S> {
    pub value: S,
    options: PhantomData<fn() -> E>,
}

impl<E: TagOptionList, S: EnumStorage> TagEnum<E, S> {
    pub fn new(variant: Option<E>) -> Self {
        let value = variant.map(|v| v.index() as i64).unwrap_or(-1);
        TagEnum { value: S::from_index(value), options: PhantomData }
    }

    pub fn get(&self) -> Option<E> {
        usize::try_from(self.value.to_index()).ok().and_then(|i| E::VARIANTS.get(i)).copied()
    }

    /// The option's display name, as the definitions spell it.
    pub fn name(&self) -> Option<&'static str> {
        usize::try_from(self.value.to_index()).ok().and_then(|i| E::NAMES.get(i)).copied()
    }
}

impl<E, S: Default> Default for TagEnum<E, S> {
    /// The first option, as tool zeroes a field the tag doesn't have.
    fn default() -> Self {
        TagEnum { value: S::default(), options: PhantomData }
    }
}

impl<E, S: Copy> Clone for TagEnum<E, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<E, S: Copy> Copy for TagEnum<E, S> {}

impl<E, S: PartialEq> PartialEq for TagEnum<E, S> {
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<E: TagOptionList + fmt::Debug, S: EnumStorage> fmt::Debug for TagEnum<E, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.get() {
            Some(v) => write!(f, "{v:?}"),
            None => write!(f, "Unrecognized({:?})", self.value),
        }
    }
}

impl<E: TagOptionList, S: EnumStorage> TagDecode for TagEnum<E, S> {
    fn decode(field: TagField<'_>, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        Self::decode_planned(field, &OptionPlan::default(), member, path, cx)
    }

    fn decode_planned(field: TagField<'_>, options: &OptionPlan, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        let value = match field.enum_index() {
            Some(value) => value,
            None => match field.value() {
                Some(other) => match integer(&other) {
                    Some(value) => value,
                    None => return mismatched(&field, path, cx),
                },
                None => return absent(&field, path, cx),
            },
        };
        let variant = options.variant::<E>(&field, member, value).map(i64::from).unwrap_or_else(|| {
            // Tool sets an enum whose option the list lacks to 0
            // (`tag_field_fixup.cpp`): the variant that is this game's 0.
            let name = field.enum_option().map_or_else(|| value.to_string(), str::to_owned);
            unknown_option(&field, &name, path, cx);
            E::MEMBER_VALUES.get(member as usize).and_then(|v| v.first()).map(|v| i64::from(*v)).unwrap_or(-1)
        });
        TagEnum { value: S::from_index(variant), options: PhantomData }
    }
}

/// Storage for [`TagFlags`]: the engine's `c_flags` type parameter.
pub trait FlagStorage: Copy + Default + fmt::Debug + PartialEq {
    fn test(self, bit: u32) -> bool;
    fn set(&mut self, bit: u32);
}

macro_rules! flag_storage {
    ($($t:ty),*) => {$(
        impl FlagStorage for $t {
            fn test(self, bit: u32) -> bool { bit < <$t>::BITS && self & (1 << bit) != 0 }
            fn set(&mut self, bit: u32) { if bit < <$t>::BITS { *self |= 1 << bit; } }
        }
    )*};
}
flag_storage!(u8, u16, u32, u64, u128);

/// A flags field: one bit per variant (the engine's `c_flags<E, S>`), the same
/// whichever game it came from.
pub struct TagFlags<E, S> {
    pub bits: S,
    options: PhantomData<fn() -> E>,
}

impl<E: TagOptionList, S: FlagStorage> TagFlags<E, S> {
    pub fn contains(&self, flag: E) -> bool {
        self.bits.test(flag.index())
    }

    pub fn insert(&mut self, flag: E) {
        self.bits.set(flag.index());
    }

    /// The set flags, in variant order.
    pub fn iter(&self) -> impl Iterator<Item = E> + '_ {
        E::VARIANTS.iter().copied().filter(|v| self.contains(*v))
    }
}

impl<E, S: Default> Default for TagFlags<E, S> {
    fn default() -> Self {
        TagFlags { bits: S::default(), options: PhantomData }
    }
}

impl<E, S: Copy> Clone for TagFlags<E, S> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<E, S: Copy> Copy for TagFlags<E, S> {}

impl<E, S: PartialEq> PartialEq for TagFlags<E, S> {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<E: TagOptionList + fmt::Debug, S: FlagStorage> fmt::Debug for TagFlags<E, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

impl<E: TagOptionList, S: FlagStorage> TagDecode for TagFlags<E, S> {
    fn decode(field: TagField<'_>, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        Self::decode_planned(field, &OptionPlan::default(), member, path, cx)
    }

    fn decode_planned(field: TagField<'_>, options: &OptionPlan, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        let mut left = match field.flag_bits() {
            Some(bits) => bits,
            None => match field.value() {
                Some(other) => match integer(&other) {
                    Some(value) => value as u64,
                    None => return mismatched(&field, path, cx),
                },
                None => return absent(&field, path, cx),
            },
        };
        let mut out = Self::default();
        while left != 0 {
            let bit = left.trailing_zeros();
            left &= left - 1;
            match options.variant::<E>(&field, member, i64::from(bit)) {
                Some(variant) => out.bits.set(variant),
                // Tool drops a bit the current list has no option for.
                None => {
                    let name = field.flag_names().find(|(b, _)| *b == bit).map_or_else(|| format!("bit {bit}"), |(_, name)| name.to_owned());
                    unknown_option(&field, &name, path, cx);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_block_reads_through_its_indices() {
        let elements = vec![10, 20, 30];
        let block = TypedTagBlock::from(&elements);
        assert_eq!(block.len(), 3);
        assert_eq!(block.get(TagBlockIndex::new(Some(1))), Some(&20));
        assert_eq!(block.get(TagBlockIndex::new(Some(3))), None, "past the end");
        assert_eq!(block.get(TagBlockIndex::new(None)), None, "NONE");
        assert_eq!(block.iter().sum::<i32>(), 60);
    }
}
