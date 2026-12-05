//! Typed, schema-name-resolved enum & flags wrappers.
//!
//! # Why this exists
//!
//! Tag enum/flags fields store a raw integer. Historically the walkers
//! decoded that integer *positionally* (`from_int(2) => Water`), which
//! interprets the wire value against ONE fixed ordering and ignores the
//! schema embedded in the tag. Halo's option/flag lists were reordered
//! across development, so the same wire value can mean different options
//! in tags authored under different schema revisions — a silent
//! mis-decode (the `cook torrance` / riverworld cube-validation class of
//! bug).
//!
//! The fix: resolve by NAME. The field decoder already resolves the
//! embedded option/bit names ([`crate::fields::TagFieldData::CharEnum`] etc. carry
//! `name` / `names`). We map those names onto a canonical Rust enum `T`
//! whose variants + discriminants come from the authoritative
//! `definitions/halo3_mcc/*.json` (`enums_flags`). The stored value is
//! re-expressed in `T`'s canonical bit order, so consumers compare
//! against typed variants and are immune to wire drift.
//!
//! # Authoring a `T`
//!
//! `T` is a fieldless enum. Variant discriminants are the canonical
//! bit/option indices from the JSON `options` list. Per-variant
//! `#[strum(serialize = "...")]` carries the exact schema name. All
//! behaviour is derived — no hand-written methods:
//!
//! ```ignore
//! #[derive(Clone, Copy, PartialEq, Eq, Debug,
//!          num_derive::FromPrimitive, num_derive::ToPrimitive,
//!          strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
//! #[strum(ascii_case_insensitive)]
//! #[repr(i8)]
//! pub enum BeamProfileShape {
//!     #[strum(serialize = "aligned ribbon")] AlignedRibbon = 0,
//!     #[strum(serialize = "cross")]          Cross = 1,
//!     #[strum(serialize = "n-gon")]          NGon = 2,
//! }
//! ```
//!
//! Single-choice enum type names must NOT end in `Enum` — the schema
//! strings (`beam_profile_shape_enum`) are definition *variable* names,
//! not type names. A `Flags` suffix on flag types is fine and avoids
//! colliding with the matching definition struct (e.g.
//! `light_definition_flags` -> `LightDefinitionFlags`, distinct from
//! `LightDefinition`).

use std::fmt;
use std::marker::PhantomData;

use num_traits::{FromPrimitive, ToPrimitive};
use strum::VariantArray;

// ---------------------------------------------------------------------------
// SchemaEnum — blanket-implemented for any T built from the derives above.
// ---------------------------------------------------------------------------

/// A fieldless enum whose variants map to schema option/bit names and to
/// canonical integer indices. Blanket-implemented; you never write this
/// by hand — deriving `FromPrimitive`, `ToPrimitive`, `EnumString`,
/// `IntoStaticStr`, and `VariantArray` is enough.
pub trait SchemaEnum: Copy + 'static + fmt::Debug + FromPrimitive + ToPrimitive {
    /// Resolve a schema option/bit name to a variant. Tries an exact
    /// (case-insensitive) match first, then a normalized match that
    /// folds away spaces / dashes / underscores / case so cosmetic
    /// embedded-vs-JSON spelling differences still resolve.
    fn from_schema_name(name: &str) -> Option<Self>;
    /// The canonical schema name of this variant.
    fn schema_name(self) -> &'static str;
    /// Canonical bit/option index (the variant discriminant).
    fn to_index(self) -> u32;
    /// Variant for a canonical bit/option index, if any.
    fn from_index(index: u32) -> Option<Self>;
    /// All variants (for diagnostics).
    fn variants() -> &'static [Self];
}

/// Schema-name special characters, per `Bungie.Tags.TagFieldNameInfo`.
/// The canonical field name is the substring BEFORE the first of these:
/// `#` description, `&` display-name, `:` units, `!` hidden,
/// `*` read-only, `^` block-element label. (`/` is path-normalized to
/// `\` in the canonical name but isn't a terminator; it folds away as
/// non-alphanumeric regardless.)
const NAME_SPECIALS: [char; 6] = ['#', '&', ':', '!', '*', '^'];

/// Fold a schema name to a comparison key.
///
/// Mirrors `TagFieldNameInfo`: take the text before the first special
/// character (the metadata after it — tooltip / display name / units —
/// is UI-only, carried in the source schema → our JSON, but NOT in tag
/// files), then drop everything non-alphanumeric and lowercase so
/// cosmetic spacing/dash/underscore/case differences also fold away.
/// `"allow shadows and gels#CPU lights..."`, `"shader flags*"`,
/// `"type^"`, `"N-Gon"` fold to `"allowshadowsandgels"`,
/// `"shaderflags"`, `"type"`, `"ngon"`.
fn fold(name: &str) -> String {
    folded_chars(name).collect()
}

/// Whether `fold(name) == key`, compared character by character so a miss
/// allocates nothing.
fn folds_to(name: &str, key: &str) -> bool {
    folded_chars(name).eq(key.chars())
}

/// The characters [`fold`] keeps, lazily.
fn folded_chars(name: &str) -> impl Iterator<Item = char> + '_ {
    // Strip Bungie field-name markers first, then any `{alternate name}`
    // annotation. Enum option strings in the source schema list old /
    // display alternates after the canonical name as `primary{alternate}`
    // (e.g. `system age{emitter age}`); only the primary is canonical, and
    // a tag may embed either form, so cut at the first `{` on both sides.
    let base = name.split(NAME_SPECIALS).next().unwrap_or(name);
    let base = base.split('{').next().unwrap_or(base);
    base.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
}

impl<T> SchemaEnum for T
where
    T: Copy
        + 'static
        + fmt::Debug
        + std::str::FromStr
        + Into<&'static str>
        + ToPrimitive
        + FromPrimitive
        + VariantArray,
{
    fn from_schema_name(name: &str) -> Option<Self> {
        if let Ok(v) = name.parse::<T>() {
            return Some(v);
        }
        let key = fold(name);
        T::VARIANTS
            .iter()
            .copied()
            .find(|v| folds_to((*v).into(), &key))
    }

    fn schema_name(self) -> &'static str {
        self.into()
    }

    fn to_index(self) -> u32 {
        // Discriminants are small non-negative bit/option indices.
        self.to_u32()
            .expect("SchemaEnum discriminant must fit in u32")
    }

    fn from_index(index: u32) -> Option<Self> {
        T::from_u32(index)
    }

    fn variants() -> &'static [Self] {
        T::VARIANTS
    }
}

// ---------------------------------------------------------------------------
// TagInt — the storage integer widths a tag enum/flags field can use.
// ---------------------------------------------------------------------------

/// The raw storage integer type backing an enum/flags field
/// (`U` in `Enum<T, U>` / `Flags<T, U>`).
pub trait TagInt: Copy + 'static + fmt::Debug + Eq {
    fn from_i128(v: i128) -> Self;
    fn to_u64(self) -> u64;
    /// Width in bits (8/16/32) — bounds the flag-bit scan.
    const BITS: u32;
    const ZERO: Self;
}

// `to_u64` goes through the unsigned type of the same width, so a signed
// storage word zero-extends: an `i8` holding discriminant 200 stores -56,
// and sign-extending that back gave a value no variant has.
macro_rules! impl_tag_int {
    ($($t:ty => $unsigned:ty),*) => {$(
        impl TagInt for $t {
            #[inline] fn from_i128(v: i128) -> Self { v as $t }
            #[inline] fn to_u64(self) -> u64 { self as $unsigned as u64 }
            const BITS: u32 = <$t>::BITS;
            const ZERO: Self = 0;
        }
    )*};
}
impl_tag_int!(i8 => u8, i16 => u16, i32 => u32, u8 => u8, u16 => u16, u32 => u32);

/// The mask for flag bit `index`, or 0 when the index is past 64 bits (no
/// storage word is that wide, so such a flag can never be set).
#[inline]
fn flag_mask(index: u64) -> u64 {
    u32::try_from(index).ok().and_then(|index| 1u64.checked_shl(index)).unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Enum<T, U> — a single-choice enum field.
// ---------------------------------------------------------------------------

/// The canonical discriminant of a variant as a `u64` (its bit/option index).
#[inline]
fn discriminant<T: ToPrimitive + Copy>(v: T) -> u64 {
    v.to_u64().expect("enum discriminant must fit in u64")
}

/// A decoded single-choice enum field. Stores ONLY the canonical discriminant
/// of the resolved variant in the field's storage int — `#[repr(transparent)]`
/// over `U`, so it is `Copy` and layout-identical to `U` (usable as a runtime
/// datum member). The integer is never exposed publicly.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Enum<T, U> {
    /// `resolved_variant.to_index()` in the storage int. By-name schema
    /// resolution is baked in at [`Self::resolve`], so positional `from_u64`
    /// here is drift-safe.
    raw: U,
    _t: PhantomData<T>,
}

impl<T: FromPrimitive + ToPrimitive + Copy, U: TagInt> Enum<T, U> {
    /// The resolved canonical variant.
    #[inline]
    pub fn get(self) -> T {
        T::from_u64(self.raw.to_u64()).expect("Enum holds a valid canonical discriminant")
    }
    /// Set the variant (e.g. for synthesized / overridden values).
    #[inline]
    pub fn set(&mut self, variant: T) {
        self.raw = U::from_i128(discriminant(variant) as i128);
    }
    /// Build directly from a variant (for synthesized/overridden values).
    pub fn from_variant(variant: T) -> Self {
        Enum {
            raw: U::from_i128(discriminant(variant) as i128),
            _t: PhantomData,
        }
    }

    /// The raw storage value (the canonical discriminant).
    ///
    /// `#[cfg(test)]` on purpose: callers operate on the typed variant and
    /// never on the integer, so this has no production use — but that the
    /// wrapper *keeps* the raw discriminant is behaviour worth asserting.
    #[cfg(test)]
    #[inline]
    pub(crate) fn raw(self) -> U {
        self.raw
    }
}

impl<T: SchemaEnum, U: TagInt> Enum<T, U> {
    /// The canonical schema name of the resolved variant.
    #[inline]
    pub fn name(self) -> &'static str {
        self.get().schema_name()
    }

    /// Resolve a raw value + its embedded name into a typed `Enum`, or `None`
    /// when they name no variant: the value is out of range for the tag's option
    /// list (no embedded name), or the name is one `T` has no variant for.
    ///
    /// This is the shape a reader needs. Both halves are facts about a file — a
    /// corpus this old has an option nobody mapped, and a hand-edited or corrupt
    /// tag has an index past the end of the list — and `try_read_enum` is the
    /// accessor callers reach for precisely because a value may not resolve. Until
    /// now it called `resolve`, so the accessor named "try" was the one that ended
    /// the process (the audit's E01c-02), and every `.unwrap_or_default()` written
    /// against it was unreachable.
    ///
    /// As in [`Self::resolve`], the resolved variant's CANONICAL discriminant is
    /// stored rather than the wire value, which folds away bit-order drift.
    pub(crate) fn try_resolve(_field: &str, _raw: U, name: Option<&str>) -> Option<Self> {
        let variant = name.and_then(T::from_schema_name)?;
        Some(Enum::from_variant(variant))
    }

    /// Why [`Self::try_resolve`] said no, in the words [`Self::resolve`] panics
    /// with: the schema names `T` does know, so a mapping gap is readable from the
    /// message alone.
    fn unresolved_reason(field: &str, raw: U, name: Option<&str>) -> String {
        match name {
            Some(n) => format!(
                "enum field {field:?}: schema name {n:?} (raw {raw:?}) \
                 has no matching {} variant; known: {:?}",
                std::any::type_name::<T>(),
                T::variants()
                    .iter()
                    .map(|v| v.schema_name())
                    .collect::<Vec<_>>(),
            ),
            None => format!(
                "enum field {field:?}: raw value {raw:?} has no embedded \
                 schema name (out of range for the tag's option list); \
                 cannot resolve to {}",
                std::any::type_name::<T>()
            ),
        }
    }

    /// [`Self::try_resolve`], for a required enum.
    ///
    /// Panics, so it belongs on a path that has already proved the value resolves —
    /// a value this crate wrote itself, say. Nothing that reads a shipped tag should
    /// call it: use `TagStruct::try_read_enum`. `TagStruct::read_enum` is the strict
    /// accessor and reaches it deliberately, for callers that want the panic.
    pub(crate) fn resolve(field: &str, raw: U, name: Option<&str>) -> Self {
        Self::try_resolve(field, raw, name)
            .unwrap_or_else(|| panic!("{}", Self::unresolved_reason(field, raw, name)))
    }
}

impl<T: FromPrimitive + ToPrimitive + Copy + fmt::Debug, U: TagInt> fmt::Debug for Enum<T, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.get())
    }
}

/// `Display` = the resolved variant's canonical schema name (the by-name
/// representation — no raw bits). Lets diagnostics print enum fields
/// directly with `{}`.
impl<T: SchemaEnum, U: TagInt> fmt::Display for Enum<T, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.get().schema_name())
    }
}

/// `Default` for explicit fallback construction only — NOT a decode
/// path (decode always goes through `Enum::resolve`, which panics on
/// an unresolved value). Requires `T: Default` (mark a `#[default]`
/// variant). Lets walker structs keep `#[derive(Default)]`.
impl<T: SchemaEnum + Default, U: TagInt> Default for Enum<T, U> {
    fn default() -> Self {
        Enum::from_variant(T::default())
    }
}

impl<T, U: TagInt> PartialEq for Enum<T, U> {
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}
impl<T, U: TagInt> Eq for Enum<T, U> {}

impl<T: FromPrimitive + ToPrimitive + Copy + PartialEq, U: TagInt> PartialEq<T> for Enum<T, U> {
    fn eq(&self, other: &T) -> bool {
        self.get() == *other
    }
}

// ---------------------------------------------------------------------------
// Flags<T, U> — a bitfield. Stored as the resolved set of canonical
// variants only: bits with no schema name, or a name `T` has no variant
// for, are dropped at read time.
// ---------------------------------------------------------------------------

/// A decoded flags field: the set of canonical variants whose bits are
/// set, re-expressed in `T`'s canonical bit order. The raw authored value
/// is not retained, so this is a reading, not a round-trip form.
///
/// Stores ONLY the canonical bit pattern (bits at `T` discriminant
/// positions). `#[repr(transparent)]` over the storage int, so it is `Copy`,
/// heap-free, and layout-identical to `U` — usable both for decoded tag
/// fields AND as a runtime bitfield member of a byte-laid-out struct. The
/// integer is never exposed publicly; callers use the typed flag API.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Flags<T, U> {
    /// Canonical bits — bit `i` set ⇔ the `T` variant with `to_index() == i`
    /// is present. By-name schema resolution is baked in at [`Self::resolve`].
    bits: U,
    _t: PhantomData<T>,
}

impl<T: FromPrimitive + ToPrimitive + Copy, U: TagInt> Flags<T, U> {
    /// The set flags, in canonical (bit-index) order. Recovers each set bit's
    /// variant via `from_u64` — a set bit with no matching variant (runtime /
    /// over-range) is skipped.
    pub fn get(&self) -> Vec<T> {
        self.iter().collect()
    }
    /// Is `flag` set?
    #[inline]
    pub fn contains(&self, flag: T) -> bool {
        self.bits.to_u64() & flag_mask(discriminant(flag)) != 0
    }
    /// Are ALL of `flags` set?
    pub fn test(&self, flags: &[T]) -> bool {
        flags.iter().all(|f| self.contains(*f))
    }
    /// Are ANY of `flags` set?
    pub fn test_any(&self, flags: &[T]) -> bool {
        flags.iter().any(|f| self.contains(*f))
    }
    /// Set or clear a flag.
    pub fn set(&mut self, flag: T, on: bool) {
        let mask = flag_mask(discriminant(flag));
        let bits = if on {
            self.bits.to_u64() | mask
        } else {
            self.bits.to_u64() & !mask
        };
        self.bits = U::from_i128(bits as i128);
    }
    /// Flip a flag (Ares `c_flags::toggle`).
    pub fn toggle(&mut self, flag: T) {
        self.set(flag, !self.contains(flag));
    }
    /// Build directly from a set of flags (synthesized values).
    pub fn from_slice(flags: &[T]) -> Self {
        let mut f = Self::default();
        for &flag in flags {
            f.set(flag, true);
        }
        f
    }

    /// Build from a raw canonical bit pattern (bit `i` set ⇔ the variant with
    /// discriminant `i` is present). For runtime-computed bit summaries that are
    /// not schema-decoded (e.g. a mask indexed by an index enum).
    pub const fn from_bits(bits: U) -> Self {
        Self { bits, _t: PhantomData }
    }

    /// The raw canonical bit pattern (bit `i` set ⇔ variant with discriminant
    /// `i`). Inverse of [`Self::from_bits`], for interop with runtime mask math.
    pub const fn bits(&self) -> U {
        self.bits
    }
    /// Iterate the set flags (canonical order), without allocating.
    pub fn iter(&self) -> impl Iterator<Item = T> + '_ {
        let bits = self.bits.to_u64();
        (0..U::BITS)
            .filter(move |&i| bits & flag_mask(u64::from(i)) != 0)
            .filter_map(|i| T::from_u64(u64::from(i)))
    }
    /// No flags set.
    pub fn is_empty(&self) -> bool {
        self.bits == U::ZERO
    }

    /// Canonical bit pattern (bits at `T` discriminants, *not* the embedded
    /// wire positions).
    ///
    /// `#[cfg(test)]` on purpose: no production caller needs the raw word, but
    /// that the re-pack is canonical rather than a replay of the tag's own bit
    /// order is the load-bearing invariant of this type.
    #[cfg(test)]
    pub(crate) fn canonical_bits(&self) -> u64 {
        self.bits.to_u64()
    }
}

// --- typed bitset arithmetic: for runtime dirty-tracking masks (e.g. the
// particle-state `used`/`updated` words) that combine flag sets with &/|/^/! ---
impl<T, U: TagInt> std::ops::BitAnd for Flags<T, U> {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self {
        Flags { bits: U::from_i128((self.bits.to_u64() & rhs.bits.to_u64()) as i128), _t: PhantomData }
    }
}
impl<T, U: TagInt> std::ops::BitOr for Flags<T, U> {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Flags { bits: U::from_i128((self.bits.to_u64() | rhs.bits.to_u64()) as i128), _t: PhantomData }
    }
}
impl<T, U: TagInt> std::ops::BitXor for Flags<T, U> {
    type Output = Self;
    fn bitxor(self, rhs: Self) -> Self {
        Flags { bits: U::from_i128((self.bits.to_u64() ^ rhs.bits.to_u64()) as i128), _t: PhantomData }
    }
}
impl<T, U: TagInt> std::ops::Not for Flags<T, U> {
    type Output = Self;
    /// Complement within `U`'s bit width (bits above `U::BITS` stay clear).
    fn not(self) -> Self {
        let mask = if U::BITS >= 64 { u64::MAX } else { (1u64 << U::BITS) - 1 };
        Flags { bits: U::from_i128((!self.bits.to_u64() & mask) as i128), _t: PhantomData }
    }
}
impl<T, U: TagInt> std::ops::BitAndAssign for Flags<T, U> {
    fn bitand_assign(&mut self, rhs: Self) {
        self.bits = U::from_i128((self.bits.to_u64() & rhs.bits.to_u64()) as i128);
    }
}
impl<T, U: TagInt> std::ops::BitOrAssign for Flags<T, U> {
    fn bitor_assign(&mut self, rhs: Self) {
        self.bits = U::from_i128((self.bits.to_u64() | rhs.bits.to_u64()) as i128);
    }
}
impl<T, U: TagInt> std::ops::BitXorAssign for Flags<T, U> {
    fn bitxor_assign(&mut self, rhs: Self) {
        self.bits = U::from_i128((self.bits.to_u64() ^ rhs.bits.to_u64()) as i128);
    }
}

impl<T: SchemaEnum, U: TagInt> Flags<T, U> {
    /// Schema names of the set flags.
    pub fn names(&self) -> Vec<&'static str> {
        self.iter().map(|f| f.schema_name()).collect()
    }

    /// Resolve a raw value + its embedded set-bit names into a typed
    /// `Flags`. `names` are the embedded `(bit, name)` pairs of the SET
    /// bits (from the decoder); each is mapped to its canonical `T`
    /// discriminant and OR'd into `bits`, so wire bit-order drift is folded
    /// away at read time. A set bit with NO embedded name (past the schema's
    /// string list — a runtime/over-range bit) cannot be typed and is dropped,
    /// as is a named bit `T` has no variant for; that is tolerated, unlike
    /// enums. So is a variant whose index is past `U::BITS`: the storage
    /// word has no bit for it, so it is refused here rather than truncated
    /// away when the word is narrowed.
    pub(crate) fn resolve(names: &[(u32, String)]) -> Self {
        let mut bits = 0u64;
        for (_bit, n) in names {
            if let Some(v) = T::from_schema_name(n) {
                let index = v.to_index();
                if index < U::BITS {
                    bits |= flag_mask(u64::from(index));
                }
            }
        }
        Flags {
            bits: U::from_i128(bits as i128),
            _t: PhantomData,
        }
    }
}

impl<T, U: TagInt> Default for Flags<T, U> {
    fn default() -> Self {
        Flags {
            bits: U::ZERO,
            _t: PhantomData,
        }
    }
}

impl<T, U: TagInt> PartialEq for Flags<T, U> {
    fn eq(&self, other: &Self) -> bool {
        self.bits == other.bits
    }
}

impl<T: FromPrimitive + ToPrimitive + Copy + fmt::Debug, U: TagInt> fmt::Debug for Flags<T, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.get().iter()).finish()
    }
}

/// Hex display forwards to the canonical bit pattern — lets dump tools keep
/// `{:x}` / `{:#x}` on a flags field (`Debug` already prints variant names).
impl<T, U: fmt::LowerHex> fmt::LowerHex for Flags<T, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::LowerHex::fmt(&self.bits, f)
    }
}
impl<T, U: fmt::UpperHex> fmt::UpperHex for Flags<T, U> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::UpperHex::fmt(&self.bits, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The allocation-free comparison agrees with folding both names.
    #[test]
    fn comparing_folded_characters_agrees_with_folding() {
        for (name, key) in [
            ("allow shadows and gels!", "allowshadowsandgels"),
            ("system age{emitter age}", "systemage"),
            ("N-Gon", "ngon"),
            ("N-Gon", "ngo"),
            ("type^", "types"),
            ("", ""),
        ] {
            assert_eq!(folds_to(name, key), fold(name) == key, "{name:?} vs {key:?}");
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug, num_derive::FromPrimitive, num_derive::ToPrimitive)]
    #[repr(u8)]
    enum WideOption {
        Low = 0,
        High = 200,
    }

    /// A discriminant above 127 in signed byte storage reads back as itself.
    /// Sign-extending the stored -56 asked for a variant 0xFFFF_FFFF_FFFF_FFC8
    /// that does not exist, and `get` panicked.
    #[test]
    fn a_discriminant_above_the_signed_range_round_trips_through_signed_storage() {
        let value = Enum::<WideOption, i8>::from_variant(WideOption::High);
        assert_eq!(value.get(), WideOption::High);
        let low = Enum::<WideOption, i8>::from_variant(WideOption::Low);
        assert_eq!(low.get(), WideOption::Low);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug,
             num_derive::FromPrimitive, num_derive::ToPrimitive,
             strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
    #[strum(ascii_case_insensitive)]
    #[repr(i8)]
    enum BeamProfileShape {
        #[strum(serialize = "aligned ribbon")] AlignedRibbon = 0,
        #[strum(serialize = "cross")]          Cross = 1,
        #[strum(serialize = "n-gon")]          NGon = 2,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug,
             num_derive::FromPrimitive, num_derive::ToPrimitive,
             strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
    #[strum(ascii_case_insensitive)]
    #[repr(u16)]
    enum ContentFlags {
        #[strum(serialize = "double-sided")] DoubleSided = 0,
        #[strum(serialize = "additive")]     Additive = 1,
        #[strum(serialize = "subtractive")]  Subtractive = 2,
    }

    #[test]
    fn enum_resolves_by_name_and_normalized() {
        // exact
        assert_eq!(BeamProfileShape::from_schema_name("cross"), Some(BeamProfileShape::Cross));
        // case-insensitive (strum) + dash/space/underscore folding (our fold)
        assert_eq!(BeamProfileShape::from_schema_name("N-Gon"), Some(BeamProfileShape::NGon));
        assert_eq!(BeamProfileShape::from_schema_name("n gon"), Some(BeamProfileShape::NGon));
        assert_eq!(BeamProfileShape::from_schema_name("aligned_ribbon"), Some(BeamProfileShape::AlignedRibbon));
        // schema markers (#desc &display :units ! * ^) are stripped before matching
        assert_eq!(ContentFlags::from_schema_name("double-sided#renders both faces"), Some(ContentFlags::DoubleSided));
        assert_eq!(ContentFlags::from_schema_name("additive*"), Some(ContentFlags::Additive));
        assert_eq!(ContentFlags::from_schema_name("subtractive^"), Some(ContentFlags::Subtractive));
        // `{alternate name}` annotations are stripped before matching, so a
        // tag embedding either the primary or the full `primary{alt}` form
        // resolves to the same variant.
        assert_eq!(ContentFlags::from_schema_name("additive{old additive}"), Some(ContentFlags::Additive));
        assert_eq!(BeamProfileShape::from_schema_name("bogus"), None);
        // index <-> variant
        assert_eq!(BeamProfileShape::Cross.to_index(), 1);
        assert_eq!(<BeamProfileShape as SchemaEnum>::from_index(2), Some(BeamProfileShape::NGon));
    }

    #[test]
    fn enum_wrapper_resolves_and_keeps_raw() {
        let e: Enum<BeamProfileShape, i8> =
            Enum::resolve("profile shape", 2, Some("n-gon"));
        assert_eq!(e.get(), BeamProfileShape::NGon);
        assert_eq!(e.raw(), 2i8);
        assert_eq!(e.name(), "n-gon");
        assert!(e == BeamProfileShape::NGon);
    }

    #[test]
    #[should_panic(expected = "no matching")]
    fn enum_panics_on_unknown_name() {
        let _: Enum<BeamProfileShape, i8> = Enum::resolve("profile shape", 9, Some("zorp"));
    }

    /// `try_resolve` says no where `resolve` panics.
    ///
    /// Both ways a value can fail to resolve are here: an out-of-range index (the
    /// decoder hands back no name at all) and a name the Rust enum has no variant
    /// for. The second is the case that used to abort a `render_model` read on a
    /// three-option H3 list with a fourth entry, and `try_read_enum` — the accessor
    /// every one of those 14 call sites uses — took the process down with it.
    #[test]
    fn try_resolve_reports_a_name_that_maps_to_no_variant() {
        let good: Option<Enum<BeamProfileShape, i8>> =
            Enum::try_resolve("profile shape", 2, Some("n-gon"));
        assert_eq!(good.expect("a known name resolves").get(), BeamProfileShape::NGon);

        let unknown: Option<Enum<BeamProfileShape, i8>> =
            Enum::try_resolve("profile shape", 9, Some("zorp"));
        assert!(unknown.is_none(), "a name with no variant resolved anyway");

        let out_of_range: Option<Enum<BeamProfileShape, i8>> =
            Enum::try_resolve("profile shape", 9, None);
        assert!(out_of_range.is_none(), "an index past the option list resolved anyway");
    }

    /// The strict path still says why, in the same words: a mapping gap has to be
    /// readable from the message, and this is the only place those names are worth
    /// listing.
    #[test]
    #[should_panic(expected = "has no matching")]
    fn resolve_still_names_the_variants_it_did_not_find() {
        let reason = Enum::<BeamProfileShape, i8>::unresolved_reason(
            "profile shape", 9i8, Some("zorp"),
        );
        assert!(reason.contains("known:"), "{reason}");
        panic!("{reason}");
    }

    #[test]
    fn flags_resolve_by_name_and_repack() {
        // embedded order: say the tag put "additive" at bit 5, "double-sided" at bit 0.
        let names = vec![(0u32, "double-sided".to_string()), (5u32, "additive".to_string())];
        let f: Flags<ContentFlags, u16> = Flags::resolve(&names);
        // typed queries — no raw integer in sight
        assert_eq!(f.get(), vec![ContentFlags::DoubleSided, ContentFlags::Additive]);
        assert!(f.contains(ContentFlags::DoubleSided));
        assert!(f.test(&[ContentFlags::DoubleSided, ContentFlags::Additive]));
        assert!(!f.test(&[ContentFlags::DoubleSided, ContentFlags::Subtractive]));
        assert!(f.test_any(&[ContentFlags::Subtractive, ContentFlags::Additive]));
        assert!(!f.test_any(&[ContentFlags::Subtractive]));
        assert_eq!(f.names(), vec!["double-sided", "additive"]);
        // canonical re-pack uses T discriminants (0 and 1), NOT the embedded bit 5:
        // only the canonical bits are stored (the wire pattern is not retained).
        assert_eq!(f.canonical_bits(), 0b11);
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug,
             num_derive::FromPrimitive, num_derive::ToPrimitive,
             strum::EnumString, strum::IntoStaticStr, strum::VariantArray)]
    #[strum(ascii_case_insensitive)]
    #[repr(u8)]
    enum WideFlags {
        #[strum(serialize = "low")]  Low = 1,
        #[strum(serialize = "wide")] Wide = 9,
    }

    /// A named flag whose variant index is past the storage width is
    /// refused; the flags that fit are kept.
    #[test]
    fn flags_resolve_refuses_a_variant_past_the_storage_width() {
        let names = vec![(1u32, "low".to_string()), (9u32, "wide".to_string())];
        let narrow: Flags<WideFlags, u8> = Flags::resolve(&names);
        assert_eq!(narrow.get(), vec![WideFlags::Low]);
        assert_eq!(narrow.canonical_bits(), 0b10);
        let wide: Flags<WideFlags, u16> = Flags::resolve(&names);
        assert_eq!(wide.get(), vec![WideFlags::Low, WideFlags::Wide]);
    }

    #[test]
    fn flags_and_enum_mutation() {
        let mut f: Flags<ContentFlags, u16> = Flags::from_slice(&[ContentFlags::Additive]);
        assert!(f.contains(ContentFlags::Additive));
        f.set(ContentFlags::Subtractive, true);
        f.set(ContentFlags::Additive, false);
        assert_eq!(f.get(), vec![ContentFlags::Subtractive]);
        assert_eq!(f.canonical_bits(), 0b100);

        let mut e: Enum<BeamProfileShape, i8> = Enum::from_variant(BeamProfileShape::Cross);
        assert_eq!(e.get(), BeamProfileShape::Cross);
        e.set(BeamProfileShape::NGon);
        assert_eq!(e.get(), BeamProfileShape::NGon);
        assert_eq!(e.name(), "n-gon");
    }

    #[test]
    fn flags_empty_is_default() {
        let f: Flags<ContentFlags, u16> = Flags::resolve(&[]);
        assert!(f.is_empty());
        assert_eq!(f, Flags::<ContentFlags, u16>::default());
    }
}
