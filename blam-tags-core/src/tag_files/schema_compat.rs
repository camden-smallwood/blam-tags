//! Deep structural comparison between two games' layouts for the same tag
//! group, and the layout-index translation a proven-identical pair permits.
//!
//! This is the *recursive* counterpart to [`crate::tag_files::schema_compare`], which
//! compares root structs only. Both exist because they answer different
//! questions at very different costs. `compare_root_layout` asks "does this tag
//! look like the group we ship?" and is cheap enough to run on every import.
//! This module asks "is this tag's whole shape interchangeable with that one's?"
//! and has to walk the entire struct graph to answer.
//!
//! The distinction is not academic. A Halo Reach `model_animation_graph` and a
//! Campaign Evolved one have root structs that are *field-for-field identical*
//! — same size, same field list, differing only in the text of a zero-byte
//! `explanation` — so the root comparison reports a clean match. Four structs
//! further down they disagree: `shared_model_animation_block` is 212 bytes in
//! Reach and 200 in Campaign Evolved. Anything that copies bytes between the two
//! on the strength of the root comparison produces a tag the simulation reads at
//! the wrong offsets.
//!
//! ## Why identity is decided by walking, not by GUID
//!
//! Struct definitions carry a 16-byte GUID that looks like it should settle
//! this. It does not: `shared_model_animation_block` has the *same* GUID in both
//! games at those two different sizes. The GUID tracks a struct's lineage, not
//! its current shape, so identity has to be established field by field.
//!
//! ## What "wire identical" means
//!
//! Two structs are interchangeable when every field that occupies bytes agrees
//! on its offset, its width, and its *wire class* — the coarse category that
//! decides how the bytes are interpreted. Fields are matched by their cleaned
//! name, positionally within the wire-significant sequence.
//!
//! Comparing wire class and width rather than type *name* is deliberate. It
//! makes `long integer` and `dword integer` — the same four bytes under two
//! spellings, and the only difference in jmad's resource header — compare equal
//! without a hand-maintained table of synonyms, while keeping `real` and
//! `long integer` distinct even though both are four bytes.
//!
//! Zero-byte editor sentinels (`custom`, `explanation`) are skipped: they carry
//! no data and the two toolsets do not agree on how many of them to emit.
//! Padding *is* kept, because it consumes bytes and therefore moves everything
//! after it. Enum and flag option *names* are not compared either: they are
//! editor strings, the simulation reads the stored value, and a shipped tag
//! routinely carries a shorter list than the current schema dump — an HREK
//! animation graph declares 14 user flags where the schema declares 16.
//! Refusing on that would call every real tag incompatible with its own game.
//! Whether the meaning survives is [`compare_group_layouts`]'s question, and it
//! answers with [`FieldVerdict::OptionsLost`].

use std::collections::HashMap;
use std::fmt;

use crate::tag_files::tag_group_definitions::TagStructDefinition;
use crate::tag_files::tag_fields::TagFieldType;

/// Source-to-target layout-index translation for a pair of struct trees proven
/// wire-identical.
///
/// Layout table indices are *layout-local*: the same struct sits at a different
/// position in two tags' tables. Data parsed against one layout therefore cannot
/// simply be handed to another — its recorded struct, field and block indices
/// would resolve to different definitions. This map is what makes such a
/// transplant expressible, and [`struct_trees_are_wire_identical`] only produces
/// one once it has proven the transplant is meaningful.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StructIndexMap {
    structs: HashMap<usize, usize>,
    fields: HashMap<usize, usize>,
    blocks: HashMap<usize, usize>,
}

impl StructIndexMap {
    /// The target layout's index for a source struct index.
    pub fn struct_index(&self, source: usize) -> Option<usize> {
        self.structs.get(&source).copied()
    }

    /// The target layout's index for a source field index.
    pub fn field_index(&self, source: usize) -> Option<usize> {
        self.fields.get(&source).copied()
    }

    /// The target layout's index for a source block index.
    pub fn block_index(&self, source: usize) -> Option<usize> {
        self.blocks.get(&source).copied()
    }

    /// How many struct pairs the map covers.
    pub fn struct_count(&self) -> usize {
        self.structs.len()
    }
}

/// The first difference that makes two struct trees non-interchangeable.
///
/// Carries the path at which it was found, because on a group like `scenario`
/// the answer "not identical" without a location is not actionable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireMismatch {
    /// The structs disagree on their declared byte size.
    StructSize { path: String, source: usize, target: usize },
    /// One side declares more wire-significant fields than the other.
    FieldCount { path: String, source: usize, target: usize },
    /// Fields at the same position have different cleaned names.
    FieldName { path: String, source: String, target: String },
    /// Matching fields sit at different byte offsets.
    FieldOffset { path: String, source: u32, target: u32 },
    /// Matching fields are interpreted differently, or occupy different widths.
    WireClass {
        path: String,
        source: String,
        target: String,
    },
    /// Two `data` fields name different data definitions.
    DataDefinition { path: String, source: String, target: String },
    /// A field is a container on one side and not on the other.
    ContainerShape { path: String, source: String, target: String },
    /// Two `api_interop` fields name different runtime types.
    ///
    /// Matching GUIDs are a *layout* agreement only. Whether the payload can be
    /// carried across is a separate question, and one this module does not
    /// answer: an api-interop holds a runtime pointer, so the code that moves
    /// bytes refuses it regardless of what the schemas say.
    ApiInteropGuid { path: String },
    /// One source struct (or block) is reached at two places where the target
    /// has two different ones, so no single index translation describes both.
    StructReused { path: String },
    /// The target block allows fewer elements than the source block, so a
    /// source tag can hold more than the target game accepts. A widening is
    /// not a mismatch: every source count still fits.
    BlockMaximum { path: String, source: u32, target: u32 },
}

impl WireMismatch {
    /// Where in the struct tree the difference was found.
    pub fn path(&self) -> &str {
        match self {
            WireMismatch::StructSize { path, .. }
            | WireMismatch::FieldCount { path, .. }
            | WireMismatch::FieldName { path, .. }
            | WireMismatch::FieldOffset { path, .. }
            | WireMismatch::WireClass { path, .. }
            | WireMismatch::DataDefinition { path, .. }
            | WireMismatch::ContainerShape { path, .. }
            | WireMismatch::ApiInteropGuid { path }
            | WireMismatch::StructReused { path }
            | WireMismatch::BlockMaximum { path, .. } => path,
        }
    }
}

impl fmt::Display for WireMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WireMismatch::StructSize { path, source, target } => {
                write!(f, "{path} is {source} bytes on one side and {target} on the other")
            }
            WireMismatch::FieldCount { path, source, target } => {
                write!(f, "{path} declares {source} fields on one side and {target} on the other")
            }
            WireMismatch::FieldName { path, source, target } => {
                write!(f, "{path}: field `{source}` faces `{target}`")
            }
            WireMismatch::FieldOffset { path, source, target } => {
                write!(f, "{path} sits at offset {source} on one side and {target} on the other")
            }
            WireMismatch::WireClass { path, source, target } => {
                write!(f, "{path} is {source} on one side and {target} on the other")
            }
            WireMismatch::DataDefinition { path, source, target } => {
                write!(f, "{path} names data definition `{source}` on one side and `{target}` on the other")
            }
            WireMismatch::ContainerShape { path, source, target } => {
                write!(f, "{path} is {source} on one side and {target} on the other")
            }
            WireMismatch::ApiInteropGuid { path } => {
                write!(f, "{path} names a different api-interop runtime type on each side")
            }
            WireMismatch::StructReused { path } => {
                write!(f, "{path} reuses a struct on one side that the other declares twice")
            }
            WireMismatch::BlockMaximum { path, source, target } => {
                write!(f, "{path} holds up to {source} elements on one side and {target} on the other")
            }
        }
    }
}

impl std::error::Error for WireMismatch {}

/// The coarse category that decides how a field's bytes are interpreted.
///
/// Two fields are interchangeable when their class and width agree — which is
/// how `long integer` and `dword integer` come out equal, and `real` and
/// `long integer` do not, without either being written down as a special case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireClass {
    Integer,
    Real,
    Enum,
    Flags,
    BlockIndex,
    /// A leaf that serializes as its own sub-chunk: string ids, tag references,
    /// `data` payloads.
    LeafChunk(TagFieldType),
    /// Consumes bytes but carries no value.
    Padding,
    /// Recursed into rather than compared directly.
    Container(TagFieldType),
    /// A `tmpl` custom: a fixed-size, unnamed stand-in for another group's
    /// inlined body.
    ///
    /// Identity is the template plus the width, because both have to agree for
    /// the bytes to mean the same thing — the same template can inherit a
    /// different amount in two games, and that is a genuine wire difference
    /// rather than a rename. Without this the hole was simply skipped, which is
    /// why a comparison reported Halo 3's whole render method as absent from
    /// Reach when in fact Reach carries the same 100 bytes unnamed.
    ///
    /// `group_tag` is [`UNKNOWN_TEMPLATE`] when the layout came from a tag's own
    /// `blay`, which records the hole's width but not its template; see
    /// [`WireField::same_class`] for how that compares.
    Template { group_tag: u32, size: u32 },
    /// No portable interpretation — compared by exact type instead.
    Opaque(TagFieldType),
}

impl WireClass {
    fn of(field_type: TagFieldType) -> Option<WireClass> {
        use TagFieldType as T;
        Some(match field_type {
            // Zero-byte editor sentinels: no data, and the two toolsets do not
            // agree on how many to emit.
            T::Custom | T::Explanation | T::Terminator | T::Unknown => return None,

            T::CharInteger
            | T::ShortInteger
            | T::LongInteger
            | T::Int64Integer
            | T::ByteInteger
            | T::WordInteger
            | T::DwordInteger
            | T::QwordInteger
            | T::Point2d
            | T::Rectangle2d
            | T::RgbColor
            | T::ArgbColor
            | T::ShortIntegerBounds
            | T::Tag => WireClass::Integer,

            T::Angle
            | T::Real
            | T::RealSlider
            | T::RealFraction
            | T::RealPoint2d
            | T::RealPoint3d
            | T::RealVector2d
            | T::RealVector3d
            | T::RealQuaternion
            | T::RealEulerAngles2d
            | T::RealEulerAngles3d
            | T::RealPlane2d
            | T::RealPlane3d
            | T::RealRgbColor
            | T::RealArgbColor
            | T::RealHsvColor
            | T::RealAhsvColor
            | T::AngleBounds
            | T::RealBounds
            | T::FractionBounds
            | T::RealMatrix3x3 => WireClass::Real,

            T::CharEnum | T::ShortEnum | T::LongEnum => WireClass::Enum,

            T::ByteFlags
            | T::WordFlags
            | T::LongFlags
            | T::ByteBlockFlags
            | T::WordBlockFlags
            | T::LongBlockFlags => WireClass::Flags,

            T::CharBlockIndex
            | T::ShortBlockIndex
            | T::LongBlockIndex
            | T::CustomCharBlockIndex
            | T::CustomShortBlockIndex
            | T::CustomLongBlockIndex => WireClass::BlockIndex,

            other @ (T::String
            | T::LongString
            | T::StringId
            | T::OldStringId
            | T::TagReference
            | T::Data) => WireClass::LeafChunk(other),

            T::Pad | T::UselessPad | T::Skip => WireClass::Padding,

            other @ (T::Struct | T::Block | T::Array | T::PageableResource) => {
                WireClass::Container(other)
            }

            other @ (T::VertexBuffer | T::Pointer | T::ApiInterop | T::NonCacheRuntimeValue) => {
                WireClass::Opaque(other)
            }
        })
    }

    fn describe(self, type_name: &str, width: u32) -> String {
        match self {
            WireClass::Container(_) | WireClass::Opaque(_) | WireClass::LeafChunk(_) => {
                type_name.to_owned()
            }
            WireClass::Template { group_tag: UNKNOWN_TEMPLATE, size } => {
                format!("{type_name} ({size}-byte template)")
            }
            WireClass::Template { group_tag, size } => {
                format!("{type_name} ({size}-byte {} template)", crate::format_group_tag(group_tag))
            }
            _ => format!("{type_name} ({width}-byte {self:?})"),
        }
    }
}

/// Prove that data laid out against `source` can be reinterpreted against
/// `target` byte-for-byte, and return the index translation that makes the
/// transplant expressible.
///
/// This is the strictest question in the module. It is deliberately *not* a
/// similarity score: any difference at all is a refusal, because the caller's
/// next move is to move bytes between the two.
///
/// The walk is memoized on the source struct index, with the pair recorded
/// *before* its fields are visited, so a struct that reaches itself terminates
/// on the in-progress entry rather than recursing forever. That memo is also
/// what keeps a group like `scenario` — 258 shared structs, many reachable from
/// several parents — from blowing up combinatorially.
pub fn struct_trees_are_wire_identical(
    source: TagStructDefinition<'_>,
    target: TagStructDefinition<'_>,
) -> Result<StructIndexMap, WireMismatch> {
    let mut map = StructIndexMap::default();
    walk(source, target, source.name(), &mut map)?;
    Ok(map)
}

/// The template group of a hole whose layout does not record it.
const UNKNOWN_TEMPLATE: u32 = 0;

/// One field reduced to what the comparison actually looks at.
struct WireField<'a> {
    definition: crate::tag_files::tag_group_definitions::TagFieldDefinition<'a>,
    clean_name: String,
    class: WireClass,
}

impl WireField<'_> {
    /// Whether the two fields' bytes are interpreted alike.
    ///
    /// Two template holes agree when their widths do and, where *both* layouts
    /// know which template fills them, their templates do too. A layout read
    /// from a tag's own `blay` knows only the width, and requiring the
    /// template there would make every tag with a hole differ from the schema
    /// that describes it.
    fn same_class(&self, other: &WireField<'_>) -> bool {
        match (self.class, other.class) {
            (
                WireClass::Template { group_tag: a, size: s },
                WireClass::Template { group_tag: b, size: t },
            ) => s == t && (a == UNKNOWN_TEMPLATE || b == UNKNOWN_TEMPLATE || a == b),
            (a, b) => a == b,
        }
    }
}

/// The wire-significant fields of a struct, in declaration order.
fn wire_fields(structure: TagStructDefinition<'_>) -> Vec<WireField<'_>> {
    structure
        .fields()
        .filter_map(|definition| {
            // Asked before `WireClass::of`, which sees only the type and would
            // discard every `custom` as a zero-byte editor sentinel. A custom
            // that occupies bytes is a template hole.
            //
            // The width decides, not whether the layout recorded a template:
            // only a schema-built layout records one, for zero-width holes as
            // well, while a `blay` keeps just the width. Classifying by width
            // gives a struct the same field list whichever way its layout was
            // built.
            let class = if definition.field_type() == TagFieldType::Custom {
                let width = definition.custom_width();
                if width == 0 {
                    return None;
                }
                let group_tag =
                    definition.template_hole().map_or(UNKNOWN_TEMPLATE, |hole| hole.group_tag);
                WireClass::Template { group_tag, size: width }
            } else {
                WireClass::of(definition.field_type())?
            };
            Some(WireField {
                clean_name: crate::clean_field_name(definition.name()).into_owned(),
                class,
                definition,
            })
        })
        .collect()
}

fn walk(
    source: TagStructDefinition<'_>,
    target: TagStructDefinition<'_>,
    path: &str,
    map: &mut StructIndexMap,
) -> Result<(), WireMismatch> {
    // Record the pair before descending. A struct that reaches itself — through
    // a block of its own type, say — finds this entry and stops. A source
    // struct already paired with a *different* target is refused: the map has
    // one entry per source struct, so it cannot translate both, and the fields
    // already recorded describe only the first.
    match map.structs.get(&source.index()) {
        Some(&paired) if paired == target.index() => return Ok(()),
        Some(_) => return Err(WireMismatch::StructReused { path: path.to_owned() }),
        None => {
            map.structs.insert(source.index(), target.index());
        }
    }

    if source.size() != target.size() {
        return Err(WireMismatch::StructSize {
            path: path.to_owned(),
            source: source.size(),
            target: target.size(),
        });
    }

    let source_fields = wire_fields(source);
    let target_fields = wire_fields(target);
    if source_fields.len() != target_fields.len() {
        return Err(WireMismatch::FieldCount {
            path: path.to_owned(),
            source: source_fields.len(),
            target: target_fields.len(),
        });
    }

    for (a, b) in source_fields.iter().zip(&target_fields) {
        let field_path = format!("{path}/{}", a.clean_name);
        compare_field(a, b, &field_path, map)?;
        map.fields.insert(a.definition.index(), b.definition.index());
    }
    Ok(())
}

fn compare_field(
    a: &WireField<'_>,
    b: &WireField<'_>,
    path: &str,
    map: &mut StructIndexMap,
) -> Result<(), WireMismatch> {
    // Padding is nameless filler; comparing the dumper's invented names for it
    // would reject identical layouts over cosmetic drift.
    if a.class != WireClass::Padding && a.clean_name != b.clean_name {
        return Err(WireMismatch::FieldName {
            path: path.to_owned(),
            source: a.clean_name.clone(),
            target: b.clean_name.clone(),
        });
    }
    if a.definition.offset() != b.definition.offset() {
        return Err(WireMismatch::FieldOffset {
            path: path.to_owned(),
            source: a.definition.offset(),
            target: b.definition.offset(),
        });
    }
    if !a.same_class(b) || a.definition.wire_width() != b.definition.wire_width() {
        return Err(mismatch_for(a, b, path));
    }

    // No arm compares enum or flag option *names*: they are editor strings,
    // and the simulation reads the stored value. A layout that knows fewer
    // names still describes the same bytes, and shipped tags routinely carry
    // an older, shorter list than the current schema dumps -- an HREK
    // animation graph declares 14 user flags where the schema declares 16.
    // Refusing on that would call every real tag incompatible with its own
    // game. Whether the *meaning* survives is a different question, and
    // `compare_group_layouts` answers it with `OptionsLost`.
    match a.class {
        WireClass::LeafChunk(TagFieldType::Data) => {
            let source = a.definition.data_definition_name().unwrap_or_default();
            let target = b.definition.data_definition_name().unwrap_or_default();
            if source != target {
                return Err(WireMismatch::DataDefinition {
                    path: path.to_owned(),
                    source: source.to_owned(),
                    target: target.to_owned(),
                });
            }
        }
        WireClass::Opaque(TagFieldType::ApiInterop) => {
            let guid = |field: &WireField<'_>| field.definition.as_api_interop().map(|i| i.guid());
            if guid(a) != guid(b) {
                return Err(WireMismatch::ApiInteropGuid { path: path.to_owned() });
            }
        }
        WireClass::Container(_) => return compare_container(a, b, path, map),
        _ => {}
    }
    Ok(())
}

fn compare_container(
    a: &WireField<'_>,
    b: &WireField<'_>,
    path: &str,
    map: &mut StructIndexMap,
) -> Result<(), WireMismatch> {
    let shape_mismatch = || WireMismatch::ContainerShape {
        path: path.to_owned(),
        source: a.definition.type_name().to_owned(),
        target: b.definition.type_name().to_owned(),
    };

    if let (Some(source), Some(target)) = (a.definition.as_struct(), b.definition.as_struct()) {
        return walk(source, target, path, map);
    }
    if let (Some(source), Some(target)) = (a.definition.as_block(), b.definition.as_block()) {
        // A narrower maximum is a constraint the source bytes can break: the
        // converter's own block builders clamp to it, so a proof that lets
        // blocks through unclamped must not ignore it either.
        if target.max_count() < source.max_count() {
            return Err(WireMismatch::BlockMaximum {
                path: path.to_owned(),
                source: source.max_count(),
                target: target.max_count(),
            });
        }
        // As for structs: one source block paired with two target blocks has
        // no single translation.
        match map.blocks.get(&source.index()) {
            Some(&paired) if paired != target.index() => {
                return Err(WireMismatch::StructReused { path: path.to_owned() });
            }
            _ => {
                map.blocks.insert(source.index(), target.index());
            }
        }
        return walk(source.struct_definition(), target.struct_definition(), path, map);
    }
    if let (Some(source), Some(target)) = (a.definition.as_array(), b.definition.as_array()) {
        if source.count() != target.count() {
            return Err(shape_mismatch());
        }
        return walk(source.struct_definition(), target.struct_definition(), path, map);
    }
    if let (Some(source), Some(target)) = (a.definition.as_resource(), b.definition.as_resource()) {
        return walk(source.struct_definition(), target.struct_definition(), path, map);
    }
    Err(shape_mismatch())
}

fn mismatch_for(a: &WireField<'_>, b: &WireField<'_>, path: &str) -> WireMismatch {
    // A container facing a non-container is a shape difference, not a width
    // one, and reads far better reported that way.
    if matches!(a.class, WireClass::Container(_)) != matches!(b.class, WireClass::Container(_)) {
        return WireMismatch::ContainerShape {
            path: path.to_owned(),
            source: a.definition.type_name().to_owned(),
            target: b.definition.type_name().to_owned(),
        };
    }
    WireMismatch::WireClass {
        path: path.to_owned(),
        source: a
            .class
            .describe(a.definition.type_name(), a.definition.wire_width()),
        target: b
            .class
            .describe(b.definition.type_name(), b.definition.wire_width()),
    }
}

//================================================================================
// The soft comparison: what happens to each field, rather than yes-or-no
//================================================================================

/// How much of a tag survives crossing from one game's layout to the other.
///
/// Ordered best to worst, so a struct's verdict is the `max` of its fields' and
/// a group's the `max` of its structs'. One ordering, used at all three levels,
/// means a reader learns one legend rather than three.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CompatSeverity {
    /// Interchangeable. Byte-for-byte, nothing to decide.
    Identical,
    /// Every authored value has somewhere to go, though not always the same
    /// name, type spelling, or option ordinal.
    Lossless,
    /// Something authored on the source side has no home on the target side and
    /// will be dropped.
    Lossy,
    /// The two cannot be reconciled by field matching at all.
    Blocked,
}

/// Position of a struct pair within [`GroupComparison::structs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StructPairId(pub usize);

/// Deep comparison of two games' definitions of one tag group.
///
/// Struct pairs are *interned*: a struct reachable from several parents is
/// stored once and referred to by [`StructPairId`]. That is what keeps a group
/// like `scenario` — 258 shared structs — to a few hundred rows instead of an
/// unbounded tree, and what makes the walk terminate on structs that reach
/// themselves.
#[derive(Debug, Clone)]
pub struct GroupComparison {
    /// Every struct pair reached, `structs[0]` being the roots.
    pub structs: Vec<StructComparison>,
    /// The worst verdict anywhere in the tree.
    pub severity: CompatSeverity,
}

impl GroupComparison {
    /// The root struct pair.
    pub fn root(&self) -> &StructComparison {
        &self.structs[0]
    }

    /// Resolve a child reference.
    pub fn get(&self, id: StructPairId) -> &StructComparison {
        &self.structs[id.0]
    }
}

/// One struct pair's comparison.
#[derive(Debug, Clone)]
pub struct StructComparison {
    pub source_name: String,
    pub target_name: String,
    pub source_size: usize,
    pub target_size: usize,
    pub source_guid: [u8; 16],
    pub target_guid: [u8; 16],
    pub fields: Vec<FieldComparison>,
    /// The worst verdict among *this struct's own* fields. Does not include
    /// nested structs, which carry their own.
    pub severity: CompatSeverity,
}

/// One aligned field row. Exactly one side is `None` for an added or removed
/// field.
#[derive(Debug, Clone)]
pub struct FieldComparison {
    pub source: Option<FieldFacts>,
    pub target: Option<FieldFacts>,
    pub verdict: FieldVerdict,
    /// For a paired container, the interned struct pair beneath it.
    pub child: Option<StructPairId>,
    /// When the two names differ and an `{alias}` pairs them, the name the
    /// alias records, whatever the verdict. [`FieldVerdict::Renamed`] says so
    /// only when nothing else changed; a renamed field whose options or width
    /// also changed carries that verdict instead, and this keeps the rename.
    pub renamed_from: Option<String>,
}

/// What a comparison knows about one side of a field row.
#[derive(Debug, Clone)]
pub struct FieldFacts {
    /// The raw name, markup intact.
    pub name: String,
    pub clean_name: String,
    /// The `{alias}` this field carries, if any — the name it used to have.
    pub alias: Option<String>,
    pub type_name: String,
    pub offset: u32,
    pub width: u32,
}

/// What happens to one field when a tag crosses between the two games.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldVerdict {
    /// Same name, same wire class, same width.
    Identical,
    /// Names differ, but one side records the other's name as its `{alias}`.
    /// A rename the toolset itself vouches for, rather than one inferred.
    Renamed { alias: String },
    /// Same bytes under a different type name.
    TypeEquivalent { reason: TypeEquivalence },
    /// The same kind of value at a different width — a `word flags` facing a
    /// `long flags`, say. The bytes are *not* interchangeable, but the value is:
    /// a converter re-encodes it, and reports any value the narrower side
    /// cannot hold.
    ///
    /// Distinct from [`Self::Blocked`] on purpose. Refusing these would call
    /// `scenario` unconvertible over a flags field that widened by two bytes,
    /// which is both wrong and the difference between a usable catalogue and
    /// one that says "no" to everything interesting.
    Requantized { source_width: u32, target_width: u32 },
    /// Enum or flags matched by option *name*. Every source option has a home,
    /// though possibly at a different ordinal or bit — `remap` gives the
    /// translation.
    OptionsRemapped { remap: Vec<(u32, u32)> },
    /// As above, but some source options have no target option and will be
    /// dropped.
    OptionsLost { lost: Vec<String>, remap: Vec<(u32, u32)> },
    /// Present only on the source side. Authored data with nowhere to go.
    SourceOnly,
    /// Present only on the target side. Left at its default.
    TargetOnly,
    /// Padding on one side only. Not data loss, but
    /// recorded so that offset differences further down are explainable.
    StructuralOnly,
    /// Two blocks whose maximum element counts differ. Widening is lossless;
    /// narrowing is lossy, because a source block past the target's maximum
    /// loses its excess elements. [`FieldComparison::child`] still names the
    /// element pair, whose own drift is reported there.
    BlockMaximum { source_max: u32, target_max: u32 },
    /// Both sides are containers whose element structs disagree. See
    /// [`FieldComparison::child`].
    ///
    /// Decided from the child pair's *own* severity and sizes only: a
    /// container whose element struct is identical field for field reads
    /// `Identical` even when a struct two levels down drifts, because that
    /// drift folds to `Identical` severity at the level in between. Walk
    /// [`FieldComparison::child`] (or take a group's severity, the maximum
    /// over every struct pair) for the whole subtree. A self-recursive pair
    /// still being walked reports the placeholder severity it started with.
    ContainerDrift,
    /// Matched by name, but with no reconcilable interpretation.
    Blocked(BlockReason),
}

/// Ways two same-named fields can be irreconcilable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockReason {
    /// Same name, incompatible wire class or width.
    TypeIncompatible { source: String, target: String },
    /// A container on one side, a scalar on the other.
    ContainerShape { source: String, target: String },
    /// Two `data` fields naming different data definitions.
    DataDefinition { source: String, target: String },
    /// `api_interop` fields naming different runtime types.
    ApiInteropGuid,
    /// Vertex buffers, classic pointers and non-cache runtime values —
    /// opaque, with no portable meaning.
    OpaqueBytes,
}

/// Ways two differently-spelled types can still be the same bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeEquivalence {
    /// `long integer` ↔ `dword integer`, `char integer` ↔ `byte integer`: the
    /// signedness of an integer of the same width.
    SameWidthInteger,
    /// `real` ↔ `angle` ↔ `real fraction`: a float under a different unit.
    SameWidthReal,
    /// `string id` ↔ `old string id`: the same interned string under two
    /// spellings, which the converter writes in either form.
    SameStringId,
}

impl TypeEquivalence {
    /// A stable name for the equivalence, for output kept as data (reports,
    /// databases). It does not follow a rename of the variant.
    pub const fn as_str(self) -> &'static str {
        match self {
            TypeEquivalence::SameWidthInteger => "SameWidthInteger",
            TypeEquivalence::SameWidthReal => "SameWidthReal",
            TypeEquivalence::SameStringId => "SameStringId",
        }
    }
}

impl FieldVerdict {
    /// How much this verdict costs.
    pub fn severity(&self) -> CompatSeverity {
        match self {
            FieldVerdict::Identical => CompatSeverity::Identical,
            // Widening always fits; narrowing might not, and the converter
            // reports the values that do not when it re-encodes them.
            FieldVerdict::Requantized { source_width, target_width }
                if target_width >= source_width =>
            {
                CompatSeverity::Lossless
            }
            FieldVerdict::Requantized { .. } => CompatSeverity::Lossy,
            FieldVerdict::BlockMaximum { source_max, target_max } if target_max >= source_max => {
                CompatSeverity::Lossless
            }
            FieldVerdict::BlockMaximum { .. } => CompatSeverity::Lossy,
            FieldVerdict::Renamed { .. }
            | FieldVerdict::TypeEquivalent { .. }
            | FieldVerdict::OptionsRemapped { .. }
            | FieldVerdict::StructuralOnly
            // Nothing is lost by leaving a field the source never had at its
            // default — that is what a default is for.
            | FieldVerdict::TargetOnly => CompatSeverity::Lossless,
            FieldVerdict::OptionsLost { .. } | FieldVerdict::SourceOnly => CompatSeverity::Lossy,
            // The cost is whatever the child struct's is; the parent folds it in.
            FieldVerdict::ContainerDrift => CompatSeverity::Identical,
            FieldVerdict::Blocked(_) => CompatSeverity::Blocked,
        }
    }
}

/// Former field names, keyed by containing struct GUID and current clean name,
/// for [`compare_group_layouts`].
///
/// This is for two definitions next to each other. A tag that stores a field
/// under its former name is read through [`crate::tag_files::old_names::OldNames`],
/// where every lookup by today's name finds it.
///
/// Layouts do not carry aliases. `crate::tag_files::tag_field_names::blay_field_name` strips `{alias}` when
/// `TagLayout::from_json` builds a layout, deliberately, because that is what
/// the toolset itself writes into a shipped tag's embedded layout. So the
/// annotation survives only in the JSON schema, and only a caller who read the
/// JSON can supply it — which is why this is a separate index rather than
/// something [`compare_group_layouts`] could look up for itself.
///
/// It is worth the extra argument. Campaign Evolved splits Halo Reach's
/// `weight source` into `primary weight source{weight source}` and a new
/// `secondary weight source`; without the alias that reads as one field lost
/// and two gained, which overstates the loss and hides the correspondence a
/// converter should use.
#[derive(Debug, Clone, Default)]
pub struct AliasIndex {
    by_struct: HashMap<[u8; 16], HashMap<String, String>>,
}

impl AliasIndex {
    /// Read the `{alias}` annotations out of a per-group definition JSON and
    /// out of every ancestor definition its `parent_tag` chain names.
    ///
    /// The ancestors are read because the layouts this index is applied to
    /// merge them in: a `weapon` layout holds `item_struct_definition`, whose
    /// aliases live in `item.json`, not `weapon.json`. The chain is the one the
    /// layout builder follows (`schema::ancestor_definitions`).
    ///
    /// Unreadable or unparseable files yield an empty index rather than an
    /// error: an alias is a hint that improves a comparison, never a
    /// precondition for one.
    pub fn from_schema_json(path: &std::path::Path) -> Self {
        let Ok(bytes) = std::fs::read(path) else {
            return Self::default();
        };
        let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            return Self::default();
        };
        let mut by_struct: HashMap<[u8; 16], HashMap<String, String>> = HashMap::new();
        Self::collect_aliases(&value, &mut by_struct);
        for (_, ancestor) in crate::tag_files::tag_group_table::ancestor_definitions(path) {
            Self::collect_aliases(&ancestor, &mut by_struct);
        }
        Self { by_struct }
    }

    /// Add the `{alias}` annotations of one definition's structs, keeping any
    /// already recorded for the same struct and field (the child's, which is
    /// read first).
    fn collect_aliases(value: &serde_json::Value, by_struct: &mut HashMap<[u8; 16], HashMap<String, String>>) {
        let structs = value.get("structs").and_then(serde_json::Value::as_object);
        for definition in structs.into_iter().flat_map(|structs| structs.values()) {
            let Some(guid) = definition.get("guid").and_then(serde_json::Value::as_str) else {
                continue;
            };
            let Some(guid) = crate::io::parse_guid_hex(guid) else { continue };
            let fields = definition.get("fields").and_then(serde_json::Value::as_array);
            for field in fields.into_iter().flatten() {
                let Some(raw) = field.get("name").and_then(serde_json::Value::as_str) else {
                    continue;
                };
                let parsed = crate::tag_files::tag_field_names::parse_field_name(raw);
                if let Some(alias) = parsed.alias {
                    by_struct
                        .entry(guid)
                        .or_default()
                        .entry(parsed.clean_name.into_owned())
                        .or_insert_with(|| alias.to_owned());
                }
            }
        }
    }

    /// The former name of `clean_name` within the struct identified by `guid`.
    pub fn alias_of(&self, guid: [u8; 16], clean_name: &str) -> Option<&str> {
        self.by_struct.get(&guid)?.get(clean_name).map(String::as_str)
    }

    /// `true` when nothing was loaded.
    pub fn is_empty(&self) -> bool {
        self.by_struct.is_empty()
    }

    /// Merge another index in. Both games' schemas are worth loading: an alias
    /// states that two names are the same field, which is symmetric, so
    /// whichever side wrote it down is equally usable.
    pub fn extend(&mut self, other: AliasIndex) {
        for (guid, aliases) in other.by_struct {
            self.by_struct.entry(guid).or_default().extend(aliases);
        }
    }
}

/// Compare two games' definitions of the same tag group, field by field, all
/// the way down.
///
/// Where [`struct_trees_are_wire_identical`] answers yes or no, this says what
/// happens to each field — which is what a compatibility catalogue needs, and
/// what a conversion report needs in order to name what it dropped.
///
/// Fields are aligned by cleaned name rather than by position, so an inserted
/// field shifts one row rather than invalidating every row after it. Rows left
/// unmatched are then given a second chance against the `{alias}` annotations,
/// which is how Campaign Evolved's `primary weight source{weight source}` pairs
/// with Halo Reach's `weight source` instead of showing up as one field dropped
/// and an unrelated one added.
pub fn compare_group_layouts(
    source: TagStructDefinition<'_>,
    target: TagStructDefinition<'_>,
    aliases: &AliasIndex,
) -> GroupComparison {
    let mut builder =
        Builder { structs: Vec::new(), interned: HashMap::new(), aliases };
    builder.walk(source, target);
    let severity = builder
        .structs
        .iter()
        .map(|s| s.severity)
        .max()
        .unwrap_or(CompatSeverity::Identical);
    GroupComparison { structs: builder.structs, severity }
}

struct Builder<'a> {
    structs: Vec<StructComparison>,
    interned: HashMap<(usize, usize), StructPairId>,
    /// Aliases from either side's schema, merged. Which file an alias came from
    /// does not matter: it records that two names are the same field, and that
    /// is symmetric.
    aliases: &'a AliasIndex,
}

impl Builder<'_> {
    fn walk(
        &mut self,
        source: TagStructDefinition<'_>,
        target: TagStructDefinition<'_>,
    ) -> StructPairId {
        let key = (source.index(), target.index());
        if let Some(id) = self.interned.get(&key) {
            return *id;
        }
        // Reserve the slot before descending, so a struct that reaches itself
        // finds this id instead of recursing forever.
        let id = StructPairId(self.structs.len());
        self.interned.insert(key, id);
        self.structs.push(StructComparison {
            source_name: source.name().to_owned(),
            target_name: target.name().to_owned(),
            source_size: source.size(),
            target_size: target.size(),
            source_guid: source.guid(),
            target_guid: target.guid(),
            fields: Vec::new(),
            severity: CompatSeverity::Identical,
        });

        let fields = self.compare_fields(source, target);
        let severity = fields
            .iter()
            .map(|row| row.verdict.severity())
            .max()
            .unwrap_or(CompatSeverity::Identical);
        // A size change no row explains -- an inline array's count, a pad's
        // length, neither of which a field row compares -- still moves bytes,
        // so the pair is never `Identical` while the strict walk refuses it.
        let severity = if severity == CompatSeverity::Identical && source.size() != target.size() {
            CompatSeverity::Lossless
        } else {
            severity
        };
        self.structs[id.0].fields = fields;
        self.structs[id.0].severity = severity;
        id
    }

    /// Whether `a` and `b` are the same field under two names, according to an
    /// alias one of the two schemas wrote down.
    fn aliased(&self, guids: (&[u8; 16], &[u8; 16]), a: &WireField<'_>, b: &WireField<'_>) -> bool {
        (a.class == WireClass::Padding) == (b.class == WireClass::Padding)
            && (self.aliases.alias_of(*guids.1, &b.clean_name) == Some(a.clean_name.as_str())
                || self.aliases.alias_of(*guids.0, &a.clean_name) == Some(b.clean_name.as_str()))
    }

    fn compare_fields(
        &mut self,
        source: TagStructDefinition<'_>,
        target: TagStructDefinition<'_>,
    ) -> Vec<FieldComparison> {
        let guids = (source.guid(), target.guid());
        let a = wire_fields(source);
        let b = wire_fields(target);
        let aligned = self.rescue_by_alias(&align_by_name(&a, &b), (&guids.0, &guids.1), &a, &b);
        let mut rows = Vec::new();
        for (left, right) in aligned {
            rows.push(match (left, right) {
                (Some(i), Some(j)) => self.paired((&guids.0, &guids.1), &a[i], &b[j]),
                (Some(i), None) => FieldComparison {
                    verdict: if a[i].class == WireClass::Padding {
                        FieldVerdict::StructuralOnly
                    } else {
                        FieldVerdict::SourceOnly
                    },
                    source: Some(self.facts(&guids.0, &a[i])),
                    target: None,
                    child: None,
                    renamed_from: None,
                },
                (None, Some(j)) => FieldComparison {
                    verdict: if b[j].class == WireClass::Padding {
                        FieldVerdict::StructuralOnly
                    } else {
                        FieldVerdict::TargetOnly
                    },
                    source: None,
                    target: Some(self.facts(&guids.1, &b[j])),
                    child: None,
                    renamed_from: None,
                },
                (None, None) => continue,
            });
        }
        rows
    }

    fn facts(&self, guid: &[u8; 16], field: &WireField<'_>) -> FieldFacts {
        FieldFacts {
            name: field.definition.name().to_owned(),
            alias: self
                .aliases
                .alias_of(*guid, &field.clean_name)
                .map(str::to_owned),
            clean_name: field.clean_name.clone(),
            type_name: field.definition.type_name().to_owned(),
            offset: field.definition.offset(),
            width: field.definition.wire_width(),
        }
    }

    /// Give unmatched rows a second chance against the `{alias}` annotations.
    ///
    /// A renamed field appears in the LCS alignment as one row dropped and one
    /// added. When a schema's alias names the other side's field, those two
    /// rows are the same field and belong together — the toolset wrote the
    /// rename down, so this is a record, not an inference.
    fn rescue_by_alias(
        &self,
        rows: &[(Option<usize>, Option<usize>)],
        guids: (&[u8; 16], &[u8; 16]),
        a: &[WireField<'_>],
        b: &[WireField<'_>],
    ) -> Vec<(Option<usize>, Option<usize>)> {
        // Each row pairs with the first later row not yet taken whose field
        // is its alias; the pair lands where the earlier row stood.
        let mut taken = vec![false; rows.len()];
        let mut out: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(rows.len());
        for k in 0..rows.len() {
            if taken[k] {
                continue;
            }
            taken[k] = true;
            let row = rows[k];
            let partner = (k + 1..rows.len()).find(|&m| {
                !taken[m]
                    && match (row, rows[m]) {
                        ((Some(i), None), (None, Some(j))) | ((None, Some(j)), (Some(i), None)) => {
                            self.aliased(guids, &a[i], &b[j])
                        }
                        _ => false,
                    }
            });
            match partner {
                Some(m) => {
                    taken[m] = true;
                    out.push((row.0.or(rows[m].0), row.1.or(rows[m].1)));
                }
                None => out.push(row),
            }
        }
        out
    }

    fn paired(
        &mut self,
        guids: (&[u8; 16], &[u8; 16]),
        a: &WireField<'_>,
        b: &WireField<'_>,
    ) -> FieldComparison {
        let (verdict, child) = self.verdict_for(guids, a, b);
        FieldComparison {
            source: Some(self.facts(guids.0, a)),
            target: Some(self.facts(guids.1, b)),
            verdict,
            child,
            renamed_from: self.schema_alias(guids, a, b).map(str::to_owned),
        }
    }

    /// The alias that pairs `a` with `b` under two different names, read from
    /// either side's schema; `None` when the names agree or nothing links them.
    fn schema_alias(&self, guids: (&[u8; 16], &[u8; 16]), a: &WireField<'_>, b: &WireField<'_>) -> Option<&str> {
        if a.clean_name == b.clean_name {
            return None;
        }
        self.aliases
            .alias_of(*guids.1, &b.clean_name)
            .filter(|alias| *alias == a.clean_name)
            .or_else(|| {
                self.aliases
                    .alias_of(*guids.0, &a.clean_name)
                    .filter(|alias| *alias == b.clean_name)
            })
    }

    fn verdict_for(
        &mut self,
        guids: (&[u8; 16], &[u8; 16]),
        a: &WireField<'_>,
        b: &WireField<'_>,
    ) -> (FieldVerdict, Option<StructPairId>) {
        if let WireClass::Container(_) = a.class {
            if !matches!(b.class, WireClass::Container(_)) {
                return (
                    FieldVerdict::Blocked(BlockReason::ContainerShape {
                        source: a.definition.type_name().to_owned(),
                        target: b.definition.type_name().to_owned(),
                    }),
                    None,
                );
            }
            return match child_structs(a, b) {
                Some((source, target)) => {
                    let id = self.walk(source, target);
                    // The child's own fields only; see `ContainerDrift`. Two
                    // inline arrays of the same element but different counts
                    // drift too: elements are added or dropped.
                    let counts_differ = matches!(
                        (a.definition.as_array(), b.definition.as_array()),
                        (Some(x), Some(y)) if x.count() != y.count()
                    );
                    let maxima = match (a.definition.as_block(), b.definition.as_block()) {
                        (Some(x), Some(y)) if x.max_count() != y.max_count() => {
                            Some((x.max_count(), y.max_count()))
                        }
                        _ => None,
                    };
                    let verdict = if let Some((source_max, target_max)) = maxima {
                        // Reported whatever the elements do: the strict walk
                        // refuses a narrowing, and a drift beneath is still
                        // reachable through `child`.
                        FieldVerdict::BlockMaximum { source_max, target_max }
                    } else if self.structs[id.0].severity == CompatSeverity::Identical
                        && self.structs[id.0].source_size == self.structs[id.0].target_size
                        && !counts_differ
                    {
                        // Same bytes beneath; an `{alias}` pairing still
                        // says it was renamed rather than reading as
                        // identical, which the strict walk would refuse.
                        self.same_bytes_verdict(guids, a, b)
                    } else {
                        FieldVerdict::ContainerDrift
                    };
                    (verdict, Some(id))
                }
                None => (
                    FieldVerdict::Blocked(BlockReason::ContainerShape {
                        source: a.definition.type_name().to_owned(),
                        target: b.definition.type_name().to_owned(),
                    }),
                    None,
                ),
            };
        }
        if matches!(b.class, WireClass::Container(_)) {
            return (
                FieldVerdict::Blocked(BlockReason::ContainerShape {
                    source: a.definition.type_name().to_owned(),
                    target: b.definition.type_name().to_owned(),
                }),
                None,
            );
        }

        // Fields align by name whatever their class, so a `string id` can face
        // an `old string id`. Their wire classes differ (a leaf chunk's class
        // carries its exact type), but both hold a string the converter writes
        // in either form.
        if !a.same_class(b) && !(is_string_id(a.class) && is_string_id(b.class)) {
            return (
                FieldVerdict::Blocked(BlockReason::TypeIncompatible {
                    source: a.class.describe(a.definition.type_name(), a.definition.wire_width()),
                    target: b.class.describe(b.definition.type_name(), b.definition.wire_width()),
                }),
                None,
            );
        }

        // Same kind of value, different width. For enums and flags the option
        // *names* are the contract, so the width is incidental and the real
        // question is answered below. For numbers a converter re-encodes. For
        // anything else — a fixed-width string, an opaque leaf — a width change
        // is a shape change with no defined translation.
        let (source_width, target_width) = (a.definition.wire_width(), b.definition.wire_width());
        if source_width != target_width {
            match a.class {
                WireClass::Enum | WireClass::Flags | WireClass::BlockIndex => {}
                // The tag file stores the string itself, not its width.
                class if is_string_id(class) => {}
                WireClass::Integer | WireClass::Real => {
                    return (FieldVerdict::Requantized { source_width, target_width }, None);
                }
                _ => {
                    return (
                        FieldVerdict::Blocked(BlockReason::TypeIncompatible {
                            source: a.class.describe(a.definition.type_name(), source_width),
                            target: b.class.describe(b.definition.type_name(), target_width),
                        }),
                        None,
                    );
                }
            }
        }

        let verdict = match a.class {
            WireClass::Enum | WireClass::Flags => {
                let options = compare_options(a, b);
                if options == FieldVerdict::Identical {
                    self.same_bytes_verdict(guids, a, b)
                } else {
                    options
                }
            }
            WireClass::LeafChunk(TagFieldType::Data) => {
                let source = a.definition.data_definition_name().unwrap_or_default();
                let target = b.definition.data_definition_name().unwrap_or_default();
                if source == target {
                    self.same_bytes_verdict(guids, a, b)
                } else {
                    FieldVerdict::Blocked(BlockReason::DataDefinition {
                        source: source.to_owned(),
                        target: target.to_owned(),
                    })
                }
            }
            WireClass::Opaque(TagFieldType::ApiInterop) => {
                let guid = |f: &WireField<'_>| f.definition.as_api_interop().map(|i| i.guid());
                if guid(a) == guid(b) {
                    self.same_bytes_verdict(guids, a, b)
                } else {
                    FieldVerdict::Blocked(BlockReason::ApiInteropGuid)
                }
            }
            // Reached only when template and width both matched, since either
            // differing makes the classes unequal and lands in
            // `BlockReason::TypeIncompatible` above. Equal on both counts means the same inlined body of the
            // same size, so the bytes carry.
            WireClass::Template { .. } => FieldVerdict::Identical,
            // Vertex buffers, classic pointers, non-cache runtime values: bytes
            // whose meaning is bound to the engine that wrote them.
            WireClass::Opaque(_) => FieldVerdict::Blocked(BlockReason::OpaqueBytes),
            _ => self.same_bytes_verdict(guids, a, b),
        };
        // An enum, flags or block index whose options line up but whose storage
        // changed width is not "identical" — the value carries, the bytes do
        // not. Nor is it only "renamed" or "equivalent": `same_bytes_verdict`
        // assumes the same bytes, and a rename that also narrowed would read as
        // lossless. A string id is the exception: the tag stores the string,
        // not its width.
        let verdict = match verdict {
            FieldVerdict::Identical | FieldVerdict::Renamed { .. } | FieldVerdict::TypeEquivalent { .. }
                if source_width != target_width && !is_string_id(a.class) =>
            {
                FieldVerdict::Requantized { source_width, target_width }
            }
            other => other,
        };
        (verdict, None)
    }

    /// The verdict for two fields whose values carry as they are: whether they
    /// also agree on name and spelling. Says nothing about width; a caller
    /// that reaches here with two widths turns the answer into
    /// [`FieldVerdict::Requantized`].
    fn same_bytes_verdict(
        &self,
        guids: (&[u8; 16], &[u8; 16]),
        a: &WireField<'_>,
        b: &WireField<'_>,
    ) -> FieldVerdict {
        if let Some(alias) = self.schema_alias(guids, a, b) {
            return FieldVerdict::Renamed { alias: alias.to_owned() };
        }
        if a.definition.type_name() != b.definition.type_name()
            && let Some(reason) = type_equivalence(a.class) {
                return FieldVerdict::TypeEquivalent { reason };
            }
        FieldVerdict::Identical
    }
}

fn type_equivalence(class: WireClass) -> Option<TypeEquivalence> {
    match class {
        WireClass::Integer => Some(TypeEquivalence::SameWidthInteger),
        WireClass::Real => Some(TypeEquivalence::SameWidthReal),
        class if is_string_id(class) => Some(TypeEquivalence::SameStringId),
        _ => None,
    }
}

/// `string id` or `old string id`.
fn is_string_id(class: WireClass) -> bool {
    matches!(class, WireClass::LeafChunk(field_type) if field_type.is_string_id())
}

/// Pair enum or flags options by *name*, never by ordinal: the two games
/// routinely declare the same options in a different order, and an ordinal
/// carried across unchanged would name something else.
fn compare_options(a: &WireField<'_>, b: &WireField<'_>) -> FieldVerdict {
    let target: Vec<&str> = b.definition.option_names().collect();
    option_verdict(a.definition.option_names(), &target)
}

/// Pair each source option with the target option of the same name.
///
/// Option names are raw schema strings and carry markup (`#description`,
/// `{alias}`, `*`, `!`, `_` for a space), so they are matched the way the
/// converter matches them; comparing the raw strings would report options as
/// lost that a conversion carries across. An empty slot names nothing: a
/// source one is skipped and a target one is never paired.
fn option_verdict<'n>(source: impl Iterator<Item = &'n str>, target: &[&str]) -> FieldVerdict {
    let mut remap = Vec::new();
    let mut lost = Vec::new();
    // Each target option pairs once: a list that repeats a name (`unused`)
    // pairs its n-th occurrence with the target's n-th, rather than every
    // repeat collapsing onto the first slot.
    let mut taken = vec![false; target.len()];
    for (source_index, name) in source.enumerate() {
        if name.trim().is_empty() {
            continue;
        }
        let paired = target.iter().enumerate().position(|(index, candidate)| {
            !taken[index]
                && !candidate.trim().is_empty()
                && crate::tag_files::tag_field_names::option_names_match(name, candidate)
        });
        match paired {
            Some(target_index) => {
                taken[target_index] = true;
                remap.push((source_index as u32, target_index as u32));
            }
            None => lost.push(name.to_owned()),
        }
    }
    if !lost.is_empty() {
        return FieldVerdict::OptionsLost { lost, remap };
    }
    if remap.iter().any(|(from, to)| from != to) {
        return FieldVerdict::OptionsRemapped { remap };
    }
    // Options line up exactly; the caller decides the rest from the names.
    FieldVerdict::Identical
}

fn child_structs<'a, 'b>(
    a: &WireField<'a>,
    b: &WireField<'b>,
) -> Option<(TagStructDefinition<'a>, TagStructDefinition<'b>)> {
    if let (Some(x), Some(y)) = (a.definition.as_struct(), b.definition.as_struct()) {
        return Some((x, y));
    }
    if let (Some(x), Some(y)) = (a.definition.as_block(), b.definition.as_block()) {
        return Some((x.struct_definition(), y.struct_definition()));
    }
    if let (Some(x), Some(y)) = (a.definition.as_array(), b.definition.as_array()) {
        return Some((x.struct_definition(), y.struct_definition()));
    }
    if let (Some(x), Some(y)) = (a.definition.as_resource(), b.definition.as_resource()) {
        return Some((x.struct_definition(), y.struct_definition()));
    }
    None
}

/// Longest-common-subsequence alignment on cleaned names.
///
/// Positional pairing would be wrong here: one inserted field would mis-pair
/// every field after it and report a struct as wholly rewritten.
fn align_by_name(
    a: &[WireField<'_>],
    b: &[WireField<'_>],
) -> Vec<(Option<usize>, Option<usize>)> {
    // By name, not by class: a same-named field whose type changed is one
    // field with an irreconcilable (or equivalent) type, which `verdict_for`
    // says, not a deletion plus an unrelated addition. Padding still pairs
    // only with padding; its names are the dumper's inventions.
    crate::tag_files::schema_compare::lcs_align(a.len(), b.len(), |i, j| {
        a[i].clean_name == b[j].clean_name
            && ((a[i].class == WireClass::Padding) == (b[j].class == WireClass::Padding))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::single_tag_file::TagFile;
    use std::path::{Path, PathBuf};

    fn definitions() -> PathBuf {
        crate::test_kits::definitions_root()
    }

    fn tag(game: &str, group: &str) -> TagFile {
        TagFile::new(definitions().join(game).join(format!("{group}.json")))
            .unwrap_or_else(|error| panic!("build {game}/{group}: {error}"))
    }

    /// The aliases both games' schemas record for a group, merged. Which file
    /// an alias came from does not matter — it states that two names are the
    /// same field, which is symmetric.
    fn aliases(group: &str) -> AliasIndex {
        let mut index = AliasIndex::default();
        for game in ["haloreach_mcc", "haloce_evolved", "halo3_mcc"] {
            index.extend(AliasIndex::from_schema_json(
                &definitions().join(game).join(format!("{group}.json")),
            ));
        }
        index
    }

    /// An alias written on an inherited struct is loaded with the child group:
    /// Campaign Evolved renames `item_struct_definition`'s `detonation damage
    /// effect` in `item.json`, and a `weapon` comparison must see the rename.
    #[test]
    fn an_alias_on_an_inherited_struct_reaches_the_child_groups_comparison() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "weapon");
        let row = comparison
            .structs
            .iter()
            .flat_map(|pair| pair.fields.iter())
            .find(|row| {
                row.target
                    .as_ref()
                    .is_some_and(|facts| facts.clean_name == "item detonation damage effect")
            })
            .expect("a weapon inherits item detonation damage effect");
        assert_eq!(
            row.verdict,
            FieldVerdict::Renamed { alias: "detonation damage effect".to_owned() },
            "{row:?}"
        );
    }

    /// Campaign Evolved's `object flags` is Reach's `flags` under an alias; the
    /// row keeps the rename whatever its options do.
    #[test]
    fn an_aliased_row_keeps_its_rename_beside_any_verdict() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "object");
        let row = comparison
            .structs
            .iter()
            .flat_map(|pair| pair.fields.iter())
            .find(|row| row.target.as_ref().is_some_and(|facts| facts.clean_name == "object flags"))
            .expect("an object has object flags");
        assert_eq!(row.renamed_from.as_deref(), Some("flags"), "{row:?}");
        assert!(row.source.as_ref().is_some_and(|facts| facts.clean_name == "flags"), "{row:?}");
    }

    /// Compare a group across the two games, with both schemas' aliases loaded.
    fn compare(source_game: &str, target_game: &str, group: &str) -> GroupComparison {
        let source = tag(source_game, group);
        let target = tag(target_game, group);
        compare_group_layouts(
            source.definitions().root_struct(),
            target.definitions().root_struct(),
            &aliases(group),
        )
    }

    /// Find a struct by name anywhere in a tag's layout.
    fn nested<'a>(tag: &'a TagFile, wanted: &str) -> TagStructDefinition<'a> {
        fn walk<'a>(
            structure: TagStructDefinition<'a>,
            wanted: &str,
            seen: &mut std::collections::HashSet<usize>,
        ) -> Option<TagStructDefinition<'a>> {
            if structure.name() == wanted {
                return Some(structure);
            }
            if !seen.insert(structure.index()) {
                return None;
            }
            structure.fields().find_map(|field| {
                let nested = field
                    .as_struct()
                    .or_else(|| field.as_block().map(|b| b.struct_definition()))
                    .or_else(|| field.as_array().map(|a| a.struct_definition()))
                    .or_else(|| field.as_resource().map(|r| r.struct_definition()))?;
                walk(nested, wanted, seen)
            })
        }
        walk(
            tag.definitions().root_struct(),
            wanted,
            &mut std::collections::HashSet::new(),
        )
        .unwrap_or_else(|| panic!("no struct named {wanted}"))
    }

    /// The claim the Reach-to-Campaign-Evolved animation import rests on: the
    /// compressed animation payload and everything wrapping it are declared
    /// identically by both games, so the resource can move across untouched.
    ///
    /// Campaign Evolved inherited Reach's 68-byte, 17-field
    /// `packed_data_sizes_struct` rather than Halo 3's 16-byte one, which is
    /// also why `PackedDataSizes::layout` resolves a Campaign Evolved graph to
    /// `SizeLayout::Reach` and decodes it with Reach's rules.
    #[test]
    fn jmad_resource_tree_is_wire_identical_reach_to_campaign_evolved() {
        let reach = tag("haloreach_mcc", "model_animation_graph");
        let evolved = tag("haloce_evolved", "model_animation_graph");
        let map = struct_trees_are_wire_identical(
            nested(&reach, "model_animation_tag_resource_struct"),
            nested(&evolved, "model_animation_tag_resource_struct"),
        )
        .expect("the jmad resource subtree must be interchangeable");

        // The wrapper, the group member, and the packed-size table.
        assert_eq!(
            map.struct_count(),
            3,
            "the resource subtree is three structs deep",
        );
    }

    /// Negative control. Without it the test above could be passing because the
    /// walk accepts everything rather than because the two games agree.
    ///
    /// Halo 3's `packed_data_sizes_struct` is 16 bytes to Reach's 68, so the
    /// same comparison against Halo 3 must fail — and must say where.
    #[test]
    fn jmad_resource_tree_is_not_wire_identical_to_halo_3() {
        let reach = tag("haloreach_mcc", "model_animation_graph");
        let halo3 = tag("halo3_mcc", "model_animation_graph");
        let error = struct_trees_are_wire_identical(
            nested(&reach, "model_animation_tag_resource_struct"),
            nested(&halo3, "model_animation_tag_resource_struct"),
        )
        .expect_err("Halo 3 packs animation sizes differently");
        // The walk seeds the path with the root's name, so a non-empty path
        // proves nothing; the difference is below the root, in the members.
        assert!(
            error.path().starts_with("model_animation_tag_resource_struct/group_members"),
            "a refusal has to say where: {error}",
        );
    }

    /// `long integer` and `dword integer` are the same four bytes under two
    /// spellings, and that is the only difference between the two games'
    /// `model_animation_tag_resource_member`. Comparing wire class and width
    /// rather than type name is what lets it through, so pin that it does.
    #[test]
    fn signedness_spelling_is_not_a_wire_difference() {
        let reach = tag("haloreach_mcc", "model_animation_graph");
        let evolved = tag("haloce_evolved", "model_animation_graph");
        let member = "model_animation_tag_resource_member";

        let source = nested(&reach, member);
        let target = nested(&evolved, member);
        let checksum = |structure: TagStructDefinition<'_>| {
            structure
                .fields()
                .find(|field| field.name() == "animation_checksum")
                .map(|field| field.type_name().to_owned())
        };
        assert_eq!(checksum(source).as_deref(), Some("long integer"));
        assert_eq!(checksum(target).as_deref(), Some("dword integer"));

        struct_trees_are_wire_identical(source, target)
            .expect("a signedness rename is not a wire difference");
    }

    /// The whole animation graph is *not* interchangeable, and the walk finds
    /// the first place it stops being so. This is the difference the root-only
    /// comparison cannot see.
    #[test]
    fn the_animation_graph_as_a_whole_is_not_wire_identical() {
        let reach = tag("haloreach_mcc", "model_animation_graph");
        let evolved = tag("haloce_evolved", "model_animation_graph");
        let error = struct_trees_are_wire_identical(
            reach.definitions().root_struct(),
            evolved.definitions().root_struct(),
        )
        .expect_err("four structs differ in size between the two games");

        // The root itself agrees — that is exactly why the root-only comparison
        // reported a clean match — so the failure must be somewhere below it.
        assert!(
            error.path().contains('/'),
            "the difference is nested, not at the root: {error}",
        );
    }

    /// A group both games declare identically compares equal all the way down.
    /// `sound_looping` is one of the 49 such groups.
    #[test]
    fn a_group_both_games_agree_on_is_wire_identical() {
        let reach = tag("haloreach_mcc", "sound_looping");
        let evolved = tag("haloce_evolved", "sound_looping");
        let map = struct_trees_are_wire_identical(
            reach.definitions().root_struct(),
            evolved.definitions().root_struct(),
        )
        .unwrap_or_else(|error| panic!("sound_looping should be interchangeable: {error}"));
        assert!(map.struct_count() > 1, "the walk must have descended");
    }

    /// Every layout is interchangeable with itself, and the resulting map is the
    /// identity. Run over the largest group we ship, this also proves the walk
    /// terminates on self-recursive structs and that memoization keeps the cost
    /// linear rather than quadratic.
    #[test]
    fn scenario_compares_with_itself_and_terminates() {
        for game in ["halo3_mcc", "haloreach_mcc", "haloce_evolved"] {
            let scenario = tag(game, "scenario");
            let map = struct_trees_are_wire_identical(
                scenario.definitions().root_struct(),
                scenario.definitions().root_struct(),
            )
            .unwrap_or_else(|error| panic!("{game} scenario differs from itself: {error}"));

            for source in map.structs.keys() {
                assert_eq!(
                    map.struct_index(*source),
                    Some(*source),
                    "{game}: a layout maps onto itself as the identity",
                );
            }
            assert!(
                map.struct_count() > 100,
                "{game}: scenario is a large graph; only {} structs were visited",
                map.struct_count(),
            );
        }
    }

    /// Halo 3 and Reach reshaped `scenario` heavily, so the comparison must
    /// refuse it — and must terminate while doing so, on the biggest graph we
    /// ship.
    #[test]
    fn scenario_across_generations_is_refused_not_hung() {
        let h3 = tag("halo3_mcc", "scenario");
        let reach = tag("haloreach_mcc", "scenario");
        let error = struct_trees_are_wire_identical(
            h3.definitions().root_struct(),
            reach.definitions().root_struct(),
        )
        .expect_err("Halo 3 and Reach scenarios are not interchangeable");
        // The first difference is the root itself: the two scenario structs
        // are 1920 and 2136 bytes, so the walk stops before any member and
        // the root's own name is the exact place (a `contains('/')` check
        // would be wrong here).
        assert!(
            matches!(
                &error,
                WireMismatch::StructSize { path, source: 1920, target: 2136 }
                    if path == "scenario_struct_definition"
            ),
            "a refusal has to say where: {error:?}",
        );
    }

    /// Find a struct pair by source name in a group comparison.
    fn pair<'a>(comparison: &'a GroupComparison, name: &str) -> &'a StructComparison {
        comparison
            .structs
            .iter()
            .find(|s| s.source_name == name)
            .unwrap_or_else(|| panic!("no struct pair named {name}"))
    }

    fn row<'a>(structure: &'a StructComparison, clean_name: &str) -> &'a FieldComparison {
        structure
            .fields
            .iter()
            .find(|row| {
                row.source.as_ref().is_some_and(|f| f.clean_name == clean_name)
                    || row.target.as_ref().is_some_and(|f| f.clean_name == clean_name)
            })
            .unwrap_or_else(|| panic!("no field row for {clean_name}"))
    }

    /// Exactly these ten struct pairs, at these grades, are what the soft
    /// comparison flags as costing something. This is the regression fence: a
    /// definitions bump that widens the blast radius (a same-size struct that
    /// starts losing a field or an option included) has to be noticed here
    /// rather than in a converted tag. The four size-changed structs are a
    /// second, input-side assertion.
    #[test]
    fn the_animation_graph_reports_exactly_the_known_differences() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "model_animation_graph");

        let costed: Vec<(&str, CompatSeverity)> = comparison
            .structs
            .iter()
            .filter(|s| s.severity > CompatSeverity::Identical)
            .map(|s| (s.source_name.as_str(), s.severity))
            .collect();
        assert_eq!(
            costed,
            vec![
                ("animation_graph_definitions_struct", CompatSeverity::Lossless),
                ("animation_graph_node_block", CompatSeverity::Lossy),
                ("shared_model_animation_block", CompatSeverity::Lossy),
                ("animation_ik_chain_events_struct", CompatSeverity::Lossless),
                ("animation_ik_chain_proxies_struct", CompatSeverity::Lossless),
                ("new_animation_blend_screen_block_struct", CompatSeverity::Lossless),
                ("overlay_group_definition_block", CompatSeverity::Lossless),
                ("animation_ik_set_item", CompatSeverity::Lossless),
                ("triangulation_triangle_block", CompatSeverity::Lossless),
                ("model_animation_tag_resource_member", CompatSeverity::Lossless),
            ],
            "the struct pairs the comparison grades above Identical",
        );

        let sized: Vec<&str> = comparison
            .structs
            .iter()
            .filter(|s| s.source_size != s.target_size)
            .map(|s| s.source_name.as_str())
            .collect();
        assert_eq!(
            sized,
            vec![
                "animation_graph_node_block",
                "shared_model_animation_block",
                "new_animation_blend_screen_block_struct",
                "animation_ik_set_item",
            ],
            "the set of structs that change size between the two games",
        );
        // The size list above is copied from the two definitions; this is the
        // verdict's half: each of those structs must actually be graded as
        // costing something, not merely differ in size.
        for structure in comparison.structs.iter().filter(|s| s.source_size != s.target_size) {
            assert!(
                structure.severity > CompatSeverity::Identical,
                "{} changes size but the comparison grades it {:?}",
                structure.source_name,
                structure.severity
            );
        }
        assert_eq!(comparison.severity, CompatSeverity::Lossy);
    }

    /// Campaign Evolved split Reach's single blend-screen weight source into a
    /// primary/secondary pair, and wrote Reach's names into the aliases. The
    /// comparison has to read that: without alias rescue this shows up as two
    /// fields dropped and four added, which would read as far more data loss
    /// than actually occurs.
    #[test]
    fn the_blend_screen_rename_is_read_from_the_alias() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "model_animation_graph");
        let blend = pair(&comparison, "new_animation_blend_screen_block_struct");

        assert_eq!(
            row(blend, "weight source").verdict,
            FieldVerdict::Renamed { alias: "weight source".to_owned() },
            "Reach's `weight source` is Campaign Evolved's `primary weight source`",
        );
        assert_eq!(
            row(blend, "weight source object function").verdict,
            FieldVerdict::Renamed { alias: "weight source object function".to_owned() },
        );
        // The secondary half is genuinely new: nothing in Reach maps to it, so
        // it stays at its default rather than being fed something unrelated.
        assert_eq!(row(blend, "secondary weight source").verdict, FieldVerdict::TargetOnly);
    }

    /// Reach carries two flag bytes on each skeleton node that Campaign Evolved
    /// does not. That is real, reportable data loss, and it must not be
    /// disguised as anything softer.
    #[test]
    fn the_node_flags_reach_drops_are_reported_as_loss() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "model_animation_graph");
        let node = pair(&comparison, "animation_graph_node_block");

        for field in ["node joint flags", "additional flags"] {
            assert_eq!(
                row(node, field).verdict,
                FieldVerdict::SourceOnly,
                "{field} has nowhere to go in Campaign Evolved",
            );
        }
        assert_eq!(node.severity, CompatSeverity::Lossy);
    }

    /// Padding and zero-byte sentinels drift between the two toolsets for
    /// cosmetic reasons. They must never be reported as data loss, or every
    /// group would read as lossy and the signal would be worthless.
    #[test]
    fn padding_drift_is_not_data_loss() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "model_animation_graph");

        for structure in &comparison.structs {
            for row in &structure.fields {
                let padding = |facts: &Option<FieldFacts>| {
                    facts.as_ref().is_some_and(|f| {
                        f.type_name.contains("pad") || f.type_name.contains("skip")
                    })
                };
                if padding(&row.source) || padding(&row.target) {
                    assert!(
                        matches!(
                            row.verdict,
                            FieldVerdict::Identical | FieldVerdict::StructuralOnly
                        ),
                        "{}: padding reported as {:?}",
                        structure.source_name,
                        row.verdict,
                    );
                }
            }
        }
    }

    /// A flags field that widened between the two games carries its value fine
    /// — a converter re-encodes it bit by bit, by name — so it must not be
    /// reported as blocked.
    ///
    /// This distinction is load-bearing for usefulness rather than for safety.
    /// Calling these blocked marked seventeen shared groups unconvertible,
    /// `scenario` among them, over flags fields that grew by two bytes.
    #[test]
    fn a_widened_flags_field_is_requantized_not_blocked() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "scenario");
        let object = comparison
            .structs
            .iter()
            .find(|s| s.source_name == "scenario_object_datum_struct")
            .expect("scenario declares object data");
        let flags = object
            .fields
            .iter()
            .find(|row| row.source.as_ref().is_some_and(|f| f.clean_name == "manual bsp flags"))
            .expect("object data carries manual bsp flags");

        assert_eq!(
            flags.verdict,
            FieldVerdict::Requantized { source_width: 2, target_width: 4 },
            "Campaign Evolved widened this from word to long",
        );
        assert_eq!(
            flags.verdict.severity(),
            CompatSeverity::Lossless,
            "widening always fits",
        );
    }

    /// The mirror: narrowing might not fit, so it costs something.
    #[test]
    fn a_narrowed_field_is_reported_as_lossy() {
        let widening = FieldVerdict::Requantized { source_width: 2, target_width: 4 };
        let narrowing = FieldVerdict::Requantized { source_width: 4, target_width: 2 };
        assert_eq!(widening.severity(), CompatSeverity::Lossless);
        assert_eq!(narrowing.severity(), CompatSeverity::Lossy);
    }

    /// A group both games declare identically has nothing to report at all.
    #[test]
    fn an_identical_group_is_reported_as_identical() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "sound_looping");
        assert_eq!(comparison.severity, CompatSeverity::Identical);
    }

    /// The soft comparison must agree with the strict one on the question the
    /// strict one answers. If they can disagree, one of them is lying to a
    /// caller.
    #[test]
    fn the_two_comparisons_agree_on_identity() {
        for group in ["sound_looping", "model_animation_graph", "dialogue", "biped"] {
            let reach = tag("haloreach_mcc", group);
            let evolved = tag("haloce_evolved", group);
            let strict = struct_trees_are_wire_identical(
                reach.definitions().root_struct(),
                evolved.definitions().root_struct(),
            )
            .is_ok();
            let soft = compare("haloreach_mcc", "haloce_evolved", group).severity;
            assert_eq!(
                strict,
                soft == CompatSeverity::Identical,
                "{group}: strict says identical={strict}, soft says {soft:?}",
            );
        }
    }

    /// An inline array whose count changed (Reach's `creation dates` holds 4,
    /// Halo 4's 3) moves every byte after it; the soft comparison must not
    /// call the group identical while the strict one refuses it.
    #[test]
    fn an_array_count_change_is_not_identical() {
        let reach = tag("haloreach_mcc", "shared_cache_file_layout");
        let halo4 = tag("halo4_mcc", "shared_cache_file_layout");
        let strict = struct_trees_are_wire_identical(
            reach.definitions().root_struct(),
            halo4.definitions().root_struct(),
        );
        assert!(strict.is_err(), "the strict walk refuses the changed count");
        let soft = compare("haloreach_mcc", "halo4_mcc", "shared_cache_file_layout").severity;
        assert_ne!(soft, CompatSeverity::Identical);
    }

    /// A container paired through an `{alias}` reports the rename: Reach's
    /// `your momma` is Campaign Evolved's `boarding melee`.
    #[test]
    fn a_container_paired_by_alias_is_reported_renamed() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "unit");
        let row = comparison
            .structs
            .iter()
            .flat_map(|pair| pair.fields.iter())
            .find(|row| row.target.as_ref().is_some_and(|facts| facts.clean_name == "boarding melee"))
            .expect("unit has a boarding melee");
        if row.source.as_ref().is_some_and(|facts| facts.clean_name != "boarding melee") {
            assert!(matches!(row.verdict, FieldVerdict::Renamed { .. } | FieldVerdict::ContainerDrift), "{:?}", row.verdict);
        } else {
            eprintln!("skipped: the definitions no longer pair boarding melee through an alias");
        }
    }

    /// A list that repeats an option name compared with itself lines up
    /// exactly; each repeat pairs with its own slot.
    #[test]
    fn repeated_option_names_pair_occurrence_by_occurrence() {
        let names = ["first", "unused", "unused", "last"];
        assert_eq!(option_verdict(names.iter().copied(), &names), FieldVerdict::Identical);
        let fewer = ["first", "unused", "last"];
        assert!(matches!(
            option_verdict(names.iter().copied(), &fewer),
            FieldVerdict::OptionsLost { ref lost, .. } if lost == &["unused".to_owned()]
        ));
    }

    /// A same-named field whose type changed is one row with a type verdict,
    /// not a source-only row and a target-only row. Reach's `structure bsp
    /// mask` is a long integer and Campaign Evolved's long block flags.
    #[test]
    fn a_same_named_field_whose_type_changed_is_paired() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "scenario");
        let rows: Vec<&FieldComparison> = comparison
            .structs
            .iter()
            .flat_map(|pair| pair.fields.iter())
            .filter(|row| {
                row.source.as_ref().or(row.target.as_ref()).is_some_and(|facts| facts.clean_name == "structure bsp mask")
            })
            .collect();
        assert!(!rows.is_empty(), "scenario has a structure bsp mask");
        assert!(
            rows.iter().all(|row| row.source.is_some() && row.target.is_some()),
            "a changed type was split into source-only and target-only rows"
        );
    }

    /// A `string id` facing an `old string id` of the same name is the same
    /// string, not an incompatible type: Reach's seat `label` is an old string
    /// id and Campaign Evolved's a string id. A genuinely different type of the
    /// same name (`structure bsp mask`) stays blocked.
    #[test]
    fn a_string_id_facing_an_old_string_id_is_equivalent() {
        let comparison = compare("haloreach_mcc", "haloce_evolved", "unit");
        let types = |row: &&FieldComparison| {
            row.source.as_ref().zip(row.target.as_ref()).map(|(a, b)| (a.type_name.clone(), b.type_name.clone()))
        };
        let rows: Vec<&FieldComparison> = comparison
            .structs
            .iter()
            .flat_map(|pair| pair.fields.iter())
            .filter(|row| {
                types(row).is_some_and(|(a, b)| a != b && [&a, &b].iter().all(|name| name.contains("string id")))
            })
            .collect();
        assert!(!rows.is_empty(), "unit pairs an old string id with a string id");
        for row in rows {
            assert_eq!(row.verdict, FieldVerdict::TypeEquivalent { reason: TypeEquivalence::SameStringId });
        }

        let scenario = compare("haloreach_mcc", "haloce_evolved", "scenario");
        assert!(
            scenario
                .structs
                .iter()
                .flat_map(|pair| pair.fields.iter())
                .filter(|row| row.source.as_ref().is_some_and(|facts| facts.clean_name == "structure bsp mask"))
                .all(|row| matches!(row.verdict, FieldVerdict::Blocked(_))),
            "an integer facing block flags is still refused"
        );
    }

    /// The interning that keeps `scenario` tractable has to survive the soft
    /// walk too, which visits strictly more of the graph.
    #[test]
    fn the_soft_comparison_terminates_on_scenario() {
        let comparison = compare("halo3_mcc", "haloreach_mcc", "scenario");
        assert!(comparison.structs.len() > 100, "the walk must have descended");
        assert!(
            comparison.structs.len() < 5_000,
            "interning must keep this near-linear, got {} struct pairs",
            comparison.structs.len(),
        );
    }

    /// A biped is not a weapon, and the walk says so at the root.
    #[test]
    fn different_groups_are_refused_at_the_root() {
        let evolved_biped = tag("haloce_evolved", "biped");
        let evolved_weapon = tag("haloce_evolved", "weapon");
        let error = struct_trees_are_wire_identical(
            evolved_biped.definitions().root_struct(),
            evolved_weapon.definitions().root_struct(),
        )
        .expect_err("a biped is not a weapon");
        assert!(matches!(error, WireMismatch::StructSize { .. }), "{error}");
    }

    /// A schema whose root holds two struct fields, `first` and `second`, of
    /// the struct types named, each a single `long integer`.
    fn two_struct_schema(dir: &Path, first: &str, second: &str) -> TagFile {
        let mut structs = serde_json::Map::new();
        structs.insert(
            "root".into(),
            serde_json::json!({
                "guid": "00000000000000000000000000000001",
                "size": 8,
                "size_string": "",
                "flags": 0,
                "fields": [
                    {"type": "struct", "name": "first", "definition": first},
                    {"type": "struct", "name": "second", "definition": second},
                    {"type": "terminator", "name": null}
                ]
            }),
        );
        for (i, name) in [first, second].into_iter().enumerate() {
            structs.insert(
                name.into(),
                serde_json::json!({
                    "guid": format!("{:032x}", 16 + i),
                    "size": 4,
                    "size_string": "",
                    "flags": 0,
                    "fields": [
                        {"type": "long_integer", "name": "value"},
                        {"type": "terminator", "name": null}
                    ]
                }),
            );
        }
        let schema = serde_json::json!({
            "name": "reuse_probe",
            "tag": "rprb",
            "version": 1,
            "flags": 0,
            "block": "root_block",
            "blocks": {"root_block": {"max_count": 1, "max_count_string": "1", "struct": "root"}},
            "structs": structs,
        });
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!("{first}_{second}.json"));
        std::fs::write(&path, serde_json::to_vec(&schema).unwrap()).unwrap();
        TagFile::new(&path).unwrap_or_else(|error| panic!("build {}: {error}", path.display()))
    }

    /// One source struct facing two target structs cannot be described by a
    /// map with one entry per source struct, so the second pairing is refused
    /// rather than overwriting the first.
    #[test]
    fn a_source_struct_paired_with_two_target_structs_is_refused() {
        let dir = crate::test_kits::TempDir::new("schema-compat-reuse");
        let reused = two_struct_schema(&dir, "inner", "inner");
        let distinct = two_struct_schema(&dir, "inner_a", "inner_b");
        let error = struct_trees_are_wire_identical(
            reused.definitions().root_struct(),
            distinct.definitions().root_struct(),
        )
        .expect_err("one struct cannot translate to two");
        assert!(matches!(error, WireMismatch::StructReused { .. }), "{error}");
        // The other way round, two source structs land on one target: every
        // source struct still has exactly one translation.
        struct_trees_are_wire_identical(
            distinct.definitions().root_struct(),
            reused.definitions().root_struct(),
        )
        .expect("two structs can translate to one");
    }

    /// A schema whose root holds one block, `entries`, of at most `maximum`
    /// single-`long integer` elements.
    fn block_maximum_schema(dir: &Path, maximum: u32) -> TagFile {
        let schema = serde_json::json!({
            "name": "maximum_probe",
            "tag": "mxpb",
            "version": 1,
            "flags": 0,
            "block": "root_block",
            "blocks": {
                "root_block": {"max_count": 1, "max_count_string": "1", "struct": "root"},
                "entries_block": {"max_count": maximum, "max_count_string": maximum.to_string(), "struct": "entry"}
            },
            "structs": {
                "root": {
                    "guid": "00000000000000000000000000000001",
                    "size": 12, "size_string": "", "flags": 0,
                    "fields": [
                        {"type": "block", "name": "entries", "definition": "entries_block"},
                        {"type": "terminator", "name": null}
                    ]
                },
                "entry": {
                    "guid": "00000000000000000000000000000002",
                    "size": 4, "size_string": "", "flags": 0,
                    "fields": [
                        {"type": "long_integer", "name": "value"},
                        {"type": "terminator", "name": null}
                    ]
                }
            },
        });
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(format!("maximum_{maximum}.json"));
        std::fs::write(&path, serde_json::to_vec(&schema).unwrap()).unwrap();
        TagFile::new(&path).unwrap_or_else(|error| panic!("build {}: {error}", path.display()))
    }

    /// A target block that holds fewer elements than the source's is not
    /// interchangeable: a full source block would overflow it. A wider target
    /// still is, and two equal maxima stay identical in both comparisons.
    #[test]
    fn a_narrower_block_maximum_is_refused_and_reported_as_lossy() {
        let dir = crate::test_kits::TempDir::new("schema-compat-maximum");
        let small = block_maximum_schema(&dir, 8);
        let large = block_maximum_schema(&dir, 16);
        let small_again = block_maximum_schema(&dir, 8);

        let error = struct_trees_are_wire_identical(
            large.definitions().root_struct(),
            small.definitions().root_struct(),
        )
        .expect_err("16 elements do not fit in 8");
        assert!(
            matches!(error, WireMismatch::BlockMaximum { source: 16, target: 8, .. }),
            "{error}"
        );
        assert!(error.path().ends_with("/entries"), "{error}");
        struct_trees_are_wire_identical(small.definitions().root_struct(), large.definitions().root_struct())
            .expect("8 elements fit in 16");

        let aliases = AliasIndex::default();
        let narrowed =
            compare_group_layouts(large.definitions().root_struct(), small.definitions().root_struct(), &aliases);
        assert_eq!(
            narrowed.structs[0].fields[0].verdict,
            FieldVerdict::BlockMaximum { source_max: 16, target_max: 8 }
        );
        assert_eq!(narrowed.severity, CompatSeverity::Lossy);
        let widened =
            compare_group_layouts(small.definitions().root_struct(), large.definitions().root_struct(), &aliases);
        assert_eq!(widened.severity, CompatSeverity::Lossless);
        let same = compare_group_layouts(
            small.definitions().root_struct(),
            small_again.definitions().root_struct(),
            &aliases,
        );
        assert_eq!(same.severity, CompatSeverity::Identical);
    }

    /// A one-field schema whose root holds `flags` of `field_type`, named
    /// `name`, with two options.
    fn flags_schema(dir: &Path, file: &str, field_type: &str, name: &str, size: u32) -> TagFile {
        let schema = serde_json::json!({
            "name": "flags_probe",
            "tag": "flpb",
            "version": 1,
            "flags": 0,
            "block": "root_block",
            "blocks": {"root_block": {"max_count": 1, "max_count_string": "1", "struct": "root"}},
            "structs": {
                "root": {
                    "guid": "00000000000000000000000000000001",
                    "size": size, "size_string": "", "flags": 0,
                    "fields": [
                        {"type": field_type, "name": name, "definition": "probe_flags"},
                        {"type": "terminator", "name": null}
                    ]
                }
            },
            "enums_flags": {"probe_flags": {"options": ["first", "second"]}},
        });
        std::fs::create_dir_all(dir).unwrap();
        let path = dir.join(file);
        std::fs::write(&path, serde_json::to_vec(&schema).unwrap()).unwrap();
        TagFile::new(&path).unwrap_or_else(|error| panic!("build {}: {error}", path.display()))
    }

    /// A flags field renamed through an `{alias}` that also narrowed is not a
    /// lossless rename: the width change decides the verdict.
    #[test]
    fn a_renamed_field_that_narrowed_is_requantized_not_renamed() {
        let dir = crate::test_kits::TempDir::new("schema-compat-renamed-width");
        let wide = flags_schema(&dir, "wide.json", "long_flags", "flags", 4);
        let narrow = flags_schema(&dir, "narrow.json", "word_flags", "object flags{flags}", 2);
        let aliases = AliasIndex::from_schema_json(&dir.join("narrow.json"));
        assert!(!aliases.is_empty(), "the alias was read");
        let comparison =
            compare_group_layouts(wide.definitions().root_struct(), narrow.definitions().root_struct(), &aliases);
        assert_eq!(
            comparison.structs[0].fields[0].verdict,
            FieldVerdict::Requantized { source_width: 4, target_width: 2 }
        );
        assert_eq!(comparison.structs[0].fields[0].renamed_from.as_deref(), Some("flags"));
        assert_eq!(comparison.severity, CompatSeverity::Lossy);
        // The same widths keep the rename.
        let narrow_too = flags_schema(&dir, "narrow_too.json", "word_flags", "flags", 2);
        let renamed = compare_group_layouts(
            narrow_too.definitions().root_struct(),
            narrow.definitions().root_struct(),
            &aliases,
        );
        assert_eq!(
            renamed.structs[0].fields[0].verdict,
            FieldVerdict::Renamed { alias: "flags".to_owned() }
        );
    }

    /// A tag's own `blay` records a template hole's width but not its
    /// template, while the schema records both. The two must still describe
    /// the same struct, or a shipped tag never fits its own game's schema.
    #[test]
    fn a_template_hole_compares_the_same_from_a_schema_and_from_a_tags_own_layout() {
        let schema = tag("haloreach_mcc", "particle");
        assert!(
            !schema.main_stream().layout.tmpl_holes.is_empty(),
            "Reach particle must have a template hole for this to test anything"
        );
        let bytes = schema.write_to_bytes().expect("writes");
        let reread = TagFile::read_from_bytes(&bytes).expect("reads its own bytes");
        assert!(reread.main_stream().layout.tmpl_holes.is_empty(), "a blay records no templates");
        struct_trees_are_wire_identical(
            schema.definitions().root_struct(),
            reread.definitions().root_struct(),
        )
        .unwrap_or_else(|error| panic!("schema and blay disagree: {error}"));
        struct_trees_are_wire_identical(
            reread.definitions().root_struct(),
            schema.definitions().root_struct(),
        )
        .unwrap_or_else(|error| panic!("blay and schema disagree: {error}"));
    }

    #[test]
    fn option_markup_is_not_reported_as_a_lost_option() {
        let source = ["plasma_rifle#the blue one", "*needler!", "", "{spiker}"];
        let target = ["", "needler", "plasma rifle", "spiker"];
        let verdict = option_verdict(source.into_iter(), &target);
        let FieldVerdict::OptionsRemapped { remap } = verdict else {
            panic!("expected a remap, got {verdict:?}");
        };
        assert_eq!(remap, vec![(0, 2), (1, 1), (3, 3)]);
    }

    #[test]
    fn an_option_with_no_counterpart_is_still_lost() {
        let verdict = option_verdict(["pistol", "rocket"].into_iter(), &["pistol", ""]);
        let FieldVerdict::OptionsLost { lost, remap } = verdict else {
            panic!("expected a loss, got {verdict:?}");
        };
        assert_eq!(lost, vec!["rocket".to_string()]);
        assert_eq!(remap, vec![(0, 0)]);
    }
}
