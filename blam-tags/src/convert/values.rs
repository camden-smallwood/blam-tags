//! Value translation: enums, flags and flag families, integers, reals, and the type and meaningful-value predicates.

use super::*;
use crate::tag_files::tag_field_names::option_key;

pub(super) fn convert_enum(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let source_name = match source.value() {
        Some(TagFieldData::CharEnum { name, .. })
        | Some(TagFieldData::ShortEnum { name, .. })
        | Some(TagFieldData::LongEnum { name, .. }) => name,
        _ => None,
    };
    let Some(source_name) = source_name else {
        if field_has_meaningful_value(source) {
            record_unsupported(
                context,
                path.to_owned(),
                "Unresolved source enum value".to_owned(),
            );
        }
        return;
    };
    let Some(TagOptions::Enum { names, .. }) = target.as_ref().options() else {
        return;
    };
    let found = enum_option_index(&names, &source_name, |name| {
        context.mapping_catalog.option_names_match(
            context.group_name,
            path,
            context.source_game.as_str(),
            context.target_game.as_str(),
            &source_name,
            name,
        )
    });
    let Some((index, mapped_by_catalog)) = found else {
        let message = structure_geometry::unsupported_lightmapping_policy(context, path, &source_name)
            .map(str::to_owned)
            .unwrap_or_else(|| format!("Target enum has no {source_name:?} option"));
        record_unsupported(context, path.to_owned(), message);
        return;
    };
    if mapped_by_catalog {
        context.report.tally(Tally::MappedAlias);
    }
    // The target's own spelling of the option, as reading the saved tag back
    // would give it: a loose or catalog match spells it differently from the
    // source, and a draft is shown before it is saved.
    let target_name = names.get(index).map(|name| (*name).to_owned());
    let value = match target.as_ref().field_type() {
        TagFieldType::CharEnum => TagFieldData::CharEnum {
            value: index as i8,
            name: target_name,
        },
        TagFieldType::ShortEnum => TagFieldData::ShortEnum {
            value: index as i16,
            name: target_name,
        },
        TagFieldType::LongEnum => TagFieldData::LongEnum {
            value: index as i32,
            name: target_name,
        },
        _ => return,
    };
    set_converted(&mut target, value, path, false, context);
}

/// The target enum option a source option goes to, and whether the catalog
/// said so: the exact name first, then the catalog, then the loose match.
/// The loose match drops dashes, so on its own a model region's sort order
/// `1` took the first of `-1` and `1`, which is `-1`. The catalog comes
/// before it because a reviewed rule must not lose to a loose hit on an
/// earlier option's `{alias}`: Halo 3's `xRGB (gamma about 2.0){SRGB (gamma
/// 2.2)}` would otherwise take Reach's `sRGB (gamma 2.2)` ahead of the rule
/// that sends it to `sRGB`.
///
/// Each step goes through [`find_option`], so within the stored and the loose
/// steps a name two options answer to is refused rather than given to the
/// first of them.
pub(super) fn enum_option_index(
    names: &[&str],
    source_name: &str,
    catalog_matches: impl Fn(&str) -> bool,
) -> Option<(usize, bool)> {
    find_option(names.iter().copied(), source_name, STRICT_OPTION_TIERS)
        .map(|(index, _)| (index, false))
        .or_else(|| names.iter().position(|name| catalog_matches(name)).map(|index| (index, true)))
        .or_else(|| {
            find_option(names.iter().copied(), source_name, LOOSE_OPTION_TIERS)
                .map(|(index, _)| (index, false))
        })
}

/// The tiers a source option is matched at before the catalog is asked: the
/// name as written, without its markup or comment. The loose tiers drop
/// dashes and underscores, so on their own a heading bit such as
/// `------ENGAGE------` and the real `engage` bit read the same: a style's
/// `engage`, `search`, `retreat`, `alert` and `idle` landed on their headings.
pub(super) const STRICT_OPTION_TIERS: &[NameTier] = &[NameTier::Exact, NameTier::Stored];

/// The tiers a source option is matched at after the catalog.
pub(super) const LOOSE_OPTION_TIERS: &[NameTier] = &[NameTier::Loose, NameTier::Alias];

pub(super) fn convert_flags(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let names = match source.value() {
        Some(TagFieldData::ByteFlags { value, names }) => (value as u64, names),
        Some(TagFieldData::WordFlags { value, names }) => (value as u64, names),
        Some(TagFieldData::LongFlags { value, names }) => (u64::from(value), names),
        _ => return,
    };
    record_unnamed_flag_bits(names.0, &names.1, path, context);
    if names.1.is_empty() && names.0 != 0 {
        return;
    }
    let Some(TagOptions::Flags(target_options)) = target.as_ref().options() else {
        return;
    };
    let mut raw = 0u64;
    let option_names = || target_options.iter().map(|option| option.name);
    for (_, source_name) in names.1 {
        // An exact name first, so a heading bit can't take a real one's
        // place (see `STRICT_OPTION_TIERS`). Then a reviewed catalog rule,
        // then the loose match, in that order for the reason
        // `enum_option_index` gives.
        let found = find_option(option_names(), &source_name, STRICT_OPTION_TIERS)
            .map(|(index, _)| (&target_options[index], false))
            .or_else(|| {
                target_options
                    .iter()
                    .find(|option| {
                        context.mapping_catalog.option_names_match(
                            context.group_name,
                            path,
                            context.source_game.as_str(),
                            context.target_game.as_str(),
                            &source_name,
                            option.name,
                        )
                    })
                    .map(|option| (option, true))
            })
            .or_else(|| {
                find_option(option_names(), &source_name, LOOSE_OPTION_TIERS)
                    .map(|(index, _)| (&target_options[index], false))
            });
        let Some((option, mapped_by_catalog)) = found else {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target flags have no {source_name:?} bit"),
            );
            continue;
        };
        if mapped_by_catalog {
            context.report.tally(Tally::MappedAlias);
        }
        let Some(mask) = flag_mask(option.bit) else {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target flags bit {} for {source_name:?} is past 64 bits", option.bit),
            );
            continue;
        };
        raw |= mask;
    }
    let Some(value) = flags_value(target.as_ref().field_type(), raw, path, context) else {
        return;
    };
    set_converted(&mut target, value, path, false, context);
}

/// The set bits of `value` that no source option names: the reader lists
/// only the bits its string list covers, so these would otherwise vanish
/// from the conversion without a word.
pub(super) fn unnamed_flag_bits(value: u64, names: &[(u32, String)]) -> Vec<u32> {
    let named = names
        .iter()
        .filter_map(|(bit, _)| flag_mask(*bit))
        .fold(0u64, |mask, bit| mask | bit);
    let unnamed = value & !named;
    (0..64).filter(|bit| unnamed & (1u64 << bit) != 0).collect()
}

/// Record the set source bits with no option name as unsupported at `path`.
pub(super) fn record_unnamed_flag_bits(
    value: u64,
    names: &[(u32, String)],
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let unnamed = unnamed_flag_bits(value, names);
    if !unnamed.is_empty() {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Set source flag bits {unnamed:?} have no names"),
        );
    }
}

/// The mask for flag bit `bit`, or `None` past 64 bits: a schema is
/// user-editable, and a plain shift there panics in debug and wraps in release.
pub(super) fn flag_mask(bit: u32) -> Option<u64> {
    1u64.checked_shl(bit)
}

/// A flags field's value with exactly the `raw` bits set. Bits wider than
/// the field are recorded as unsupported at `path` rather than cut off
/// without a word.
pub(super) fn flags_value(
    field_type: TagFieldType,
    raw: u64,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> Option<TagFieldData> {
    let width = match field_type {
        TagFieldType::ByteFlags => 8,
        TagFieldType::WordFlags => 16,
        TagFieldType::LongFlags => 32,
        _ => return None,
    };
    let dropped = raw >> width;
    if dropped != 0 {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Target flags are {width} bits wide; bits {dropped:#x} above that were dropped"),
        );
    }
    Some(match field_type {
        TagFieldType::ByteFlags => TagFieldData::ByteFlags {
            value: raw as u8,
            names: Vec::new(),
        },
        TagFieldType::WordFlags => TagFieldData::WordFlags {
            value: raw as u16,
            names: Vec::new(),
        },
        TagFieldType::LongFlags => TagFieldData::LongFlags {
            value: raw as u32,
            names: Vec::new(),
        },
        _ => return None,
    })
}

/// A numbered flags list split across fields, such as a style's
/// `Behaviors1` to `Behaviors7`, on both sides of a conversion.
pub(super) struct FlagFamily {
    pub(super) sources: Vec<FlagFamilySource>,
    /// Every target flags field of the stem: its ordinal and key.
    targets: Vec<(usize, String)>,
}

/// One source field of a numbered flags family.
pub(super) struct FlagFamilySource {
    pub(super) source: usize,
    /// The target field the plan paired it with, if any, whose bits it tries
    /// first.
    own: Option<usize>,
    key: String,
}

/// A field name's stem when it ends in a number: `behaviors` for `Behaviors7`.
pub(super) fn numbered_stem(key: &str) -> Option<&str> {
    let stem = key.trim_end_matches(|character: char| character.is_ascii_digit());
    let stem = stem.trim_end();
    (stem.len() < key.len() && !stem.is_empty()).then_some(stem)
}

/// The struct's numbered flags fields that hold one list between them, such
/// as a style's `Behaviors1` to `Behaviors7`: flags fields sharing a stem,
/// with three or more between the source and the target. A game that adds a
/// bit to such a list pushes the rest along, some into the next field, so a
/// bit is looked for across the whole family, not only in the field with its
/// own number.
///
/// Each side holds every flags field of the stem, paired or not. A shipped
/// tag can carry an older layout with fewer fields than the target (ODST's
/// styles on disk stop at `Behaviors6`, Halo 3's go to `Behaviors7`), and the
/// target's extra field still takes the bits that belong in it. Pairing only
/// says which target field a source field tries first.
pub(super) fn flag_families(source: TagStruct<'_>, target: TagStruct<'_>, plan: &MatchPlan) -> Vec<FlagFamily> {
    let mut families: Vec<(String, FlagFamily)> = Vec::new();
    let family = |families: &mut Vec<(String, FlagFamily)>, stem: &str| -> usize {
        match families.iter().position(|(known, _)| known == stem) {
            Some(found) => found,
            None => {
                families.push((
                    stem.to_owned(),
                    FlagFamily {
                        sources: Vec::new(),
                        targets: Vec::new(),
                    },
                ));
                families.len() - 1
            }
        }
    };
    // Target fields the plan pairs with a source field outside the family
    // are that field's to write.
    let mut paired_elsewhere: HashSet<usize> = HashSet::new();
    for (index, (field, planned)) in source.fields().zip(plan.fields.iter()).enumerate() {
        let Some(stem) = numbered_stem(&planned.key).filter(|_| is_flags_type(field.field_type())) else {
            if let Some(matched) = planned.target {
                paired_elsewhere.insert(matched.ordinal);
            }
            continue;
        };
        let at = family(&mut families, stem);
        families[at].1.sources.push(FlagFamilySource {
            source: index,
            own: planned.target.map(|matched| matched.ordinal),
            key: planned.key.clone(),
        });
    }
    for (ordinal, field) in target.fields().enumerate() {
        if !is_flags_type(field.field_type()) || paired_elsewhere.contains(&ordinal) {
            continue;
        }
        let key = clean_field_key(field.name());
        let Some(stem) = numbered_stem(&key) else { continue };
        if let Some(at) = families.iter().position(|(known, _)| known == stem) {
            families[at].1.targets.push((ordinal, key));
        }
    }
    families
        .into_iter()
        .map(|(_, family)| family)
        .filter(|family| {
            // A source field paired outside the stem's target fields keeps
            // its own conversion.
            let ours = |own: &Option<usize>| own.is_none_or(|own| family.targets.iter().any(|(target, _)| *target == own));
            !family.sources.is_empty()
                && !family.targets.is_empty()
                && family.sources.iter().all(|member| ours(&member.own))
                && family.sources.len() + family.targets.len() > 2
        })
        .collect()
}

/// Convert a numbered flags family together. Each set source bit goes to the
/// target bit of the same name, looked for in this order: an exact name in
/// its own field, an exact name in any field of the family, then a loose name
/// or a rename the catalog knows in its own field (as a lone flags field
/// would look), then a loose name in any field. So a bit the target keeps in
/// the next field along still comes across.
/// Returns how many target fields the plan left unpaired it wrote bits into.
pub(super) fn convert_flag_family(
    source: TagStruct<'_>,
    target: &mut TagStructMut<'_>,
    family: &FlagFamily,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> usize {
    // Every target bit of the family: its field, bit, name and the name's
    // stored key (computed once here, not once per source bit compared).
    let mut options: Vec<(usize, u32, String, String)> = Vec::new();
    let mut raw: Vec<(usize, u64, String)> = Vec::new();
    {
        // One walk of the struct's fields, not one `nth` per member.
        let target_view = target.as_ref();
        let target_fields: Vec<_> = target_view.fields().collect();
        for (ordinal, key) in &family.targets {
            let Some(field) = target_fields.get(*ordinal) else {
                continue;
            };
            if let Some(TagOptions::Flags(found)) = field.options() {
                options.extend(found.iter().map(|option| {
                    let stored = option_key(option.name, NameTier::Stored).into_owned();
                    (*ordinal, option.bit, option.name.to_owned(), stored)
                }));
            }
            raw.push((*ordinal, 0, join_path(path, key)));
        }
    }
    let source_fields: Vec<_> = source.fields().collect();
    for member in &family.sources {
        let Some(field) = source_fields.get(member.source) else {
            continue;
        };
        let field_path = join_path(path, &member.key);
        let (value, names) = match field.value() {
            Some(TagFieldData::ByteFlags { value, names }) => (value as u64, names),
            Some(TagFieldData::WordFlags { value, names }) => (value as u64, names),
            Some(TagFieldData::LongFlags { value, names }) => (u64::from(value), names),
            _ => continue,
        };
        record_unnamed_flag_bits(value, &names, &field_path, context);
        if names.is_empty() {
            continue;
        }
        for (_, source_name) in names {
            // `names_match` at `Stored`, on the keys computed once.
            let source_stored = option_key(&source_name, NameTier::Stored);
            let exact = |stored: &str| stored == source_stored;
            let own = |target: usize| member.own == Some(target);
            let found = options
                .iter()
                .find(|(target, _, _, stored)| own(*target) && exact(stored))
                .or_else(|| options.iter().find(|(_, _, _, stored)| exact(stored)))
                .map(|found| (found, false))
                // A reviewed catalog rule before the loose match, for the
                // reason `enum_option_index` gives.
                .or_else(|| {
                    options
                        .iter()
                        .filter(|(target, _, _, _)| own(*target))
                        .find(|(_, _, name, _)| {
                            context.mapping_catalog.option_names_match(
                                context.group_name,
                                &field_path,
                                context.source_game.as_str(),
                                context.target_game.as_str(),
                                &source_name,
                                name,
                            )
                        })
                        .map(|found| (found, true))
                })
                .or_else(|| {
                    options
                        .iter()
                        .filter(|(target, _, _, _)| own(*target))
                        .find(|(_, _, name, _)| option_names_match(name, &source_name))
                        .map(|found| (found, false))
                })
                .or_else(|| {
                    options
                        .iter()
                        .find(|(_, _, name, _)| option_names_match(name, &source_name))
                        .map(|found| (found, false))
                });
            let Some(((target, bit, _, _), mapped_by_catalog)) = found else {
                record_unsupported(
                    context,
                    field_path.clone(),
                    format!("Target flags have no {source_name:?} bit"),
                );
                continue;
            };
            if mapped_by_catalog {
                context.report.tally(Tally::MappedAlias);
            }
            let Some(mask) = flag_mask(*bit) else {
                record_unsupported(
                    context,
                    field_path.clone(),
                    format!("Target flags bit {bit} for {source_name:?} is past 64 bits"),
                );
                continue;
            };
            if let Some(slot) = raw.iter_mut().find(|(known, _, _)| known == target) {
                slot.1 |= mask;
            }
        }
    }
    let mut unpaired_filled = 0;
    for (ordinal, bits, field_path) in raw {
        // A target field no source field was paired with, and that took no
        // bits, stays at its default.
        let unpaired = !family.sources.iter().any(|member| member.own == Some(ordinal));
        if bits == 0 && unpaired {
            continue;
        }
        let Some(mut field) = target.field_at_mut(ordinal) else {
            continue;
        };
        let Some(value) = flags_value(field.as_ref().field_type(), bits, &field_path, context) else {
            continue;
        };
        if set_converted(&mut field, value, &field_path, false, context) && unpaired {
            unpaired_filled += 1;
        }
    }
    unpaired_filled
}

/// Byte width of an integer field type, or `None` if it is not one.
pub(super) fn integer_width(field_type: TagFieldType) -> Option<u32> {
    Some(match field_type {
        TagFieldType::CharInteger | TagFieldType::ByteInteger => 1,
        TagFieldType::ShortInteger | TagFieldType::WordInteger => 2,
        TagFieldType::LongInteger | TagFieldType::DwordInteger => 4,
        TagFieldType::Int64Integer | TagFieldType::QwordInteger => 8,
        _ => return None,
    })
}

pub(super) fn is_signed_integer(field_type: TagFieldType) -> bool {
    matches!(
        field_type,
        TagFieldType::CharInteger
            | TagFieldType::ShortInteger
            | TagFieldType::LongInteger
            | TagFieldType::Int64Integer
    )
}

/// Reinterpret `value` between two same-width integer types of different
/// signedness, leaving every other pair alone.
///
/// The two declare the same bytes; only how an editor prints them differs. A
/// signed -1 and an unsigned 255 in a one-byte field are the same 0xFF, and the
/// engine reads the byte. Passing the mathematical value through a range check
/// instead would reject the most common sentinel in the format.
///
/// Widening and narrowing are deliberately untouched: those really can lose a
/// value, and the range check is what catches it.
pub(super) fn reinterpret_same_width_integer(
    source_type: TagFieldType,
    target_type: TagFieldType,
    value: i128,
) -> i128 {
    let (Some(source_width), Some(target_width)) =
        (integer_width(source_type), integer_width(target_type))
    else {
        return value;
    };
    if source_width != target_width || is_signed_integer(source_type) == is_signed_integer(target_type)
    {
        return value;
    }
    let bits = source_width * 8;
    let mask = if bits >= 128 { u128::MAX } else { (1u128 << bits) - 1 };
    let stored = value as u128 & mask;
    if is_signed_integer(target_type) {
        // Unsigned to signed: sign-extend from the top bit of the stored width.
        let shift = 128 - bits;
        ((stored << shift) as i128) >> shift
    } else {
        // Signed to unsigned: the masked bits are already the value.
        stored as i128
    }
}

pub(super) fn convert_integer(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let Some(value) = source.value().and_then(|v| v.integer()) else {
        return;
    };
    let target_type = target.as_ref().field_type();
    // Two integers of the same width under different signedness are the same
    // bytes, so carry the bits rather than the mathematical value. Halo Reach
    // declares an animation graph's IK `chain index` as `char_integer` and
    // Campaign Evolved as `byte_integer`; both write 0xFF for "none", but a
    // range check sees -1 arriving at a u8 and calls it a loss. It reported
    // 2,124 of them on one character graph, none of them real.
    let value = reinterpret_same_width_integer(source.field_type(), target_type, value);
    let Some(converted) = integer_field_value(target_type, value) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Value {value} does not fit target {target_type:?}"),
        );
        return;
    };
    set_converted(
        &mut target,
        converted,
        path,
        source.field_type() == target_type,
        context,
    );
}

/// Write a converted value and count it; `false` (with the failure recorded)
/// when the target refused it.
pub(super) fn set_converted(
    target: &mut TagFieldMut<'_>,
    value: TagFieldData,
    path: &str,
    exact: bool,
    context: &mut ConversionContext<'_>,
) -> bool {
    if let Err(error) = target.set(value) {
        record_unsupported(
            context,
            path.to_owned(),
            format!("Could not assign target value: {error:?}"),
        );
        return false;
    }
    if exact {
        context.report.tally(Tally::CopiedExact);
    } else {
        context.report.tally(Tally::ConvertedSemantic);
    }
    true
}

pub(super) fn record_unsupported(context: &mut ConversionContext<'_>, path: String, message: String) {
    context.report.issues.push(ConversionIssue {
        kind: ConversionIssueKind::Unsupported,
        path,
        message,
    });
}

pub(super) fn join_path(parent: &str, child: &str) -> String {
    if parent.is_empty() {
        child.to_owned()
    } else {
        format!("{parent}/{child}")
    }
}

pub(super) fn field_has_meaningful_value(field: TagField<'_>) -> bool {
    match field.field_type() {
        TagFieldType::Struct => field.as_struct().is_some_and(struct_has_meaningful_value),
        TagFieldType::Array => field
            .as_array()
            .is_some_and(|array| array.iter().any(struct_has_meaningful_value)),
        TagFieldType::Block => field.as_block().is_some_and(|block| !block.is_empty()),
        TagFieldType::PageableResource => field
            .as_resource()
            .is_some_and(|resource| !matches!(resource.kind(), TagResourceKind::Null)),
        _ => field.value().is_some_and(value_is_meaningful),
    }
}

pub(super) fn struct_has_meaningful_value(value: TagStruct<'_>) -> bool {
    value.fields().any(field_has_meaningful_value)
}

pub(super) fn value_is_meaningful(value: TagFieldData) -> bool {
    match value {
        TagFieldData::String(value) | TagFieldData::LongString(value) => !value.is_empty(),
        TagFieldData::StringId(value) | TagFieldData::OldStringId(value) => {
            !value.string.is_empty()
        }
        // A reference with no path names no tag, whatever group it carries: a
        // classic reader builds `Some((group, ""))` for every null (CE's group
        // is -1), and an MCC null may keep its field's group.
        TagFieldData::TagReference(value) => {
            value.group_tag_and_name.is_some_and(|(_, path)| !path.is_empty())
        }
        TagFieldData::Data(value) | TagFieldData::Custom(value) => {
            value.iter().any(|byte| *byte != 0)
        }
        TagFieldData::CharInteger(value) => value != 0,
        TagFieldData::ShortInteger(value) => value != 0,
        TagFieldData::LongInteger(value) => value != 0,
        TagFieldData::Int64Integer(value) => value != 0,
        TagFieldData::ByteInteger(value) => value != 0,
        TagFieldData::WordInteger(value) => value != 0,
        TagFieldData::DwordInteger(value) | TagFieldData::Tag(value) => value != 0,
        TagFieldData::QwordInteger(value) => value != 0,
        TagFieldData::CharEnum { value, .. } => value != 0,
        TagFieldData::ShortEnum { value, .. } => value != 0,
        TagFieldData::LongEnum { value, .. } => value != 0,
        TagFieldData::ByteFlags { value, .. } | TagFieldData::ByteBlockFlags(value) => value != 0,
        TagFieldData::WordFlags { value, .. } | TagFieldData::WordBlockFlags(value) => value != 0,
        TagFieldData::LongFlags { value, .. } | TagFieldData::LongBlockFlags(value) => value != 0,
        // An index's unset value is NONE, which is what a new element holds;
        // 0 names the target's first element, so it is as authored as any.
        TagFieldData::CharBlockIndex(value) | TagFieldData::CustomCharBlockIndex(value) => {
            value != -1
        }
        TagFieldData::ShortBlockIndex(value) | TagFieldData::CustomShortBlockIndex(value) => {
            value != -1
        }
        TagFieldData::LongBlockIndex(value) | TagFieldData::CustomLongBlockIndex(value) => {
            value != -1
        }
        TagFieldData::Angle(value)
        | TagFieldData::Real(value)
        | TagFieldData::RealSlider(value)
        | TagFieldData::RealFraction(value) => value != 0.0,
        TagFieldData::Point2d(value) => value != Default::default(),
        TagFieldData::Rectangle2d(value) => value != Default::default(),
        TagFieldData::RealPoint2d(value) => value != Default::default(),
        TagFieldData::RealPoint3d(value) => value != Default::default(),
        TagFieldData::RealVector2d(value) => value != Default::default(),
        TagFieldData::RealVector3d(value) => value != Default::default(),
        TagFieldData::RealQuaternion(value) => value != Default::default(),
        TagFieldData::RealEulerAngles2d(value) => value != Default::default(),
        TagFieldData::RealEulerAngles3d(value) => value != Default::default(),
        TagFieldData::RealPlane2d(value) => value != Default::default(),
        TagFieldData::RealPlane3d(value) => value != Default::default(),
        TagFieldData::RgbColor(value) => value != Default::default(),
        TagFieldData::ArgbColor(value) => value != Default::default(),
        TagFieldData::RealRgbColor(value) => value != Default::default(),
        TagFieldData::RealArgbColor(value) => value != Default::default(),
        TagFieldData::RealHsvColor(value) => value != Default::default(),
        TagFieldData::RealAhsvColor(value) => value != Default::default(),
        TagFieldData::ShortIntegerBounds(value) => value != Default::default(),
        TagFieldData::AngleBounds(value) => value != Default::default(),
        TagFieldData::RealBounds(value) => value != Default::default(),
        TagFieldData::FractionBounds(value) => value != Default::default(),
        TagFieldData::ApiInterop(value) => value.raw.iter().any(|byte| *byte != 0),
    }
}

pub(super) fn is_integer_type(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::CharInteger
            | TagFieldType::ShortInteger
            | TagFieldType::LongInteger
            | TagFieldType::Int64Integer
            | TagFieldType::ByteInteger
            | TagFieldType::WordInteger
            | TagFieldType::DwordInteger
            | TagFieldType::QwordInteger
            | TagFieldType::CharBlockIndex
            | TagFieldType::CustomCharBlockIndex
            | TagFieldType::ShortBlockIndex
            | TagFieldType::CustomShortBlockIndex
            | TagFieldType::LongBlockIndex
            | TagFieldType::CustomLongBlockIndex
    )
}

pub fn is_real_scalar(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::Angle
            | TagFieldType::Real
            | TagFieldType::RealSlider
            | TagFieldType::RealFraction
    )
}

/// What must happen to a real scalar's *number* when it crosses an
/// `angle`/`real` boundary.
///
/// An `angle` field stores radians and is authored in degrees — that contract is
/// pinned by `angle_fields_are_edited_in_degrees_and_stored_in_radians`, which
/// exists because Baboon once wrote 0.15 radians where Guerilla read 8.59437
/// degrees. A plain `real` stores whatever its name says. So the same quantity
/// can be typed `angle` in one game and `real` in the next, and copying the bits
/// across is wrong by 180/pi.
///
/// Five fields do exactly this across the shipped definitions: `unit`'s three
/// `grenade angle …:degrees` (ODST `angle` -> Reach/H4/H2A/CE `real`), and
/// `vehicle`'s `fixed gun pitch`/`fixed gun yaw` (H1/H2/H3/ODST `real` ->
/// Reach+ `angle`).
/// Only a matching `:units` annotation on both sides justifies rescaling. Where
/// the schemas say nothing, the bits move — which is what the shipped tags show
/// is right: `vehicle`'s `fixed gun pitch` is `real` 0.25 in H3EK/H3ODSTEK and
/// `angle` 0.24993114 in HREK/H4EK. That is the same number, not one 180/pi from
/// the other, so the type changed and the stored quantity did not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RealUnitChange {
    /// Both sides agree, or nothing proves otherwise: move the bits.
    Copy,
    /// Source stores radians, target stores degrees.
    RadiansToDegrees,
    /// Source stores degrees, target stores radians.
    DegreesToRadians,
}

/// The `:units` annotation a field name carries, if any — the `secs` in
/// `strike delay bounds:secs`. Cut the `#help` tail first so a colon inside the
/// help text cannot be mistaken for a unit.
pub(super) fn field_unit_annotation(name: &str) -> Option<String> {
    let name = name.split('#').next().unwrap_or(name);
    // The read-only and hidden markers may trail the unit (`mass:kg*!`); they
    // are not part of it, and two sides differing only in markers must not
    // read as a unit change.
    let unit = name.split_once(':')?.1.trim_end_matches(['*', '!', '^']).trim();
    (!unit.is_empty()).then(|| unit.to_ascii_lowercase())
}

/// `source_unit`/`target_unit` come from each side's *schema*, via
/// [`SchemaFieldAliases::unit_of`] — a tag's layout has already discarded them.
pub(super) fn real_scalar_unit_change(
    source_type: TagFieldType,
    source_unit: Option<&str>,
    target_type: TagFieldType,
    target_unit: Option<&str>,
) -> RealUnitChange {
    let source_angle = source_type == TagFieldType::Angle;
    let target_angle = target_type == TagFieldType::Angle;
    if source_angle == target_angle {
        return RealUnitChange::Copy;
    }
    // Only the annotation proves the authored quantity is the same on both
    // sides. `grenade angle:degrees` says `degrees` in every game that declares
    // it, so only the storage differs and the factor is provable. An
    // unannotated pair like `fixed gun pitch` says nothing, and guessing there
    // would be the same silent corruption in the other direction.
    if source_unit.is_none() || source_unit != target_unit {
        return RealUnitChange::Copy;
    }
    if source_angle {
        RealUnitChange::RadiansToDegrees
    } else {
        RealUnitChange::DegreesToRadians
    }
}

pub fn is_enum_type(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::CharEnum | TagFieldType::ShortEnum | TagFieldType::LongEnum
    )
}

pub fn is_flags_type(value: TagFieldType) -> bool {
    matches!(
        value,
        TagFieldType::ByteFlags | TagFieldType::WordFlags | TagFieldType::LongFlags
    )
}

pub(super) fn is_string_type(value: TagFieldType) -> bool {
    matches!(value, TagFieldType::String | TagFieldType::LongString)
}

pub(super) fn integer_field_value(field_type: TagFieldType, value: i128) -> Option<TagFieldData> {
    Some(match field_type {
        TagFieldType::CharInteger => TagFieldData::CharInteger(i8::try_from(value).ok()?),
        TagFieldType::ShortInteger => TagFieldData::ShortInteger(i16::try_from(value).ok()?),
        TagFieldType::LongInteger => TagFieldData::LongInteger(i32::try_from(value).ok()?),
        TagFieldType::Int64Integer => TagFieldData::Int64Integer(i64::try_from(value).ok()?),
        TagFieldType::ByteInteger => TagFieldData::ByteInteger(u8::try_from(value).ok()?),
        TagFieldType::WordInteger => TagFieldData::WordInteger(u16::try_from(value).ok()?),
        TagFieldType::DwordInteger => TagFieldData::DwordInteger(u32::try_from(value).ok()?),
        TagFieldType::QwordInteger => TagFieldData::QwordInteger(u64::try_from(value).ok()?),
        TagFieldType::CharBlockIndex => TagFieldData::CharBlockIndex(i8::try_from(value).ok()?),
        TagFieldType::CustomCharBlockIndex => {
            TagFieldData::CustomCharBlockIndex(i8::try_from(value).ok()?)
        }
        TagFieldType::ShortBlockIndex => TagFieldData::ShortBlockIndex(i16::try_from(value).ok()?),
        TagFieldType::CustomShortBlockIndex => {
            TagFieldData::CustomShortBlockIndex(i16::try_from(value).ok()?)
        }
        TagFieldType::LongBlockIndex => TagFieldData::LongBlockIndex(i32::try_from(value).ok()?),
        TagFieldType::CustomLongBlockIndex => {
            TagFieldData::CustomLongBlockIndex(i32::try_from(value).ok()?)
        }
        _ => return None,
    })
}

pub(super) fn real_value(value: &TagFieldData) -> Option<f32> {
    match *value {
        TagFieldData::Angle(value)
        | TagFieldData::Real(value)
        | TagFieldData::RealSlider(value)
        | TagFieldData::RealFraction(value) => Some(value),
        _ => None,
    }
}

pub fn real_field_value(field_type: TagFieldType, value: f32) -> TagFieldData {
    match field_type {
        TagFieldType::Angle => TagFieldData::Angle(value),
        TagFieldType::RealSlider => TagFieldData::RealSlider(value),
        TagFieldType::RealFraction => TagFieldData::RealFraction(value),
        _ => TagFieldData::Real(value),
    }
}
