//! Field conversion: one source field into one target field, references and function curves included, and the record of values left unmatched.

use super::*;

pub(super) fn is_reportable_target_default(field_type: TagFieldType) -> bool {
    !matches!(
        field_type,
        TagFieldType::Terminator
            | TagFieldType::Explanation
            | TagFieldType::Pad
            | TagFieldType::UselessPad
            | TagFieldType::Skip
            | TagFieldType::Custom
            | TagFieldType::ApiInterop
            | TagFieldType::PageableResource
    )
}

pub(super) fn record_unmatched_field_values(
    field: TagField<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    if structure_geometry::owns_unmatched_field(context, path) || !field_has_meaningful_value(field) {
        return;
    }
    // A built or classic layout has its `!` markers stripped from the names,
    // so the schema's own table is asked as well; the name test still covers
    // a kit-authored layout that kept them.
    let key = clean_field_key(field.name());
    let engine_managed = field.name().contains('!')
        || key.starts_with("runtime ")
        || context
            .source_field_aliases
            .is_engine_managed(&struct_definition_key(field.parent_definition()), &key);
    if engine_managed {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: path.to_owned(),
            message: "Engine-managed source value was reset for the target engine".to_owned(),
        });
        return;
    }
    match field.field_type() {
        TagFieldType::Struct => {
            if let Some(structure) = field.as_struct() {
                for child in structure.fields() {
                    let key = clean_field_key(child.name());
                    let child_path = join_path(
                        path,
                        if key.is_empty() {
                            child.type_name()
                        } else {
                            &key
                        },
                    );
                    record_unmatched_field_values(child, &child_path, context);
                }
            }
        }
        TagFieldType::Block => {
            if let Some(block) = field.as_block() {
                for (index, element) in block.iter().enumerate() {
                    for child in element.fields() {
                        let key = clean_field_key(child.name());
                        let child_path = join_path(
                            &format!("{path}[{index}]"),
                            if key.is_empty() {
                                child.type_name()
                            } else {
                                &key
                            },
                        );
                        record_unmatched_field_values(child, &child_path, context);
                    }
                }
            }
        }
        TagFieldType::Array => {
            if let Some(array) = field.as_array() {
                for (index, element) in array.iter().enumerate() {
                    for child in element.fields() {
                        let key = clean_field_key(child.name());
                        let child_path = join_path(
                            &format!("{path}[{index}]"),
                            if key.is_empty() {
                                child.type_name()
                            } else {
                                &key
                            },
                        );
                        record_unmatched_field_values(child, &child_path, context);
                    }
                }
            }
        }
        _ => {
            // A non-null resource with nowhere to go is left behind as surely as
            // one whose copy failed, and the safety check reads only this list.
            if field.field_type() == TagFieldType::PageableResource {
                context.resources_left_behind.push(path.to_owned());
            }
            // The same for a non-empty `data` blob, which the payload check
            // reads, unless the source marks it editor-owned (`*`), as the
            // matched-field path forgives it, or it is the curve the engine
            // seeds every new function with, which no author wrote.
            if field.field_type() == TagFieldType::Data
                && !is_seeded_function_curve(field)
                && !context
                    .source_field_aliases
                    .is_editor_owned(&struct_definition_key(field.parent_definition()), &key)
            {
                context.payloads_left_behind.push(path.to_owned());
            }
            record_unsupported(
                context,
                path.to_owned(),
                format!("No compatible target field for {}", field.type_name()),
            );
        }
    }
}

/// Whether `field` is a function curve still holding what a new tag is created
/// with: [`crate::default_function_definition_bytes`], the identity curve the
/// engine's own `ensure_valid` sequence leaves. A fresh Halo 3 `light` carries
/// three of them. Nothing authored is in one, so the target losing it loses
/// nothing; the target's own field, where it has one, starts from the same seed.
/// Either byte order, since a big-endian source is swapped only after the walk.
pub(super) fn is_seeded_function_curve(field: TagField<'_>) -> bool {
    use crate::io::Endian;
    field.is_function_data()
        && field.as_data().is_some_and(|bytes| {
            [Endian::Le, Endian::Be]
                .into_iter()
                .any(|endian| bytes == crate::default_function_definition_bytes(endian))
        })
}

pub(super) fn field_names_match(left: &str, right: &str) -> bool {
    let left_key = clean_field_key(left);
    let right_key = clean_field_key(right);
    if left_key == right_key {
        return true;
    }
    if left_key.is_empty() || right_key.is_empty() {
        return false;
    }
    // `|ABCDCC` and similar suffixes are editor presentation/order metadata,
    // not alternate field names. Including them made unrelated blocks with
    // the same suffix appear compatible.
    fn aliases(name: &str) -> &str {
        name.split(['#', ':', '|']).next().unwrap_or(name)
    }
    names_match(aliases(left), aliases(right), NameTier::Alias)
}

pub(super) fn compatible_field_shapes(source: TagFieldType, target: TagFieldType) -> bool {
    source == target
        || (is_integer_type(source) && is_integer_type(target))
        || (is_real_scalar(source) && is_real_scalar(target))
        || (is_enum_type(source) && is_enum_type(target))
        || (is_flags_type(source) && is_flags_type(target))
        || (is_string_type(source) && is_string_type(target))
        || (source.is_string_id() && target.is_string_id())
}

/// Whether a `mapping_function` curve is being matched across its two spellings.
///
/// Halo 2 and earlier hold the serialized curve in `block 'data' byte_block`;
/// Halo 3 onward hold it in `data 'data' function_definition_data`. The field name
/// is `data` on both sides, so the pair is unambiguous — but the *shapes* are a
/// block and a blob, which every ordinary shape rule rejects. Without this the
/// matcher never proposes the pair and [`convert_function_mapping`] never gets a
/// chance to look at it.
///
/// Deliberately permissive about what the block contains: this only decides
/// whether the pair is worth *offering*. `convert_function_mapping` still checks
/// that the target really is function data, that the block really is one byte
/// wide, and that the bytes parse as a function before writing anything.
pub(super) fn compatible_function_curve_field(
    source_key: &str,
    target_key: &str,
    source: TagFieldType,
    target: TagFieldType,
) -> bool {
    source_key == "data"
        && target_key == "data"
        && matches!(
            (source, target),
            (TagFieldType::Block, TagFieldType::Data) | (TagFieldType::Data, TagFieldType::Block)
        )
}

pub(super) fn compatible_semantic_field(
    group: &str,
    field: &str,
    source: TagFieldType,
    target: TagFieldType,
) -> bool {
    group.eq_ignore_ascii_case("lens_flare")
        && clean_field_key(field) == "occlusion inner radius scale"
        && ((is_enum_type(source) && target == TagFieldType::Real)
            || (source == TagFieldType::Real && is_enum_type(target)))
}

pub(super) fn convert_lens_flare_occlusion_scale(
    source: TagField<'_>,
    target: &mut TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    if !context.group_name.eq_ignore_ascii_case("lens_flare")
        || clean_field_key(path.split('/').next_back().unwrap_or(path))
            != "occlusion inner radius scale"
    {
        return false;
    }

    const SCALES: [(&str, f32); 7] = [
        ("none", 0.0),
        ("1/2", 0.5),
        ("1/4", 0.25),
        ("1/8", 0.125),
        ("1/16", 0.0625),
        ("1/32", 0.03125),
        ("1/64", 0.015625),
    ];
    if is_enum_type(source.field_type()) && target.as_ref().field_type() == TagFieldType::Real {
        let name = match source.value() {
            Some(TagFieldData::CharEnum { name, .. })
            | Some(TagFieldData::ShortEnum { name, .. })
            | Some(TagFieldData::LongEnum { name, .. }) => name,
            _ => None,
        };
        let Some((_, scale)) = name.as_deref().and_then(|name| {
            SCALES
                .iter()
                .find(|(candidate, _)| option_names_match(candidate, name))
        }) else {
            if field_has_meaningful_value(source) {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Unresolved lens-flare occlusion scale enum".to_owned(),
                );
            }
            return true;
        };
        set_converted(target, TagFieldData::Real(*scale), path, false, context);
        return true;
    }

    if source.field_type() == TagFieldType::Real && is_enum_type(target.as_ref().field_type()) {
        let Some(TagFieldData::Real(scale)) = source.value() else {
            return true;
        };
        let Some((name, _)) = SCALES
            .iter()
            .find(|(_, candidate)| (scale - *candidate).abs() <= f32::EPSILON)
        else {
            if scale != 0.0 {
                record_unsupported(
                    context,
                    path.to_owned(),
                    format!("Legacy lens-flare schema cannot represent occlusion scale {scale}"),
                );
            }
            return true;
        };
        // The option is found by name in the target's own list: the position
        // in the table above is only this function's ordering, not the
        // schema's.
        let Some(TagOptions::Enum { names, .. }) = target.as_ref().options() else {
            return true;
        };
        let Some((index, _)) = enum_option_index(&names, name, |_| false) else {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target enum has no {name:?} occlusion scale option"),
            );
            return true;
        };
        let target_name = names.get(index).map(|option| (*option).to_owned());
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
            _ => return false,
        };
        set_converted(target, value, path, false, context);
        return true;
    }
    false
}

pub(super) fn convert_field(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    same_struct_guid: bool,
    context: &mut ConversionContext<'_>,
) {
    let source_type = source.field_type();
    let target_type = target.as_ref().field_type();
    if convert_lens_flare_occlusion_scale(source, &mut target, path, context) {
        return;
    }
    if convert_function_mapping(source, &mut target, path, context) {
        return;
    }
    match source_type {
        TagFieldType::Struct => {
            let (Some(source_struct), Some(target_struct)) =
                (source.as_struct(), target.as_struct_mut())
            else {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Missing nested struct data".to_owned(),
                );
                return;
            };
            convert_struct(source_struct, target_struct, path, false, context);
        }
        TagFieldType::Block => {
            let (Some(source_block), Some(mut target_block)) =
                (source.as_block(), target.as_block_mut())
            else {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Missing tag block data".to_owned(),
                );
                return;
            };
            target_block.clear();
            let maximum = target_block.definition().max_count() as usize;
            let count = source_block.len().min(maximum);
            for index in 0..count {
                let target_index = target_block.add_element();
                if let (Some(source_element), Some(target_element)) = (
                    source_block.element(index),
                    target_block.element_mut(target_index),
                ) {
                    convert_struct(
                        source_element,
                        target_element,
                        &format!("{path}[{index}]"),
                        false,
                        context,
                    );
                }
            }
            if source_block.len() > count {
                let omitted = source_block.len() - count;
                context.report.record_truncated(
                    path.to_owned(),
                    format!("Target block limit omitted {omitted} element(s)"),
                    omitted,
                );
            }
        }
        TagFieldType::Array => {
            let (Some(source_array), Some(mut target_array)) =
                (source.as_array(), target.as_array_mut())
            else {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "Missing fixed-array data".to_owned(),
                );
                return;
            };
            let count = source_array.len().min(target_array.len());
            for index in 0..count {
                if let (Some(source_element), Some(target_element)) =
                    (source_array.element(index), target_array.element_mut(index))
                {
                    convert_struct(
                        source_element,
                        target_element,
                        &format!("{path}[{index}]"),
                        false,
                        context,
                    );
                }
            }
            if source_array.len() > count {
                let omitted = source_array.len() - count;
                context.report.record_truncated(
                    path.to_owned(),
                    format!("Target array omitted {omitted} element(s)"),
                    omitted,
                );
            }
        }
        TagFieldType::PageableResource => {
            transfer_resource(source, &mut target, path, context);
        }
        TagFieldType::ApiInterop => {
            if field_has_meaningful_value(source) {
                record_unsupported(
                    context,
                    path.to_owned(),
                    "API interop runtime data is not transferred".to_owned(),
                );
            }
        }
        TagFieldType::TagReference => convert_reference(source, target, path, context),
        TagFieldType::CharEnum | TagFieldType::ShortEnum | TagFieldType::LongEnum => {
            convert_enum(source, target, path, context)
        }
        TagFieldType::ByteFlags | TagFieldType::WordFlags | TagFieldType::LongFlags => {
            convert_flags(source, target, path, context)
        }
        TagFieldType::StringId | TagFieldType::OldStringId => {
            let Some(value) = source.value() else { return };
            let string = match value {
                TagFieldData::StringId(value) | TagFieldData::OldStringId(value) => value.string,
                _ => return,
            };
            let value = if target_type == TagFieldType::StringId {
                TagFieldData::StringId(StringIdData { string })
            } else {
                TagFieldData::OldStringId(StringIdData { string })
            };
            set_converted(
                &mut target,
                value,
                path,
                source_type == target_type,
                context,
            );
        }
        TagFieldType::String | TagFieldType::LongString => {
            let Some(value) = source.value() else { return };
            let string = match value {
                TagFieldData::String(value) | TagFieldData::LongString(value) => value,
                _ => return,
            };
            let limit = if target_type == TagFieldType::String {
                31
            } else {
                255
            };
            if string.len() > limit {
                record_unsupported(
                    context,
                    path.to_owned(),
                    format!(
                        "String is {} bytes but target limit is {limit}",
                        string.len()
                    ),
                );
                return;
            }
            let value = if target_type == TagFieldType::String {
                TagFieldData::String(string)
            } else {
                TagFieldData::LongString(string)
            };
            set_converted(
                &mut target,
                value,
                path,
                source_type == target_type,
                context,
            );
        }
        TagFieldType::Data | TagFieldType::Custom => {
            // A third identity key, for the blob that *is* the tag.
            //
            // The struct GUID and wire congruence both describe the enclosing
            // struct, and neither holds for a Halo 1 bitmap against a Halo 2 one:
            // Halo 1 groups its root into `processing`/`color plate` sub-structs
            // where Halo 2 flattens them, so the roots differ in size and field
            // count. But the schema's own name for what a blob holds is exactly
            // the claim needed here: these two fields hold the same kind of
            // payload. Where the two games name it the same that is enough; where
            // they differ (Halo 1's `processed_pixel_data_data` is Halo 2's
            // `bitmap_pixel_data`) a reviewed `payload_aliases` entry says so.
            //
            // Measured before relying on it: Halo 1's per-bitmap `format_enum` and
            // Halo 2's `format_enum_2` agree entry-for-entry for indices 0..=16
            // (A8 through DXT5), and the enum is carried by *name*, so Halo 1's
            // `P8` at 17 lands on Halo 2's `p8` at 18 rather than on `p8-bump`.
            // The bytes therefore mean the same thing on both sides. Halo 1's
            // `BC7` has no Halo 2 option and is reported by the enum conversion.
            let same_payload_kind = source_type == target_type
                && source
                    .data_definition_name()
                    .zip(target.as_ref().data_definition_name())
                    .is_some_and(|(source_name, target_name)| {
                        source_name == target_name
                            || context.mapping_catalog.payload_alias_allows(
                                context.group_name,
                                context.source_game.as_str(),
                                context.target_game.as_str(),
                                source_name,
                                target_name,
                            )
                    });
            if (!same_struct_guid && !same_payload_kind) || source_type != target_type {
                if field_has_meaningful_value(source) {
                    record_unsupported(
                        context,
                        path.to_owned(),
                        "Opaque bytes require an identical struct GUID and field type".to_owned(),
                    );
                    // A `data` blob is usually not one field among many — it is
                    // what the tag *is*. A bitmap's `processed pixel data`, a
                    // sound's samples, a mesh's `vertices`. Leaving one behind
                    // produces a tag whose metadata promises bytes that are not
                    // there, which reads past the end and crashes the editing kit
                    // rather than merely failing to open. Record it so the write
                    // refuses.
                    //
                    // Unless the target marks the field `*`. That is the schema's
                    // own "the editor owns this, not the author" marker, and the
                    // one blob in the corpus that carries it — an animation
                    // graph's `last import results*`, the log `tool` writes and
                    // overwrites on the next import — is exactly the kind of
                    // bookkeeping a conversion has no business refusing over.
                    let editor_owned = context.target_field_aliases.is_editor_owned(
                        &struct_definition_key(target.as_ref().parent_definition()),
                        &clean_field_key(target.as_ref().name()),
                    ) || context.source_field_aliases.is_editor_owned(
                        &struct_definition_key(source.parent_definition()),
                        &clean_field_key(source.name()),
                    );
                    if source_type == TagFieldType::Data && !editor_owned {
                        context.payloads_left_behind.push(path.to_owned());
                    }
                }
                return;
            }
            if let Some(value) = source.value() {
                set_converted(&mut target, value, path, true, context);
            }
        }
        _ if is_integer_type(source_type) && is_integer_type(target_type) => {
            convert_integer(source, target, path, context)
        }
        _ if is_real_scalar(source_type) && is_real_scalar(target_type) => {
            let Some(value) = source.value().as_ref().and_then(real_value) else {
                return;
            };
            // A NaN or an infinity is not a number an author typed, and writing one
            // into the target is worse than keeping the template's default — the
            // destination game's own tools have to read it, and a non-finite float
            // is how a tag becomes one that will not open. Halo 2 stamps junk into
            // the unused `object` collision-damage slots, and a shipped H2
            // projectile carries a NaN `material responses[0]/angular noise` that
            // this converter copied straight through into Halo 3.
            //
            // Scoped to real scalars because that is what was measured; bounds and
            // vectors travel through the same-type copy below and are not guarded.
            if !value.is_finite() {
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Warning,
                    path: path.to_owned(),
                    message: format!(
                        "Source value is not a finite number ({value}), so the target \
                         keeps its default"
                    ),
                });
                return;
            }
            let target_key = clean_field_key(target.as_ref().name());
            let value = match real_scalar_unit_change(
                source_type,
                context.source_field_aliases.unit_of(&clean_field_key(source.name())),
                target_type,
                context.target_field_aliases.unit_of(&target_key),
            ) {
                RealUnitChange::Copy => value,
                RealUnitChange::RadiansToDegrees => value.to_degrees(),
                RealUnitChange::DegreesToRadians => value.to_radians(),
            };
            let converted = real_field_value(target_type, value);
            set_converted(
                &mut target,
                converted,
                path,
                source_type == target_type,
                context,
            );
        }
        _ if source_type == target_type => {
            if let Some(value) = source.value() {
                set_converted(&mut target, value, path, true, context);
            }
        }
        _ => {
            if field_has_meaningful_value(source) {
                record_unsupported(
                    context,
                    path.to_owned(),
                    format!("Cannot convert {source_type:?} to {target_type:?}"),
                );
            }
        }
    }
}

pub(super) fn convert_reference(
    source: TagField<'_>,
    mut target: TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) {
    let Some(TagFieldData::TagReference(reference)) = source.value() else {
        return;
    };
    let Some((source_group, name)) = reference.group_tag_and_name else {
        return;
    };
    // A null reference (no path) loses nothing when its group has no home: a
    // classic tag's nulls carry group -1, and a Halo 2 null keeps a group the
    // target may not have.
    let Some(group_name) = context.source_groups.by_tag.get(&source_group) else {
        if !name.is_empty() {
            record_unsupported(
                context,
                path.to_owned(),
                format!(
                    "Source reference group {} is unknown",
                    format_group_tag(source_group)
                ),
            );
        }
        return;
    };
    let Some((target_group, _)) = resolve_target_group(
        group_name,
        context.target_groups,
        context.mapping_catalog,
        context.source_game.as_str(),
        context.target_game.as_str(),
    ) else {
        if !name.is_empty() {
            record_unsupported(
                context,
                path.to_owned(),
                format!("Target profile has no {group_name} reference group"),
            );
        }
        return;
    };
    // The target field may not accept that class at all: a Halo 2 attachment
    // can point at a contrail, a Halo 3 one cannot. Written anyway, the tag
    // holds a reference its own tools reject, and the conversion counted it
    // clean. A group accepted through its parent (an `obje` field holding a
    // `bipd`) is still accepted.
    let struct_key = struct_definition_key(target.as_ref().parent_definition());
    let field_key = clean_field_key(target.as_ref().name());
    let target_aliases = context.target_field_aliases;
    if let Some(allowed) = target_aliases
        .allowed_reference_groups(&struct_key, &field_key)
        .filter(|allowed| !allowed.is_empty())
    {
        let lineage = group_lineage(
            context.definitions_root,
            context.target_game.as_str(),
            context.target_groups,
            target_group,
        );
        if !lineage.iter().any(|group| allowed.contains(group)) {
            let accepted =
                allowed.iter().map(|group| format_group_tag(*group)).collect::<Vec<_>>().join(", ");
            record_unsupported(
                context,
                path.to_owned(),
                format!(
                    "The {} reference to {name} was dropped: this field in {} accepts only {accepted}",
                    format_group_tag(target_group),
                    context.target_game.as_str()
                ),
            );
            return;
        }
    }
    set_converted(
        &mut target,
        TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((target_group, name)),
        }),
        path,
        source_group == target_group,
        context,
    );
}

/// The bytes of a `mapping_function` held as a block of one-byte elements.
///
/// Halo 2 and earlier spell a function curve out as `block 'data' byte_block`,
/// one element per byte; Halo 3 onward store the same serialized
/// `c_function_definition` in a single `data 'data' function_definition_data`
/// field. Same name, same content, different container — so an ordinary
/// field-shape match rejects the pair and the whole curve is lost. One real Halo 2
/// `effect` carries 1,180 bytes of curve this way, which is why an effect arrived
/// in Halo 3 with 544 of its numbers sitting at zero.
pub(super) fn function_bytes_from_block(block: TagBlock<'_>) -> Option<Vec<u8>> {
    // One byte per element, as the data side's check requires of a target
    // block: a wider integer block is not a byte stream, and taking each
    // value's low byte would truncate it before the parse check.
    if block.definition().struct_definition().size() != 1 {
        return None;
    }
    let mut bytes = Vec::with_capacity(block.len());
    for element in block.iter() {
        let mut fields = element.fields().filter(|field| field.value().is_some());
        let only = fields.next()?;
        if fields.next().is_some() {
            // More than one value per element means this is not a byte block.
            return None;
        }
        // The low byte: a signed `char` element holding -1 is the byte 0xFF,
        // and the width check above makes that lossless.
        bytes.push(u8::try_from(only.value()?.integer()? & 0xff).ok()?);
    }
    Some(bytes)
}

/// The byte offset at which Halo 3 inserted `compact_size` into the
/// `c_function_definition` header.
///
/// A Halo 3 header is 32 bytes: `function_type | flags | color_graph_type | pad`,
/// then 16 bytes of clamp range (or four packed colors), then
/// `exclusion_min`/`exclusion_max`, then a 4-byte `compact_size` giving the length
/// of the per-type compact block that follows. Halo 2 stores the same fields in
/// the same order but stops at 28 bytes — it has no `compact_size`, because the
/// enclosing byte block's own element count already gives the total length.
pub(super) const FUNCTION_COMPACT_SIZE_OFFSET: usize = 28;

/// Move a serialized `c_function_definition` between the Halo 2 and Halo 3 header
/// layouts.
///
/// Halo 3 gained a 4-byte `compact_size` at [`FUNCTION_COMPACT_SIZE_OFFSET`]; the
/// bytes on either side of it are unchanged. So promoting is "splice the length
/// in" and demoting is "cut it out" — no reinterpretation of any field.
///
/// This is what a real Halo 2 effect needs: all 30 of one effect's emitter curves
/// are 28-byte headers describing constant functions, and without the splice every
/// one is rejected as too short and the emitter loses its authored value.
/// Which header layout a curve is written in cannot be told from its length — a
/// 36-byte legacy curve (28-byte header plus 8 bytes of compact data) is the same
/// size as a 36-byte modern one. The *container* settles it: a block of bytes is
/// always the legacy spelling and a `data` blob always the modern one, because no
/// game uses both.
pub(super) fn retarget_function_bytes(
    bytes: &[u8],
    source_is_modern: bool,
    target_is_modern: bool,
) -> Option<Vec<u8>> {
    if source_is_modern == target_is_modern {
        return Some(bytes.to_vec());
    }
    if target_is_modern {
        if bytes.len() < FUNCTION_COMPACT_SIZE_OFFSET {
            return None;
        }
        let compact = bytes.len() - FUNCTION_COMPACT_SIZE_OFFSET;
        let mut out = Vec::with_capacity(bytes.len() + 4);
        out.extend_from_slice(&bytes[..FUNCTION_COMPACT_SIZE_OFFSET]);
        out.extend_from_slice(&u32::try_from(compact).ok()?.to_le_bytes());
        out.extend_from_slice(&bytes[FUNCTION_COMPACT_SIZE_OFFSET..]);
        Some(out)
    } else {
        if bytes.len() < FUNCTION_COMPACT_SIZE_OFFSET + 4 {
            return None;
        }
        let mut out = Vec::with_capacity(bytes.len() - 4);
        out.extend_from_slice(&bytes[..FUNCTION_COMPACT_SIZE_OFFSET]);
        out.extend_from_slice(&bytes[FUNCTION_COMPACT_SIZE_OFFSET + 4..]);
        Some(out)
    }
}

/// Whether a curve crossing between the two spellings decodes, asked of its
/// modern (data blob) side: `retargeted` when the target is the blob, the
/// `source` bytes when the target is the legacy byte block.
pub(super) fn function_curve_parses(source: &[u8], retargeted: &[u8], target_is_data: bool) -> bool {
    let modern = if target_is_data { retargeted } else { source };
    crate::TagFunction::parse(modern).is_ok()
}

/// Carry a function curve between the block-of-bytes and data-blob spellings.
///
/// Returns `true` when the pair was recognised and handled, so the caller stops.
/// The bytes are only moved when they parse as a `c_function_definition` on the
/// way out — [`TagFunction::parse`] is the engine's own decoder, so a format the
/// target generation could not read is reported rather than written. That check
/// is the whole safety argument for copying these bytes verbatim.
pub(super) fn convert_function_mapping(
    source: TagField<'_>,
    target: &mut TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    let source_type = source.field_type();
    let target_type = target.as_ref().field_type();
    let bytes = match (source_type, target_type) {
        (TagFieldType::Block, TagFieldType::Data) => {
            if !target.as_ref().is_function_data() {
                return false;
            }
            let Some(block) = source.as_block() else {
                return false;
            };
            match function_bytes_from_block(block) {
                Some(bytes) => bytes,
                None => return false,
            }
        }
        (TagFieldType::Data, TagFieldType::Block) => {
            if !source.is_function_data() {
                return false;
            }
            // Only claim the pair if the target really is a byte block. An empty
            // block cannot prove it, so require a definition of width one.
            let Some(target_block) = target.as_block_mut() else {
                return false;
            };
            if target_block.definition().struct_definition().size() != 1 {
                return false;
            }
            source.as_data().unwrap_or_default().to_vec()
        }
        _ => return false,
    };

    if bytes.is_empty() {
        // Nothing authored. Leaving the target's default alone is correct.
        return true;
    }
    // A data blob is the modern spelling and a byte block the legacy one, so the
    // target's own shape says which header layout it wants.
    let source_len = bytes.len();
    let source_bytes = bytes;
    let Some(bytes) = retarget_function_bytes(
        &source_bytes,
        source_type == TagFieldType::Data,
        target_type == TagFieldType::Data,
    ) else {
        record_unsupported(
            context,
            path.to_owned(),
            format!("{source_len} bytes is too short to be a function definition"),
        );
        return true;
    };
    // The engine's own decoder is the arbiter. A curve that will not parse is
    // reported rather than written, because a malformed function is worse for the
    // target game's tools than an unset one.
    //
    // It decodes the modern spelling, so it is handed whichever side of the
    // pair is the data blob: the bytes just built when the target is one, the
    // source's own when the target is a byte block. The demoted bytes have the
    // legacy header, which the blob decoder misreads -- a constant or identity
    // curve is 28 bytes there and was refused as too short.
    if !function_curve_parses(&source_bytes, &bytes, target_type == TagFieldType::Data) {
        record_unsupported(
            context,
            path.to_owned(),
            format!(
                "{source_len} bytes of function curve did not parse as a function \
                 definition, so they were not carried across"
            ),
        );
        return true;
    }

    if target_type == TagFieldType::Data {
        set_converted(target, TagFieldData::Data(bytes), path, false, context);
        return true;
    }

    let Some(mut block) = target.as_block_mut() else {
        return true;
    };
    block.clear();
    // Adding elements does not enforce the schema's cap, so a curve longer
    // than the legacy byte block may hold is refused here; cut short it would
    // be a malformed function.
    let maximum = block.definition().max_count() as usize;
    if bytes.len() > maximum {
        record_unsupported(
            context,
            path.to_owned(),
            format!(
                "{} bytes of function curve exceed the target block's limit of {maximum}, so \
                 they were not carried across",
                bytes.len()
            ),
        );
        return true;
    }
    for (index, byte) in bytes.iter().enumerate() {
        let element_index = block.add_element();
        // A byte that cannot be written leaves the curve corrupt, so it is a
        // failure and the block is cleared, never a skipped element left at 0
        // or a block left half filled.
        let written = match block.element_mut(element_index) {
            None => Err("Could not grow the target function block".to_owned()),
            Some(mut element) => match element.field_at_mut(0) {
                Some(mut field) => {
                    let field_type = field.as_ref().field_type();
                    if function_byte_value(field_type, *byte).is_none_or(|value| field.set(value).is_err()) {
                        Err(format!("Could not write function byte {index}"))
                    } else {
                        Ok(())
                    }
                }
                None => Err(format!("Could not write function byte {index}")),
            },
        };
        if let Err(message) = written {
            block.clear();
            record_unsupported(context, path.to_owned(), message);
            return true;
        }
    }
    context.report.tally(Tally::CopiedExact);
    true
}

/// One byte of a serialized function curve as the value of a byte-block
/// element of `field_type`: the same eight bits, whatever the element's
/// signedness. Halo 2's byte block is a *signed* `char_integer`, so a value
/// conversion (`i8::try_from(200)`) fails for every byte from 128 up -- the
/// float `1.0` alone is `00 00 80 3F` -- and those elements were left at 0.
pub(super) fn function_byte_value(field_type: TagFieldType, byte: u8) -> Option<TagFieldData> {
    Some(match field_type {
        TagFieldType::CharInteger => TagFieldData::CharInteger(byte as i8),
        TagFieldType::ByteInteger => TagFieldData::ByteInteger(byte),
        other => integer_field_value(other, i128::from(byte))?,
    })
}
