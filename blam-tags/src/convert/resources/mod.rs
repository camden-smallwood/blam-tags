//! Carrying a pageable `tag_resource` across a profile pair, plus the
//! 360-to-PC fix-up passes that run after the walk: bitmap pixels
//! (`bitmap`), animation streams (`carry`), compiled geometry and PRT data
//! (`geometry`), and the function-curve byte swap here.
//! It owns deciding whether a resource can cross and reporting when it cannot;
//! field matching and the conversion walk belong to the parent module.

use super::*;
use crate::monolithic::{ControlReadTally, FixupAddress, FixupTier};

mod bitmap;
pub(super) use bitmap::*;
mod carry;
pub(super) use carry::*;
mod geometry;
pub(super) use geometry::*;

/// Move `source`'s pageable resource onto `target`, returning whether anything
/// was carried.
///
/// A null resource is nothing to carry and is not a loss. A non-null one either
/// crosses whole or is recorded in [`ConversionContext::resources_left_behind`],
/// which is what makes the tag refuse to be written rather than land looking
/// converted and playing nothing.
///
/// The decision is the engine's: `copy_resource_from` proves the two resource
/// definitions describe the same shape before it moves a byte. Past the header
/// struct a resource payload is an opaque codec stream — for an animation graph
/// it is the compressed animation data itself — so there is no partial or
/// best-effort translation to attempt. It fits or it does not.
pub(super) fn transfer_resource(
    source: TagField<'_>,
    target: &mut TagFieldMut<'_>,
    path: &str,
    context: &mut ConversionContext<'_>,
) -> bool {
    let Some(resource) = source.as_resource() else {
        return false;
    };
    if matches!(resource.kind(), TagResourceKind::Null) {
        // Nothing to carry. Clear the destination so a template's own resource
        // cannot survive underneath a source that had none.
        let _ = target.clear_resource();
        return false;
    }

    match target.copy_resource_from(&resource) {
        Ok(()) => {
            context.report.tally(Tally::TransferredResource);
            true
        }
        Err(error) => {
            context.resources_left_behind.push(path.to_owned());
            record_unsupported(
                context,
                path.to_owned(),
                format!("The pageable resource could not be carried across: {error}"),
            );
            false
        }
    }
}

/// A walk path with every segment reduced to its clean key (element
/// subscripts and ordinals dropped), so a recorded path and a hand-written
/// one compare equal.
fn clean_path_key(path: &str) -> String {
    path.split('/').map(clean_field_key).collect::<Vec<_>>().join("/")
}

/// The primary region of a hydrated 360 resource's payload.
///
/// Hydration lays the payload out as `secondary ‖ primary` (the high-res
/// region first, for consumers that read a bitmap base level first), while a
/// primary-tier fixup offset counts from the start of the primary region. A
/// resource with a secondary region would otherwise have every primary-tier
/// read land `optional_location_size` bytes early.
fn xsync_primary(payload: &[u8], optional_location_size: u32) -> &[u8] {
    payload.get(optional_location_size as usize..).unwrap_or(&[])
}

/// Groups whose substance the PC build keeps outside the tag.
///
/// A `sound` is the case: MCC Reach's own sound tags carry
/// `sound data resource` null and name an FMOD bank instead, so the samples
/// were never in the tag to begin with. An Xbox 360 build put them there as an
/// XMA stream, and that stream is the one thing about the tag that genuinely
/// cannot move — but it also is not wanted, because the destination does not
/// read it.
struct ExternalPayload {
    group: &'static str,
    /// Whether the group also carries geometry that has to have arrived
    /// first. A BSP's meshes come across as author-format blocks like a
    /// render model's, and forgiving its resources before checking that would
    /// write a level with no geometry and no complaint.
    needs_geometry: bool,
    /// Which left-behind resources (by walk path) this covers.
    forgives: fn(&str) -> bool,
}

const PAYLOAD_LIVES_OUTSIDE_THE_TAG: &[ExternalPayload] = &[
    ExternalPayload { group: "sound", needs_geometry: false, forgives: every_payload },
    ExternalPayload {
        group: "scenario_structure_bsp",
        needs_geometry: true,
        forgives: bsp_payload_lives_outside_the_tag,
    },
];

/// Every left-behind resource: a sound's one payload is its samples.
fn every_payload(_path: &str) -> bool {
    true
}

/// A BSP's left-behind resources other than its structure resource and its
/// geometry's GPU resources.
///
/// Both of those have their own passes, which forgive exactly what they
/// carried. One still on the list here is one those passes could not carry --
/// the structure resource failed to read, or a geometry struct was never
/// rebuilt -- and forgiving it would write a BSP that still says its
/// definitions live in a resource that is now null.
fn bsp_payload_lives_outside_the_tag(path: &str) -> bool {
    let key = clean_path_key(path);
    let interface = clean_field_key("resource interface");
    let api_resource = clean_field_key(crate::render_geometry::API_RESOURCE_FIELD);
    key.split('/').next() != Some(interface.as_str())
        && key.rsplit('/').next() != Some(api_resource.as_str())
}

/// Stop counting a resource as lost when the destination would not carry it.
///
/// Only for a byte-order upgrade, and only for a group on the list above. Both
/// halves matter. Across engines the audio really is stranded, which is what the
/// conversion catalog's `sound` rule is about; within one engine the tag is
/// simply moving to the side of that engine that keeps its samples in banks,
/// and arriving with a null resource is arriving in the right shape.
///
/// What this cannot do is bring the audio with it. The tag lands complete in
/// every other respect and finds its samples by name in the destination kit's
/// banks, exactly as a stock tag there does. Whether the kit's banks hold
/// them is not checked here (that needs the kit's bank index), so the report
/// says the samples are found outside the tag, not that they were found.
pub(super) fn forgive_externally_stored_payload(
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if context.resources_left_behind.is_empty() {
        return;
    }
    let Some(payload) = PAYLOAD_LIVES_OUTSIDE_THE_TAG
        .iter()
        .find(|payload| context.group_name.eq_ignore_ascii_case(payload.group))
    else {
        return;
    };
    if payload.needs_geometry
        && crate::render_geometry::author_geometry_populated(target) != Some(true)
    {
        return;
    }
    // Cleared rather than left as the template found it: a resource copied from
    // a kit tag underneath a source that had its own would be somebody else's
    // audio.
    clear_all_resources(&mut target.root_mut());
    let group = context.group_name.to_owned();
    let forgives = payload.forgives;
    forgive_resources(
        context,
        forgives,
        move |_| {
            format!(
                "The Xbox 360 payload was dropped; a {group} on this side of the engine carries \
                 this resource null and finds what it needs outside the tag"
            )
        },
    );
}

/// Null every pageable resource in a tag.
fn clear_all_resources(value: &mut TagStructMut<'_>) {
    for_each_struct_mut(value, false, &mut |value| {
        value.for_each_field_mut(|mut field| {
            if field.as_ref().field_type() == TagFieldType::PageableResource {
                let _ = field.clear_resource();
            }
        });
    });
}

/// Put every curve in a converted tag into the destination's byte order.
///
/// A `mapping_function` is a byte blob, so the field walk carries it across
/// verbatim and every value inside it stays in the source's order: the clamp
/// range, the control points, and the compact size the engine uses to find the
/// end of it. That last one is why this is not a cosmetic problem. The engine
/// reads a nonsense length and walks off the end of the tag, and what the mod
/// tools report is an access violation inside `tag_load` with nothing to say
/// about which field caused it.
///
/// Curves are everywhere -- animated shader parameters, particle properties,
/// light fades, weapon rates -- so this walks the whole tag rather than a list
/// of known fields. What makes that safe is that
/// [`swap_function_definition`] identifies a curve by walking its structure and
/// refuses anything that does not add up exactly.
///
/// Only for a big-endian source, whether it stays in its own profile or crosses
/// to another: the target is always little-endian, and the field walk never
/// turns a blob round. Between two little-endian profiles a curve is already in
/// the right order and swapping it would be the bug.
pub(super) fn swap_function_curves(target: &mut TagFile, context: &mut ConversionContext<'_>) {
    let mut swapped = 0usize;
    swap_curves_in(&mut target.root_mut(), &mut swapped);
    warn_count(context, swapped, |swapped| {
        format!("{swapped} function curve(s) were byte-swapped for the target")
    });
}

/// Report a whole-tag fix-up pass that touched `count` things as one warning,
/// with no path; a pass that touched nothing says nothing.
fn warn_count(context: &mut ConversionContext<'_>, count: usize, message: impl FnOnce(usize) -> String) {
    if count > 0 {
        context.report.issues.push(ConversionIssue {
            kind: ConversionIssueKind::Warning,
            path: String::new(),
            message: message(count),
        });
    }
}

/// Byte-swap every curve under `value`. Only fields declared to hold a
/// mapping function are offered: the curve validator checks a few bounds and a
/// type byte, which ordinary blobs (a small bitmap's pixels) can satisfy by
/// chance, and a match truncates and scrambles them.
fn swap_curves_in(value: &mut TagStructMut<'_>, swapped: &mut usize) {
    for_each_struct_mut(value, true, &mut |value| {
        value.for_each_field_mut(|mut field| {
            if !field.as_ref().is_function_data() {
                return;
            }
            if let Some(bytes) = field.as_ref().as_data()
                && let Some(fixed) = crate::tag_function::swap_function_definition(bytes)
            {
                let _ = field.set(TagFieldData::Data(fixed));
                *swapped += 1;
            }
        });
    });
}

/// Run `visit` on `value` and then on every struct under it, depth first:
/// inline structs and block elements, and array elements too when `arrays`.
/// The resource passes each act on a struct's own fields and recurse the same
/// way, so the walk lives here once.
fn for_each_struct_mut(
    value: &mut TagStructMut<'_>,
    arrays: bool,
    visit: &mut dyn FnMut(&mut TagStructMut<'_>),
) {
    visit(value);
    value.for_each_field_mut(|mut field| {
        if let Some(mut nested) = field.as_struct_mut() {
            for_each_struct_mut(&mut nested, arrays, visit);
        } else if let Some(mut block) = field.as_block_mut() {
            block.for_each_element_mut(|mut element| for_each_struct_mut(&mut element, arrays, visit));
        } else if arrays && let Some(mut array) = field.as_array_mut() {
            array.for_each_element_mut(|mut element| for_each_struct_mut(&mut element, arrays, visit));
        }
    });
}

/// Copy every field the two structs share, by name.
///
/// Not [`crate::tag_files::tag_groups::TagBlockMut::paste_element`]: the two blocks share a
/// definition in the kit's schema but not necessarily in the tag's own, and a
/// 2011 tag widens `hardware format` differently. Name and value, coerced to
/// whatever width the destination declares, is the part that always holds.
fn copy_fields_by_name(source: &TagStruct<'_>, target: &mut TagStructMut<'_>) {
    for name in source.field_names() {
        let Some(value) = source.field(name).and_then(|f| f.value()) else {
            continue;
        };
        if let Some(number) = source.read_int_any(name) {
            set_int_field(target, name, number as i64);
            continue;
        }
        // Same kind of value on both sides, or a target with no value to
        // compare against (its bytes absent, which `set` then refuses). A
        // refused set leaves the target's own value, as a type mismatch does.
        if let Some(mut field) = target.field_mut(name)
            && field
                .as_ref()
                .value()
                .is_none_or(|current| std::mem::discriminant(&current) == std::mem::discriminant(&value))
        {
            let _ = field.set(value);
        }
    }
}

/// Point an enum field at the option with this format's name.
///
/// By name rather than by number: the option list is the schema's business
/// and its order is not something this should be repeating.
fn set_enum_option(
    elem: &mut TagStructMut<'_>,
    field: &str,
    format: crate::bitmap::BitmapFormat,
) {
    let Some(wanted) = elem
        .as_ref()
        .field(field)
        .and_then(|found| found.options())
        .and_then(|options| match options {
            TagOptions::Enum { names, .. } => names
                .iter()
                .position(|name| {
                    crate::bitmap::BitmapFormat::from_schema_name(name) == Some(format)
                })
                .map(|at| at as i64),
            TagOptions::Flags(_) => None,
        })
    else {
        return;
    };
    set_int_field(elem, field, wanted);
}

/// Set an integer-shaped field at whatever width and shape the schema declares.
///
/// The same field is a `char_integer` in one profile and a `short_integer` in
/// the next, and `TagFieldMut::set` takes the variant rather than a number, so
/// guessing the wrong one writes nothing at all. Enums, flags and block indices
/// are integer-shaped too -- [`TagStruct::read_int_any`] reads all of them --
/// and a setter that handled only the plain widths would silently drop half of
/// what a caller copying a struct by name hands it.
fn set_int_field(elem: &mut TagStructMut<'_>, name: &str, value: i64) {
    let Some(mut field) = elem.field_mut(name) else {
        return;
    };
    let Some(replacement) = field.as_ref().value().and_then(|v| v.with_int(value)) else {
        return;
    };
    let _ = field.set(replacement);
}

/// Take every left-behind resource `matches` accepts off the lost list, leaving a
/// warning on the report in place of the refusal.
///
/// Shared by every post-walk pass that either carried a resource some other
/// way (the structure, animation and bitmap passes) or showed it is not
/// needed. Callers must forgive only paths they actually handled. None deletes
/// the issue: somebody comparing this tag against a kit-authored one should
/// still be told what happened to the resource, and why.
///
/// Returns how many resources were forgiven, so a pass that carried them can
/// count them as transferred; a pass that only showed them unneeded does not.
fn forgive_resources(
    context: &mut ConversionContext<'_>,
    matches: impl Fn(&str) -> bool,
    message: impl Fn(&str) -> String,
) -> usize {
    let forgiven: Vec<String> = context
        .resources_left_behind
        .iter()
        .filter(|path| matches(path))
        .cloned()
        .collect();
    if forgiven.is_empty() {
        return 0;
    }
    let count = forgiven.len();
    context
        .resources_left_behind
        .retain(|path| !forgiven.contains(path));
    // A rewritten issue is a warning now, so it leaves `unsupported_source`,
    // which is read off the issues, by being rewritten.
    for path in forgiven {
        for issue in &mut context.report.issues {
            if issue.path == path && issue.kind == ConversionIssueKind::Unsupported {
                issue.kind = ConversionIssueKind::Warning;
                issue.message = message(&path);
            }
        }
    }
    count
}

#[cfg(test)]
mod processed_flag;

#[cfg(test)]
mod tests;
