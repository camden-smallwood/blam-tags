//! A walk over a tag structure's fields: the tools' `c_tag_field_visitor`
//! (reach-tool_faux `tag_field_visitor.h`, tool.exe's
//! `tag_files\tag_field_visitor.cpp`), which enters blocks, structs, arrays
//! and resources and hands each field to the caller, with the place it sits
//! at (`c_tag_field_location::get_scope_string`) when one is asked for.
//!
//! The Rust visitor is a closure rather than a subclass: [`visit_fields`]
//! calls it for every leaf field (a field holding a value), and the closure
//! stops the walk by breaking.

use std::fmt::Write as _;
use std::ops::ControlFlow;

use crate::tag_files::tag_field_names::clean_field_name;
use crate::{TagField, TagStruct};

/// How [`visit_fields`] writes each field's segment of the path it builds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldSegment {
    /// `clean name#ordinal`, as an editor and every edit address a field.
    Positional,
    /// The clean name alone, as a breadcrumb reads.
    Clean,
}

/// How deep a walk goes. Real tags nest far less; a malformed one cannot
/// recurse without end.
const MAX_DEPTH: usize = 256;

/// Visit every field under `tag_struct` that holds a value, in definition
/// order: nested structs and exploded resources inline, blocks and arrays
/// element by element (`c_tag_field_visitor::visit_tag_struct`). `path`, when
/// given, is the path of `tag_struct` and is grown in place for each field
/// (`name/child`, `block[2]/child`), so a walk that names no field builds no
/// path. `visit` gets each field and its path, and stops the walk by
/// breaking.
pub fn visit_fields<'a>(
    tag_struct: TagStruct<'a>,
    mut path: Option<(&mut String, FieldSegment)>,
    visit: &mut impl FnMut(&TagField<'a>, Option<&str>) -> ControlFlow<()>,
) -> ControlFlow<()> {
    visit_fields_at(tag_struct, &mut path, 0, visit)
}

/// [`visit_fields`] at `depth` (`visit_tag_struct_recursive`).
fn visit_fields_at<'a>(
    tag_struct: TagStruct<'a>,
    path: &mut Option<(&mut String, FieldSegment)>,
    depth: usize,
    visit: &mut impl FnMut(&TagField<'a>, Option<&str>) -> ControlFlow<()>,
) -> ControlFlow<()> {
    if depth > MAX_DEPTH {
        return ControlFlow::Continue(());
    }
    for field in tag_struct.fields() {
        let parent_len = path.as_ref().map(|(path, _)| path.len());
        if let Some((path, segment)) = path.as_mut() {
            if !path.is_empty() {
                path.push('/');
            }
            match segment {
                FieldSegment::Positional => {
                    let _ = write!(path, "{}#{}", field.clean_name(), field.ordinal());
                }
                FieldSegment::Clean => path.push_str(&clean_field_name(field.name())),
            }
        }
        let flow = if let Some(nested) = struct_or_resource(&field) {
            visit_fields_at(nested, path, depth + 1, visit)
        } else if let Some(block) = field.as_block() {
            visit_elements(block.len(), |index| block.element(index), path, depth, visit)
        } else if let Some(array) = field.as_array() {
            visit_elements(array.len(), |index| array.element(index), path, depth, visit)
        } else {
            visit(&field, path.as_ref().map(|(path, _)| path.as_str()))
        };
        if let (Some((path, _)), Some(len)) = (path.as_mut(), parent_len) {
            path.truncate(len);
        }
        flow?;
    }
    ControlFlow::Continue(())
}

/// [`visit_fields_at`] over a block's or an array's elements, each at
/// `path[index]` (`visit_tag_block_recursive`, `visit_tag_array_recursive`).
fn visit_elements<'a>(
    len: usize,
    element: impl Fn(usize) -> Option<TagStruct<'a>>,
    path: &mut Option<(&mut String, FieldSegment)>,
    depth: usize,
    visit: &mut impl FnMut(&TagField<'a>, Option<&str>) -> ControlFlow<()>,
) -> ControlFlow<()> {
    for index in 0..len {
        let Some(child) = element(index) else { continue };
        let parent_len = path.as_ref().map(|(path, _)| path.len());
        if let Some((path, _)) = path.as_mut() {
            let _ = write!(path, "[{index}]");
        }
        let flow = visit_fields_at(child, path, depth + 1, visit);
        if let (Some((path, _)), Some(len)) = (path.as_mut(), parent_len) {
            path.truncate(len);
        }
        flow?;
    }
    ControlFlow::Continue(())
}

/// The struct a field holds: a nested struct, or an exploded pageable
/// resource's header struct (`visit_tag_resource_recursive`). An editor draws
/// a resource's fields inline under the resource's own path, and walkers that
/// skipped resources missed every reference and value in them.
pub fn struct_or_resource<'a>(field: &TagField<'a>) -> Option<TagStruct<'a>> {
    field.as_struct().or_else(|| field.as_resource().and_then(|resource| resource.as_struct()))
}
