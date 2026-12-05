//! `inspect` — the workhorse tree view. Walks structs/blocks/arrays
//! under `path` (or the current REPL nav, if no path), with name /
//! value filters. Two modes: **flat** (default) recurses through
//! structs / arrays / pageable_resources but stops at blocks (just
//! shows the count); **`--full`** recurses through blocks too. Text
//! mode goes through the shared [`walk`] visitor; JSON mode stays
//! bespoke because its naturally-recursive output shape is awkward
//! to emit through the flat visitor protocol.

use anyhow::{Context, Result};
use blam_tags::{TagArray, TagBlock, TagField, TagResource, TagResourceKind, TagStruct};
use serde_json::{json, Value};

use crate::context::CliContext;
use crate::format::{format_value, value_to_json};
use crate::walk::{walk, FieldVisitor, VisitControl};

/// Name / value filtering options accepted by the `inspect` subcommand.
/// An empty [`InspectFilters`] matches every field.
pub struct InspectFilters {
    pub names: Vec<String>,
    pub excludes: Vec<String>,
    pub value: Option<String>,
}

impl InspectFilters {
    fn is_active(&self) -> bool {
        !self.names.is_empty() || !self.excludes.is_empty() || self.value.is_some()
    }

    /// Leaf-level match. Containers aren't filtered (they recurse
    /// regardless so descendants can match).
    fn leaf_matches(&self, name: &str, formatted: Option<&str>) -> bool {
        if !self.names.is_empty() && !self.names.iter().any(|s| name.contains(s)) {
            return false;
        }
        if self.excludes.iter().any(|s| name.contains(s)) {
            return false;
        }
        if let Some(needle) = &self.value {
            let Some(f) = formatted else { return false };
            if !f.contains(needle) {
                return false;
            }
        }
        true
    }
}

pub fn run(
    ctx: &mut CliContext,
    path: Option<&str>,
    show_all: bool,
    full: bool,
    json_output: bool,
    filters: &InspectFilters,
) -> Result<()> {
    let nav_path = ctx.nav.join("/");
    let resolved = path.map(|p| ctx.resolve_path(p));
    let loaded = ctx.loaded.as_ref().context("`inspect` needs a loaded tag")?;
    let root = loaded.tag.root();

    // Two cases:
    //  - No path arg: inspect the struct at the current nav position.
    //    Use `descend` so a nav like `seats[0]` lands inside that
    //    specific element rather than dumping all block elements.
    //  - With path arg: inspect that specific field, interpreting
    //    block/array endpoints as the container itself (so
    //    `inspect seats` dumps the block).
    if resolved.is_none() {
        let target = if nav_path.is_empty() {
            root
        } else {
            root.descend(&nav_path)
                .with_context(|| format!("nav path '{}' does not resolve to a struct", nav_path))?
        };
        if json_output {
            println!("{}", serde_json::to_string_pretty(&struct_to_json(ctx, target, filters, show_all, full))?);
        } else {
            print_via_walker(ctx, target, filters, show_all, full);
        }
        return Ok(());
    }

    let resolved = resolved.unwrap();
    let p = resolved.as_str();

    // Trailing `[N]` selects an element; descend straight into that
    // element's struct so `inspect block[0]` drills in regardless of
    // `--full`. Without a trailing index, fall back to the
    // field-as-target dispatch (so `inspect block` still shows
    // count + descendants per the `--full` rule).
    // An index that is out of range is an error, not a cue to print the
    // whole container `field_path` would find by ignoring the index.
    if p.ends_with(']') {
        let target = root
            .descend(p)
            .with_context(|| format!("'{}' does not resolve (is the element index in range?)", p))?;
        if json_output {
            println!("{}", serde_json::to_string_pretty(&struct_to_json(ctx, target, filters, show_all, full))?);
        } else {
            print_via_walker(ctx, target, filters, show_all, full);
        }
        return Ok(());
    }

    let field = root.field_path(p).with_context(|| format!("field '{}' not found", p))?;

    if let Some(nested) = field.as_struct() {
        if json_output {
            println!("{}", serde_json::to_string_pretty(&struct_to_json(ctx, nested, filters, show_all, full))?);
        } else {
            print_via_walker(ctx, nested, filters, show_all, full);
        }
    } else if let Some(block) = field.as_block() {
        print_block(ctx, block, p, json_output, filters, show_all, full)?;
    } else if let Some(array) = field.as_array() {
        print_array(ctx, array, p, json_output, filters, show_all, full)?;
    } else if let Some(resource) = field.as_resource() {
        print_resource(ctx, resource, p, json_output, filters, show_all, full)?;
    } else {
        anyhow::bail!("field '{}' is not a struct, block, array, or pageable_resource", p);
    }

    Ok(())
}

/// Text-mode tree walker. Uses the shared [`FieldVisitor`]
/// infrastructure; indent is derived from walker-provided depth.
fn print_via_walker(ctx: &CliContext, start: TagStruct<'_>, filters: &InspectFilters, show_all: bool, full: bool) {
    let mut visitor = InspectText::new(ctx, filters, show_all, full);
    walk(start, &mut visitor);
}

struct InspectText<'a> {
    ctx: &'a CliContext,
    filters: &'a InspectFilters,
    show_all: bool,
    /// Recursively expand everything. When false (flat mode),
    /// `enter_block` prints the count line and stops; structs /
    /// arrays / resources still recurse so the user sees one-step
    /// descents. When true, blocks recurse too.
    full: bool,
    /// Indent levels added to every line, for a walk that starts under a
    /// header the caller already printed (an element's `[i]`).
    base_depth: usize,
    /// The path of the walk's start, put before a leaf's own path when
    /// filters are on and the headers that would place it are not printed.
    prefix: String,
}

impl<'a> InspectText<'a> {
    fn new(ctx: &'a CliContext, filters: &'a InspectFilters, show_all: bool, full: bool) -> Self {
        Self { ctx, filters, show_all, full, base_depth: 0, prefix: String::new() }
    }

    fn indent(&self, depth: usize) -> String {
        " ".repeat((depth + self.base_depth) * 2)
    }

    /// A leaf's label: its name, or under filters (which print no headers)
    /// its whole path, so a match can be told from a same-named field
    /// elsewhere.
    fn leaf_label(&self, path: &str, name: &str) -> String {
        if !self.filters.is_active() {
            name.to_owned()
        } else if self.prefix.is_empty() {
            path.to_owned()
        } else {
            format!("{}/{path}", self.prefix)
        }
    }

    /// If `elem` is an inline-able single-leaf element, print the
    /// `[i] name: type = value` line at indent `depth` and return
    /// `true` (consuming the element). Otherwise return `false` and
    /// leave printing to the caller's normal multi-line path.
    ///
    /// Under filters nothing is inlined: the walk descends instead, so a
    /// matching leaf prints with its full path.
    fn try_inline_element(&self, depth: usize, index: usize, elem: TagStruct<'_>) -> bool {
        if self.show_all || self.filters.is_active() {
            return false;
        }
        let mut iter = elem.fields();
        let only = match (iter.next(), iter.next()) {
            (Some(only), None) if only.value().is_some() => only,
            _ => return false,
        };
        let value = only.value().unwrap();
        let formatted = format_value(self.ctx, &value, false);
        let name = only.name();
        println!("{}[{index}] {name}: {type_name} = {formatted}",
            self.indent(depth),
            type_name = only.type_name());
        true
    }
}

impl<'a> FieldVisitor for InspectText<'a> {
    fn include_padding(&self) -> bool {
        self.show_all
    }

    fn enter_struct(&mut self, _path: &str, depth: usize, field: TagField<'_>) -> VisitControl {
        if !self.filters.is_active() {
            println!("{}{}: struct", self.indent(depth), field.name());
        }
        VisitControl::Descend
    }

    fn enter_block(&mut self, _path: &str, depth: usize, field: TagField<'_>, block: TagBlock<'_>) -> VisitControl {
        if !self.filters.is_active() {
            println!("{}{}: block [{} elements]", self.indent(depth), field.name(), block.len());
        }
        if self.full { VisitControl::Descend } else { VisitControl::Skip }
    }

    fn enter_array(&mut self, _path: &str, depth: usize, field: TagField<'_>, array: TagArray<'_>) -> VisitControl {
        if !self.filters.is_active() {
            println!("{}{}: array [{} elements]", self.indent(depth), field.name(), array.len());
        }
        VisitControl::Descend
    }

    fn enter_element(&mut self, _path: &str, depth: usize, index: usize, elem: TagStruct<'_>) -> VisitControl {
        // If the element collapses to a single-leaf inline line,
        // print it and skip recursion. This is the common case for
        // spherical-harmonic / coefficient arrays where each element
        // is a one-field struct, and the vertical form chews up
        // screen space without adding information.
        // `depth` is the element's (one past its block or array, the
        // depth its fields print at). The `[i]` sits one level out, in the
        // container's own column, with the fields indented under it; an
        // inlined element takes the same column so the two forms line up.
        let header = depth.saturating_sub(1);
        if self.try_inline_element(header, index, elem) {
            return VisitControl::Skip;
        }

        if !self.filters.is_active() {
            println!("{}[{index}]", self.indent(header));
        }
        VisitControl::Descend
    }

    fn enter_resource(&mut self, _path: &str, depth: usize, field: TagField<'_>, resource: TagResource<'_>) -> VisitControl {
        if !self.filters.is_active() {
            println!(
                "{}{}: pageable_resource [{}]",
                self.indent(depth),
                field.name(),
                format_resource_summary(resource),
            );
        }
        VisitControl::Descend
    }

    fn visit_leaf(&mut self, path: &str, depth: usize, field: TagField<'_>) {
        let name = field.name();
        let type_name = field.type_name();
        // Under filters the headers are not printed, so neither is the
        // indent they would explain.
        let indent = if self.filters.is_active() { String::new() } else { self.indent(depth) };
        match field.value() {
            Some(value) => {
                let formatted = format_value(self.ctx, &value, false);
                if !self.filters.is_active() || self.filters.leaf_matches(name, Some(&formatted)) {
                    println!("{indent}{}: {type_name} = {formatted}", self.leaf_label(path, name));
                }
            }
            None => {
                if !self.filters.is_active() || self.filters.leaf_matches(name, None) {
                    println!("{indent}{}: {type_name}", self.leaf_label(path, name));
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn print_block(ctx: &CliContext, block: TagBlock<'_>, label: &str, json_output: bool, filters: &InspectFilters, show_all: bool, full: bool) -> Result<()> {
    if json_output {
        if full {
            let values: Vec<Value> = block.iter().map(|s| struct_to_json(ctx, s, filters, show_all, full)).collect();
            println!("{}", serde_json::to_string_pretty(&values)?);
        } else {
            println!("{}", serde_json::to_string_pretty(&json!({
                "kind": "block",
                "count": block.len(),
            }))?);
        }
    } else {
        println!("{}: block [{} elements]", label, block.len());
        if full {
            for (i, s) in block.iter().enumerate() {
                walk_element(InspectText::new(ctx, filters, show_all, full), label, i, s);
            }
        } else {
            println!("  (pass --full to expand, or inspect a single element with `{}[<index>]`)", label);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn print_resource(ctx: &CliContext, resource: TagResource<'_>, label: &str, json_output: bool, filters: &InspectFilters, show_all: bool, full: bool) -> Result<()> {
    // Resources walk as their header struct (Exploded only) — same
    // dispatch shape as `as_struct`. Null and Xsync just print the
    // summary line; there's no parsed tree to descend into.
    if json_output {
        let mut obj = serde_json::Map::new();
        obj.insert("kind".into(), json!("pageable_resource"));
        obj.insert("resource_kind".into(), json!(match resource.kind() {
            TagResourceKind::Null => "null",
            TagResourceKind::Exploded => "exploded",
            TagResourceKind::Xsync => "xsync",
        }));
        if let Some(payload) = resource.exploded_payload() {
            obj.insert("payload_bytes".into(), json!(payload.len()));
        }
        if let Some(payload) = resource.xsync_payload() {
            obj.insert("payload_bytes".into(), json!(payload.len()));
        }
        if let Some(header) = resource.as_struct() {
            obj.insert("fields".into(), struct_to_json(ctx, header, filters, show_all, full));
        }
        println!("{}", serde_json::to_string_pretty(&Value::Object(obj))?);
    } else {
        println!("{}: pageable_resource [{}]", label, format_resource_summary(resource));
        if let Some(header) = resource.as_struct() {
            // The header's fields sit under the summary line.
            let mut v = InspectText { base_depth: 1, prefix: label.to_owned(), ..InspectText::new(ctx, filters, show_all, full) };
            walk(header, &mut v);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn print_array(ctx: &CliContext, array: TagArray<'_>, label: &str, json_output: bool, filters: &InspectFilters, show_all: bool, full: bool) -> Result<()> {
    // Arrays are fixed-count from the schema, so they're always
    // expanded regardless of `--full`.
    if json_output {
        let values: Vec<Value> = array.iter().map(|s| struct_to_json(ctx, s, filters, show_all, full)).collect();
        println!("{}", serde_json::to_string_pretty(&values)?);
    } else {
        println!("{}: array [{} elements]", label, array.len());
        for (i, s) in array.iter().enumerate() {
            walk_element(InspectText::new(ctx, filters, show_all, full), label, i, s);
        }
    }
    Ok(())
}

/// One element of a block or array printed under its container's line:
/// inlined at `  [i] name: …`, or `  [i]` with its fields indented under it.
fn walk_element(mut v: InspectText<'_>, label: &str, index: usize, element: TagStruct<'_>) {
    if v.try_inline_element(1, index, element) {
        return;
    }
    if !v.filters.is_active() {
        println!("  [{index}]");
    }
    v.base_depth = 2;
    v.prefix = format!("{label}[{index}]");
    walk(element, &mut v);
}

//================================================================================
// JSON mode stays bespoke — its output shape is naturally a
// recursive tree, and shoe-horning that through the visitor adds
// more complexity than it removes.
//================================================================================

fn struct_to_json(ctx: &CliContext, s: TagStruct<'_>, filters: &InspectFilters, show_all: bool, full: bool) -> Value {
    let iter: Box<dyn Iterator<Item = TagField<'_>>> =
        if show_all { Box::new(s.fields_all()) } else { Box::new(s.fields()) };
    let fields: Vec<Value> = iter
        .filter_map(|field| field_to_json(ctx, field, filters, show_all, full))
        .collect();
    json!(fields)
}

fn field_to_json(ctx: &CliContext, field: TagField<'_>, filters: &InspectFilters, show_all: bool, full: bool) -> Option<Value> {
    let name = field.name();
    let mut obj = serde_json::Map::new();
    obj.insert("name".into(), json!(name));
    obj.insert("type".into(), json!(field.type_name()));

    if let Some(nested) = field.as_struct() {
        obj.insert("fields".into(), struct_to_json(ctx, nested, filters, show_all, full));
    } else if let Some(block) = field.as_block() {
        obj.insert("count".into(), json!(block.len()));
        if full {
            let elements: Vec<Value> = block.iter().map(|s| struct_to_json(ctx, s, filters, show_all, full)).collect();
            obj.insert("elements".into(), json!(elements));
        }
    } else if let Some(array) = field.as_array() {
        // Arrays are fixed-count, always expanded.
        obj.insert("count".into(), json!(array.len()));
        let elements: Vec<Value> = array.iter().map(|s| struct_to_json(ctx, s, filters, show_all, full)).collect();
        obj.insert("elements".into(), json!(elements));
    } else if let Some(resource) = field.as_resource() {
        obj.insert("kind".into(), json!("pageable_resource"));
        obj.insert("resource_kind".into(), json!(resource_kind_str(resource.kind())));
        if let Some(payload) = resource.exploded_payload() {
            obj.insert("payload_bytes".into(), json!(payload.len()));
        }
        if let Some(payload) = resource.xsync_payload() {
            obj.insert("payload_bytes".into(), json!(payload.len()));
        }
        if let Some(header) = resource.as_struct() {
            obj.insert("fields".into(), struct_to_json(ctx, header, filters, show_all, full));
        }
    } else if let Some(value) = field.value() {
        let formatted = format_value(ctx, &value, false);
        if filters.is_active() && !filters.leaf_matches(name, Some(&formatted)) {
            return None;
        }
        obj.insert("value".into(), value_to_json(ctx, &value));
    } else if filters.is_active() && !filters.leaf_matches(name, None) {
        return None;
    }

    Some(Value::Object(obj))
}

fn resource_kind_str(kind: TagResourceKind) -> &'static str {
    match kind {
        TagResourceKind::Null => "null",
        TagResourceKind::Exploded => "exploded",
        TagResourceKind::Xsync => "xsync",
    }
}

fn format_resource_summary(resource: TagResource<'_>) -> String {
    let kind = resource_kind_str(resource.kind());
    if let Some(payload) = resource.exploded_payload() {
        format!("{kind}, payload {} bytes", payload.len())
    } else if let Some(payload) = resource.xsync_payload() {
        format!("{kind}, payload {} bytes", payload.len())
    } else {
        kind.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_element_walk_indents_its_fields_under_its_header_and_a_filtered_leaf_names_its_path() {
        let ctx = CliContext::new(None, None).unwrap();
        let none = InspectFilters { names: Vec::new(), excludes: Vec::new(), value: None };
        let element = InspectText { base_depth: 2, prefix: "seats[3]".to_owned(), ..InspectText::new(&ctx, &none, false, false) };
        assert_eq!(element.indent(0), "    ", "a field of `  [3]` sits two columns further in");
        assert_eq!(element.leaf_label("flags", "flags"), "flags", "unfiltered output keeps the bare name");

        let filtered = InspectFilters { names: vec!["flags".to_owned()], excludes: Vec::new(), value: None };
        let element = InspectText { prefix: "seats[3]".to_owned(), ..InspectText::new(&ctx, &filtered, false, false) };
        assert_eq!(element.leaf_label("unit/flags", "flags"), "seats[3]/unit/flags");
        let root = InspectText::new(&ctx, &filtered, false, false);
        assert_eq!(root.leaf_label("unit/seats[2]/flags", "flags"), "unit/seats[2]/flags");
    }
}
