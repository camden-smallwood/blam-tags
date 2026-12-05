//! `export` — emit a tag's current state as a sequence of `set`
//! commands that reproduce it.
//!
//! Primarily useful for:
//!   - diffing tag states (`export a > a.cmds; export b > b.cmds; diff a.cmds b.cmds`)
//!   - committing tag edits as reviewable patches
//!   - reproducible tag authoring pipelines
//!
//! Non-settable leaf types (data blobs, math composites, colors,
//! bounds, api-interop, vertex-buffer) are skipped with a comment so
//! callers can see what wasn't captured. Block shapes aren't replayed
//! either: each block's element count is written as a `#` note, and the
//! target must already have those elements.

use std::fs::File;
use std::io::{BufWriter, Write};

use anyhow::{Context, Result};
use blam_tags::{TagBlock, TagField, TagFieldData};

use crate::context::CliContext;
use crate::walk::{walk, FieldVisitor, VisitControl};

pub fn run(ctx: &CliContext, subtree: Option<&str>, output: Option<&str>) -> Result<()> {
    let loaded = ctx.loaded.as_ref().context("`export` needs a loaded tag")?;
    let tag_path = loaded.path.to_string_lossy().into_owned();
    let root = loaded.tag.root();

    // Relative to the REPL's navigation, as every tag command is (a leading
    // `/` is absolute); with no subtree, the struct navigated to.
    let subtree = match subtree {
        Some(sub) => Some(ctx.resolve_path(sub)),
        None if !ctx.nav.is_empty() => Some(ctx.resolve_path("")),
        None => None,
    };
    let subtree = subtree.as_deref();
    let start = if let Some(sub) = subtree {
        root.descend(sub)
            .with_context(|| format!("subtree '{}' does not resolve to a struct", sub))?
    } else {
        root
    };

    // Collect lines first so we can route to a file or stdout.
    let mut visitor = ExportVisitor {
        ctx,
        prefix: subtree.map(String::from).unwrap_or_default(),
        tag_path: &tag_path,
        lines: Vec::new(),
        skipped: Vec::new(),
    };
    walk(start, &mut visitor);

    let mut out: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(
            File::create(path).with_context(|| format!("failed to open '{}' for writing", path))?,
        )),
        None => Box::new(std::io::stdout().lock()),
    };

    writeln!(out, "# exported from {tag_path}")?;
    if let Some(sub) = subtree {
        writeln!(out, "# subtree: {sub}")?;
    }
    writeln!(out)?;
    for line in &visitor.lines {
        writeln!(out, "{line}")?;
    }
    if !visitor.skipped.is_empty() {
        writeln!(out)?;
        writeln!(out, "# {} field(s) skipped (type not round-trippable via set):", visitor.skipped.len())?;
        for (path, reason) in &visitor.skipped {
            writeln!(out, "#   {path}: {reason}")?;
        }
    }
    out.flush()?;

    Ok(())
}

struct ExportVisitor<'a> {
    ctx: &'a CliContext,
    prefix: String,
    tag_path: &'a str,
    lines: Vec<String>,
    skipped: Vec<(String, &'static str)>,
}

impl<'a> ExportVisitor<'a> {
    /// `path` from the walker is relative to `start`. When exporting
    /// a subtree, we prepend the user-supplied subtree path so the
    /// emitted commands remain valid against the root tag.
    fn absolute(&self, path: &str) -> String {
        if self.prefix.is_empty() {
            path.to_string()
        } else if path.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}/{}", self.prefix, path)
        }
    }
}

impl<'a> FieldVisitor for ExportVisitor<'a> {
    /// `set` addresses existing elements only, so each block's element count
    /// is written as a note: a replay against a tag with fewer elements
    /// fails those lines, and one with more keeps its extras.
    fn enter_block(&mut self, path: &str, _depth: usize, _field: TagField<'_>, block: TagBlock<'_>) -> VisitControl {
        self.lines.push(format!("# block {}: {} element(s)", self.absolute(path), block.len()));
        VisitControl::Descend
    }

    fn visit_leaf(&mut self, path: &str, _depth: usize, field: TagField<'_>) {
        let Some(value) = field.value() else { return };

        match export_value(self.ctx, &value) {
            Some(v) => {
                let abs = self.absolute(path);
                self.lines.push(format!(
                    "set {file} {path} {value}",
                    file = shell_quote(self.tag_path),
                    path = shell_quote(&abs),
                    value = shell_quote(&v),
                ));
            }
            // Unnamed fields are schema-level filler / engine-computed
            // cells that the user has no way to address in a `set`
            // anyway — excluding them keeps the skipped-report
            // focused on things someone might want to edit but can't
            // yet.
            None if field.name().is_empty() => {}
            None => {
                self.skipped
                    .push((self.absolute(path), non_settable_reason(&value)));
            }
        }
    }
}

/// Render a `TagFieldData` as a string the shell's `set` command will
/// accept, or `None` if the type isn't CLI-settable. `ctx` provides
/// the [`blam_tags::text::TagNameIndex`] used to resolve tag-reference
/// group tags to friendly group-name suffixes.
fn export_value(ctx: &CliContext, v: &TagFieldData) -> Option<String> {
    match v {
        TagFieldData::CharInteger(x) => Some(x.to_string()),
        TagFieldData::ShortInteger(x) => Some(x.to_string()),
        TagFieldData::LongInteger(x) => Some(x.to_string()),
        TagFieldData::Int64Integer(x) => Some(x.to_string()),
        TagFieldData::ByteInteger(x) => Some(x.to_string()),
        TagFieldData::WordInteger(x) => Some(x.to_string()),
        TagFieldData::DwordInteger(x) => Some(x.to_string()),
        TagFieldData::QwordInteger(x) => Some(x.to_string()),
        TagFieldData::Tag(x) => Some(format_tag_value(*x)),

        TagFieldData::Angle(x)
        | TagFieldData::Real(x)
        | TagFieldData::RealSlider(x)
        | TagFieldData::RealFraction(x) => Some(x.to_string()),

        TagFieldData::CharEnum { value, .. } => Some(value.to_string()),
        TagFieldData::ShortEnum { value, .. } => Some(value.to_string()),
        TagFieldData::LongEnum { value, .. } => Some(value.to_string()),

        TagFieldData::ByteFlags { value, .. } => Some(format!("0x{:02X}", value)),
        TagFieldData::WordFlags { value, .. } => Some(format!("0x{:04X}", value)),
        TagFieldData::LongFlags { value, .. } => Some(format!("0x{:08X}", *value as u32)),

        TagFieldData::ByteBlockFlags(x) => Some(format!("0x{:02X}", x)),
        TagFieldData::WordBlockFlags(x) => Some(format!("0x{:04X}", x)),
        TagFieldData::LongBlockFlags(x) => Some(format!("0x{:08X}", *x as u32)),

        TagFieldData::CharBlockIndex(x) | TagFieldData::CustomCharBlockIndex(x) => {
            Some(block_index(*x as i64))
        }
        TagFieldData::ShortBlockIndex(x) | TagFieldData::CustomShortBlockIndex(x) => {
            Some(block_index(*x as i64))
        }
        TagFieldData::LongBlockIndex(x) | TagFieldData::CustomLongBlockIndex(x) => {
            Some(block_index(*x as i64))
        }

        TagFieldData::String(s) | TagFieldData::LongString(s) => Some(s.clone()),
        TagFieldData::StringId(s) | TagFieldData::OldStringId(s) => Some(s.string.clone()),

        TagFieldData::TagReference(r) => Some(match &r.group_tag_and_name {
            None => "none".into(),
            Some(_) => ctx.format_reference(r),
        }),

        // Anything else isn't round-trippable via `set`.
        _ => None,
    }
}

/// Text for a `tag`-typed field that [`blam_tags::text::parse_tag_value`]
/// reads back to the same value. Four printable characters (trailing spaces
/// trimmed, as the group-tag form pads them back) are written as the tag;
/// anything else, such as zero, NONE or bytes that are not ASCII, as `0x`
/// and eight hex digits, since the name form would read back as spaces or
/// not at all.
fn format_tag_value(tag: u32) -> String {
    let name = blam_tags::format_group_tag(tag);
    let printable = !name.is_empty() && name.bytes().all(|b| b.is_ascii_graphic() || b == b' ');
    if printable && !name.starts_with(' ') && blam_tags::parse_group_tag(&name) == Some(tag) {
        name
    } else {
        format!("0x{tag:08X}")
    }
}

fn block_index(v: i64) -> String {
    if v == -1 { "none".into() } else { v.to_string() }
}

fn non_settable_reason(v: &TagFieldData) -> &'static str {
    match v {
        TagFieldData::Data(_) => "data blob",
        TagFieldData::Custom(_) => "custom bytes",
        TagFieldData::ApiInterop(_) => "runtime handle (use 'set <path> reset' to scrub)",
        TagFieldData::Point2d(_)
        | TagFieldData::Rectangle2d(_)
        | TagFieldData::RealPoint2d(_)
        | TagFieldData::RealPoint3d(_)
        | TagFieldData::RealVector2d(_)
        | TagFieldData::RealVector3d(_)
        | TagFieldData::RealQuaternion(_)
        | TagFieldData::RealEulerAngles2d(_)
        | TagFieldData::RealEulerAngles3d(_)
        | TagFieldData::RealPlane2d(_)
        | TagFieldData::RealPlane3d(_) => "math composite",
        TagFieldData::RgbColor(_)
        | TagFieldData::ArgbColor(_)
        | TagFieldData::RealRgbColor(_)
        | TagFieldData::RealArgbColor(_)
        | TagFieldData::RealHsvColor(_)
        | TagFieldData::RealAhsvColor(_) => "color",
        TagFieldData::ShortIntegerBounds(_)
        | TagFieldData::AngleBounds(_)
        | TagFieldData::RealBounds(_)
        | TagFieldData::FractionBounds(_) => "bounds",
        _ => "type not supported by `set`",
    }
}

fn shell_quote(s: &str) -> String {
    shlex::try_quote(s).map(|c| c.into_owned()).unwrap_or_else(|_| format!("\"{}\"", s.replace('"', "\\\"")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsigned_integers_export_as_set_reads_them() {
        let ctx = CliContext::new(None, None).unwrap();
        for (value, text) in [
            (TagFieldData::ByteInteger(200), "200"),
            (TagFieldData::WordInteger(60_000), "60000"),
            (TagFieldData::DwordInteger(4_000_000_000), "4000000000"),
            (TagFieldData::QwordInteger(u64::MAX), "18446744073709551615"),
        ] {
            assert_eq!(export_value(&ctx, &value).as_deref(), Some(text));
        }
    }

    #[test]
    fn a_tag_value_reads_back_from_its_own_text() {
        for tag in [0, 0xFFFF_FFFF, 0x2020_2020, u32::from_be_bytes(*b"bipd"), u32::from_be_bytes(*b"mo  "), 0x0102_0304] {
            assert_eq!(blam_tags::text::parse_tag_value(&format_tag_value(tag)), Some(tag), "{tag:#010X}");
        }
        assert_eq!(format_tag_value(0), "0x00000000", "zero is not written as an empty name");
        assert_eq!(format_tag_value(u32::from_be_bytes(*b"bipd")), "bipd");
    }

    /// Every leaf `export` writes, as `(path, value text)`, in walk order.
    fn exported(ctx: &CliContext, tag: &blam_tags::TagFile) -> Vec<(String, String)> {
        let mut visitor =
            ExportVisitor { ctx, prefix: String::new(), tag_path: "probe", lines: Vec::new(), skipped: Vec::new() };
        walk(tag.root(), &mut visitor);
        visitor
            .lines
            .iter()
            .filter(|line| line.starts_with("set "))
            .map(|line| {
                let words = shlex::split(line).unwrap_or_else(|| panic!("unquotable line {line}"));
                let [_, _, path, value] = words.as_slice() else { panic!("not a set line: {line}") };
                (path.clone(), value.clone())
            })
            .collect()
    }

    /// Parse `text` for the field at `path` as `set` does and store it.
    fn set(ctx: &CliContext, tag: &mut blam_tags::TagFile, path: &str, text: &str) {
        let parsed = {
            let root = tag.root();
            let field = root.field_path(path).unwrap_or_else(|| panic!("{path} does not resolve"));
            blam_tags::text::parse_value(&ctx.tag_index, &field, text)
                .unwrap_or_else(|error| panic!("{path} = {text:?} does not parse: {error}"))
        };
        tag.root_mut()
            .field_path_mut(path)
            .unwrap()
            .set(parsed)
            .unwrap_or_else(|error| panic!("{path} = {text:?} does not store: {error}"));
    }

    /// What `export` writes, replayed through `set` into a fresh tag of the
    /// same group, gives back every value it wrote: integers at their
    /// range's ends, reals, angles, enums, flags, block indices and string
    /// ids, on a Halo 3 `damage_effect` built in memory.
    #[test]
    fn an_exported_tag_replays_through_set_to_the_same_values() {
        let ctx = CliContext::new(None, None).unwrap();
        let schema = concat!(env!("CARGO_MANIFEST_DIR"), "/../definitions/halo3_mcc/damage_effect.json");
        let mut original = blam_tags::TagFile::new(schema).expect("a Halo 3 damage_effect");
        // Give every leaf `export` writes a value other than its default.
        for (path, _) in exported(&ctx, &original) {
            let text = {
                let root = original.root();
                let field = root.field_path(&path).unwrap();
                let options = field.options().map_or(0, |options| match options {
                    blam_tags::TagOptions::Enum { names, .. } => names.len(),
                    blam_tags::TagOptions::Flags(flags) => flags.len(),
                });
                match field.value() {
                    Some(TagFieldData::CharInteger(_)) => i8::MIN.to_string(),
                    Some(TagFieldData::ShortInteger(_)) => i16::MAX.to_string(),
                    Some(TagFieldData::LongInteger(_)) => i32::MIN.to_string(),
                    Some(TagFieldData::ByteInteger(_)) => u8::MAX.to_string(),
                    Some(TagFieldData::WordInteger(_)) => u16::MAX.to_string(),
                    Some(TagFieldData::DwordInteger(_)) => u32::MAX.to_string(),
                    Some(TagFieldData::Angle(_) | TagFieldData::Real(_) | TagFieldData::RealSlider(_)) => "1.25".into(),
                    Some(TagFieldData::RealFraction(_)) => "0.75".into(),
                    Some(TagFieldData::CharEnum { .. } | TagFieldData::ShortEnum { .. } | TagFieldData::LongEnum { .. })
                        if options > 1 =>
                    {
                        (options - 1).to_string()
                    }
                    Some(TagFieldData::ByteFlags { .. } | TagFieldData::WordFlags { .. } | TagFieldData::LongFlags { .. })
                        if options > 0 =>
                    {
                        "0x1".into()
                    }
                    Some(TagFieldData::StringId(_)) => "probe_name".into(),
                    _ => continue,
                }
            };
            set(&ctx, &mut original, &path, &text);
        }
        let written = exported(&ctx, &original);
        assert!(written.len() > 20, "too few leaves to say anything: {}", written.len());

        let mut replayed = blam_tags::TagFile::new(schema).unwrap();
        for (path, text) in &written {
            set(&ctx, &mut replayed, path, text);
        }
        let default = blam_tags::TagFile::new(schema).unwrap();
        let mut changed = 0usize;
        for (path, text) in &written {
            let value = |tag: &blam_tags::TagFile| tag.root().field_path(path).and_then(|field| field.value());
            assert_eq!(value(&replayed), value(&original), "{path} = {text:?} came back different");
            changed += usize::from(value(&replayed) != value(&default));
        }
        assert!(changed > 20, "the replay carried too few non-default values: {changed}");
    }
}
