//! `check` — integrity validator.
//!
//! Walks every field and reports the issues that are cheap to detect
//! without extra schema plumbing:
//!
//! - **Enum out of range** — the stored int didn't resolve to a
//!   named variant. A symptom of schema drift or a hand-edited tag.
//! - **Unknown flag bits** — bits in the mask that aren't covered by
//!   any declared flag name.
//! - **Non-finite reals** — `NaN` or `±inf` in any real/angle/slider
//!   /fraction field. Invariably a bug upstream.
//! - **Missing tag references** — when `--tags-root DIR` is supplied,
//!   we check that each tag_reference points at a file on disk (the
//!   group's own extension with `--game`, else any extension). Without
//!   `--tags-root` this check is skipped, and asking for it by name with
//!   `--only` is an error.
//!
//! `--only <kinds>` restricts to a comma-separated list of
//! `enum,flag,real,reference`.
//!
//! `--strict` makes the process exit non-zero on any finding, for
//! CI use.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use blam_tags::{TagField, TagFieldData};
use serde_json::json;

use crate::context::CliContext;
use crate::walk::{walk, FieldVisitor};

/// One category of finding [`run`] can surface. The `--only` flag
/// narrows the report to a subset; default is all four.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CheckKind {
    /// Enum value didn't resolve to a named variant.
    Enum,
    /// Flag bits set without a declared name.
    Flag,
    /// Non-finite (`NaN` / `±inf`) real value.
    Real,
    /// Tag reference that doesn't resolve to a file under the
    /// supplied tags root.
    Reference,
}

impl CheckKind {
    fn all() -> HashSet<CheckKind> {
        [CheckKind::Enum, CheckKind::Flag, CheckKind::Real, CheckKind::Reference]
            .into_iter().collect()
    }

    fn parse(s: &str) -> Result<CheckKind> {
        Ok(match s.trim() {
            "enum" | "enums" => CheckKind::Enum,
            "flag" | "flags" => CheckKind::Flag,
            "real" | "reals" => CheckKind::Real,
            "reference" | "references" | "ref" | "refs" => CheckKind::Reference,
            other => anyhow::bail!("unknown check kind '{other}' (expected: enum, flag, real, reference)"),
        })
    }

    fn label(self) -> &'static str {
        match self {
            CheckKind::Enum => "enum",
            CheckKind::Flag => "flag",
            CheckKind::Real => "real",
            CheckKind::Reference => "reference",
        }
    }
}

fn parse_only(raw: Option<&str>) -> Result<HashSet<CheckKind>> {
    let Some(raw) = raw else { return Ok(CheckKind::all()) };
    raw.split(',').map(CheckKind::parse).collect()
}

pub fn run(
    ctx: &mut CliContext,
    tags_root: Option<&str>,
    only: Option<&str>,
    json_output: bool,
    strict: bool,
) -> Result<()> {
    let kinds = parse_only(only)?;
    let tags_root = tags_root.map(PathBuf::from);
    // Asked for by name, a check that cannot run is an error, not a clean
    // result (in CI under `--strict` it would be a gate that always passes).
    if only.is_some() && kinds.contains(&CheckKind::Reference) && tags_root.is_none() {
        anyhow::bail!("the reference check needs `--tags-root DIR` to know where the tags are");
    }

    let loaded = ctx.loaded("check")?;
    // Under REPL navigation, the struct navigated to, as every tag command.
    let root = if ctx.nav.is_empty() {
        loaded.tag.root()
    } else {
        let here = ctx.resolve_path("");
        loaded.tag.root().descend(&here).with_context(|| format!("nav path '{here}' does not resolve"))?
    };

    let mut visitor = CheckVisitor {
        enabled: &kinds,
        findings: Vec::new(),
    };
    walk(root, &mut visitor);
    let mut findings = visitor.findings;

    // Reference disk-existence is cheaper as a single post-pass: we
    // can dedupe candidates (many refs point at the same target) and
    // share one `read_dir` per folder across them.
    if kinds.contains(&CheckKind::Reference) {
        match &tags_root {
            Some(root) => check_references_on_disk(&loaded.tag, &ctx.tag_index, root, &mut findings),
            None if !json_output => println!("(reference check skipped: no --tags-root)"),
            None => {}
        }
    }

    emit(&findings, json_output)?;

    if strict && !findings.is_empty() {
        anyhow::bail!("{} finding(s)", findings.len());
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct Finding {
    path: String,
    kind: CheckKind,
    detail: String,
}

struct CheckVisitor<'a> {
    enabled: &'a HashSet<CheckKind>,
    findings: Vec<Finding>,
}

impl<'a> FieldVisitor for CheckVisitor<'a> {
    fn visit_leaf(&mut self, path: &str, _depth: usize, field: TagField<'_>) {
        let Some(value) = field.value() else { return };

        match &value {
            TagFieldData::CharEnum { value: v, name: None }
                if self.enabled.contains(&CheckKind::Enum) =>
            {
                self.findings.push(Finding {
                    path: path.to_string(),
                    kind: CheckKind::Enum,
                    detail: format!("{v} is not a declared variant"),
                });
            }
            TagFieldData::ShortEnum { value: v, name: None }
                if self.enabled.contains(&CheckKind::Enum) =>
            {
                self.findings.push(Finding {
                    path: path.to_string(),
                    kind: CheckKind::Enum,
                    detail: format!("{v} is not a declared variant"),
                });
            }
            TagFieldData::LongEnum { value: v, name: None }
                if self.enabled.contains(&CheckKind::Enum) =>
            {
                self.findings.push(Finding {
                    path: path.to_string(),
                    kind: CheckKind::Enum,
                    detail: format!("{v} is not a declared variant"),
                });
            }

            TagFieldData::ByteFlags { value: v, names }
                if self.enabled.contains(&CheckKind::Flag) =>
            {
                if let Some(extra) = extra_bits(*v as u64, names) {
                    self.findings.push(Finding {
                        path: path.to_string(),
                        kind: CheckKind::Flag,
                        detail: format!("bits 0x{:02X} set without a declared name", extra),
                    });
                }
            }
            TagFieldData::WordFlags { value: v, names }
                if self.enabled.contains(&CheckKind::Flag) =>
            {
                if let Some(extra) = extra_bits(*v as u64, names) {
                    self.findings.push(Finding {
                        path: path.to_string(),
                        kind: CheckKind::Flag,
                        detail: format!("bits 0x{:04X} set without a declared name", extra),
                    });
                }
            }
            TagFieldData::LongFlags { value: v, names }
                if self.enabled.contains(&CheckKind::Flag) =>
            {
                if let Some(extra) = extra_bits(*v as u32 as u64, names) {
                    self.findings.push(Finding {
                        path: path.to_string(),
                        kind: CheckKind::Flag,
                        detail: format!("bits 0x{:08X} set without a declared name", extra),
                    });
                }
            }

            other if self.enabled.contains(&CheckKind::Real) => {
                if let Some(components) = real_components(other)
                    && let Some((at, f)) = components.iter().enumerate().find(|(_, f)| !f.is_finite())
                {
                    let detail = if components.len() == 1 {
                        format!("value is {f}")
                    } else {
                        format!("component {at} is {f}")
                    };
                    self.findings.push(Finding { path: path.to_string(), kind: CheckKind::Real, detail });
                }
            }

            _ => {}
        }
    }
}

/// Every real a field holds: one for a scalar, each component of a point,
/// vector, plane, angle set, real color or bounds. Bad imports leave their
/// NaNs in positions, normals and rotations more than in scalars.
fn real_components(value: &TagFieldData) -> Option<Vec<f32>> {
    use TagFieldData as D;
    Some(match value {
        D::Angle(f) | D::Real(f) | D::RealSlider(f) | D::RealFraction(f) => vec![*f],
        D::RealPoint2d(p) => vec![p.x, p.y],
        D::RealPoint3d(p) => vec![p.x, p.y, p.z],
        D::RealVector2d(v) => vec![v.i, v.j],
        D::RealVector3d(v) => vec![v.i, v.j, v.k],
        D::RealQuaternion(q) => vec![q.i, q.j, q.k, q.w],
        D::RealEulerAngles2d(e) => vec![e.yaw, e.pitch],
        D::RealEulerAngles3d(e) => vec![e.yaw, e.pitch, e.roll],
        D::RealPlane2d(p) => vec![p.i, p.j, p.d],
        D::RealPlane3d(p) => vec![p.i, p.j, p.k, p.d],
        D::RealRgbColor(c) => vec![c.red, c.green, c.blue],
        D::RealArgbColor(c) => vec![c.alpha, c.red, c.green, c.blue],
        D::RealHsvColor(c) => vec![c.hue, c.saturation, c.value],
        D::RealAhsvColor(c) => vec![c.alpha, c.hue, c.saturation, c.value],
        D::AngleBounds(b) | D::RealBounds(b) | D::FractionBounds(b) => vec![b.lower, b.upper],
        _ => return None,
    })
}

/// Return the bits that are set in `value` but not covered by any
/// declared name, or `None` if every set bit has a name.
fn extra_bits(value: u64, names: &[(u32, String)]) -> Option<u64> {
    let declared: u64 = names.iter().map(|(bit, _)| 1u64 << bit).fold(0, |a, b| a | b);
    let extra = value & !declared;
    (extra != 0).then_some(extra)
}

/// Reference-existence pass. The library stores references as
/// `group:backslash\path` with no extension, but on disk the file has a
/// descriptive extension (`.biped`, `.model_animation_graph`, …). With
/// `--game` the group names that extension, and the exact file must exist
/// (Halo keeps `elite.biped`, `elite.model` and `elite.render_model` side by
/// side, so any file with the stem would hide a missing one). Without it,
/// any file with the stem counts, and the finding says the group was not
/// checked. Names compare ignoring case, as the Windows tools do.
fn check_references_on_disk(
    tag: &blam_tags::TagFile,
    tag_index: &blam_tags::text::TagNameIndex,
    tags_root: &Path,
    findings: &mut Vec<Finding>,
) {
    struct RefCollector {
        refs: Vec<(String, u32, String)>,
    }
    impl FieldVisitor for RefCollector {
        fn visit_leaf(&mut self, path: &str, _depth: usize, field: TagField<'_>) {
            if let Some(TagFieldData::TagReference(r)) = field.value()
                && let Some((group, p)) = r.group_tag_and_name
                // A classic unset reference keeps its group with an empty
                // path; it names no file.
                && !p.is_empty()
            {
                self.refs.push((path.to_string(), group, p));
            }
        }
    }
    let mut collector = RefCollector { refs: Vec::new() };
    walk(tag.root(), &mut collector);

    let mut listings = DirListings::default();
    let mut seen_missing: BTreeSet<(u32, String)> = BTreeSet::new();
    for (field_path, group, stem_raw) in collector.refs {
        // Normalize Halo's `\` separator.
        let rel: PathBuf = stem_raw.split('\\').collect();
        let abs = tags_root.join(&rel);
        let parent = abs.parent().unwrap_or(tags_root);
        let stem = abs.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let extension = tag_index.name_for(group);

        let exists = match extension {
            Some(extension) => listings.has(parent, &format!("{stem}.{extension}")),
            None => listings.has_stem(parent, stem),
        };
        if !exists && seen_missing.insert((group, stem_raw.clone())) {
            let detail = match extension {
                Some(extension) => format!("no file '{stem_raw}.{extension}' under {}", tags_root.display()),
                None => format!(
                    "no file with stem '{stem_raw}' under {} (group not checked: no --game)",
                    tags_root.display()
                ),
            };
            findings.push(Finding { path: field_path, kind: CheckKind::Reference, detail });
        }
    }
}

/// Each folder's file names, lowercased, read once however many references
/// point into it.
#[derive(Default)]
struct DirListings {
    folders: HashMap<PathBuf, HashSet<String>>,
}

impl DirListings {
    fn names(&mut self, folder: &Path) -> &HashSet<String> {
        self.folders.entry(folder.to_path_buf()).or_insert_with(|| {
            fs::read_dir(folder)
                .map(|entries| {
                    entries
                        .flatten()
                        .filter_map(|e| e.file_name().to_str().map(str::to_ascii_lowercase))
                        .collect()
                })
                .unwrap_or_default()
        })
    }

    /// Whether `folder` holds a file named `name`, ignoring case.
    fn has(&mut self, folder: &Path, name: &str) -> bool {
        self.names(folder).contains(&name.to_ascii_lowercase())
    }

    /// Whether `folder` holds any `stem.<extension>` file, ignoring case.
    fn has_stem(&mut self, folder: &Path, stem: &str) -> bool {
        let needle = format!("{}.", stem.to_ascii_lowercase());
        self.names(folder).iter().any(|name| name.starts_with(&needle))
    }
}

fn emit(findings: &[Finding], json_output: bool) -> Result<()> {
    if json_output {
        let arr: Vec<_> = findings
            .iter()
            .map(|f| json!({
                "path": f.path,
                "kind": f.kind.label(),
                "detail": f.detail,
            }))
            .collect();
        println!("{}", serde_json::to_string_pretty(&arr).context("json serialize")?);
    } else if findings.is_empty() {
        println!("clean — no issues found");
    } else {
        for f in findings {
            println!("[{}] {}: {}", f.kind.label(), f.path, f.detail);
        }
        println!();
        println!("{} finding(s)", findings.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_nan_in_a_composite_real_is_found() {
        let q = TagFieldData::RealQuaternion(blam_tags::math::RealQuaternion { i: 0.0, j: f32::NAN, k: 0.0, w: 1.0 });
        let components = real_components(&q).expect("a quaternion holds reals");
        assert!(components.iter().any(|f| !f.is_finite()));
        assert!(real_components(&TagFieldData::LongInteger(1)).is_none());
    }

    #[test]
    fn a_folder_is_listed_once_and_names_match_ignoring_case() {
        let dir = std::env::temp_dir().join(format!("blam-shell-check-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("Elite.Model"), b"").unwrap();
        let mut listings = DirListings::default();
        assert!(listings.has(&dir, "elite.model"));
        assert!(!listings.has(&dir, "elite.render_model"), "a sibling with the stem is not the file");
        assert!(listings.has_stem(&dir, "ELITE"));
        assert_eq!(listings.folders.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
