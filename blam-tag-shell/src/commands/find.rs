//! `find` — deep value search across a directory of tags.
//!
//! Walks every tag under the given root (in parallel via rayon) and
//! prints every field whose formatted value matches the query. Data blobs
//! and custom fields are skipped: their text is only their size
//! (`data [N bytes]`), so a query like `bytes` would match every one of them
//! and their content could never be found.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use blam_tags::{TagField, TagFieldData};
use rayon::prelude::*;
use regex::Regex;
use serde_json::json;

use crate::context::CliContext;
use crate::format::format_value;
use crate::walk::{walk, FieldVisitor};

/// Filters threaded into [`run`] from the `find` subcommand's clap
/// args. Bundle so the function signature doesn't grow with every
/// new flag. Whatever the filters, data and custom fields are never
/// searched (see the module doc).
pub struct FindFilters {
    /// Restrict the walk to tags of one group, by long name (`"weapon"`) or
    /// 4-character tag (`"weap"`), matched against the file extension.
    pub group: Option<String>,
    /// Only match against fields whose name matches this regex.
    pub field_name: Option<String>,
    /// Treat the `query` string as a regex instead of a substring.
    pub regex: bool,
    /// Emit JSON instead of human-readable output.
    pub json: bool,
    /// Fail the command on any unreadable tag (vs warn-and-continue).
    pub strict: bool,
}

pub fn run(ctx: &CliContext, dir: &str, query: &str, filters: &FindFilters) -> Result<()> {
    let value_re = if filters.regex {
        Some(Regex::new(query).context("invalid regex query")?)
    } else {
        None
    };
    let field_name_re = filters
        .field_name
        .as_deref()
        .map(Regex::new)
        .transpose()
        .context("invalid --field-name regex")?;

    let mut tag_paths = Vec::new();
    // A mistyped folder would otherwise find nothing and exit 0, which reads
    // as "no matches".
    if !Path::new(dir).is_dir() {
        anyhow::bail!("`{dir}` is not a directory");
    }
    crate_walk_dir(Path::new(dir), &mut tag_paths)?;
    // `read_dir` order is the filesystem's; sorted, the output diffs cleanly
    // between machines.
    tag_paths.sort();
    // `--group` by file extension, before anything is read, as `list` does
    // (accepting the long name or the 4-character tag).
    if let Some(group) = filters.group.as_deref() {
        let extension = super::list::resolve_group(ctx, group)?;
        tag_paths.retain(|path| {
            path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case(&extension))
        });
    }

    let per_tag: Vec<Result<Vec<Hit>>> = tag_paths
        .par_iter()
        .map(|path| search_tag(ctx, path, query, value_re.as_ref(), field_name_re.as_ref(), filters.strict))
        .collect();
    let mut hits: Vec<Hit> = Vec::new();
    for r in per_tag {
        hits.extend(r?);
    }

    if filters.json {
        let arr: Vec<_> = hits
            .iter()
            .map(|h| {
                json!({
                    "tag": h.tag.to_string_lossy(),
                    "field": h.field_path,
                    "value": h.value,
                })
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&arr)?);
    } else {
        for hit in &hits {
            println!("{} :: {} = {}", hit.tag.display(), hit.field_path, hit.value);
        }
    }

    Ok(())
}

struct Hit {
    tag: PathBuf,
    field_path: String,
    value: String,
}

fn search_tag(
    ctx: &CliContext,
    path: &Path,
    query: &str,
    value_re: Option<&Regex>,
    field_name_re: Option<&Regex>,
    strict: bool,
) -> Result<Vec<Hit>> {
    // Through the context's reader, so classic (CE / H2) tags are searched
    // rather than skipped.
    let tag = match ctx.read_tag_file(path) {
        Ok(t) => t,
        Err(e) => {
            if strict {
                return Err(e.context(format!("failed to read '{}'", path.display())));
            }
            return Ok(Vec::new());
        }
    };

    let mut visitor = FindVisitor {
        ctx,
        query,
        value_re,
        field_name_re,
        tag_path: path,
        hits: Vec::new(),
    };
    walk(tag.root(), &mut visitor);
    Ok(visitor.hits)
}

struct FindVisitor<'a> {
    ctx: &'a CliContext,
    query: &'a str,
    value_re: Option<&'a Regex>,
    field_name_re: Option<&'a Regex>,
    tag_path: &'a Path,
    hits: Vec<Hit>,
}

impl<'a> FieldVisitor for FindVisitor<'a> {
    fn visit_leaf(&mut self, path: &str, _depth: usize, field: TagField<'_>) {
        if let Some(re) = self.field_name_re
            && !re.is_match(field.name()) {
                return;
            }
        let Some(value) = field.value() else { return };
        if is_blob(&value) {
            return;
        }
        let formatted = format_value(self.ctx, &value, false);
        let matched = match self.value_re {
            Some(re) => re.is_match(&formatted),
            None => formatted.contains(self.query),
        };
        if matched {
            self.hits.push(Hit {
                tag: self.tag_path.to_path_buf(),
                field_path: path.to_string(),
                value: formatted,
            });
        }
    }
}

/// A data blob or custom field, whose formatted text is only its size.
fn is_blob(value: &TagFieldData) -> bool {
    matches!(value, TagFieldData::Data(_) | TagFieldData::Custom(_))
}

fn crate_walk_dir(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.is_dir() {
        return Ok(());
    }
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            crate_walk_dir(&path, out)?;
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && name == ".DS_Store" {
                continue;
            }
        out.push(path);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A blob formats as `data [N bytes]`, so searching it matched every blob
    /// for `bytes` and never its content; blobs are left out of the search.
    #[test]
    fn data_and_custom_fields_are_not_searched() {
        assert!(is_blob(&TagFieldData::Data(vec![1, 2, 3])));
        assert!(is_blob(&TagFieldData::Custom(vec![0; 4])));
        assert!(!is_blob(&TagFieldData::String("bytes".to_owned())));
    }
}
