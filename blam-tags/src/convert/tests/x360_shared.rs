//! Helpers the Xbox 360 cache tests share with the `reach_x360_probe` example,
//! which includes this file by path. Names resolve through the includer's
//! imports, so it uses no `crate::` paths.

use super::*;

/// The Halo Reach July 2011 tags build this was developed against.
///
/// Not a fixture that can be committed — it is a 27 GB game build. Every
/// test here says so and returns rather than failing, which is the same
/// bargain the kit-backed tests make.
pub(super) fn reach_x360_cache() -> Option<MonolithicCache> {
    let root = std::env::var("BLAM_TEST_REACH_X360_CACHE").ok()?;
    let root = PathBuf::from(root);
    if !root.join("blob_index.dat").is_file() {
        return None;
    }
    MonolithicCache::open(&root).ok()
}

/// The kit folder the ManagedBlam probe's tags are written under.
pub(super) const PROBE_FOLDER: &str = "zz_baboon_probe";

/// How deep [`diff_structs`] descends before it reports a subtree as not
/// compared rather than walking it.
const DIFF_DEPTH_LIMIT: usize = 12;

/// Every difference between a converted struct and the kit's copy, one
/// line per difference, as `path: detail`.
///
/// Fields pair by clean name and occurrence, so a struct that repeats a
/// name compares each occurrence with its own counterpart, and a field
/// either side has alone is reported. `DIFF_CEILING` (read once) caps the
/// list; hitting the cap, or the depth limit, is reported rather than
/// passing for "identical".
pub(super) fn diff_structs(
    path: &str,
    ours: &TagStruct<'_>,
    theirs: &TagStruct<'_>,
    out: &mut Vec<String>,
    depth: usize,
) {
    let ceiling: usize = std::env::var("DIFF_CEILING")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4000);
    diff_struct_fields(path, ours, theirs, out, depth, ceiling);
    if out.len() >= ceiling {
        out.push(format!("{path}: stopped after {ceiling} difference(s); set DIFF_CEILING to see more"));
    }
}

/// A struct's fields keyed by clean name and occurrence, in order.
fn occurrence_keyed_fields<'a>(fields: &TagStruct<'a>) -> Vec<((String, usize), TagField<'a>)> {
    let mut seen: std::collections::HashMap<String, usize> = Default::default();
    fields
        .fields()
        .map(|field| {
            let name = field.clean_name().into_owned();
            let slot = seen.entry(name.clone()).or_default();
            let key = (name, *slot);
            *slot += 1;
            (key, field)
        })
        .collect()
}

fn diff_struct_fields(
    path: &str,
    ours: &TagStruct<'_>,
    theirs: &TagStruct<'_>,
    out: &mut Vec<String>,
    depth: usize,
    ceiling: usize,
) {
    if out.len() >= ceiling {
        return;
    }
    if depth > DIFF_DEPTH_LIMIT {
        out.push(format!("{path}: deeper than {DIFF_DEPTH_LIMIT} levels, not compared"));
        return;
    }
    let label = |(name, occurrence): &(String, usize)| {
        let name = if *occurrence == 0 { name.clone() } else { format!("{name}#{occurrence}") };
        if path.is_empty() { name } else { format!("{path}/{name}") }
    };
    let ours_fields = occurrence_keyed_fields(ours);
    let theirs_fields = occurrence_keyed_fields(theirs);
    for (key, _) in &ours_fields {
        if !theirs_fields.iter().any(|(other, _)| other == key) {
            out.push(format!("{}: only in ours", label(key)));
        }
    }
    for (key, b) in &theirs_fields {
        if out.len() >= ceiling {
            return;
        }
        let here = label(key);
        let Some((_, a)) = ours_fields.iter().find(|(other, _)| other == key) else {
            out.push(format!("{here}: only in the kit's"));
            continue;
        };
        if let (Some(ab), Some(bb)) = (a.as_block(), b.as_block()) {
            if ab.len() != bb.len() {
                out.push(format!("{here}: {} element(s) vs {}", ab.len(), bb.len()));
                continue;
            }
            for i in 0..ab.len() {
                let (Some(ae), Some(be)) = (ab.element(i), bb.element(i)) else { continue };
                diff_struct_fields(&format!("{here}[{i}]"), &ae, &be, out, depth + 1, ceiling);
            }
            continue;
        }
        if let (Some(aa), Some(ba)) = (a.as_array(), b.as_array()) {
            if aa.len() != ba.len() {
                out.push(format!("{here}: {} array element(s) vs {}", aa.len(), ba.len()));
            }
            for i in 0..aa.len().min(ba.len()) {
                let (Some(ae), Some(be)) = (aa.element(i), ba.element(i)) else { continue };
                diff_struct_fields(&format!("{here}<{i}>"), &ae, &be, out, depth + 1, ceiling);
            }
            continue;
        }
        if let (Some(a_s), Some(b_s)) = (a.as_struct(), b.as_struct()) {
            diff_struct_fields(&here, &a_s, &b_s, out, depth + 1, ceiling);
            continue;
        }
        let (av, bv) = (a.value(), b.value());
        let (astr, bstr) = (format!("{av:?}"), format!("{bv:?}"));
        if astr != bstr {
            out.push(format!("{here}: {astr} vs {bstr}"));
        }
    }
}

/// Every file under a folder, depth first.
pub(super) fn collect_files(at: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(entries) = std::fs::read_dir(at) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// Every geometry struct under `value` whose meshes name a vertex buffer
/// it does not have, as `(highest index, buffer count)`.
///
/// Judged per geometry struct, because a tag can hold several and one with
/// more buffers must not hide another that names a missing one. Index 0
/// into no buffers is not counted: a settled kit mesh keeps the array and
/// zeroes it. Every element is walked.
pub(super) fn scan_geometry(value: &TagStruct<'_>, dangling: &mut Vec<(i128, usize)>, depth: usize) {
    if depth > 6 { return }
    if let Some(meshes) = value.field("meshes").and_then(|f| f.as_block())
        && value.field("runtime flags").is_some()
    {
        let mut buffers = 0usize;
        if let Some(resource) = value
            .field_path("api resource")
            .and_then(|f| f.as_resource())
            .and_then(|r| r.as_struct())
        {
            for name in ["pc vertex buffers", "xenon vertex buffers"] {
                if let Some(block) = resource.field(name).and_then(|f| f.as_block()) {
                    buffers = buffers.max(block.len());
                }
            }
        }
        let mut worst: i128 = -1;
        for i in 0..meshes.len() {
            let Some(mesh) = meshes.element(i) else { continue };
            if let Some(array) = mesh.field("vertex buffer indices").and_then(|f| f.as_array()) {
                for k in 0..array.len() {
                    if let Some(v) = array.element(k).and_then(|e| e.read_int_any("vertex buffer index")) {
                        worst = worst.max(v);
                    }
                }
            }
        }
        if worst > 0 && usize::try_from(worst).is_ok_and(|index| index >= buffers) {
            dangling.push((worst, buffers));
        }
    }
    for field in value.fields() {
        if let Some(nested) = field.as_struct() {
            scan_geometry(&nested, dangling, depth + 1);
        } else if let Some(block) = field.as_block() {
            for i in 0..block.len() {
                if let Some(e) = block.element(i) {
                    scan_geometry(&e, dangling, depth + 1);
                }
            }
        }
    }
}
