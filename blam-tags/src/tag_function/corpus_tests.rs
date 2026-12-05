//! A digest of every function blob in the Halo 3, ODST, Reach and Halo 4
//! kits: as parsed and written back, as rebuilt from the parsed curves, as
//! byte-swapped to big-endian and back, and as evaluated; and of every Reach
//! shader's functions after `version_update`. Written one line per blob to the
//! file `BLAM_FUNCTION_DIGEST` names, so two builds of the codec can be
//! compared blob by blob.
//!
//! Run with the kit variables set:
//!   BLAM_FUNCTION_DIGEST=/tmp/digest.tsv cargo test --release -p blam-tags \
//!     a_function_corpus_digest -- --ignored

use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

use crate::api::TagStruct;
use crate::TagFile;

use super::{swap_function_definition, BlobFunction};

fn digest(bytes: Option<&[u8]>) -> String {
    match bytes {
        None => "-".to_owned(),
        Some(bytes) => {
            let mut hasher = DefaultHasher::new();
            bytes.hash(&mut hasher);
            format!("{:016x}", hasher.finish())
        }
    }
}

/// The blob in the other byte order: `swap_function_definition` run the other
/// way, the structure read from the little-endian side. A reference written
/// out here, kept apart from the codec it checks.
fn to_big_endian(data: &[u8]) -> Option<Vec<u8>> {
    use super::{FunctionFlags, FunctionType};
    fn swap(bytes: &mut [u8]) {
        for word in bytes.chunks_exact_mut(4) {
            word.reverse();
        }
    }
    let word = |bytes: &[u8], at: usize| -> Option<i32> {
        Some(i32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?))
    };
    if data.len() < 32 || data.len() > 4096 || !data.len().is_multiple_of(4) {
        return None;
    }
    let ftype = FunctionType::from_byte(data[0])?;
    let flags = FunctionFlags(data[1]);
    let compact_total = usize::try_from(word(data, 28)?).ok()?;
    let compact_end = 32 + compact_total;
    if compact_end > data.len() || !compact_total.is_multiple_of(4) {
        return None;
    }
    let fixed = |t| match t {
        FunctionType::Identity | FunctionType::Constant => Some(0usize),
        FunctionType::Transition | FunctionType::Exponent => Some(12),
        FunctionType::Periodic => Some(20),
        FunctionType::Linear => Some(8),
        FunctionType::Spline => Some(16),
        FunctionType::Spline2 => Some(28),
        FunctionType::LinearKey => Some(80),
        _ => None,
    };
    let has_compact = !matches!(ftype, FunctionType::Constant | FunctionType::Identity);
    let graphs = if flags.is_ranged() && has_compact { 2 } else { 1 };
    if let Some(each) = fixed(ftype)
        && compact_total != each * graphs
    {
        return None;
    }
    let index_first = matches!(ftype, FunctionType::Transition | FunctionType::Periodic);
    let mut out = data.to_vec();
    swap(&mut out[4..32]);
    if ftype == FunctionType::MultiSpline {
        let mut offset = 32;
        while offset + 4 <= compact_end {
            let count = word(data, offset)?;
            if !(1..=16).contains(&count) {
                return None;
            }
            out[offset..offset + 4].reverse();
            offset += 4;
            for _ in 0..count {
                let body = match FunctionType::from_byte(*data.get(offset)?) {
                    Some(FunctionType::Linear) => 8,
                    Some(FunctionType::Spline) => 16,
                    Some(FunctionType::Spline2) => 28,
                    _ => return None,
                };
                let end = offset + 8 + body;
                if end > compact_end {
                    return None;
                }
                out[offset + 4..offset + 8].reverse();
                swap(&mut out[offset + 8..end]);
                offset = end;
            }
        }
        if offset != compact_end {
            return None;
        }
    } else {
        let start = if index_first && compact_total >= 4 { 36 } else { 32 };
        swap(&mut out[start.min(compact_end)..compact_end]);
    }
    if out.len() > compact_end {
        let each = match ftype {
            FunctionType::Transition | FunctionType::Exponent => 12,
            FunctionType::Periodic => 20,
            FunctionType::MultiSpline => 148,
            _ => return None,
        };
        let wanted = each * graphs;
        if out.len() - compact_end < wanted {
            return None;
        }
        out.truncate(compact_end + wanted);
        for chunk in out[compact_end..].chunks_exact_mut(each) {
            if ftype == FunctionType::MultiSpline {
                chunk[..4].reverse();
                for part in chunk[4..].chunks_exact_mut(36) {
                    swap(&mut part[4..]);
                }
            } else {
                swap(&mut chunk[if index_first { 4 } else { 0 }..]);
            }
        }
    }
    Some(out)
}

/// `bytes` with every byte the layout leaves unused set to zero: the header's
/// fourth byte, the three after a transition or periodic index (in every
/// compact and every editor struct), and the three after a multi_part part's
/// type. What a writer that does not keep them would have written.
fn without_padding(bytes: &[u8]) -> Vec<u8> {
    use super::FunctionType;
    let mut out = bytes.to_vec();
    if out.len() < 32 {
        return out;
    }
    out[3] = 0;
    let compact_end = 32 + usize::try_from(i32::from_le_bytes(out[28..32].try_into().unwrap())).unwrap_or(0);
    match FunctionType::from_byte(out[0]) {
        Some(FunctionType::Transition | FunctionType::Periodic) => {
            let each = if out[0] == FunctionType::Transition as u8 { 12 } else { 20 };
            let mut at = 32;
            while at + each <= out.len() {
                out[at + 1..at + 4].fill(0);
                at += each;
            }
        }
        Some(FunctionType::MultiSpline) => {
            let mut at = 32;
            while at + 4 <= compact_end.min(out.len()) {
                let count = i32::from_le_bytes(out[at..at + 4].try_into().unwrap());
                at += 4;
                for _ in 0..count.clamp(0, 16) {
                    if at + 8 > out.len() {
                        return out;
                    }
                    let body = match FunctionType::from_byte(out[at]) {
                        Some(FunctionType::Linear) => 8,
                        Some(FunctionType::Spline) => 16,
                        Some(FunctionType::Spline2) => 28,
                        _ => return out,
                    };
                    out[at + 1..at + 4].fill(0);
                    at += 8 + body;
                }
            }
        }
        _ => {}
    }
    out
}

/// One line for one blob: as written back, as rebuilt (and so again with its
/// unused bytes zeroed), swapped to big-endian, swapped back, and its values at
/// a few inputs.
fn blob_line(data: &[u8]) -> String {
    let parsed = BlobFunction::parse(data);
    let written = parsed.as_ref().ok().map(BlobFunction::to_bytes);
    let rebuilt = parsed.as_ref().ok().map(|function| {
        let mut function = function.clone();
        // No flag: only forces the rebuild from the parsed curves.
        function.set_flag(0, true);
        function.to_bytes()
    });
    let big = to_big_endian(data);
    let back = big.as_deref().and_then(swap_function_definition);
    let mut values = Vec::new();
    if let Ok(function) = &parsed {
        for input in [0.0f32, 0.1, 0.37, 0.5, 0.83, 1.0, 1.7] {
            for range in [0.0f32, 0.6, 1.0] {
                values.extend_from_slice(&function.evaluate(input, range).to_bits().to_le_bytes());
                let color = function.evaluate_color(input, range);
                for channel in [color.red, color.green, color.blue] {
                    values.extend_from_slice(&channel.to_bits().to_le_bytes());
                }
            }
        }
        values.push(u8::from(function.is_constant()));
    }
    let unpadded = rebuilt.as_deref().map(without_padding);
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}",
        digest(written.as_deref()),
        digest(rebuilt.as_deref()),
        digest(unpadded.as_deref()),
        digest(big.as_deref()),
        digest(back.as_deref()),
        digest(parsed.is_ok().then_some(&values[..])),
    )
}

fn functions_in(value: TagStruct<'_>, trail: &str, out: &mut Vec<(String, Vec<u8>)>) {
    for field in value.fields_all() {
        let here = format!("{trail}/{}", field.name());
        if field.is_function_data()
            && let Some(data) = field.as_data()
            && !data.is_empty()
        {
            out.push((here.clone(), data.to_vec()));
        }
        if let Some(nested) = field.as_struct() {
            functions_in(nested, &here, out);
        } else if let Some(block) = field.as_block() {
            for (i, element) in block.iter().enumerate() {
                functions_in(element, &format!("{here}[{i}]"), out);
            }
        } else if let Some(array) = field.as_array() {
            for (i, element) in array.iter().enumerate() {
                functions_in(element, &format!("{here}[{i}]"), out);
            }
        }
    }
}

fn kit_lines(tags: &Path, label: &str) -> Vec<String> {
    let mut files: Vec<PathBuf> = crate::convert::walk_files(tags);
    files.sort();
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    // Files are taken one at a time from a shared counter: a few tags (big
    // scenarios) take far longer than the rest, and fixed chunks would leave
    // one thread walking them alone.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut lines: Vec<String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut lines = Vec::new();
                    loop {
                        let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(path) = files.get(at) else { break };
                        let Ok(tag) = TagFile::read(path) else { continue };
                        let mut found = Vec::new();
                        functions_in(tag.root(), "", &mut found);
                        let name = path.strip_prefix(tags).unwrap_or(path).display().to_string();
                        for (field, data) in found {
                            lines.push(format!("{label}\t{name}{field}\t{}", blob_line(&data)));
                        }
                    }
                    lines
                })
            })
            .collect();
        handles.into_iter().flat_map(|handle| handle.join().unwrap()).collect()
    });
    lines.sort();
    lines
}

/// Every Reach shader's function blobs after `version_update`.
fn version_update_lines(tags: &Path) -> Vec<String> {
    use crate::render_method::{RenderMethod, RenderMethodDefinition};
    let Ok(definition) = TagFile::read(tags.join("shaders/shader.render_method_definition")) else {
        return Vec::new();
    };
    let Ok(definition) = RenderMethodDefinition::from_tag(&definition) else { return Vec::new() };
    let mut lines = Vec::new();
    for path in crate::convert::walk_files(tags) {
        if path.extension().is_none_or(|e| e != "shader") {
            continue;
        }
        let Ok(tag) = TagFile::read(&path) else { continue };
        let Ok(mut shader) = RenderMethod::from_tag(&tag) else { continue };
        let before = shader.version;
        shader.version_update(&definition);
        let name = path.strip_prefix(tags).unwrap_or(&path).display().to_string();
        let mut line = format!("update\t{name}\t{before}->{}", shader.version);
        for parameter in &shader.parameters {
            for animated in &parameter.animated_parameters {
                let bytes = animated.function.as_ref().map(crate::TagFunction::to_bytes);
                let _ = write!(line, "\t{}:{}", parameter.parameter_name, digest(bytes.as_deref()));
            }
            let _ = write!(line, "\t{}={:08x}", parameter.parameter_name, parameter.real_parameter.to_bits());
        }
        let _ = write!(line, "\t{:?}", shader.options);
        lines.push(line);
    }
    lines.sort();
    lines
}

#[test]
#[ignore = "walks four editing kits; set BLAM_FUNCTION_DIGEST and the kit variables"]
fn a_function_corpus_digest() {
    let Some(out) = std::env::var_os("BLAM_FUNCTION_DIGEST") else {
        eprintln!("skipping: set BLAM_FUNCTION_DIGEST");
        return;
    };
    let mut text = String::new();
    for (var, label) in [
        ("BLAM_TEST_H3EK", "h3"),
        (crate::test_kits::ODST_KIT, "odst"),
        ("BLAM_TEST_HREK", "reach"),
        ("BLAM_TEST_H4EK", "h4"),
    ] {
        let Some(tags) = crate::test_kits::kit_tags(var) else { continue };
        let lines = kit_lines(&tags, label);
        eprintln!("{label}: {} function blobs", lines.len());
        for line in lines {
            text.push_str(&line);
            text.push('\n');
        }
        if label == "reach" {
            for line in version_update_lines(&tags) {
                text.push_str(&line);
                text.push('\n');
            }
        }
    }
    std::fs::write(out, text).unwrap();
}
