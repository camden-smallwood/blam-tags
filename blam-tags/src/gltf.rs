//! glTF 2.0 → JMS.
//!
//! The other half of importing Halo 3 geometry from formats Bungie's
//! tooling never supported. `tool.exe`'s own `fbx-to-jms` verb converts
//! FBX by building the importer's intermediate scene and then
//! **serialising it back out as JMS text** — text is the sanctioned seam,
//! not a workaround — so writing JMS is exactly what a new front end
//! should do. [`crate::jms::JmsFile::write`] is the finished back end;
//! this module is a front end onto it.
//!
//! glTF rather than FBX because `tool.exe` already covers FBX, and glTF
//! needs no SDK: it is JSON plus a binary blob, and the subset that
//! carries rigid and skinned meshes is small enough to read directly.
//!
//! # What is supported
//!
//! * `.glb` (binary container) and `.gltf` (JSON), with buffers inline,
//!   in a sibling `.bin`, or in a `data:` URI.
//! * `TRIANGLES` primitives. Other modes are refused rather than
//!   silently approximated.
//! * `POSITION`, `NORMAL`, `TEXCOORD_0`, `TEXCOORD_1`, `COLOR_0`,
//!   `JOINTS_0`, `WEIGHTS_0`. A primitive without `NORMAL` gets normals
//!   computed from its faces, as glTF requires of a reader.
//! * Skinning, with the bind pose taken from `inverseBindMatrices` where
//!   present, because that is the pose the skin was authored against —
//!   the node's current transform may be an animation frame.
//! * Nodes named `#something` become JMS **markers** rather than
//!   skeleton nodes, following Halo's own naming convention.
//!
//! Deliberately refused, with a named error rather than a guess: sparse
//! accessors, non-triangle primitives, more than four influences per
//! vertex (a second `JOINTS_1`/`WEIGHTS_1` set), and a skin without
//! `inverseBindMatrices`.
//!
//! Only the nodes the scene reaches are converted: a node in another
//! scene, or in none, has no placement to give it.
//!
//! # Two conversions that are not optional
//!
//! **Axes.** glTF is right-handed Y-up; Halo is right-handed Z-up. The
//! conversion is a +90° rotation about X — `(x, y, z) → (x, −z, y)` —
//! applied to positions, normals and node orientations alike. Its
//! determinant is +1, so winding order is preserved and no triangle
//! needs flipping. Skipping it lays every model on its side.
//!
//! **Scale.** JMS units are hundredths of a Halo world unit; the
//! importer multiplies by 0.01 on the way in. What a glTF file's units
//! *mean* is not recorded anywhere in the file, so this module will not
//! guess: [`GltfOptions::scale`] defaults to 1.0, meaning "the glTF is
//! already in JMS units". A model authored in metres against Halo's
//! 3.048 m world unit wants [`METRES_TO_JMS`].
//!
//! # What it cannot know
//!
//! JMS carries region and permutation per *material*, and glTF has no
//! such concept. Everything lands in one region and one permutation,
//! both named by [`GltfOptions`]. Split it afterwards with
//! [`crate::jms_split`], which is the piece that gets a big mesh past
//! `tool.exe`'s per-section limit.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};
use std::rc::Rc;

use serde_json::Value;

use crate::io::Endian;
use crate::io::slice;

use crate::jms::{JmsFile, JmsMarker, JmsMaterial, JmsNode, JmsTriangle, JmsVertex};
use crate::math::{RealPoint2d, RealPoint3d, RealQuaternion, RealVector3d};

/// Multiply glTF metres by this to get JMS units, assuming Halo's world
/// unit of 3.048 m (ten feet). `100 / 3.048`.
pub const METRES_TO_JMS: f32 = 32.808_4;

/// JMS node ceiling. Also `tool.exe`'s, and the engine's — u8 node maps.
pub const MAX_NODES: usize = 255;

/// How to interpret the glTF.
#[derive(Debug, Clone)]
pub struct GltfOptions {
    /// Multiplier applied to every position and translation. See the
    /// module docs — 1.0 means the file is already in JMS units.
    pub scale: f32,
    /// Rotate Y-up into Halo's Z-up. Leave on unless the source was
    /// already authored Z-up.
    pub y_up_to_z_up: bool,
    /// Permutation written into every material label.
    pub permutation: String,
    /// Region written into every material label.
    pub region: String,
}

impl Default for GltfOptions {
    fn default() -> Self {
        Self {
            scale: 1.0,
            y_up_to_z_up: true,
            permutation: "default".to_owned(),
            region: "default".to_owned(),
        }
    }
}

/// Why a glTF could not be converted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GltfError {
    /// Not a `.glb` container and not parseable as JSON.
    NotGltf(String),
    /// Structurally valid JSON that is missing something required.
    Malformed(String),
    /// A buffer could not be resolved — an external `.bin` that is not
    /// next to the `.gltf`, or an unsupported URI scheme.
    MissingBuffer(String),
    /// Present in the file, understood, and deliberately not handled.
    Unsupported(String),
    /// The result would not fit JMS or `tool.exe`.
    TooLarge(String),
    /// The `.gltf`/`.glb` itself could not be read from disk.
    Io(String),
}

impl std::fmt::Display for GltfError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotGltf(m) => write!(f, "not a glTF file: {m}"),
            Self::Malformed(m) => write!(f, "malformed glTF: {m}"),
            Self::MissingBuffer(m) => write!(f, "cannot resolve buffer: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported glTF feature: {m}"),
            Self::TooLarge(m) => write!(f, "{m}"),
            Self::Io(m) => write!(f, "cannot read glTF file: {m}"),
        }
    }
}

impl std::error::Error for GltfError {}

type R<T> = Result<T, GltfError>;

fn bad(m: impl Into<String>) -> GltfError {
    GltfError::Malformed(m.into())
}

/// Convert a glTF file to a JMS scene.
///
/// `base_dir` is where external `.bin` buffers are looked for; pass the
/// directory holding the `.gltf`. `None` refuses external buffers.
pub fn jms_from_gltf(bytes: &[u8], base_dir: Option<&Path>, opts: &GltfOptions) -> R<JmsFile> {
    let doc = Document::load(bytes, base_dir)?;
    doc.to_jms(opts)
}

/// Read a glTF from disk, resolving external buffers next to it.
pub fn jms_from_gltf_path(path: &Path, opts: &GltfOptions) -> R<JmsFile> {
    let bytes = std::fs::read(path)
        .map_err(|e| GltfError::Io(format!("{}: {e}", path.display())))?;
    jms_from_gltf(&bytes, path.parent(), opts)
}

// ---------------------------------------------------------------- document

struct Document {
    json: Value,
    /// Shared so that every URI-less buffer can point at the one GLB BIN
    /// chunk instead of each holding its own copy of it.
    buffers: Vec<Rc<[u8]>>,
}

/// Where an accessor's rows sit: its view's bytes, the stride between rows
/// and the first row's offset.
struct Rows<'a> {
    data: &'a [u8],
    stride: usize,
    base: usize,
}

/// The most rows an accessor without a buffer view (all zeros, by spec) may
/// claim. It has no bytes to bound its count by, so this does.
const MAX_UNVIEWED_ROWS: usize = 1 << 20;

/// Extensions this reader can honor when a file says it requires them.
/// `KHR_mesh_quantization` only widens the component types, which
/// `decode_component` already reads.
const SUPPORTED_REQUIRED_EXTENSIONS: &[&str] = &["KHR_mesh_quantization"];

impl Document {
    fn load(bytes: &[u8], base_dir: Option<&Path>) -> R<Self> {
        // GLB: 'glTF', version, total length, then length-tagged chunks.
        let (json_bytes, glb_bin) = if bytes.len() >= 12 && slice::bytes(bytes, 0, 4) == Ok(b"glTF") {
            let version = slice::u32_at(bytes, 4, Endian::Le).map_err(|_| bad("GLB header cut short"))?;
            if version != 2 {
                return Err(GltfError::Unsupported(format!("GLB version {version}, expected 2")));
            }
            let mut json = None;
            let mut bin = None;
            let mut at = 12usize;
            // A chunk header: its length and its kind.
            while let (Ok(len), Ok(kind)) = (slice::u32_at(bytes, at, Endian::Le), slice::bytes(bytes, at + 4, 4)) {
                let start = at + 8;
                let content = slice::bytes(bytes, start, len as usize).map_err(|_| {
                    if start.checked_add(len as usize).is_none() {
                        bad("GLB chunk overflows")
                    } else {
                        bad("GLB chunk runs past end of file")
                    }
                })?;
                match kind {
                    b"JSON" => json = Some(content.to_vec()),
                    b"BIN\0" => bin = Some(Rc::<[u8]>::from(content)),
                    _ => {} // unknown chunks are skippable by spec
                }
                let end = start + content.len();
                at = end + (4 - end % 4) % 4;
            }
            (json.ok_or_else(|| bad("GLB has no JSON chunk"))?, bin)
        } else {
            (bytes.to_vec(), None)
        };

        let json: Value = serde_json::from_slice(&json_bytes)
            .map_err(|e| GltfError::NotGltf(e.to_string()))?;
        if !json.is_object() {
            return Err(GltfError::NotGltf("top level is not an object".into()));
        }
        // A required extension changes what the accessors mean. Draco, the
        // common one, leaves each accessor's count but no buffer view, which
        // would otherwise read as every vertex at the origin.
        for name in arr(&json, "extensionsRequired").iter().filter_map(Value::as_str) {
            if !SUPPORTED_REQUIRED_EXTENSIONS.contains(&name) {
                return Err(GltfError::Unsupported(format!("required extension {name}")));
            }
        }

        // Resolve every buffer up front — a dangling one is a hard error,
        // not a surprise halfway through geometry.
        let mut buffers = Vec::new();
        for (i, buf) in arr(&json, "buffers").iter().enumerate() {
            let len = buf.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
            let data: Rc<[u8]> = match buf.get("uri").and_then(Value::as_str) {
                None => glb_bin
                    .clone()
                    .ok_or_else(|| bad(format!("buffer {i} has no uri and there is no BIN chunk")))?,
                Some(uri) if uri.starts_with("data:") => {
                    let payload = uri
                        .split_once(";base64,")
                        .map(|(_, b)| b)
                        .ok_or_else(|| GltfError::Unsupported(
                            "data: URI that is not ;base64,".into(),
                        ))?;
                    decode_base64(payload)
                        .ok_or_else(|| bad(format!("buffer {i} has invalid base64")))?
                        .into()
                }
                Some(uri) => {
                    let dir = base_dir.ok_or_else(|| {
                        GltfError::MissingBuffer(format!(
                            "buffer {i} is external ({uri}) but no base directory was given"
                        ))
                    })?;
                    let relative = percent_decode(uri);
                    if !stays_inside(Path::new(&relative)) {
                        return Err(GltfError::MissingBuffer(format!(
                            "buffer {i} ({uri}) points outside the glTF's folder"
                        )));
                    }
                    let path = dir.join(relative);
                    std::fs::read(&path)
                        .map_err(|e| GltfError::MissingBuffer(format!("{}: {e}", path.display())))?
                        .into()
                }
            };
            if data.len() < len {
                return Err(bad(format!(
                    "buffer {i} declares {len} bytes but only {} are available",
                    data.len()
                )));
            }
            buffers.push(data);
        }

        Ok(Self { json, buffers })
    }

    fn accessor(&self, index: usize) -> R<&Value> {
        arr(&self.json, "accessors")
            .get(index)
            .ok_or_else(|| bad(format!("accessor {index} does not exist")))
    }

    /// Read an accessor as rows of up to four floats, applying the
    /// `normalized` rule for integer component types.
    fn read_floats(&self, index: usize) -> R<Vec<[f32; 4]>> {
        let acc = self.accessor(index)?;
        if acc.get("sparse").is_some() {
            return Err(GltfError::Unsupported("sparse accessors".into()));
        }
        let comps = type_components(acc)?;
        let ctype = acc
            .get("componentType")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("accessor has no componentType"))? as u32;
        let normalized = acc.get("normalized").and_then(Value::as_bool).unwrap_or(false);
        let size = component_size(ctype)?;

        // An accessor with no bufferView reads as zeros, by spec.
        let (count, rows) = self.rows(index, acc, size * comps)?;
        let mut out = vec![[0.0f32; 4]; count];
        let Some(Rows { data, stride, base }) = rows else {
            return Ok(out);
        };

        for (i, row) in out.iter_mut().enumerate() {
            let at = base + i * stride;
            for (c, slot) in row.iter_mut().enumerate().take(comps) {
                let o = at + c * size;
                let raw = slice::bytes(data, o, size)
                    .map_err(|_| bad(format!("accessor {index} reads past its buffer view")))?;
                *slot = decode_component(ctype, raw, normalized)?;
            }
        }
        Ok(out)
    }

    /// Read an accessor as unsigned integers — indices and joint ids.
    fn read_uints(&self, index: usize) -> R<Vec<u32>> {
        let acc = self.accessor(index)?;
        if acc.get("sparse").is_some() {
            return Err(GltfError::Unsupported("sparse accessors".into()));
        }
        let comps = type_components(acc)?;
        let ctype = acc
            .get("componentType")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("accessor has no componentType"))? as u32;
        let size = component_size(ctype)?;

        let (count, rows) = self.rows(index, acc, size * comps)?;
        let mut out = vec![0u32; count * comps];
        let Some(Rows { data, stride, base }) = rows else {
            return Ok(out);
        };

        for i in 0..count {
            let at = base + i * stride;
            for c in 0..comps {
                let o = at + c * size;
                let raw = slice::bytes(data, o, size)
                    .map_err(|_| bad(format!("accessor {index} reads past its buffer view")))?;
                let short = |_| bad(format!("accessor {index} reads past its buffer view"));
                out[i * comps + c] = match ctype {
                    5120 => (slice::u8_at(raw, 0).map_err(short)? as i8).max(0) as u32,
                    5121 => slice::u8_at(raw, 0).map_err(short)? as u32,
                    5122 => slice::i16_at(raw, 0, Endian::Le).map_err(short)?.max(0) as u32,
                    5123 => slice::u16_at(raw, 0, Endian::Le).map_err(short)? as u32,
                    5125 => slice::u32_at(raw, 0, Endian::Le).map_err(short)?,
                    other => return Err(bad(format!("componentType {other} is not an integer"))),
                };
            }
        }
        Ok(out)
    }

    /// An accessor's row count and, when it has a buffer view, where its
    /// rows are. The count comes from the JSON, so it is checked against the
    /// bytes before anything is sized by it: every row of `element` bytes
    /// must lie inside the view. An accessor with no view reads as zeros and
    /// has no bytes to check against, so its count is capped instead; without
    /// either, a 200-byte file claiming a trillion rows aborted the process.
    fn rows(&self, index: usize, acc: &Value, element: usize) -> R<(usize, Option<Rows<'_>>)> {
        let count = acc.get("count").and_then(Value::as_u64).unwrap_or(0);
        let count = usize::try_from(count)
            .map_err(|_| bad(format!("accessor {index} has an impossible count {count}")))?;
        let Some(view_index) = acc.get("bufferView").and_then(Value::as_u64) else {
            if count > MAX_UNVIEWED_ROWS {
                return Err(GltfError::Unsupported(format!(
                    "accessor {index} has {count} rows and no buffer view (over {MAX_UNVIEWED_ROWS})"
                )));
            }
            return Ok((count, None));
        };
        let (data, stride) = self.view(view_index as usize, element)?;
        let base = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        if count > 0 {
            let fits = (count - 1)
                .checked_mul(stride)
                .and_then(|last| last.checked_add(base))
                .and_then(|last| last.checked_add(element))
                .is_some_and(|end| end <= data.len());
            if !fits {
                return Err(bad(format!(
                    "accessor {index} has {count} rows, which run past its buffer view"
                )));
            }
        }
        Ok((count, Some(Rows { data, stride, base })))
    }

    /// A buffer view's bytes, and the stride to walk it with.
    fn view(&self, index: usize, element: usize) -> R<(&[u8], usize)> {
        let view = arr(&self.json, "bufferViews")
            .get(index)
            .ok_or_else(|| bad(format!("bufferView {index} does not exist")))?;
        let buffer = view.get("buffer").and_then(Value::as_u64).unwrap_or(0) as usize;
        let offset = view.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let length = view.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
        let stride = view
            .get("byteStride")
            .and_then(Value::as_u64)
            .map(|s| s as usize)
            .unwrap_or(element)
            .max(1);
        let data = self
            .buffers
            .get(buffer)
            .ok_or_else(|| bad(format!("bufferView {index} points at missing buffer {buffer}")))?;
        let end = offset
            .checked_add(length)
            .filter(|e| *e <= data.len())
            .ok_or_else(|| bad(format!("bufferView {index} runs past its buffer")))?;
        Ok((&data[offset..end], stride))
    }
}

// ---------------------------------------------------------------- helpers

/// Whether a buffer URI names a file under the glTF's own folder. An
/// absolute path, a drive or root prefix, or a `..` would let a file name
/// any file on the machine and have it read in as vertex data.
fn stays_inside(relative: &Path) -> bool {
    relative.components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
}

fn arr<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key).and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[])
}

fn type_components(acc: &Value) -> R<usize> {
    match acc.get("type").and_then(Value::as_str) {
        Some("SCALAR") => Ok(1),
        Some("VEC2") => Ok(2),
        Some("VEC3") => Ok(3),
        Some("VEC4") => Ok(4),
        Some("MAT4") => Ok(16),
        Some(other) => Err(GltfError::Unsupported(format!("accessor type {other}"))),
        None => Err(bad("accessor has no type")),
    }
}

fn component_size(ctype: u32) -> R<usize> {
    Ok(match ctype {
        5120 | 5121 => 1,
        5122 | 5123 => 2,
        5125 | 5126 => 4,
        other => return Err(bad(format!("unknown componentType {other}"))),
    })
}

fn decode_component(ctype: u32, raw: &[u8], normalized: bool) -> R<f32> {
    let short = |_| bad("accessor component cut short");
    Ok(match ctype {
        5126 => slice::f32_at(raw, 0, Endian::Le).map_err(short)?,
        5121 => {
            let v = slice::u8_at(raw, 0).map_err(short)? as f32;
            if normalized { v / 255.0 } else { v }
        }
        5120 => {
            let v = slice::u8_at(raw, 0).map_err(short)? as i8 as f32;
            if normalized { (v / 127.0).max(-1.0) } else { v }
        }
        5123 => {
            let v = slice::u16_at(raw, 0, Endian::Le).map_err(short)? as f32;
            if normalized { v / 65535.0 } else { v }
        }
        5122 => {
            let v = slice::i16_at(raw, 0, Endian::Le).map_err(short)? as f32;
            if normalized { (v / 32767.0).max(-1.0) } else { v }
        }
        5125 => slice::u32_at(raw, 0, Endian::Le).map_err(short)? as f32,
        other => return Err(bad(format!("unknown componentType {other}"))),
    })
}

/// Minimal base64, enough for `data:` URIs. Returns `None` on anything
/// that is not valid standard base64.
fn decode_base64(text: &str) -> Option<Vec<u8>> {
    fn sextet(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a') as u32 + 26,
            b'0'..=b'9' => (c - b'0') as u32 + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    let mut out = Vec::with_capacity(text.len() / 4 * 3);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for &c in text.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | sextet(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

/// `%20` and friends. glTF URIs are percent-encoded.
fn percent_decode(uri: &str) -> String {
    let bytes = uri.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

// ------------------------------------------------------------------ maths

/// Column-major 4x4, glTF's own layout.
type Mat4 = [f32; 16];

const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 1.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut out = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += a[k * 4 + r] * b[c * 4 + k];
            }
            out[c * 4 + r] = sum;
        }
    }
    out
}

fn mat_point(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

fn mat_dir(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2],
    ]
}

/// Determinant of the upper 3x3: negative for a transform that mirrors.
fn mat_det3(m: &Mat4) -> f32 {
    let (a, b, c) = (m[0], m[4], m[8]);
    let (d, e, f) = (m[1], m[5], m[9]);
    let (g, h, i) = (m[2], m[6], m[10]);
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
}

/// The inverse-transpose of `m`'s upper 3x3, for carrying normals: unlike
/// `m` itself it keeps them perpendicular to the surface under a
/// non-uniform scale. The result wants normalising afterwards.
fn normal_matrix(m: &Mat4) -> Mat4 {
    let inv = mat_invert_affine(m);
    let mut out = IDENTITY;
    for c in 0..3 {
        for r in 0..3 {
            out[c * 4 + r] = inv[r * 4 + c];
        }
    }
    out
}

/// Invert an affine 4x4 (the bottom row is assumed `0 0 0 1`, which is
/// true of every transform glTF can express). Returns identity if the
/// upper 3x3 is singular, which only a degenerate file produces.
fn mat_invert_affine(m: &Mat4) -> Mat4 {
    let (a, b, c) = (m[0], m[4], m[8]);
    let (d, e, f) = (m[1], m[5], m[9]);
    let (g, h, i) = (m[2], m[6], m[10]);
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if det.abs() < 1e-20 {
        return IDENTITY;
    }
    let inv = 1.0 / det;
    // Inverse of the upper 3x3, written column-major.
    let r = [
        (e * i - f * h) * inv,
        -(d * i - f * g) * inv,
        (d * h - e * g) * inv,
        -(b * i - c * h) * inv,
        (a * i - c * g) * inv,
        -(a * h - b * g) * inv,
        (b * f - c * e) * inv,
        -(a * f - c * d) * inv,
        (a * e - b * d) * inv,
    ];
    let t = [m[12], m[13], m[14]];
    let mut out = IDENTITY;
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    out[4] = r[3];
    out[5] = r[4];
    out[6] = r[5];
    out[8] = r[6];
    out[9] = r[7];
    out[10] = r[8];
    out[12] = -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]);
    out[13] = -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]);
    out[14] = -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]);
    out
}

/// The rotation part of a matrix as a quaternion, with scale divided out.
fn mat_to_quat(m: &Mat4) -> RealQuaternion {
    // Normalise each basis column so a scaled matrix still yields a unit
    // quaternion — Halo's node transforms carry no scale.
    let col = |c: usize| {
        let v = [m[c * 4], m[c * 4 + 1], m[c * 4 + 2]];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len > 1e-20 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 0.0] }
    };
    let (x, y, z) = (col(0), col(1), col(2));
    let (m00, m01, m02) = (x[0], y[0], z[0]);
    let (m10, m11, m12) = (x[1], y[1], z[1]);
    let (m20, m21, m22) = (x[2], y[2], z[2]);

    let trace = m00 + m11 + m22;
    let (i, j, k, w) = if trace > 0.0 {
        let s = (trace + 1.0).sqrt() * 2.0;
        ((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        (0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        ((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        ((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    let len = (i * i + j * j + k * k + w * w).sqrt();
    if len > 1e-20 {
        RealQuaternion { i: i / len, j: j / len, k: k / len, w: w / len }
    } else {
        RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 }
    }
}

/// Y-up → Z-up: a +90° rotation about X. `(x, y, z) → (x, −z, y)`.
const Y_UP_TO_Z_UP: Mat4 = [
    1.0, 0.0, 0.0, 0.0, //
    0.0, 0.0, 1.0, 0.0, //
    0.0, -1.0, 0.0, 0.0, //
    0.0, 0.0, 0.0, 1.0,
];

fn node_local_matrix(node: &Value) -> Mat4 {
    if let Some(m) = node.get("matrix").and_then(Value::as_array) {
        let mut out = IDENTITY;
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = m.get(i).and_then(Value::as_f64).unwrap_or(0.0) as f32;
        }
        return out;
    }
    let t = node
        .get("translation")
        .and_then(Value::as_array)
        .map(|a| {
            [
                a.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(2).and_then(Value::as_f64).unwrap_or(0.0) as f32,
            ]
        })
        .unwrap_or([0.0; 3]);
    let r = node
        .get("rotation")
        .and_then(Value::as_array)
        .map(|a| {
            [
                a.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(2).and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(3).and_then(Value::as_f64).unwrap_or(1.0) as f32,
            ]
        })
        .unwrap_or([0.0, 0.0, 0.0, 1.0]);
    let s = node
        .get("scale")
        .and_then(Value::as_array)
        .map(|a| {
            [
                a.first().and_then(Value::as_f64).unwrap_or(1.0) as f32,
                a.get(1).and_then(Value::as_f64).unwrap_or(1.0) as f32,
                a.get(2).and_then(Value::as_f64).unwrap_or(1.0) as f32,
            ]
        })
        .unwrap_or([1.0; 3]);

    let (x, y, z, w) = (r[0], r[1], r[2], r[3]);
    let mut m = IDENTITY;
    m[0] = (1.0 - 2.0 * (y * y + z * z)) * s[0];
    m[1] = (2.0 * (x * y + z * w)) * s[0];
    m[2] = (2.0 * (x * z - y * w)) * s[0];
    m[4] = (2.0 * (x * y - z * w)) * s[1];
    m[5] = (1.0 - 2.0 * (x * x + z * z)) * s[1];
    m[6] = (2.0 * (y * z + x * w)) * s[1];
    m[8] = (2.0 * (x * z + y * w)) * s[2];
    m[9] = (2.0 * (y * z - x * w)) * s[2];
    m[10] = (1.0 - 2.0 * (x * x + y * y)) * s[2];
    m[12] = t[0];
    m[13] = t[1];
    m[14] = t[2];
    m
}

// -------------------------------------------------------------- conversion

impl Document {
    fn to_jms(&self, opts: &GltfOptions) -> R<JmsFile> {
        let nodes = arr(&self.json, "nodes");

        // The permutation and region go into the material label, which is
        // split on whitespace and reads a two-character `l<digit>` token as
        // a LOD, so they are folded the way material names are and a
        // permutation that would read as a LOD is refused.
        let permutation = sanitise_material(&opts.permutation);
        let region = sanitise_material(&opts.region);
        if crate::jms_split::is_lod_token(&permutation) {
            return Err(bad(format!(
                "permutation {permutation:?} would be read back as a LOD"
            )));
        }

        // Bind-pose overrides from inverseBindMatrices: the pose the skin
        // was authored against, which the node's own transform may no
        // longer be.
        let mut bind = BTreeMap::<usize, Mat4>::new();
        for (skin_index, skin) in arr(&self.json, "skins").iter().enumerate() {
            let Some(ibm) = skin.get("inverseBindMatrices").and_then(Value::as_u64) else {
                continue;
            };
            let rows = self.read_mat4s(ibm as usize)?;
            let joints = arr(skin, "joints");
            if rows.len() < joints.len() {
                return Err(bad(format!(
                    "skin {skin_index} has {} joints but only {} inverse bind matrices",
                    joints.len(),
                    rows.len()
                )));
            }
            for (joint, m) in joints.iter().zip(&rows) {
                let Some(joint) = joint.as_u64().map(|j| j as usize) else { continue };
                bind.insert(joint, mat_invert_affine(m));
            }
        }

        // Every node in its bind pose: a joint where its inverse bind
        // matrix puts it, and anything below one carried along with it, so
        // a file saved mid-animation does not leave sockets, markers and
        // rigid meshes at the posed place while their joints sit at bind.
        let walk = self.scene_walk(nodes, &bind)?;
        let world = &walk.world;
        let parent = &walk.parent;

        // A node whose name starts with '#' is a marker, following the
        // convention Halo's own exporters use, and is kept out of the
        // skeleton.
        let is_marker = |i: usize| {
            nodes[i].get("name").and_then(Value::as_str).is_some_and(|n| n.starts_with('#'))
        };
        let in_skeleton = |i: usize| walk.reached[i] && !is_marker(i);

        // JMS chains nodes parent-before-child, which glTF's array order
        // does not promise. Array order is kept, except that a node whose
        // ancestor comes later in the array waits for that ancestor.
        let mut skeleton: Vec<usize> = Vec::new();
        let mut placed = vec![false; nodes.len()];
        for i in 0..nodes.len() {
            if !in_skeleton(i) || placed[i] {
                continue;
            }
            let mut chain = Vec::new();
            let mut at = i as i32;
            // The walk's parents form a tree, but the bound keeps a
            // malformed chain from looping all the same.
            for _ in 0..nodes.len() {
                let Ok(a) = usize::try_from(at) else { break };
                if placed[a] {
                    break;
                }
                if in_skeleton(a) {
                    placed[a] = true;
                    chain.push(a);
                }
                at = parent[a];
            }
            skeleton.extend(chain.into_iter().rev());
        }
        if skeleton.len() > MAX_NODES {
            return Err(GltfError::TooLarge(format!(
                "{} nodes, but JMS and the engine allow {MAX_NODES}",
                skeleton.len()
            )));
        }
        // Map glTF node index -> JMS node index; markers and nodes outside
        // the scene have none.
        let mut jms_index = vec![usize::MAX; nodes.len()];
        for (slot, &n) in skeleton.iter().enumerate() {
            jms_index[n] = slot;
        }

        let convert = |m: &Mat4| -> Mat4 {
            if opts.y_up_to_z_up {
                // Change of basis: B * M * B^-1, so the transform means
                // the same thing expressed in Halo's axes.
                mat_mul(&mat_mul(&Y_UP_TO_Z_UP, m), &mat_invert_affine(&Y_UP_TO_Z_UP))
            } else {
                *m
            }
        };
        let convert_point = |p: [f32; 3]| -> [f32; 3] {
            let p = if opts.y_up_to_z_up { mat_point(&Y_UP_TO_Z_UP, p) } else { p };
            [p[0] * opts.scale, p[1] * opts.scale, p[2] * opts.scale]
        };
        let convert_dir = |d: [f32; 3]| -> [f32; 3] {
            if opts.y_up_to_z_up { mat_dir(&Y_UP_TO_Z_UP, d) } else { d }
        };

        let mut jms = JmsFile::default();

        let mut used_names = BTreeSet::new();
        for &n in &skeleton {
            let converted = convert(&world[n]);
            let t = [converted[12], converted[13], converted[14]];
            // Parent must point at a JMS index; a marker parent is
            // skipped over to the nearest real ancestor.
            let p = skeleton_ancestor(parent[n], parent, &jms_index);
            jms.nodes.push(JmsNode {
                name: unique_name(node_name(&nodes[n], n), &mut used_names),
                parent: p.map_or(-1, |p| p as i16),
                rotation: mat_to_quat(&converted),
                translation: RealPoint3d {
                    x: t[0] * opts.scale,
                    y: t[1] * opts.scale,
                    z: t[2] * opts.scale,
                },
            });
        }
        if jms.nodes.is_empty() {
            // JMS needs a skeleton. A rigid model with no nodes gets one
            // root at the origin, which is what every vertex binds to.
            jms.nodes.push(JmsNode {
                name: "frame".into(),
                parent: -1,
                rotation: RealQuaternion { i: 0.0, j: 0.0, k: 0.0, w: 1.0 },
                translation: RealPoint3d::default(),
            });
        }

        for (i, node) in nodes.iter().enumerate() {
            if !walk.reached[i] || !is_marker(i) {
                continue;
            }
            let node_index = skeleton_ancestor(parent[i], parent, &jms_index).unwrap_or(0);
            // A JMS marker is local to the node it is attached to; the
            // importer composes it with that node's bind pose. So the
            // marker's world transform is taken back through the same bind
            // pose the node was written with.
            let local = match skeleton.get(node_index) {
                Some(&n) => mat_mul(&mat_invert_affine(&world[n]), &world[i]),
                // No skeleton: the synthetic root is at the origin.
                None => world[i],
            };
            let converted = convert(&local);
            jms.markers.push(JmsMarker {
                name: node_name(node, i).trim_start_matches('#').to_owned(),
                node_index: node_index as i16,
                rotation: mat_to_quat(&converted),
                translation: RealPoint3d {
                    x: converted[12] * opts.scale,
                    y: converted[13] * opts.scale,
                    z: converted[14] * opts.scale,
                },
                radius: 0.0,
            });
        }

        // One JMS material per glTF material actually used, in first-use
        // order so the output is stable.
        let mut material_slot: BTreeMap<i64, i32> = BTreeMap::new();
        let materials = arr(&self.json, "materials");

        for (node_index, node) in nodes.iter().enumerate() {
            if !walk.reached[node_index] {
                continue;
            }
            let Some(mesh_index) = node.get("mesh").and_then(Value::as_u64) else { continue };
            let Some(mesh) = arr(&self.json, "meshes").get(mesh_index as usize) else { continue };
            // A skin that is not a valid index is an error, not a rigid
            // mesh that quietly loses its node transform.
            let skin = match node.get("skin") {
                None => None,
                Some(s) => Some(
                    s.as_u64()
                        .and_then(|s| arr(&self.json, "skins").get(s as usize))
                        .ok_or_else(|| bad(format!("node {node_index} names a skin that does not exist")))?,
                ),
            };
            if let Some(skin) = skin
                && skin.get("inverseBindMatrices").is_none()
            {
                // Without them glTF's bind matrices are the identity, so the
                // vertices are relative to each joint and would have to be
                // carried out by their weighted joints to land in place.
                return Err(GltfError::Unsupported(format!(
                    "the skin on node {node_index} has no inverseBindMatrices"
                )));
            }
            let skinned = skin.is_some();
            let skin_joints: Vec<usize> = skin
                .map(|s| arr(s, "joints").iter().filter_map(|j| j.as_u64().map(|j| j as usize)).collect())
                .unwrap_or_default();
            // A skinned mesh's vertices are already in skin space, so the
            // node transform must NOT be applied — glTF says so
            // explicitly, and applying it doubles the transform.
            let place = if skinned { IDENTITY } else { world[node_index] };
            // Normals carry through the inverse-transpose, which is what
            // keeps them perpendicular under a non-uniform scale, and a
            // mirroring transform turns every triangle inside out unless
            // its winding is reversed too.
            let normal_place = normal_matrix(&place);
            let mirrored = (mat_det3(&place) < 0.0) != (opts.scale < 0.0);
            let wind = |tri: &[u32; 3]| if mirrored { [tri[0], tri[2], tri[1]] } else { *tri };
            // A mesh on a marker node follows the marker's nearest real
            // ancestor, as the marker itself does.
            let default_bind =
                skeleton_ancestor(node_index as i32, parent, &jms_index).unwrap_or(0);

            for prim in arr(mesh, "primitives") {
                let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
                if mode != 4 {
                    return Err(GltfError::Unsupported(format!(
                        "primitive mode {mode}; only TRIANGLES (4) is supported"
                    )));
                }
                let attrs = prim.get("attributes").ok_or_else(|| bad("primitive has no attributes"))?;
                // Only the first set of four influences is read, so a second
                // set is refused rather than dropped.
                if attrs.get("JOINTS_1").is_some() || attrs.get("WEIGHTS_1").is_some() {
                    return Err(GltfError::Unsupported(
                        "more than four node influences on a vertex (JOINTS_1/WEIGHTS_1)".into(),
                    ));
                }
                let Some(pos_acc) = attrs.get("POSITION").and_then(Value::as_u64) else {
                    return Err(bad("primitive has no POSITION"));
                };
                let positions = self.read_floats(pos_acc as usize)?;
                let normals = match attrs.get("NORMAL").and_then(Value::as_u64) {
                    Some(a) => Some(self.read_floats(a as usize)?),
                    None => None,
                };
                let uv0 = match attrs.get("TEXCOORD_0").and_then(Value::as_u64) {
                    Some(a) => Some(self.read_floats(a as usize)?),
                    None => None,
                };
                let uv1 = match attrs.get("TEXCOORD_1").and_then(Value::as_u64) {
                    Some(a) => Some(self.read_floats(a as usize)?),
                    None => None,
                };
                let color = match attrs.get("COLOR_0").and_then(Value::as_u64) {
                    Some(a) => Some(self.read_floats(a as usize)?),
                    None => None,
                };
                let joints = match attrs.get("JOINTS_0").and_then(Value::as_u64) {
                    Some(a) => Some(self.read_uints(a as usize)?),
                    None => None,
                };
                let weights = match attrs.get("WEIGHTS_0").and_then(Value::as_u64) {
                    Some(a) => Some(self.read_floats(a as usize)?),
                    None => None,
                };

                let indices = match prim.get("indices").and_then(Value::as_u64) {
                    Some(a) => self.read_uints(a as usize)?,
                    None => (0..positions.len() as u32).collect(),
                };
                if indices.len() % 3 != 0 {
                    return Err(bad("index count is not a multiple of three"));
                }
                // Every attribute is read per vertex by the POSITION index,
                // and every index names a vertex, so all of it has to agree
                // with POSITION's count before anything is indexed.
                let vertex_count = positions.len();
                for (name, len) in [
                    ("NORMAL", normals.as_ref().map(Vec::len)),
                    ("TEXCOORD_0", uv0.as_ref().map(Vec::len)),
                    ("TEXCOORD_1", uv1.as_ref().map(Vec::len)),
                    ("COLOR_0", color.as_ref().map(Vec::len)),
                    ("WEIGHTS_0", weights.as_ref().map(Vec::len)),
                ] {
                    if len.is_some_and(|len| len < vertex_count) {
                        return Err(bad(format!(
                            "{name} has fewer entries than POSITION's {vertex_count}"
                        )));
                    }
                }
                if joints.as_ref().is_some_and(|j| j.len() < vertex_count.saturating_mul(4)) {
                    return Err(bad(format!("JOINTS_0 has fewer entries than POSITION's {vertex_count}")));
                }
                if let Some(&index) = indices.iter().find(|&&i| i as usize >= vertex_count) {
                    return Err(bad(format!(
                        "index {index} names a vertex past POSITION's {vertex_count}"
                    )));
                }

                // Material: one JMS entry per distinct glTF material.
                let mat_id = prim.get("material").and_then(Value::as_i64).unwrap_or(-1);
                let material = *material_slot.entry(mat_id).or_insert_with(|| {
                    let name = if mat_id >= 0 {
                        materials
                            .get(mat_id as usize)
                            .and_then(|m| m.get("name"))
                            .and_then(Value::as_str)
                            .unwrap_or("default")
                            .to_owned()
                    } else {
                        "default".to_owned()
                    };
                    let slot = jms.materials.len();
                    jms.materials.push(JmsMaterial {
                        name: sanitise_material(&name),
                        material_name: format!("({slot}) {permutation} {region}"),
                    });
                    slot as i32
                });

                let base = u32::try_from(jms.vertices.len())
                    .ok()
                    .filter(|base| u32::try_from(vertex_count).ok().and_then(|n| base.checked_add(n)).is_some())
                    .ok_or_else(|| GltfError::TooLarge("more vertices than a JMS can index".into()))?;
                // glTF requires a reader to make normals for a primitive that
                // has none. Each vertex takes the sum of its faces' normals,
                // weighted by area, so a flat face shades flat.
                let face_normals = if normals.is_none() {
                    let placed: Vec<[f32; 3]> = positions
                        .iter()
                        .map(|p| convert_point(mat_point(&place, [p[0], p[1], p[2]])))
                        .collect();
                    let mut sums = vec![[0.0f32; 3]; vertex_count];
                    for tri in indices.as_chunks::<3>().0.iter() {
                        let [a, b, c] = wind(tri).map(|v| v as usize);
                        let e1 = [0, 1, 2].map(|k| placed[b][k] - placed[a][k]);
                        let e2 = [0, 1, 2].map(|k| placed[c][k] - placed[a][k]);
                        let face = [
                            e1[1] * e2[2] - e1[2] * e2[1],
                            e1[2] * e2[0] - e1[0] * e2[2],
                            e1[0] * e2[1] - e1[1] * e2[0],
                        ];
                        for v in [a, b, c] {
                            for (sum, f) in sums[v].iter_mut().zip(face) {
                                *sum += f;
                            }
                        }
                    }
                    Some(sums)
                } else {
                    None
                };
                for i in 0..positions.len() {
                    let p = convert_point(mat_point(&place, [
                        positions[i][0],
                        positions[i][1],
                        positions[i][2],
                    ]));
                    let n = normals
                        .as_ref()
                        .map(|n| convert_dir(mat_dir(&normal_place, [n[i][0], n[i][1], n[i][2]])))
                        .or_else(|| face_normals.as_ref().map(|f| f[i]))
                        .unwrap_or([0.0, 0.0, 1.0]);
                    let n = {
                        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                        if len > 1e-12 {
                            [n[0] / len, n[1] / len, n[2] / len]
                        } else {
                            [0.0, 0.0, 1.0]
                        }
                    };

                    let mut node_sets = crate::jms::JmsNodeSets::new();
                    if let (Some(j), Some(w)) = (&joints, &weights) {
                        for (c, &weight) in w[i].iter().enumerate() {
                            if weight <= 0.0 {
                                continue;
                            }
                            let joint = j.get(i * 4 + c).copied().unwrap_or(0) as usize;
                            // A joint that is a marker binds to its nearest
                            // real ancestor, as marker parents do.
                            let target = skin_joints
                                .get(joint)
                                .and_then(|&n| i32::try_from(n).ok())
                                .and_then(|n| skeleton_ancestor(n, parent, &jms_index))
                                .unwrap_or(default_bind);
                            node_sets.push((target as i16, weight));
                        }
                    }
                    if node_sets.is_empty() {
                        node_sets.push((default_bind as i16, 1.0));
                    }
                    // `tool.exe` renormalises on the way in, but the
                    // corpus shows 191 shipped vertices whose weights do
                    // not sum to 1 — so do it here and leave nothing to
                    // chance.
                    let sum: f32 = node_sets.iter().map(|(_, w)| *w).sum();
                    if sum > 0.0 {
                        for slot in &mut node_sets {
                            slot.1 /= sum;
                        }
                    }

                    // glTF puts the texture origin at the top left and Halo's
                    // source formats at the bottom left, so V flips on the way in.
                    // Every other importer here does it (`ass.rs`, `jms.rs`,
                    // `sbsp_import.rs`); this one copied the coordinate straight
                    // through, which made every texture import upside down.
                    let mut uvs = crate::jms::JmsUvs::new();
                    if let Some(u) = &uv0 {
                        uvs.push(RealPoint2d { x: u[i][0], y: 1.0 - u[i][1] });
                    }
                    if let Some(u) = &uv1 {
                        if uvs.is_empty() {
                            uvs.push(RealPoint2d::default());
                        }
                        uvs.push(RealPoint2d { x: u[i][0], y: 1.0 - u[i][1] });
                    }

                    jms.vertices.push(JmsVertex {
                        position: RealPoint3d { x: p[0], y: p[1], z: p[2] },
                        normal: RealVector3d { i: n[0], j: n[1], k: n[2] },
                        tangent: None,
                        binormal: None,
                        node_sets,
                        uvs,
                        color: color.as_ref().map(|c| RealPoint3d {
                            x: c[i][0],
                            y: c[i][1],
                            z: c[i][2],
                        }),
                    });
                }

                for tri in indices.as_chunks::<3>().0.iter() {
                    let [a, b, c] = wind(tri);
                    jms.triangles.push(JmsTriangle {
                        material,
                        v: [base + a, base + b, base + c],
                        region: 0,
                    });
                }
            }
        }

        if jms.materials.is_empty() {
            jms.materials.push(JmsMaterial {
                name: "default".into(),
                material_name: format!("(0) {permutation} {region}"),
            });
        }
        Ok(jms)
    }

    fn read_mat4s(&self, accessor: usize) -> R<Vec<Mat4>> {
        let acc = self.accessor(accessor)?;
        // Anything but a float MAT4 would be read as some other shape of
        // number and come out as a singular matrix, which inverts to the
        // identity and silently drops the joint at the origin.
        if acc.get("type").and_then(Value::as_str) != Some("MAT4") {
            return Err(bad(format!("accessor {accessor} is not a MAT4")));
        }
        if acc.get("componentType").and_then(Value::as_u64) != Some(5126) {
            return Err(bad(format!("accessor {accessor} is a MAT4 of non-float components")));
        }
        let rows = self.read_floats_wide(accessor, 16)?;
        Ok(rows
            .as_chunks::<16>().0.iter()
            .map(|c| {
                let mut m = IDENTITY;
                m.copy_from_slice(c);
                m
            })
            .collect())
    }

    /// Like [`Document::read_floats`] but for wide types (MAT4), returned flat.
    fn read_floats_wide(&self, index: usize, comps: usize) -> R<Vec<f32>> {
        let acc = self.accessor(index)?;
        if acc.get("sparse").is_some() {
            return Err(GltfError::Unsupported("sparse accessors".into()));
        }
        let ctype = acc
            .get("componentType")
            .and_then(Value::as_u64)
            .ok_or_else(|| bad("accessor has no componentType"))? as u32;
        let size = component_size(ctype)?;
        let (count, rows) = self.rows(index, acc, size * comps)?;
        let mut out = vec![0.0f32; count * comps];
        let Some(Rows { data, stride, base }) = rows else {
            return Ok(out);
        };
        for i in 0..count {
            let at = base + i * stride;
            for c in 0..comps {
                let o = at + c * size;
                let raw = slice::bytes(data, o, size)
                    .map_err(|_| bad(format!("accessor {index} reads past its buffer view")))?;
                out[i * comps + c] = decode_component(ctype, raw, false)?;
            }
        }
        Ok(out)
    }

    /// World transform per node, from the scene roots down, with `bind`
    /// replacing the transform of the nodes it names (and so carrying
    /// their descendants along). Also says which nodes the scene reaches
    /// and which node each was reached from.
    fn scene_walk(&self, nodes: &[Value], bind: &BTreeMap<usize, Mat4>) -> R<SceneWalk> {
        let mut out = vec![IDENTITY; nodes.len()];
        let mut seen = vec![false; nodes.len()];
        let mut from = vec![-1i32; nodes.len()];
        let mut stack: Vec<(usize, i32, Mat4)> = Vec::new();

        // Scene roots, or every node that is nobody's child.
        let scene = self.json.get("scene").and_then(Value::as_u64).unwrap_or(0) as usize;
        let roots: Vec<usize> = arr(&self.json, "scenes")
            .get(scene)
            .map(|s| arr(s, "nodes").iter().filter_map(|n| n.as_u64().map(|n| n as usize)).collect())
            .unwrap_or_default();
        let roots = if roots.is_empty() {
            let mut child = vec![false; nodes.len()];
            for node in nodes {
                for c in arr(node, "children") {
                    if let Some(c) = c.as_u64().map(|c| c as usize).filter(|c| *c < child.len()) {
                        child[c] = true;
                    }
                }
            }
            (0..nodes.len()).filter(|i| !child[*i]).collect()
        } else {
            roots
        };

        for r in roots {
            stack.push((r, -1, IDENTITY));
        }
        while let Some((i, parent_index, parent)) = stack.pop() {
            let Some(node) = nodes.get(i) else { continue };
            if seen[i] {
                // A cycle, or a node reachable twice. Take the first
                // placement and move on rather than looping forever.
                continue;
            }
            seen[i] = true;
            from[i] = parent_index;
            let m = bind
                .get(&i)
                .copied()
                .unwrap_or_else(|| mat_mul(&parent, &node_local_matrix(node)));
            out[i] = m;
            for c in arr(node, "children") {
                if let Some(c) = c.as_u64() {
                    stack.push((c as usize, i as i32, m));
                }
            }
        }
        Ok(SceneWalk { world: out, reached: seen, parent: from })
    }
}

/// What [`Document::scene_walk`] found.
struct SceneWalk {
    /// World (bind-pose) transform per node; identity for nodes the scene
    /// does not reach.
    world: Vec<Mat4>,
    /// Whether the scene reaches the node. Nodes in another scene, or in
    /// none, have no placement and are left out of the conversion.
    reached: Vec<bool>,
    /// The node each was reached from, or -1 for a root. Taken from the
    /// walk so that it is a tree even when the file's children lists are
    /// not.
    parent: Vec<i32>,
}

/// The JMS node that glTF node `start` hangs from: itself when it is in
/// the skeleton, otherwise its nearest ancestor that is. Markers and nodes
/// outside the skeleton are skipped over. The walk is bounded by the node
/// count, so a malformed parent chain cannot loop.
fn skeleton_ancestor(start: i32, parent: &[i32], jms_index: &[usize]) -> Option<usize> {
    let mut at = start;
    for _ in 0..=parent.len() {
        let a = usize::try_from(at).ok()?;
        let j = *jms_index.get(a)?;
        if j != usize::MAX {
            return Some(j);
        }
        at = *parent.get(a)?;
    }
    None
}

/// JMS and render_model look nodes up by name, and glTF allows two nodes
/// to share one, so later duplicates get `_1`, `_2`, and so on. Names are
/// compared without case, as the importers fold it.
fn unique_name(name: String, used: &mut BTreeSet<String>) -> String {
    if used.insert(name.to_ascii_lowercase()) {
        return name;
    }
    let mut k = 1usize;
    loop {
        let candidate = format!("{name}_{k}");
        if used.insert(candidate.to_ascii_lowercase()) {
            return candidate;
        }
        k += 1;
    }
}

fn node_name(node: &Value, index: usize) -> String {
    node.get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.trim().is_empty())
        .map(|n| n.trim().to_owned())
        .unwrap_or_else(|| format!("node{index}"))
}

/// JMS material names are whitespace-delimited tokens inside a
/// tab-delimited file, so a space in a shader name would split it. The
/// corpus does contain spaces in material names, but only in files the
/// importer itself wrote; a converter has no reason to risk it.
///
/// The importers also read leading and trailing symbol runs (`*`, `@`,
/// `)` and the rest of [`crate::jms_split::material_symbol_flags`]'s
/// table) as shader and collision flags, so an ordinary DCC name such as
/// `glass*` or `Material (1)` would quietly change how its faces build.
/// Those runs are stripped.
fn sanitise_material(name: &str) -> String {
    let cleaned: String = crate::jms_split::material_base_name(name)
        .chars()
        .map(|c| if c.is_whitespace() { '_' } else { c })
        .collect();
    if cleaned.is_empty() { "default".to_owned() } else { cleaned }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A minimal glTF: one triangle, positions in a base64 buffer.
    fn one_triangle(y_up: [[f32; 3]; 3]) -> Vec<u8> {
        let mut bin = Vec::new();
        for p in y_up {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let b64 = encode_base64(&bin);
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "mesh_node"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "mode": 4}]}],
            "accessors": [{
                "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"
            }],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": bin.len()}],
            "buffers": [{"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{b64}")}]
        });
        serde_json::to_vec(&doc).unwrap()
    }

    /// The same triangle with a `TEXCOORD_0` per corner.
    fn one_triangle_with_uvs(uvs: [[f32; 2]; 3]) -> Vec<u8> {
        let mut positions = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                positions.extend_from_slice(&c.to_le_bytes());
            }
        }
        let mut texcoords = Vec::new();
        for uv in uvs {
            for c in uv {
                texcoords.extend_from_slice(&c.to_le_bytes());
            }
        }
        let bin = [positions.as_slice(), texcoords.as_slice()].concat();
        let b64 = encode_base64(&bin);
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0, "name": "mesh_node"}],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "TEXCOORD_0": 1},
                "mode": 4,
            }]}],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" },
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": positions.len() },
                { "buffer": 0, "byteOffset": positions.len(), "byteLength": texcoords.len() },
            ],
            "buffers": [{"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{b64}")}]
        });
        serde_json::to_vec(&doc).unwrap()
    }

    /// The one-triangle glTF as a GLB: header, then its JSON as one chunk
    /// (padded to four bytes) and nothing else.
    fn one_triangle_glb() -> Vec<u8> {
        let mut json = one_triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        json.resize(json.len().next_multiple_of(4), b' ');
        let mut glb = b"glTF".to_vec();
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(12 + 8 + json.len() as u32).to_le_bytes());
        glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json);
        glb
    }

    /// A GLB cut at any length is refused, never read past its end.
    #[test]
    fn a_glb_cut_at_any_length_is_refused() {
        let glb = one_triangle_glb();
        let opts = GltfOptions::default();
        assert_eq!(jms_from_gltf(&glb, None, &opts).unwrap().triangles.len(), 1);
        for length in 0..glb.len() {
            assert!(jms_from_gltf(&glb[..length], None, &opts).is_err(), "cut to {length}");
        }
    }

    /// Every other importer in this crate flips V coming in, because glTF puts
    /// the texture origin at the top left and Halo's source formats at the bottom
    /// left. The glTF path did not, so a mesh imported with its textures upside
    /// down — and the JMS written back out carried the unflipped pair, so the two
    /// conventions had also started to disagree inside one file.
    #[test]
    fn a_gl_tf_texture_coordinate_comes_in_with_v_flipped() {
        let jms = jms_from_gltf(
            &one_triangle_with_uvs([[0.25, 0.0], [0.5, 0.25], [0.75, 1.0]]),
            None,
            &GltfOptions::default(),
        )
        .expect("convert");

        assert_eq!(jms.vertices.len(), 3);
        for (index, (x, y)) in [(0usize, (0.25, 1.0)), (1, (0.5, 0.75)), (2, (0.75, 0.0))] {
            let uv = &jms.vertices[index].uvs[0];
            assert!(
                (uv.x - x).abs() < 1e-6 && (uv.y - y).abs() < 1e-6,
                "vertex {index}: expected ({x}, {y}), got ({}, {})",
                uv.x,
                uv.y,
            );
        }
    }

    fn encode_base64(data: &[u8]) -> String {
        const T: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
            let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | b[2] as u32;
            out.push(T[(n >> 18) as usize & 63] as char);
            out.push(T[(n >> 12) as usize & 63] as char);
            out.push(if chunk.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
            out.push(if chunk.len() > 2 { T[n as usize & 63] as char } else { '=' });
        }
        out
    }

    #[test]
    fn base64_round_trips() {
        for case in [&b""[..], b"a", b"ab", b"abc", b"abcd", &[0u8, 255, 128, 1, 2][..]] {
            assert_eq!(decode_base64(&encode_base64(case)).unwrap(), case, "{case:?}");
        }
    }

    #[test]
    fn a_triangle_converts_and_the_axes_change() {
        // A triangle lying in glTF's XZ plane (its "ground"), which after
        // conversion must lie in Halo's XY plane.
        let bytes = one_triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let jms = jms_from_gltf(&bytes, None, &GltfOptions::default()).unwrap();
        assert_eq!(jms.triangles.len(), 1);
        assert_eq!(jms.vertices.len(), 3);
        // (x, y, z) -> (x, -z, y): the third vertex was +Z, so it becomes -Y.
        let v = &jms.vertices[2].position;
        assert!((v.x - 0.0).abs() < 1e-6, "{v:?}");
        assert!((v.y - -1.0).abs() < 1e-6, "{v:?}");
        assert!((v.z - 0.0).abs() < 1e-6, "{v:?}");
        // Every vertex is bound to a node, and JMS always has a skeleton.
        assert_eq!(jms.nodes.len(), 1);
        assert_eq!(jms.vertices[0].node_sets.as_slice(), [(0, 1.0)]);
    }

    #[test]
    fn the_axis_swap_can_be_turned_off() {
        let bytes = one_triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let opts = GltfOptions { y_up_to_z_up: false, ..Default::default() };
        let jms = jms_from_gltf(&bytes, None, &opts).unwrap();
        let v = &jms.vertices[2].position;
        assert!((v.z - 1.0).abs() < 1e-6, "z should be untouched: {v:?}");
    }

    #[test]
    fn scale_multiplies_positions() {
        let bytes = one_triangle([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let opts = GltfOptions { scale: 10.0, ..Default::default() };
        let jms = jms_from_gltf(&bytes, None, &opts).unwrap();
        assert!((jms.vertices[1].position.x - 20.0).abs() < 1e-4);
    }

    #[test]
    fn the_axis_change_preserves_handedness() {
        // determinant of the 3x3 must be +1, or winding flips and every
        // triangle faces inward.
        let m = Y_UP_TO_Z_UP;
        let det = m[0] * (m[5] * m[10] - m[9] * m[6]) - m[4] * (m[1] * m[10] - m[9] * m[2])
            + m[8] * (m[1] * m[6] - m[5] * m[2]);
        assert!((det - 1.0).abs() < 1e-6, "determinant is {det}, not +1");
    }

    #[test]
    fn affine_inverse_is_actually_an_inverse() {
        let m = node_local_matrix(&json!({
            "translation": [1.0, 2.0, 3.0],
            "rotation": [0.2, 0.3, 0.1, 0.927],
            "scale": [2.0, 2.0, 2.0]
        }));
        let product = mat_mul(&m, &mat_invert_affine(&m));
        for (i, expected) in IDENTITY.iter().enumerate() {
            assert!((product[i] - expected).abs() < 1e-4, "slot {i}: {}", product[i]);
        }
    }

    #[test]
    fn a_matrix_round_trips_through_the_quaternion() {
        let m = node_local_matrix(&json!({"rotation": [0.2, 0.3, 0.1, 0.927]}));
        let q = mat_to_quat(&m);
        let back = node_local_matrix(&json!({"rotation": [q.i, q.j, q.k, q.w]}));
        for i in [0, 1, 2, 4, 5, 6, 8, 9, 10] {
            assert!((m[i] - back[i]).abs() < 1e-3, "slot {i}: {} vs {}", m[i], back[i]);
        }
    }

    #[test]
    fn markers_come_from_hash_prefixed_nodes_and_leave_the_skeleton() {
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "root", "children": [1]},
                {"name": "#primary_trigger", "translation": [0.0, 1.0, 0.0]}
            ],
            "meshes": [], "accessors": [], "bufferViews": [], "buffers": []
        });
        let jms = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap();
        assert_eq!(jms.nodes.len(), 1, "the marker must not be a skeleton node");
        assert_eq!(jms.nodes[0].name, "root");
        assert_eq!(jms.markers.len(), 1);
        assert_eq!(jms.markers[0].name, "primary_trigger", "the '#' is stripped");
        assert_eq!(jms.markers[0].node_index, 0, "parented to the nearest real node");
        // +Y in glTF becomes +Z in Halo.
        assert!((jms.markers[0].translation.z - 1.0).abs() < 1e-6);
    }

    /// A marker under a moved and turned node keeps its place relative to
    /// that node: JMS markers are node-local, so its world transform is not
    /// written as if it were.
    #[test]
    fn a_marker_under_a_moved_node_is_written_local_to_it() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                // Moved 5 along glTF X and turned a quarter about glTF Y.
                {"name": "root", "children": [1], "translation": [5.0, 0.0, 0.0],
                 "rotation": [0.0, half, 0.0, half]},
                {"name": "#tip", "translation": [0.0, 1.0, 0.0]}
            ],
            "meshes": [], "accessors": [], "bufferViews": [], "buffers": []
        });
        let jms = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap();
        let marker = &jms.markers[0];
        assert_eq!(marker.node_index, 0);
        // Local +Y in glTF is local +Z in Halo, untouched by the node's
        // own translation and rotation.
        assert!((marker.translation.x).abs() < 1e-5, "{:?}", marker.translation);
        assert!((marker.translation.y).abs() < 1e-5, "{:?}", marker.translation);
        assert!((marker.translation.z - 1.0).abs() < 1e-5, "{:?}", marker.translation);
    }

    /// An index past POSITION's count is refused rather than written into
    /// the JMS for a builder to index past the end.
    #[test]
    fn an_index_past_the_positions_is_refused() {
        let mut doc: Value = serde_json::from_slice(&one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).unwrap();
        // Three u32 indices, the last naming vertex 9, after the positions.
        let mut bin = Vec::new();
        for p in [[0.0f32; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let positions_len = bin.len();
        for i in [0u32, 1, 9] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        doc["buffers"][0] = json!({"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", encode_base64(&bin))});
        doc["bufferViews"] = json!([
            {"buffer": 0, "byteOffset": 0, "byteLength": positions_len},
            {"buffer": 0, "byteOffset": positions_len, "byteLength": 12}
        ]);
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"
        }));
        doc["meshes"][0]["primitives"][0]["indices"] = json!(1);
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "{err:?}");
    }

    /// An attribute with fewer entries than POSITION is refused, not read
    /// past its end.
    #[test]
    fn an_attribute_shorter_than_position_is_refused() {
        let mut doc: Value = serde_json::from_slice(&one_triangle_with_uvs([[0.0; 2]; 3])).unwrap();
        doc["accessors"][1]["count"] = json!(2);
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "{err:?}");
    }

    /// A count larger than the buffer view can hold is refused before
    /// anything is sized by it, and so is a huge count with no view at all.
    #[test]
    fn an_absurd_accessor_count_is_refused_before_allocating() {
        let mut doc: Value = serde_json::from_slice(&one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).unwrap();
        doc["accessors"][0]["count"] = json!(1_000_000_000_000u64);
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "{err:?}");
        doc["accessors"][0].as_object_mut().unwrap().remove("bufferView");
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Unsupported(_)), "{err:?}");
    }

    /// A file that requires Draco is refused by name instead of read as
    /// zero-filled accessors.
    #[test]
    fn a_required_extension_this_reader_lacks_is_refused() {
        let mut doc: Value = serde_json::from_slice(&one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])).unwrap();
        doc["extensionsRequired"] = json!(["KHR_draco_mesh_compression"]);
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert_eq!(err, GltfError::Unsupported("required extension KHR_draco_mesh_compression".into()));
        doc["extensionsRequired"] = json!(["KHR_mesh_quantization"]);
        assert!(jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default()).is_ok());
    }

    #[test]
    fn a_non_triangle_primitive_is_refused_not_approximated() {
        let mut doc: Value =
            serde_json::from_slice(&one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
                .unwrap();
        doc["meshes"][0]["primitives"][0]["mode"] = json!(5); // TRIANGLE_STRIP
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Unsupported(_)), "{err:?}");
    }

    #[test]
    fn a_sparse_accessor_is_refused_not_silently_wrong() {
        let mut doc: Value =
            serde_json::from_slice(&one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
                .unwrap();
        doc["accessors"][0]["sparse"] = json!({"count": 1});
        let err = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Unsupported(_)), "{err:?}");
    }

    #[test]
    fn glb_and_gltf_produce_the_same_scene() {
        let json_bytes = one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let from_json = jms_from_gltf(&json_bytes, None, &GltfOptions::default()).unwrap();

        // Wrap the identical JSON in a GLB container, JSON chunk only.
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        let padded = json_bytes.len().div_ceil(4) * 4;
        glb.extend_from_slice(&((12 + 8 + padded) as u32).to_le_bytes());
        glb.extend_from_slice(&(padded as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_bytes);
        glb.resize(12 + 8 + padded, b' ');
        let from_glb = jms_from_gltf(&glb, None, &GltfOptions::default()).unwrap();

        assert_eq!(from_glb.vertices.len(), from_json.vertices.len());
        assert_eq!(from_glb.triangles.len(), from_json.triangles.len());
        assert_eq!(
            from_glb.vertices[2].position.y,
            from_json.vertices[2].position.y
        );
    }

    #[test]
    fn material_labels_come_out_in_the_form_the_splitter_expects() {
        let mut doc: Value =
            serde_json::from_slice(&one_triangle([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
                .unwrap();
        doc["materials"] = json!([{"name": "hull plate"}]);
        doc["meshes"][0]["primitives"][0]["material"] = json!(0);
        let opts = GltfOptions {
            permutation: "base".into(),
            region: "body".into(),
            ..Default::default()
        };
        let jms =
            jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &opts).unwrap();
        assert_eq!(jms.materials.len(), 1);
        // Spaces would split the token, so they are folded.
        assert_eq!(jms.materials[0].name, "hull_plate");
        assert_eq!(jms.materials[0].material_name, "(0) base body");

        let label = crate::jms_split::MaterialLabel::parse(&jms.materials[0].material_name);
        assert_eq!(label.permutation, "base");
        assert_eq!(label.region, "body");
    }

    /// A two-joint skin, with the bind pose supplied by
    /// `inverseBindMatrices` and the joints deliberately *posed*
    /// elsewhere, so the test distinguishes "used the bind pose" from
    /// "used the current transform".
    #[test]
    fn skinning_uses_the_inverse_bind_matrices_not_the_posed_transform() {
        let mut bin: Vec<u8> = Vec::new();
        let push_f32 = |bin: &mut Vec<u8>, v: &[f32]| {
            for f in v {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        };

        // positions: 3 verts
        let pos_off = bin.len();
        push_f32(&mut bin, &[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // joints: 3 x u16x4
        let joint_off = bin.len();
        for j in [[0u16, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0]] {
            for c in j {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        // weights: 3 x f32x4 — the last vertex is split 50/50, and the
        // second is deliberately unnormalised to prove renormalisation.
        let weight_off = bin.len();
        push_f32(&mut bin, &[1.0, 0.0, 0.0, 0.0]);
        push_f32(&mut bin, &[0.5, 0.0, 0.0, 0.0]);
        push_f32(&mut bin, &[0.5, 0.5, 0.0, 0.0]);
        // inverseBindMatrices: joint 0 identity, joint 1 = translate(0,-2,0)
        let ibm_off = bin.len();
        push_f32(&mut bin, &IDENTITY);
        let mut ibm1 = IDENTITY;
        ibm1[13] = -2.0;
        push_f32(&mut bin, &ibm1);

        let b64 = encode_base64(&bin);
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 2]}],
            "nodes": [
                // Joint 0, posed far away from its bind pose on purpose.
                {"name": "root", "children": [1], "translation": [99.0, 99.0, 99.0]},
                {"name": "tip"},
                {"name": "skinned_mesh", "mesh": 0, "skin": 0}
            ],
            "skins": [{"joints": [0, 1], "inverseBindMatrices": 3}],
            "meshes": [{"primitives": [{
                "attributes": {"POSITION": 0, "JOINTS_0": 1, "WEIGHTS_0": 2},
                "mode": 4
            }]}],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
                {"bufferView": 1, "componentType": 5123, "count": 3, "type": "VEC4"},
                {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"},
                {"bufferView": 3, "componentType": 5126, "count": 2, "type": "MAT4"}
            ],
            "bufferViews": [
                {"buffer": 0, "byteOffset": pos_off,    "byteLength": joint_off - pos_off},
                {"buffer": 0, "byteOffset": joint_off,  "byteLength": weight_off - joint_off},
                {"buffer": 0, "byteOffset": weight_off, "byteLength": ibm_off - weight_off},
                {"buffer": 0, "byteOffset": ibm_off,    "byteLength": bin.len() - ibm_off}
            ],
            "buffers": [{"byteLength": bin.len(),
                         "uri": format!("data:application/octet-stream;base64,{b64}")}]
        });

        let jms =
            jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), None, &GltfOptions::default())
                .unwrap();

        // Three skeleton nodes: two joints plus the mesh node.
        assert_eq!(jms.nodes.len(), 3);
        assert_eq!(jms.nodes[0].name, "root");
        assert_eq!(jms.nodes[1].name, "tip");
        assert_eq!(jms.nodes[1].parent, 0);

        // Joint 0's bind pose is the identity, NOT the (99,99,99) it is
        // posed at. This is the assertion the whole test exists for.
        let root = &jms.nodes[0].translation;
        assert!(
            root.x.abs() < 1e-4 && root.y.abs() < 1e-4 && root.z.abs() < 1e-4,
            "root should sit at its bind pose (origin), got {root:?}"
        );
        // Joint 1's bind pose is glTF (0, 2, 0) -> Halo (0, 0, 2).
        let tip = &jms.nodes[1].translation;
        assert!((tip.z - 2.0).abs() < 1e-4, "tip should be at z=2, got {tip:?}");

        // A skinned mesh ignores its node transform, so vertex 1 stays at
        // x = 1 rather than being displaced.
        assert!((jms.vertices[1].position.x - 1.0).abs() < 1e-5);

        // Influences map through skin.joints to JMS node indices, and
        // unnormalised weights are renormalised to sum to 1.
        assert_eq!(jms.vertices[0].node_sets.as_slice(), [(0i16, 1.0f32)]);
        assert_eq!(jms.vertices[1].node_sets.as_slice(), [(1i16, 1.0f32)], "0.5 alone must renormalise");
        assert_eq!(jms.vertices[2].node_sets.as_slice(), [(0i16, 0.5f32), (1i16, 0.5f32)]);
        for v in &jms.vertices {
            let sum: f32 = v.node_sets.iter().map(|(_, w)| *w).sum();
            assert!((sum - 1.0).abs() < 1e-5, "weights must sum to 1, got {sum}");
        }
    }

    #[test]
    fn a_converted_scene_writes_as_valid_jms_and_reparses() {
        let bytes = one_triangle([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let jms = jms_from_gltf(&bytes, None, &GltfOptions::default()).unwrap();
        let mut buf = Vec::new();
        jms.write(&mut buf, 8213).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let (back, version) = JmsFile::parse(&text).unwrap();
        assert_eq!(version, 8213);
        assert_eq!(back.triangles.len(), 1);
        assert_eq!(back.vertices.len(), 3);
        assert_eq!(back.nodes.len(), 1);
    }

    fn convert_doc(doc: &Value, opts: &GltfOptions) -> R<JmsFile> {
        jms_from_gltf(&serde_json::to_vec(doc).unwrap(), None, opts)
    }

    fn triangle_doc(positions: [[f32; 3]; 3]) -> Value {
        serde_json::from_slice(&one_triangle(positions)).unwrap()
    }

    /// A doc whose second buffer view holds one identity matrix, with
    /// accessor 1 reading it as a MAT4.
    fn with_identity_ibm(mut doc: Value) -> Value {
        let mut bin = Vec::new();
        for p in [[0.0f32; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let positions_len = bin.len();
        for f in IDENTITY {
            bin.extend_from_slice(&f.to_le_bytes());
        }
        doc["buffers"][0] = json!({"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", encode_base64(&bin))});
        doc["bufferViews"] = json!([
            {"buffer": 0, "byteOffset": 0, "byteLength": positions_len},
            {"buffer": 0, "byteOffset": positions_len, "byteLength": 64}
        ]);
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView": 1, "componentType": 5126, "count": 1, "type": "MAT4"
        }));
        doc
    }

    #[test]
    fn a_second_influence_set_is_refused_rather_than_dropped() {
        let mut doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        doc["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_1"] = json!(0);
        let err = convert_doc(&doc, &GltfOptions::default()).unwrap_err();
        assert!(matches!(err, GltfError::Unsupported(_)), "{err:?}");
    }

    #[test]
    fn a_mirroring_node_reverses_the_winding() {
        let mut doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        doc["nodes"][0]["scale"] = json!([-1.0, 1.0, 1.0]);
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        assert_eq!(jms.triangles[0].v, [0, 2, 1]);
        // The computed normal follows the reversed winding, so it still
        // faces the way the mirrored face does: glTF +Z, Halo -Y.
        let n = &jms.vertices[0].normal;
        assert!((n.j + 1.0).abs() < 1e-5, "{n:?}");
    }

    #[test]
    fn a_normal_stays_perpendicular_under_a_non_uniform_scale() {
        // Positions, then one normal per corner, for a face tilted 45°.
        let mut bin = Vec::new();
        let normal = [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2, 0.0];
        for p in [[0.0f32, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0], normal, normal, normal] {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let mut doc = triangle_doc([[0.0; 3]; 3]);
        doc["buffers"][0] = json!({"byteLength": bin.len(), "uri": format!("data:application/octet-stream;base64,{}", encode_base64(&bin))});
        doc["bufferViews"] = json!([
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 36}
        ]);
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"
        }));
        doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"] = json!(1);
        doc["nodes"][0]["scale"] = json!([2.0, 1.0, 1.0]);
        let opts = GltfOptions { y_up_to_z_up: false, ..Default::default() };
        let jms = convert_doc(&doc, &opts).unwrap();
        // The scaled face spans (2, 1, 0) and (0, 0, 1), so its normal is
        // along (1, -2, 0); carrying the normal by the matrix itself gives
        // (2, -1, 0) instead.
        let n = &jms.vertices[0].normal;
        let expected = [1.0 / 5f32.sqrt(), -2.0 / 5f32.sqrt(), 0.0];
        assert!(
            (n.i - expected[0]).abs() < 1e-5 && (n.j - expected[1]).abs() < 1e-5 && n.k.abs() < 1e-5,
            "{n:?}"
        );
    }

    #[test]
    fn a_primitive_without_normals_gets_them_from_its_faces() {
        // glTF's XZ "ground" winds to face glTF -Y, which is Halo -Z.
        let doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        for v in &jms.vertices {
            assert!((v.normal.k + 1.0).abs() < 1e-5, "{:?}", v.normal);
        }
        // A face in glTF's XY plane faces glTF +Z, which is Halo -Y.
        let doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        assert!((jms.vertices[0].normal.j + 1.0).abs() < 1e-5, "{:?}", jms.vertices[0].normal);
    }

    #[test]
    fn the_ancestor_walk_skips_markers_and_ends_on_a_cycle() {
        // 2 is a marker under bone 1.
        assert_eq!(skeleton_ancestor(2, &[-1, 0, 1], &[0, 1, usize::MAX]), Some(1));
        // 1 and 2 are markers that are each other's parent.
        assert_eq!(skeleton_ancestor(1, &[-1, 2, 1], &[0, usize::MAX, usize::MAX]), None);
        assert_eq!(skeleton_ancestor(-1, &[-1], &[0]), None);
    }

    #[test]
    fn markers_whose_children_lists_form_a_cycle_still_convert() {
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [
                {"name": "root", "children": [1]},
                {"name": "#a", "children": [2]},
                {"name": "#b", "children": [1]}
            ]
        });
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        assert_eq!(jms.markers.len(), 2);
        assert!(jms.markers.iter().all(|m| m.node_index == 0));
    }

    #[test]
    fn a_mesh_on_a_marker_binds_to_the_markers_nearest_real_ancestor() {
        let mut doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        doc["nodes"] = json!([
            {"name": "root", "children": [1]},
            {"name": "bone", "children": [2]},
            {"name": "#socket", "mesh": 0}
        ]);
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        assert_eq!(jms.vertices[0].node_sets.as_slice(), [(1i16, 1.0f32)]);
    }

    #[test]
    fn nodes_outside_the_scene_are_left_out() {
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}, {"nodes": [1]}],
            "nodes": [{"name": "here"}, {"name": "elsewhere", "translation": [5.0, 0.0, 0.0]}]
        });
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        assert_eq!(jms.nodes.len(), 1);
        assert_eq!(jms.nodes[0].name, "here");
    }

    #[test]
    fn a_child_listed_before_its_parent_is_written_after_it() {
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [1]}],
            "nodes": [{"name": "child"}, {"name": "parent", "children": [0]}]
        });
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        assert_eq!(jms.nodes[0].name, "parent");
        assert_eq!(jms.nodes[1].name, "child");
        assert_eq!(jms.nodes[1].parent, 0);
    }

    #[test]
    fn duplicate_node_names_are_made_unique() {
        let doc = json!({
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0, 1, 2]}],
            "nodes": [{"name": "bone"}, {"name": "Bone"}, {"name": "bone"}]
        });
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        let names: Vec<&str> = jms.nodes.iter().map(|n| n.name.as_str()).collect();
        assert_eq!(names, ["bone", "Bone_1", "bone_2"]);
    }

    #[test]
    fn an_external_buffer_outside_the_gltf_folder_is_refused() {
        for uri in ["../secret.bin", "/etc/hosts"] {
            let mut doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
            doc["buffers"][0]["uri"] = json!(uri);
            let err = jms_from_gltf(
                &serde_json::to_vec(&doc).unwrap(),
                Some(Path::new(".")),
                &GltfOptions::default(),
            )
            .unwrap_err();
            assert!(
                matches!(&err, GltfError::MissingBuffer(m) if m.contains("outside")),
                "{uri}: {err:?}"
            );
        }
    }

    #[test]
    fn a_skin_that_is_not_an_index_is_malformed() {
        let mut doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        doc["nodes"][0]["skin"] = json!(7);
        let err = convert_doc(&doc, &GltfOptions::default()).unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "{err:?}");
    }

    #[test]
    fn a_skin_without_inverse_bind_matrices_is_refused() {
        let mut doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        doc["nodes"][0]["skin"] = json!(0);
        doc["skins"] = json!([{"joints": [0]}]);
        let err = convert_doc(&doc, &GltfOptions::default()).unwrap_err();
        assert!(matches!(err, GltfError::Unsupported(_)), "{err:?}");
    }

    #[test]
    fn inverse_bind_matrices_must_be_one_float_mat4_per_joint() {
        let mut doc = with_identity_ibm(triangle_doc([[0.0; 3]; 3]));
        doc["nodes"] = json!([{"name": "a", "children": [1]}, {"name": "b"}]);
        doc["scenes"] = json!([{"nodes": [0]}]);
        doc["skins"] = json!([{"joints": [0, 1], "inverseBindMatrices": 1}]);
        let err = convert_doc(&doc, &GltfOptions::default()).unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "short: {err:?}");

        doc["skins"] = json!([{"joints": [0], "inverseBindMatrices": 1}]);
        doc["accessors"][1]["type"] = json!("VEC4");
        let err = convert_doc(&doc, &GltfOptions::default()).unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "not MAT4: {err:?}");

        doc["accessors"][1]["type"] = json!("MAT4");
        doc["accessors"][1]["sparse"] = json!({"count": 1});
        let err = convert_doc(&doc, &GltfOptions::default()).unwrap_err();
        assert!(matches!(err, GltfError::Unsupported(_)), "sparse: {err:?}");
    }

    /// A joint posed away from its bind pose carries its non-joint child
    /// and the child's marker back to bind with it.
    #[test]
    fn a_non_joint_under_a_posed_joint_is_written_in_bind_pose() {
        let mut doc = with_identity_ibm(triangle_doc([[0.0; 3]; 3]));
        doc["nodes"] = json!([
            {"name": "joint", "children": [1], "translation": [99.0, 99.0, 99.0]},
            {"name": "socket", "children": [2], "translation": [0.0, 1.0, 0.0]},
            {"name": "#tip", "translation": [0.0, 1.0, 0.0]}
        ]);
        doc["scenes"] = json!([{"nodes": [0]}]);
        doc["skins"] = json!([{"joints": [0], "inverseBindMatrices": 1}]);
        doc["meshes"] = json!([]);
        let jms = convert_doc(&doc, &GltfOptions::default()).unwrap();
        // glTF (0, 1, 0) is Halo (0, 0, 1), with no trace of the pose.
        let socket = &jms.nodes[1].translation;
        assert!(socket.x.abs() < 1e-4 && socket.y.abs() < 1e-4 && (socket.z - 1.0).abs() < 1e-4, "{socket:?}");
        let tip = &jms.markers[0].translation;
        assert!(tip.x.abs() < 1e-4 && tip.y.abs() < 1e-4 && (tip.z - 1.0).abs() < 1e-4, "{tip:?}");
    }

    #[test]
    fn a_file_that_cannot_be_read_is_not_reported_as_a_missing_buffer() {
        let err = jms_from_gltf_path(Path::new("no such folder/no such file.gltf"), &GltfOptions::default())
            .unwrap_err();
        assert!(matches!(err, GltfError::Io(_)), "{err:?}");
    }

    #[test]
    fn the_label_options_cannot_split_or_turn_into_a_lod() {
        let doc = triangle_doc([[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let opts = GltfOptions { region: "upper body".into(), ..Default::default() };
        let jms = convert_doc(&doc, &opts).unwrap();
        let label = crate::jms_split::MaterialLabel::parse(&jms.materials[0].material_name);
        assert_eq!(label.region, "upper_body");
        assert_eq!(label.permutation, "default");

        let opts = GltfOptions { permutation: "L1".into(), ..Default::default() };
        let err = convert_doc(&doc, &opts).unwrap_err();
        assert!(matches!(err, GltfError::Malformed(_)), "{err:?}");
    }

    #[test]
    fn a_material_name_loses_the_symbols_the_importers_read_as_flags() {
        assert_eq!(sanitise_material("glass*"), "glass");
        assert_eq!(sanitise_material("@trim"), "trim");
        assert_eq!(sanitise_material("Material (1)"), "Material_(1");
        assert_eq!(sanitise_material("***"), "default");
    }

    /// The positions of `one_triangle`'s points, as raw little-endian floats.
    fn triangle_bytes(points: [[f32; 3]; 3]) -> Vec<u8> {
        points.iter().flatten().flat_map(|c| c.to_le_bytes()).collect()
    }

    /// A doc whose only buffer has no inline data: `uri` is `None` for a
    /// GLB's BIN chunk, or the name of an external file.
    fn triangle_doc_with_buffer(uri: Option<&str>, len: usize) -> Value {
        let mut doc = triangle_doc([[0.0; 3]; 3]);
        doc["buffers"] = match uri {
            Some(uri) => json!([{"byteLength": len, "uri": uri}]),
            None => json!([{"byteLength": len}]),
        };
        doc
    }

    fn glb_chunk(out: &mut Vec<u8>, kind: [u8; 4], data: &[u8], pad: u8) {
        let padded = data.len().div_ceil(4) * 4;
        out.extend_from_slice(&(padded as u32).to_le_bytes());
        out.extend_from_slice(&kind);
        out.extend_from_slice(data);
        out.resize(out.len() + padded - data.len(), pad);
    }

    #[test]
    fn a_glb_reads_its_buffer_from_the_bin_chunk_past_an_unknown_chunk() {
        let points = [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 2.0]];
        let bin = triangle_bytes(points);
        let json_bytes = serde_json::to_vec(&triangle_doc_with_buffer(None, bin.len())).unwrap();
        let mut chunks = Vec::new();
        glb_chunk(&mut chunks, *b"JSON", &json_bytes, b' ');
        // Three bytes, so the padding rule is what finds the next chunk.
        glb_chunk(&mut chunks, *b"XTRA", &[1, 2, 3], 0);
        glb_chunk(&mut chunks, *b"BIN\0", &bin, 0);
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&((12 + chunks.len()) as u32).to_le_bytes());
        glb.extend_from_slice(&chunks);

        let jms = jms_from_gltf(&glb, None, &GltfOptions::default()).unwrap();
        // glTF (x, y, z) is Halo (x, -z, y).
        let p = &jms.vertices[1].position;
        assert!((p.x - 3.0).abs() < 1e-6 && p.y.abs() < 1e-6 && p.z.abs() < 1e-6, "{p:?}");
        let p = &jms.vertices[2].position;
        assert!(p.x.abs() < 1e-6 && (p.y + 2.0).abs() < 1e-6 && p.z.abs() < 1e-6, "{p:?}");
    }

    #[test]
    fn a_gltf_reads_an_external_bin_beside_it() {
        let dir = std::env::temp_dir().join(format!("blam_tags_gltf_external_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let points = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let bin = triangle_bytes(points);
        std::fs::write(dir.join("mesh data.bin"), &bin).unwrap();
        let doc = triangle_doc_with_buffer(Some("mesh%20data.bin"), bin.len());
        let result = jms_from_gltf(&serde_json::to_vec(&doc).unwrap(), Some(&dir), &GltfOptions::default());
        let _ = std::fs::remove_dir_all(&dir);
        let jms = result.unwrap();
        assert!((jms.vertices[1].position.x - 4.0).abs() < 1e-6, "{:?}", jms.vertices[1].position);
        assert!((jms.vertices[2].position.z - 1.0).abs() < 1e-6, "{:?}", jms.vertices[2].position);
    }
}
