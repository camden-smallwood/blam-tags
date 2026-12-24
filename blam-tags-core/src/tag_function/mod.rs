//! Halo `mapping_function` (a.k.a. `c_function_definition`) decoder
//! and evaluator.
//!
//! TagFunction is a compact byte-blob curve descriptor used pervasively
//! in Halo tags — material parameter values, animated UVs, particle
//! per-frame properties, weapon firing rates, light fades, scenario
//! interpolators. The same 32-byte header + variable-length per-type
//! compact data appears in `render_method_animated_parameter_block`,
//! particle/beam/contrail/light_volume/decal systems, lens_flare,
//! camera_fx_settings, and others.
//!
//! ## 32-byte header
//!
//! Mirrors `s_function_definition_internal` from Ares
//! `source/math/function_definitions.cpp:46-71`:
//!
//! ```text
//! byte 0:    function_type (enum 0..10)
//! byte 1:    flags (range/cyclic/clamped/exclusion/optimized/gpu)
//! byte 2:    color_graph_type (0=scalar, 1..4 = N-color)
//! byte 3:    unused
//! bytes 4-19: union { colors[4] | clamp_range_min/max | constants[2] }
//! bytes 20-23: exclusion_min
//! bytes 24-27: exclusion_max
//! bytes 28-31: size_of_compact_data (bytes after header)
//! ```
//!
//! ## Eval pipeline
//!
//! `evaluate(input, range)` → `evaluate_legacy` then
//! `map_to_output_range_legacy`. Type-specific normalized output
//! (typically [0, 1]) gets linearly mapped through
//! `[clamp_range_min, clamp_range_max]`.
//!
//! For type 1 (constant), the unranged variant returns 0.0 from
//! `evaluate_legacy`, so the operative value lives in
//! `clamp_range_min` (header bytes 4-7). When ranged, `evaluate_legacy`
//! returns the `range` argument verbatim and the output is mapped
//! through clamp_range like any other curve.
//!
//! ## Coverage status
//!
//! All 11 function types parse + evaluate scalar. Direct-formula types
//! (Linear, Spline, Spline2, Exponent) port from the engine's
//! pseudocode-commented `c_*_function_compact::evaluate` methods (Ares
//! `function_definitions.cpp` 800-1180). Compound types (LinearKey,
//! MultiPart) walk their compact-data graphs. Cyclic helpers
//! (`periodic_function_evaluate`, `transition_function_evaluate`)
//! sample the engine's own pre-baked 1024-entry lookup tables
//! (`tables.rs`), noise rows included. Exclusion re-expansion and the
//! CLAMPED pin run in `evaluate_legacy`; color graphs evaluate through
//! `evaluate_color`.
//!
//! ## Known gaps
//!
//! - **v2 functions** (`function_definitions_v2.{h,cpp}`) — Reach-era
//!   successor, irrelevant for H3 MCC tags.

// Data reaches every reader here, so none of them may end the process on it:
// a malformed file is an error. Tests may panic; that is how they say no. The
// source scan in `crate::panic_scan` keeps the rule in the test suite too.
#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

use crate::io::Endian;
use crate::io::slice::{bytes_at, f32_at, i32_at, u32_at, u8_at};
use crate::math::RealRgbColor;

/// 11 function types defined in Halo's `e_function_type` enum
/// (Ares `function_definitions.h:26-41`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, strum::FromRepr)]
pub enum FunctionType {
    Identity        = 0,
    Constant        = 1,
    Transition      = 2,
    Periodic        = 3,
    Linear          = 4,
    LinearKey       = 5,
    MultiLinearKey  = 6,
    Spline          = 7,
    /// Also called `multi_part` in the engine — same enum value.
    MultiSpline     = 8,
    Exponent        = 9,
    Spline2         = 10,
}

/// Whether a function type stores a compact after its header. Only those
/// types carry RANGE as a second graph; Constant and Identity carry it as a
/// bare flag.
fn type_has_compact(t: FunctionType) -> bool {
    !matches!(t, FunctionType::Constant | FunctionType::Identity)
}

impl FunctionType {
    /// A stable name for the type, for output kept as data (bindings,
    /// reports). It does not follow a rename of the variant.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Identity => "Identity",
            Self::Constant => "Constant",
            Self::Transition => "Transition",
            Self::Periodic => "Periodic",
            Self::Linear => "Linear",
            Self::LinearKey => "LinearKey",
            Self::MultiLinearKey => "MultiLinearKey",
            Self::Spline => "Spline",
            Self::MultiSpline => "MultiSpline",
            Self::Exponent => "Exponent",
            Self::Spline2 => "Spline2",
        }
    }

    /// The type a header's first byte names, or `None` past the eleven.
    pub fn from_byte(b: u8) -> Option<Self> {
        Self::from_repr(b)
    }
}

/// Flag bits at byte 1 of the header. From the `_function_flag_*_bit`
/// enum in Ares `function_definitions.cpp:33-42`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct FunctionFlags(pub u8);

impl FunctionFlags {
    pub const RANGE: u8     = 1 << 0;
    pub const CYCLIC: u8    = 1 << 1;
    pub const CLAMPED: u8   = 1 << 2;
    pub const EXCLUSION: u8 = 1 << 3;
    pub const OPTIMIZED: u8 = 1 << 4;
    pub const GPU: u8       = 1 << 5;

    pub fn is_ranged(self)    -> bool { (self.0 & Self::RANGE)     != 0 }
    pub fn is_cyclic(self)    -> bool { (self.0 & Self::CYCLIC)    != 0 }
    pub fn is_clamped(self)   -> bool { (self.0 & Self::CLAMPED)   != 0 }
    pub fn has_exclusion(self) -> bool { (self.0 & Self::EXCLUSION) != 0 }
    pub fn is_optimized(self) -> bool { (self.0 & Self::OPTIMIZED) != 0 }
    pub fn is_gpu(self)       -> bool { (self.0 & Self::GPU)       != 0 }
}

/// `e_color_graph_type` — selects scalar vs N-color output.
/// When non-Scalar, the union at bytes 4-19 holds 4 ARGB u32s instead
/// of clamp_range floats.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::FromRepr)]
pub enum ColorGraphType {
    Scalar     = 0,
    OneColor   = 1,
    TwoColor   = 2,
    ThreeColor = 3,
    FourColor  = 4,
}

impl ColorGraphType {
    /// The graph type a header's third byte names, or `None` past the five.
    pub fn from_byte(b: u8) -> Option<Self> {
        Self::from_repr(b)
    }
}

/// The 32 header bytes as the engine lays them out: four single bytes (type,
/// flags, color graph type, unused), then seven words (the four-word union,
/// both exclusion bounds, and the compact size). The one codec for the
/// header; [`TagFunctionHeader`] is the checked view of it.
#[derive(Debug, Clone, Copy)]
struct HeaderLayout {
    bytes: [u8; 4],
    words: [u32; 7],
}

impl HeaderLayout {
    /// The header at the front of `data`, in `endian`.
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        let bytes = bytes_at::<4>(data, 0).ok()?;
        let mut words = [0u32; 7];
        for (i, word) in words.iter_mut().enumerate() {
            *word = u32_at(data, 4 + i * 4, endian).ok()?;
        }
        Some(Self { bytes, words })
    }

    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.bytes);
        for word in self.words {
            put_u32(out, word, endian);
        }
    }

    fn compact_size(&self) -> i32 {
        self.words[6] as i32
    }
}

/// Parsed 32-byte header, as checked: its type and color graph type are ones
/// the codec knows.
///
/// Bytes 4..20 are a union in the source struct: four ARGB colors for a color
/// graph, or the output range (`clamp_range_min`, `clamp_range_max`, then two
/// unused words) for a scalar one. They are stored once, as the four words, and
/// read either way through [`Self::colors`] and [`Self::clamp_range_min`] /
/// [`Self::clamp_range_max`], so an edit through one view is what the other
/// reads.
#[derive(Debug, Clone)]
pub struct TagFunctionHeader {
    pub function_type: FunctionType,
    pub flags: FunctionFlags,
    pub color_graph_type: ColorGraphType,
    /// Byte 3, unused by the engine; kept so a header writes back as read.
    unused: u8,
    /// Bytes 4-19, the colors / output range union (see the type docs).
    union_words: [u32; 4],
    pub exclusion_min: f32,
    pub exclusion_max: f32,
    /// Bytes after the 32-byte header that belong to the per-type
    /// compact data block. Type-specific structures live here.
    pub compact_size: i32,
}

impl TagFunctionHeader {
    pub fn parse(data: &[u8]) -> Result<Self, TagFunctionError> {
        let layout = HeaderLayout::parse(data, Endian::Le).ok_or(TagFunctionError::TooShort { len: data.len() })?;
        let [function_type, flags, color_graph_type, unused] = layout.bytes;
        let function_type = FunctionType::from_byte(function_type)
            .ok_or(TagFunctionError::UnknownFunctionType { byte: function_type })?;
        let color_graph_type = ColorGraphType::from_byte(color_graph_type)
            .ok_or(TagFunctionError::UnknownColorGraphType { byte: color_graph_type })?;
        let [w0, w1, w2, w3, exclusion_min, exclusion_max, _] = layout.words;
        Ok(Self {
            function_type,
            flags: FunctionFlags(flags),
            color_graph_type,
            unused,
            union_words: [w0, w1, w2, w3],
            exclusion_min: f32::from_bits(exclusion_min),
            exclusion_max: f32::from_bits(exclusion_max),
            compact_size: layout.compact_size(),
        })
    }

    fn layout(&self) -> HeaderLayout {
        let [w0, w1, w2, w3] = self.union_words;
        HeaderLayout {
            bytes: [self.function_type as u8, self.flags.0, self.color_graph_type as u8, self.unused],
            words: [w0, w1, w2, w3, self.exclusion_min.to_bits(), self.exclusion_max.to_bits(), self.compact_size as u32],
        }
    }

    /// Bytes 4-7 read as a float. For a scalar function, the lower bound of
    /// the output range; for an unranged constant, the operative value.
    pub fn clamp_range_min(&self) -> f32 {
        f32::from_bits(self.union_words[0])
    }

    /// Bytes 8-11 read as a float: the upper bound of the output range.
    pub fn clamp_range_max(&self) -> f32 {
        f32::from_bits(self.union_words[1])
    }

    /// Bytes 4-19 read as four ARGB colors. `color_graph_type` says which
    /// are populated (see [`editor::TagFunctionEditor::get_color`]).
    pub fn colors(&self) -> [u32; 4] {
        self.union_words
    }

    /// Write the output range over the first two union words.
    fn set_clamp_range(&mut self, min: f32, max: f32) {
        self.union_words[0] = min.to_bits();
        self.union_words[1] = max.to_bits();
    }

    /// Write one of the four union words as a color. `slot` past 3 is ignored.
    fn set_color(&mut self, slot: usize, argb: u32) {
        if let Some(word) = self.union_words.get_mut(slot) {
            *word = argb;
        }
    }
}

// ---------------------------------------------------------------------------
// Periodic + transition helpers
// ---------------------------------------------------------------------------
//
// `transition_function_evaluate` / `periodic_function_evaluate` are the
// engine's 1024-entry byte-LUT evaluators (`transition_function_evaluate
// @0x180346C60` / `periodic_function_evaluate @0x180346AC0`), extracted
// verbatim from the dllcache — see `math/periodic_functions.rs`. The periodic noise / jitter /
// wander / spark rows hold *baked pseudo-random data with no closed form*, so
// the LUT is the only faithful source: those four cannot be reproduced
// analytically. (The previous closed-form approximations diverged from the
// engine — notably the transition cosine ease and every periodic noise type.)
use crate::math::periodic_functions::{periodic_function_evaluate, transition_function_evaluate};

pub mod curve;
pub mod editor;
pub mod editing_halo2;
pub mod h2;
pub use h2::{H2Function, H2FunctionError};

// ---------------------------------------------------------------------------
// Byte order
// ---------------------------------------------------------------------------

/// The largest blob worth testing as a function definition.
///
/// A `mapping_function` is a curve descriptor: a 32-byte header, a compact of
/// tens of bytes, and at most a few editor structs. Anything larger is some
/// other `data` field that happens to sit nearby, and refusing to look at it is
/// cheaper than proving it is not a curve.
const LARGEST_PLAUSIBLE_FUNCTION: usize = 4096;

/// Reverse every 4-byte word in `bytes`; a partial word at the end stays as it is.
fn swap_words(bytes: &mut [u8]) {
    for word in bytes.as_chunks_mut::<4>().0.iter_mut() {
        word.reverse();
    }
}

/// Rewrite a big-endian `mapping_function` blob as a little-endian one.
///
/// `None` when `data` is not a function definition, and the test is the
/// structure itself: the header has to name a type, the compact has to be
/// exactly the size the header declares (one fixed struct per graph, or a
/// multi_part walk that ends there), and the editor trailer has to be a
/// whole number of editor structs for that type. That is not proof on its
/// own: a short blob (32 bytes of Identity or Constant need no compact and no
/// trailer) can pass by chance. So the caller offers only fields the schema
/// declares as function data (`TagField::is_function_data`), never every
/// `data` field in a tag.
///
/// Needed because a function blob is opaque to the field walk: it crosses a
/// conversion verbatim, and every multi-byte value inside it -- the clamp
/// range, the compact size, every control point -- is still in the source's
/// byte order. The engine then reads `size_of_compact_data` as a nonsense
/// number and walks off the end of the tag, which is an access violation
/// inside `tag_load` rather than anything it can report.
pub fn swap_function_definition(data: &[u8]) -> Option<Vec<u8>> {
    convert_function_definition(data, Endian::Be, Endian::Le)
}

/// `data`, a function definition in `from` order, rewritten in `to` order:
/// every struct in it parsed in one order and written in the other, so the
/// layouts decide which bytes are single bytes (types, flags, the transition
/// and periodic index and the padding after it) and which are words. Bytes the
/// layouts leave unused are carried over as they are.
///
/// See [`swap_function_definition`] for what is refused, and why the editor
/// trailer is cut to the size the type declares.
pub fn convert_function_definition(data: &[u8], from: Endian, to: Endian) -> Option<Vec<u8>> {
    if data.len() < 32 || data.len() > LARGEST_PLAUSIBLE_FUNCTION || !data.len().is_multiple_of(4) {
        return None;
    }
    // Read loosely: only the type has to be one the codec knows.
    let header = HeaderLayout::parse(data, from)?;
    let ftype = FunctionType::from_byte(header.bytes[0])?;
    let flags = FunctionFlags(header.bytes[1]);
    let compact_total = usize::try_from(header.compact_size()).ok()?;
    let compact_end = 32usize.checked_add(compact_total)?;
    if compact_end > data.len() || !compact_total.is_multiple_of(4) {
        return None;
    }

    // A fixed-layout compact must be exactly one struct per graph; any other
    // size means the blob is not the function its first byte names.
    let graphs = if flags.is_ranged() && type_has_compact(ftype) { 2 } else { 1 };
    let fixed = compact_struct_size(ftype);
    if let Some(each) = fixed
        && compact_total != each * graphs
    {
        return None;
    }

    let mut out = Vec::with_capacity(data.len());
    header.write(to, &mut out);
    let compact = data.get(32..compact_end)?;
    match fixed {
        // Identity and Constant: no compact (checked above).
        Some(0) => {}
        Some(each) => {
            for graph in compact.chunks_exact(each) {
                typed_curve(ftype, graph, from)?.write(to, &mut out);
            }
        }
        // multi_part: compacts walked one after another, each its own size,
        // to exactly the end of the region.
        None if ftype == FunctionType::MultiSpline => {
            let mut offset = 0;
            while offset + 4 <= compact.len() {
                let part = MultiPartCompact::parse(compact.get(offset..)?, from)?;
                let start = out.len();
                part.write(to, &mut out);
                offset += out.len() - start;
            }
            if offset != compact.len() {
                return None;
            }
        }
        // multi_linear_key: words whose layout is not pinned down.
        None => FunctionCurve::parse(ftype, compact, compact.len(), from).write(to, &mut out),
    }

    // What follows the compact is the editor trailer: one fixed-size struct per
    // graph, and a ranged function carries two of everything.
    //
    // The 2011 build over-allocates it. A blob there is whatever the editor's
    // buffer happened to be, tail-filled with 0xcd, and the meaningful bytes
    // stop at the end of the structs -- so the trailer is cut to the size the
    // type declares rather than carried at whatever length it arrived. Anything
    // shorter than one struct is not a function definition.
    if data.len() > compact_end {
        let each = editor_struct_size(ftype);
        if each == 0 {
            return None;
        }
        let wanted = each.checked_mul(graphs)?;
        let trailer = data.get(compact_end..)?.get(..wanted)?;
        for editor in trailer.chunks_exact(each) {
            if ftype == FunctionType::MultiSpline {
                curve::EditorLayout::parse(editor, from)?.write(to, &mut out);
            } else {
                // The transition, periodic and exponent editors mirror the compact.
                typed_curve(ftype, editor, from)?.write(to, &mut out);
            }
        }
    }
    Some(out)
}

/// The fixed-layout `ftype` struct at the front of `data`, in `endian`; `None`
/// when it does not parse.
fn typed_curve(ftype: FunctionType, data: &[u8], endian: Endian) -> Option<FunctionCurve> {
    match FunctionCurve::parse(ftype, data, 0, endian) {
        FunctionCurve::Unparsed(_) => None,
        curve => Some(curve),
    }
}

/// Bytes of compact one graph of `ftype` carries, for the types whose compact
/// is a fixed struct. `None` for multi_part, whose compact is walked part by
/// part, and for multi_linear_key, whose layout is not pinned down, so either
/// is accepted at any word-aligned size.
fn compact_struct_size(ftype: FunctionType) -> Option<usize> {
    match ftype {
        FunctionType::Identity | FunctionType::Constant => Some(0),
        FunctionType::Transition => Some(12),
        FunctionType::Periodic => Some(20),
        FunctionType::Exponent => Some(12),
        FunctionType::Linear => Some(8),
        FunctionType::Spline => Some(16),
        FunctionType::Spline2 => Some(28),
        FunctionType::LinearKey => Some(80),
        FunctionType::MultiSpline | FunctionType::MultiLinearKey => None,
    }
}

/// Bytes of editor trailer one graph of `ftype` carries.
///
/// For transition, periodic and exponent the editor mirrors the compact; the
/// multi_part editor is its own richer 148-byte structure. A type with no
/// editor data returns zero and is rejected by the caller if a trailer is
/// nonetheless present, because that means the blob is not what it claims.
fn editor_struct_size(ftype: FunctionType) -> usize {
    match ftype {
        FunctionType::Transition => 12,
        FunctionType::Periodic => 20,
        FunctionType::Exponent => 12,
        FunctionType::MultiSpline => 148,
        _ => 0,
    }
}

/// Build the `(compact, editor)` byte pair for an identity `MultiSpline`:
/// a single Linear segment `(0,0)→(1,1)` (`f(x) = x`). The compact is the
/// derived on-disk form (20 bytes); the editor is the 148-byte rich form
/// (control points + corner flags), matching
/// `c_multi_part_function_editor::convert_old_function_identity @0x82e9c3b8`.
pub(crate) fn build_identity_multipart_bytes() -> (Vec<u8>, Vec<u8>) {
    // Compact: count=1, one Linear part, ending_x = FLT_MAX, slope=1, offset=0.
    let mut compact = Vec::with_capacity(20);
    MultiPartCompact::default().write(Endian::Le, &mut compact);

    // Editor: 148 bytes = [count:i32][4 × 36-byte parts]. Part =
    // [type, corner_l, corner_r, pad][4 × real_point2d]. Segment 0 is a
    // Linear (0,0)→(1,1); remaining points/parts stay zero.
    let mut editor = [0u8; 148];
    editor[0..4].copy_from_slice(&1i32.to_le_bytes()); // count
    editor[4] = 4; // part 0 type = Linear
    editor[8..12].copy_from_slice(&0.0f32.to_le_bytes()); // p0.x
    editor[12..16].copy_from_slice(&0.0f32.to_le_bytes()); // p0.y
    editor[16..20].copy_from_slice(&1.0f32.to_le_bytes()); // p1.x
    editor[20..24].copy_from_slice(&1.0f32.to_le_bytes()); // p1.y
    (compact, editor.to_vec())
}

// ---------------------------------------------------------------------------
// Per-type compact data structures
// ---------------------------------------------------------------------------

/// Append `value` to `out` in `endian`.
fn put_u32(out: &mut Vec<u8>, value: u32, endian: Endian) {
    out.extend_from_slice(&match endian {
        Endian::Le => value.to_le_bytes(),
        Endian::Be => value.to_be_bytes(),
    });
}

/// Append `value` to `out` in `endian`.
fn put_f32(out: &mut Vec<u8>, value: f32, endian: Endian) {
    put_u32(out, value.to_bits(), endian);
}

/// One graph's compact struct, read and written field by field in either
/// byte order.
///
/// The layout is the only thing that says which bytes are a byte and which
/// are a word, so it is the one place that reads and writes them: an edit
/// writes the struct, and a byte swap is a parse in one order and a write in
/// the other. `Default` is the struct a new graph of the type starts with.
pub(crate) trait Compact: Sized + Default {
    /// The struct at the front of `data`, in `endian`; `None` when `data` is
    /// too short to hold it or holds something it cannot be.
    fn parse(data: &[u8], endian: Endian) -> Option<Self>;
    /// Append the struct to `out` in `endian`.
    fn write(&self, endian: Endian, out: &mut Vec<u8>);
}

/// `c_linear_function_compact` — 8 bytes. `evaluate(x) = slope*x + offset`
/// per `function_definitions.cpp:823`.
#[derive(Debug, Clone, Copy)]
pub struct LinearCompact {
    pub slope: f32,
    pub offset: f32,
}

impl LinearCompact {
    fn evaluate(self, input: f32) -> f32 {
        input * self.slope + self.offset
    }
}

impl Default for LinearCompact {
    fn default() -> Self {
        Self { slope: 1.0, offset: 0.0 }
    }
}

impl Compact for LinearCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        Some(Self {
            slope: f32_at(data, 0, endian).ok()?,
            offset: f32_at(data, 4, endian).ok()?,
        })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        put_f32(out, self.slope, endian);
        put_f32(out, self.offset, endian);
    }
}

/// `c_spline_function_compact` — 16 bytes. `m_basis_elements` =
/// `real_vector4d (i, j, k, l)`. Per `function_definitions.cpp:868`:
/// `f(x) = i*x³ + j*x² + k*x + l`.
#[derive(Debug, Clone, Copy)]
pub struct SplineCompact {
    pub i: f32,
    pub j: f32,
    pub k: f32,
    pub l: f32,
}

impl SplineCompact {
    /// Its constant term, where it has no other (`0x140475210`).
    fn flat(&self) -> Option<f32> {
        [self.i, self.j, self.k].iter().all(|&term| near_zero(term)).then_some(self.l)
    }

    fn evaluate(&self, input: f32) -> f32 {
        let x2 = input * input;
        let x3 = x2 * input;
        self.i * x3 + self.j * x2 + self.k * input + self.l
    }
}

impl Default for SplineCompact {
    /// `f(x) = x`.
    fn default() -> Self {
        Self { i: 0.0, j: 0.0, k: 1.0, l: 0.0 }
    }
}

impl Compact for SplineCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        Some(Self {
            i: f32_at(data, 0, endian).ok()?,
            j: f32_at(data, 4, endian).ok()?,
            k: f32_at(data, 8, endian).ok()?,
            l: f32_at(data, 12, endian).ok()?,
        })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        for value in [self.i, self.j, self.k, self.l] {
            put_f32(out, value, endian);
        }
    }
}

/// `c_spline2_function_compact` — 28 bytes. A 1D spline restricted to
/// the sub-range `[left_x, left_x + width]`, with input remapping
/// driven by `bias`. Per `function_definitions.cpp:265-281`; `evaluate`
/// ports `c_spline2_function_compact::evaluate @0x1804FBD40`: the input
/// becomes `u = (input - left_x) / width`, unclamped (so it runs past
/// [0, 1] outside the sub-range), then `sign(u)·|u|^bias`, and the inner
/// spline is evaluated there. A zero width is guarded where the engine
/// is not (see `evaluate`).
#[derive(Debug, Clone, Copy)]
pub struct Spline2Compact {
    pub spline: SplineCompact,
    pub left_x: f32,
    pub width: f32,
    pub bias: f32,
}

impl Spline2Compact {
    fn evaluate(&self, input: f32) -> f32 {
        // `c_spline2_function_compact::evaluate @0x1804FBD40`:
        //   u  = (input - left_x) / width            (NOT clamped)
        //   u' = sign(u) * |u|^bias                  (signed power remap)
        //   return i*u'³ + j*u'² + k*u' + l          (the inner spline at u')
        // One deliberate divergence: the engine divides by a zero width
        // unguarded (±inf, or NaN at input == left_x, fed on into the power
        // and the spline). A preview gets the spline's constant term instead
        // of a non-finite value.
        if self.width == 0.0 {
            return self.spline.evaluate(0.0);
        }
        let u = (input - self.left_x) / self.width;
        let remapped = u.signum() * u.abs().powf(self.bias);
        self.spline.evaluate(remapped)
    }
}

impl Default for Spline2Compact {
    /// `f(x) = x` over `[0, 1]`.
    fn default() -> Self {
        Self { spline: SplineCompact::default(), left_x: 0.0, width: 1.0, bias: 1.0 }
    }
}

impl Compact for Spline2Compact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        Some(Self {
            spline: SplineCompact::parse(data, endian)?,
            left_x: f32_at(data, 16, endian).ok()?,
            width: f32_at(data, 20, endian).ok()?,
            bias: f32_at(data, 24, endian).ok()?,
        })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        self.spline.write(endian, out);
        for value in [self.left_x, self.width, self.bias] {
            put_f32(out, value, endian);
        }
    }
}

/// `c_transition_function_compact` — 12 bytes. Per
/// `function_definitions.cpp:1094`:
/// `f(x) = (amp_max - amp_min) * transition_function_evaluate(idx, x)
///       + amp_min`.
#[derive(Debug, Clone, Copy)]
pub struct TransitionCompact {
    pub function_index: u8,
    /// The three bytes after the index, unused by the engine (the 2011 build
    /// leaves 0xcd there); kept so a compact writes back as read.
    pub padding: [u8; 3],
    pub amplitude_min: f32,
    pub amplitude_max: f32,
}

impl TransitionCompact {
    fn evaluate(&self, input: f32) -> f32 {
        (self.amplitude_max - self.amplitude_min)
            * transition_function_evaluate(self.function_index, input)
            + self.amplitude_min
    }
}

impl Default for TransitionCompact {
    fn default() -> Self {
        Self { function_index: 0, padding: [0; 3], amplitude_min: 0.0, amplitude_max: 1.0 }
    }
}

impl Compact for TransitionCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        Some(Self {
            // The engine's `long function_index`, stored as one byte and
            // three bytes of padding.
            function_index: u8_at(data, 0).ok()?,
            padding: bytes_at(data, 1).ok()?,
            amplitude_min: f32_at(data, 4, endian).ok()?,
            amplitude_max: f32_at(data, 8, endian).ok()?,
        })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        out.push(self.function_index);
        out.extend_from_slice(&self.padding);
        put_f32(out, self.amplitude_min, endian);
        put_f32(out, self.amplitude_max, endian);
    }
}

/// `c_periodic_function_compact` — 20 bytes. Per
/// `function_definitions.cpp:1041` (decompiled body):
/// ```text
/// adjusted_time = input * frequency + phase
/// periodic_value = periodic_function_evaluate(idx, adjusted_time)
/// return (amp_max - amp_min) * periodic_value + amp_min
/// ```
#[derive(Debug, Clone, Copy)]
pub struct PeriodicCompact {
    pub function_index: u8,
    /// The three bytes after the index, as in [`TransitionCompact`].
    pub padding: [u8; 3],
    pub frequency: f32,
    pub phase: f32,
    pub amplitude_min: f32,
    pub amplitude_max: f32,
}

impl PeriodicCompact {
    fn evaluate(&self, input: f32) -> f32 {
        let adjusted = input * self.frequency + self.phase;
        let v = periodic_function_evaluate(self.function_index, adjusted);
        (self.amplitude_max - self.amplitude_min) * v + self.amplitude_min
    }
}

impl Default for PeriodicCompact {
    fn default() -> Self {
        Self { function_index: 0, padding: [0; 3], frequency: 1.0, phase: 0.0, amplitude_min: 0.0, amplitude_max: 1.0 }
    }
}

impl Compact for PeriodicCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        Some(Self {
            // One byte and three of padding, as in the transition compact.
            function_index: u8_at(data, 0).ok()?,
            padding: bytes_at(data, 1).ok()?,
            frequency: f32_at(data, 4, endian).ok()?,
            phase: f32_at(data, 8, endian).ok()?,
            amplitude_min: f32_at(data, 12, endian).ok()?,
            amplitude_max: f32_at(data, 16, endian).ok()?,
        })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        out.push(self.function_index);
        out.extend_from_slice(&self.padding);
        for value in [self.frequency, self.phase, self.amplitude_min, self.amplitude_max] {
            put_f32(out, value, endian);
        }
    }
}

/// `c_linear_key_function` — 80 bytes piecewise linear over 4 control
/// points. Layout per `function_definitions.cpp:454-457`:
/// ```text
/// real_point2d m_graph_points[4];   // 0x00 (32 bytes — x,y pairs)
/// float        m_times_vector[4];   // 0x20 (16 bytes — [-1, 0, x1, x2])
/// float        m_increment_vector[4]; // 0x30 (16 bytes — [1, 1/(x[k]-x[k-1])…])
/// float        m_y_delta_vector[4];   // 0x40 (16 bytes — [y0, y[k]-y[k-1]…])
/// ```
/// `c_linear_key_function::evaluate @0x1804FBAF0` is a **sum of three clamped
/// ramps** over the postprocess-cached vectors — `graph_points` are NOT read at
/// runtime: `y_delta[0] + Σ_{k=1,2,3} clamp((input-times[k])·increment[k],0,1)
/// · y_delta[k]`. (`y_delta[0]` is the base y; `times[k]`/`increment[k]` are the
/// per-segment start-x and 1/width.) `graph_points` is kept only for the parse.
#[derive(Debug, Clone, Copy)]
pub struct LinearKeyCompact {
    pub graph_points: [(f32, f32); 4],
    pub times_vector: [f32; 4],
    pub increment_vector: [f32; 4],
    pub y_delta_vector: [f32; 4],
}

impl LinearKeyCompact {
    fn evaluate(&self, input: f32) -> f32 {
        // Engine `c_linear_key_function::evaluate @0x1804FBAF0`: sum of three
        // clamped ramps over the cached vectors (NOT a graph_points search).
        let ramp = |time: f32, increment: f32| ((input - time) * increment).clamp(0.0, 1.0);
        self.y_delta_vector[0]
            + ramp(self.times_vector[1], self.increment_vector[1]) * self.y_delta_vector[1]
            + ramp(self.times_vector[2], self.increment_vector[2]) * self.y_delta_vector[2]
            + ramp(self.times_vector[3], self.increment_vector[3]) * self.y_delta_vector[3]
    }

    /// Rebuild the engine's cached `times`/`increment`/`y_delta` vectors
    /// from `graph_points` after an edit. The runtime evaluator reads only
    /// these caches, so this MUST be called after any `graph_points` change.
    ///
    /// `c_linear_key_function::postprocess`'s caches, as the engine lays them
    /// out for its evaluator: slot 0 is the base (`y_delta[0]` is the first
    /// key's y, taken whole), and slots 1..3 are the three ramps, each its
    /// start x, reciprocal width and rise. Each key's x is taken at least
    /// 0.001 past the one before, as postprocess forces it.
    ///
    /// The separation is applied to the caches only. Postprocess also writes
    /// it back into the keys, but the editor marks unused trailing keys by
    /// repeating the last one, and moving them apart here would turn every
    /// function into a four-key one; tool separates them again when it
    /// postprocesses the tag, to the same caches.
    fn recompute_vectors(&mut self) {
        const SEPARATION: f32 = 0.001;
        let mut keys = self.graph_points;
        let mut previous = keys[0].0;
        for key in keys.iter_mut().skip(1) {
            let floor = previous + SEPARATION;
            if floor > key.0 {
                key.0 = floor;
            }
            previous = key.0;
        }
        let [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] = keys;
        self.times_vector = [-1.0, 0.0, x1, x2];
        self.increment_vector = [1.0, 1.0 / (x1 - x0), 1.0 / (x2 - x1), 1.0 / (x3 - x2)];
        self.y_delta_vector = [y0, y1 - y0, y2 - y1, y3 - y2];
    }
}

impl Default for LinearKeyCompact {
    /// Keys (0,0), (1,1), (1,1), (1,1): an identity ramp, caches laid out.
    fn default() -> Self {
        let mut compact = Self {
            graph_points: [(0.0, 0.0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)],
            times_vector: [0.0; 4],
            increment_vector: [0.0; 4],
            y_delta_vector: [0.0; 4],
        };
        compact.recompute_vectors();
        compact
    }
}

impl Compact for LinearKeyCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        // Twenty floats: four (x, y) points, then three vectors of four.
        let float = |at: usize| f32_at(data, at, endian).ok();
        let mut graph_points = [(0.0f32, 0.0f32); 4];
        for (i, point) in graph_points.iter_mut().enumerate() {
            *point = (float(i * 8)?, float(i * 8 + 4)?);
        }
        let mut times_vector = [0.0f32; 4];
        let mut increment_vector = [0.0f32; 4];
        let mut y_delta_vector = [0.0f32; 4];
        for (i, ((time, increment), y_delta)) in
            times_vector.iter_mut().zip(&mut increment_vector).zip(&mut y_delta_vector).enumerate()
        {
            *time      = float(32 + i * 4)?;
            *increment = float(48 + i * 4)?;
            *y_delta   = float(64 + i * 4)?;
        }
        Some(Self { graph_points, times_vector, increment_vector, y_delta_vector })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        for (x, y) in self.graph_points {
            put_f32(out, x, endian);
            put_f32(out, y, endian);
        }
        for vector in [self.times_vector, self.increment_vector, self.y_delta_vector] {
            for value in vector {
                put_f32(out, value, endian);
            }
        }
    }
}

/// `c_multi_part_function_compact` — variable-size. Layout:
/// ```text
/// long              m_function_count;   // 0x0
/// s_function_part   m_function_part[m_function_count];
/// ```
/// Each `s_function_part` is `(header: 8 bytes, function: variable)`.
/// `header.type` is a `e_function_type` (only Linear=4, Spline=7,
/// Spline2=10 are valid for parts) and `header.ending_x` is where this
/// segment ends. Walk parts, find the first whose `ending_x ≥ input`,
/// and evaluate its compact function at input; past the last part the
/// value is 0.0 (the engine does not extrapolate).
///
/// Per `function_definitions.cpp:1216-1228` (`get_size_of_part`):
/// linear part = 16B (8 hdr + 8 body), spline = 24B, spline2 = 36B.
#[derive(Debug, Clone)]
pub struct MultiPartCompact {
    pub parts: Vec<MultiPartSegment>,
}

#[derive(Debug, Clone)]
pub struct MultiPartSegment {
    /// The three bytes after the part's type byte, unused by the engine;
    /// kept so a part writes back as read.
    pub padding: [u8; 3],
    pub ending_x: f32,
    pub function: MultiPartSubFunction,
}

#[derive(Debug, Clone, Copy)]
pub enum MultiPartSubFunction {
    Linear(LinearCompact),
    Spline(SplineCompact),
    Spline2(Spline2Compact),
}

impl MultiPartSubFunction {
    /// The function type its part header names.
    fn function_type(&self) -> FunctionType {
        match self {
            Self::Linear(_) => FunctionType::Linear,
            Self::Spline(_) => FunctionType::Spline,
            Self::Spline2(_) => FunctionType::Spline2,
        }
    }
}

impl MultiPartCompact {
    fn evaluate(&self, input: f32) -> f32 {
        if self.parts.is_empty() { return 0.0; }
        // Find the first part whose ending_x ≥ input. The engine's
        // pseudocode iterates `function_part` and breaks when found.
        for part in &self.parts {
            if input <= part.ending_x {
                return match &part.function {
                    MultiPartSubFunction::Linear(c)  => c.evaluate(input),
                    MultiPartSubFunction::Spline(c)  => c.evaluate(input),
                    MultiPartSubFunction::Spline2(c) => c.evaluate(input),
                };
            }
        }
        // Past the last part's ending_x: engine `c_multi_part_function_compact::
        // evaluate @0x1804FBB90` returns 0.0 (the loop only writes its accumulator
        // inside an accepted `input <= ending_x` branch; no match → 0.0). We do
        // NOT extrapolate the last part.
        0.0
    }
}

impl Default for MultiPartCompact {
    /// One linear part `f(x) = x` running to `FLT_MAX`: the compact
    /// `c_multi_part_function_editor::convert_old_function_identity` derives.
    /// (An empty part list is not a compact: the parser refuses a count of 0.)
    fn default() -> Self {
        Self {
            parts: vec![MultiPartSegment {
                padding: [0; 3],
                ending_x: f32::MAX,
                function: MultiPartSubFunction::Linear(LinearCompact::default()),
            }],
        }
    }
}

impl Compact for MultiPartCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        let function_count = i32_at(data, 0, endian).ok()?;
        if function_count <= 0 || function_count > 16 {
            // sanity bound — engine has 4-segment max but we allow
            // some headroom for malformed/forward-compat tags.
            return None;
        }
        let mut parts = Vec::with_capacity(function_count as usize);
        let mut off = 4usize;
        for _ in 0..function_count {
            let part_type = u8_at(data, off).ok()?;
            let padding = bytes_at(data, off + 1).ok()?;
            let ending_x = f32_at(data, off + 4, endian).ok()?;
            let body = data.get(off + 8..)?;
            let (function, body_len) = match FunctionType::from_byte(part_type)? {
                FunctionType::Linear => (MultiPartSubFunction::Linear(LinearCompact::parse(body, endian)?), 8),
                FunctionType::Spline => (MultiPartSubFunction::Spline(SplineCompact::parse(body, endian)?), 16),
                FunctionType::Spline2 => (MultiPartSubFunction::Spline2(Spline2Compact::parse(body, endian)?), 28),
                _ => return None,
            };
            off += 8 + body_len;
            parts.push(MultiPartSegment { padding, ending_x, function });
        }
        Some(Self { parts })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        put_u32(out, self.parts.len() as u32, endian);
        for part in &self.parts {
            out.push(part.function.function_type() as u8);
            out.extend_from_slice(&part.padding);
            put_f32(out, part.ending_x, endian);
            match &part.function {
                MultiPartSubFunction::Linear(c) => c.write(endian, out),
                MultiPartSubFunction::Spline(c) => c.write(endian, out),
                MultiPartSubFunction::Spline2(c) => c.write(endian, out),
            }
        }
    }
}

/// `c_exponent_function_compact` — 12 bytes. Per
/// `function_definitions.cpp:976-1003`:
/// ```text
/// if |exponent| < 1e-4 || (exponent < 0 && |input| < 1e-4):
///     return 1.0
/// else:
///     return powf(input, exponent) * (amplitude_max - amplitude_min)
///          + amplitude_min
/// ```
#[derive(Debug, Clone, Copy)]
pub struct ExponentCompact {
    pub amplitude_min: f32,
    pub amplitude_max: f32,
    pub exponent: f32,
}

/// The engine's exponent epsilon (`0x38D1B717`, the f32 nearest 1e-4): an
/// exponent smaller than this, or a negative one at an input this close to
/// zero, evaluates to 1.0.
const EXPONENT_EPSILON: f32 = 1e-4;

impl ExponentCompact {
    fn evaluate(&self, input: f32) -> f32 {
        if self.exponent.abs() < EXPONENT_EPSILON
            || (self.exponent < 0.0 && input.abs() < EXPONENT_EPSILON)
        {
            return 1.0;
        }
        input.powf(self.exponent) * (self.amplitude_max - self.amplitude_min)
            + self.amplitude_min
    }
}

impl Default for ExponentCompact {
    fn default() -> Self {
        Self { amplitude_min: 0.0, amplitude_max: 1.0, exponent: 1.0 }
    }
}

impl Compact for ExponentCompact {
    fn parse(data: &[u8], endian: Endian) -> Option<Self> {
        Some(Self {
            amplitude_min: f32_at(data, 0, endian).ok()?,
            amplitude_max: f32_at(data, 4, endian).ok()?,
            exponent: f32_at(data, 8, endian).ok()?,
        })
    }
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        for value in [self.amplitude_min, self.amplitude_max, self.exponent] {
            put_f32(out, value, endian);
        }
    }
}

impl TagFunctionHeader {
    pub fn to_bytes(&self) -> [u8; 32] {
        let mut out = Vec::with_capacity(32);
        self.layout().write(Endian::Le, &mut out);
        // A header layout writes exactly 32 bytes; copy them over.
        let mut bytes = [0u8; 32];
        for (to, from) in bytes.iter_mut().zip(&out) {
            *to = *from;
        }
        bytes
    }
}

// ---------------------------------------------------------------------------
// FunctionCurve
// ---------------------------------------------------------------------------

/// One graph of a function: its type's compact, decoded. All 11 function
/// types parse and evaluate. The type itself lives in the function's header,
/// which [`BlobFunction`] holds once for both graphs.
#[derive(Debug, Clone)]
pub enum FunctionCurve {
    Identity,
    Constant,
    Transition(TransitionCompact),
    Periodic(PeriodicCompact),
    Linear(LinearCompact),
    LinearKey(LinearKeyCompact),
    Spline(SplineCompact),
    Spline2(Spline2Compact),
    /// `MultiSpline` (a.k.a. `_function_type_multi_part`, enum value 8).
    /// Variable-size sequence of (Linear | Spline | Spline2) parts each
    /// covering an `[ending_x[i-1], ending_x[i]]` sub-domain.
    MultiSpline(MultiPartCompact),
    Exponent(ExponentCompact),
    /// A compact that did not parse (truncated or damaged), or a
    /// `multi_linear_key` (type 6), which is never parsed: its compact is 32
    /// floats per graph (Ares `function_definitions.cpp`
    /// `g_constant_count_by_function_type[6]`), not linear_key's 20, and the
    /// game's `evaluate_legacy` has no case for it, so its bytes are kept
    /// verbatim rather than read as something they are not. Its normalized
    /// value is 0.0, so `evaluate` returns the bottom of the output range;
    /// `as_constant()` returns None.
    ///
    /// The bytes are the unparsed compact alone (not the header, nor the
    /// second graph or the editor trailer after it), in little-endian order,
    /// so the curve writes back as header + compact like every other: header
    /// edits survive, and a dirty save does not append a second copy of the
    /// trailer.
    Unparsed(Vec<u8>),
}

/// How near two values are that the game's constant test
/// (`c_function_definition::is_constant`, Halo 3 Sapien `0x140474A90`) takes
/// for the same (`0x140D4B4A0`).
const FLAT_EPSILON: f32 = 1e-4;

fn near_zero(value: f32) -> bool {
    value.abs() < FLAT_EPSILON
}

impl FunctionCurve {
    /// Where the game's constant test (Halo 3 Sapien `0x140474A90`) finds the
    /// curve flat, the level it compares a RANGE graph's with; `None` where it
    /// varies. Each type by its own rule: a transition (`0x140475270`) or a
    /// periodic (`0x1404751E0`) by equal amplitudes or a function of one or
    /// zero (the level is then that 1 or 0, else the top amplitude); a
    /// linear by no slope (level: the offset); a linear key by no rise after
    /// its first point (`0x140475010`); a spline or a spline2 by no cubic,
    /// square or linear term (`0x140475210`, level: the constant term); a
    /// multi-part when every part is flat at the level of the one before
    /// (`0x140475080`); an exponent by equal amplitudes, whatever its power.
    /// A constant and an identity are the header's matter, a
    /// `multi_linear_key` is never flat.
    fn flat(&self) -> Option<f32> {
        let part = |function: &MultiPartSubFunction| match function {
            MultiPartSubFunction::Linear(linear) => near_zero(linear.slope).then_some(linear.offset),
            MultiPartSubFunction::Spline(spline) => spline.flat(),
            MultiPartSubFunction::Spline2(spline2) => spline2.spline.flat(),
        };
        match self {
            Self::Identity | Self::Constant | Self::Unparsed(_) => None,
            Self::Transition(transition) => match transition.function_index {
                6 => Some(1.0),
                7 => Some(0.0),
                _ => near_zero(transition.amplitude_max - transition.amplitude_min).then_some(transition.amplitude_max),
            },
            Self::Periodic(periodic) => match periodic.function_index {
                0 => Some(1.0),
                1 => Some(0.0),
                _ => near_zero(periodic.amplitude_max - periodic.amplitude_min).then_some(periodic.amplitude_max),
            },
            Self::Linear(linear) => near_zero(linear.slope).then_some(linear.offset),
            Self::LinearKey(key) => key.y_delta_vector[1..].iter().all(|&rise| near_zero(rise)).then_some(key.y_delta_vector[0]),
            Self::Spline(spline) => spline.flat(),
            Self::Spline2(spline2) => spline2.spline.flat(),
            Self::MultiSpline(multi) => {
                let mut level = None;
                for segment in &multi.parts {
                    let own = part(&segment.function)?;
                    if level.is_some_and(|level: f32| !near_zero(own - level)) {
                        return None;
                    }
                    level = Some(own);
                }
                Some(level.unwrap_or(0.0))
            }
            Self::Exponent(exponent) => near_zero(exponent.amplitude_max - exponent.amplitude_min).then_some(exponent.amplitude_max),
        }
    }

    /// The `ftype` curve at the front of `data`, in `endian`. One that does
    /// not parse keeps the first `unparsed_len` bytes of `data` (all of them
    /// when there are fewer).
    fn parse(ftype: FunctionType, data: &[u8], unparsed_len: usize, endian: Endian) -> Self {
        fn typed<C: Compact>(data: &[u8], endian: Endian, curve: fn(C) -> FunctionCurve) -> Option<FunctionCurve> {
            C::parse(data, endian).map(curve)
        }
        let parsed = match ftype {
            FunctionType::Identity => Some(Self::Identity),
            FunctionType::Constant => Some(Self::Constant),
            FunctionType::Transition => typed(data, endian, Self::Transition),
            FunctionType::Periodic => typed(data, endian, Self::Periodic),
            FunctionType::Linear => typed(data, endian, Self::Linear),
            FunctionType::Spline => typed(data, endian, Self::Spline),
            FunctionType::Spline2 => typed(data, endian, Self::Spline2),
            FunctionType::Exponent => typed(data, endian, Self::Exponent),
            FunctionType::LinearKey => typed(data, endian, Self::LinearKey),
            FunctionType::MultiSpline => typed(data, endian, Self::MultiSpline),
            // Kept whole: the compact's layout is not linear_key's (see
            // `Unparsed`), and a ranged second graph is part of these
            // bytes rather than something to look for after an 80-byte read.
            FunctionType::MultiLinearKey => None,
        };
        parsed.unwrap_or_else(|| {
            let mut bytes = data.get(..unparsed_len).unwrap_or(data).to_vec();
            if endian == Endian::Be {
                swap_words(&mut bytes);
            }
            Self::Unparsed(bytes)
        })
    }

    /// The curve a new graph of `ftype` starts with: each compact's
    /// [`Default`], and one zeroed graph of 32 floats for multi_linear_key,
    /// whose layout nothing reads.
    fn default_for(ftype: FunctionType) -> Self {
        match ftype {
            FunctionType::Identity => Self::Identity,
            FunctionType::Constant => Self::Constant,
            FunctionType::Transition => Self::Transition(TransitionCompact::default()),
            FunctionType::Periodic => Self::Periodic(PeriodicCompact::default()),
            FunctionType::Linear => Self::Linear(LinearCompact::default()),
            FunctionType::LinearKey => Self::LinearKey(LinearKeyCompact::default()),
            FunctionType::Spline => Self::Spline(SplineCompact::default()),
            FunctionType::Spline2 => Self::Spline2(Spline2Compact::default()),
            FunctionType::MultiSpline => Self::MultiSpline(MultiPartCompact::default()),
            FunctionType::Exponent => Self::Exponent(ExponentCompact::default()),
            FunctionType::MultiLinearKey => {
                const MULTI_LINEAR_KEY_COMPACT: usize = 32 * 4;
                Self::Unparsed(vec![0; MULTI_LINEAR_KEY_COMPACT])
            }
        }
    }

    /// Append the compact (nothing for Identity/Constant) in `endian`.
    fn write(&self, endian: Endian, out: &mut Vec<u8>) {
        match self {
            Self::Identity | Self::Constant => {}
            Self::Transition(c) => c.write(endian, out),
            Self::Periodic(c) => c.write(endian, out),
            Self::Linear(c) => c.write(endian, out),
            Self::LinearKey(c) => c.write(endian, out),
            Self::Spline(c) => c.write(endian, out),
            Self::Spline2(c) => c.write(endian, out),
            Self::Exponent(c) => c.write(endian, out),
            Self::MultiSpline(c) => c.write(endian, out),
            Self::Unparsed(raw) => {
                let start = out.len();
                out.extend_from_slice(raw);
                if endian == Endian::Be
                    && let Some(written) = out.get_mut(start..)
                {
                    swap_words(written);
                }
            }
        }
    }

    /// The compact in on-disk (little-endian) form.
    fn compact_to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.write(Endian::Le, &mut out);
        out
    }

    /// The raw per-type curve value at `(input, range)` BEFORE exclusion
    /// re-expansion and BEFORE output-range remapping. This is the body of
    /// the engine `c_function_definition::evaluate_legacy @0x1804F9390`
    /// per-type `switch`; `ranged` is the header's RANGE flag. The public
    /// [`BlobFunction::evaluate_legacy`] applies the range lerp and the
    /// exclusion steps.
    fn eval_legacy(&self, ranged: bool, input: f32, range: f32) -> f32 {
        match self {
            Self::Identity => input,
            Self::Constant => {
                if ranged { range } else { 0.0 }
            }
            // Compact-data evaluators output the function's value
            // directly; map_to_output_range_legacy is then applied by
            // the caller (`evaluate`). The compacts already encode
            // amplitude_min/max for types that need them
            // (Exponent), so the outer map is a no-op for those when
            // clamp_range = (0, 1). For Linear / Spline / Spline2,
            // the engine applies clamp_range as the [out_min, out_max]
            // interpretation per `map_to_output_range_legacy`.
            Self::Transition(c) => c.evaluate(input),
            Self::Periodic(c) => c.evaluate(input),
            Self::Linear(c) => c.evaluate(input),
            Self::LinearKey(c) => c.evaluate(input),
            Self::Spline(c) => c.evaluate(input),
            Self::Spline2(c) => c.evaluate(input),
            Self::MultiSpline(c) => c.evaluate(input),
            Self::Exponent(c) => c.evaluate(input),
            Self::Unparsed(_) => 0.0,
        }
    }
}

#[derive(Debug)]
pub enum TagFunctionError {
    TooShort { len: usize },
    UnknownFunctionType { byte: u8 },
    UnknownColorGraphType { byte: u8 },
    /// A Halo 2 classic byte-block failed to decode.
    H2(H2FunctionError),
}

impl std::fmt::Display for TagFunctionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TooShort { len } => write!(f, "TagFunction data too short: {len} bytes (need 32)"),
            Self::UnknownFunctionType { byte } => write!(f, "unknown function_type byte: 0x{byte:02x}"),
            Self::UnknownColorGraphType { byte } => write!(f, "unknown color_graph_type byte: 0x{byte:02x}"),
            Self::H2(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for TagFunctionError {}

// ---------------------------------------------------------------------------
// BlobFunction — the H3+ blob encoding (single curve, or two for RANGE-flagged)
// ---------------------------------------------------------------------------

/// A `mapping_function` in the H3+ blob encoding (32-byte header + typed
/// compacts; see the module docs). Holds the header once and the primary
/// [`FunctionCurve`] plus, for RANGE-flagged non-Constant functions, an
/// optional second curve of the same type — the engine blends the two by
/// the `range` argument (`first + (second - first) * range`).
#[derive(Debug, Clone)]
pub struct BlobFunction {
    header: TagFunctionHeader,
    curve: FunctionCurve,
    /// Second back-to-back compact for RANGE-flagged non-Constant
    /// functions; `None` otherwise. Boxed to keep `BlobFunction` small.
    ranged_second: Option<Box<FunctionCurve>>,
    /// Raw **editor-data trailer**: the bytes that follow the compact
    /// region on-disk. Only transition, periodic, exponent and multi_part
    /// carry one (see `has_trailer`); every other type's is empty. Layout
    /// (verified vs Reach `byte_swap_function_definition @0x82e8d2c8`):
    /// `header[32] + compact[compact_size] + editor_trailer`, where the
    /// trailer is `graph_count` fixed-size editor structs (transition 12,
    /// periodic 20, exponent 12, multi_part 148). For transition/periodic/
    /// exponent the editor bytes MIRROR the compact; only multi_part has a
    /// distinct richer editor (control points + corner flags). Preserved
    /// verbatim on round-trip so a load→save of an untouched function is
    /// byte-identical; regenerated by `TagFunctionEditor` on edit.
    editor_data: Vec<u8>,
    /// The exact bytes this function parsed from. Returned verbatim by
    /// [`Self::to_bytes`] until a mutator sets `dirty`, guaranteeing a
    /// byte-identical round-trip for unmodified functions.
    raw: Vec<u8>,
    dirty: bool,
}

impl BlobFunction {
    /// Parse a `mapping_function` `data` blob. Reads the 32-byte header, the
    /// per-graph compact(s), and preserves the editor-data trailer.
    ///
    /// `compact_size` (header bytes 28..32) is the TOTAL compact size across
    /// all graphs (= offset to the editor trailer), NOT the per-graph size.
    /// A RANGE-flagged non-Constant function holds two compacts back-to-back;
    /// the second begins right after the first graph's compact.
    pub fn parse(data: &[u8]) -> Result<Self, TagFunctionError> {
        let header = TagFunctionHeader::parse(data)?;
        let compact_total = header.compact_size.max(0) as usize;
        let ftype = header.function_type;
        // Each type's parser takes the fixed bytes it needs from the front of
        // the compact region; `compact_size` only sizes an unparsed compact.
        let compact = data.get(32..).unwrap_or(&[]);
        let curve = FunctionCurve::parse(ftype, compact, compact_total, Endian::Le);
        // A first graph that did not parse holds the whole compact region
        // (`compact_size` covers both graphs), so there is no second graph
        // left to find after it.
        let ranged = header.flags.is_ranged()
            && type_has_compact(ftype)
            && !matches!(curve, FunctionCurve::Unparsed(_));
        // The second graph's compact starts right after the first graph's
        // compact (self-delimiting size, not `compact_size`, which is the
        // total across both graphs). Unparsed, it is what is left of the
        // compact region.
        let first_len = curve.compact_to_bytes().len();
        let ranged_second = ranged.then(|| {
            let second = data.get(32 + first_len..).unwrap_or(&[]);
            Box::new(FunctionCurve::parse(ftype, second, compact_total.saturating_sub(first_len), Endian::Le))
        });
        // Editor trailer follows the whole compact region — but only
        // transition/periodic/exponent/multi_part carry one (and only when
        // not OPTIMIZED). Other types (identity/constant, and the legacy
        // linear/spline/linear-key forms) have no trailer.
        let has_trailer = matches!(
            ftype,
            FunctionType::Transition
                | FunctionType::Periodic
                | FunctionType::Exponent
                | FunctionType::MultiSpline
        ) && !header.flags.is_optimized();
        let editor_data = if has_trailer {
            let editor_off = 32 + compact_total;
            data.get(editor_off..).unwrap_or(&[]).to_vec()
        } else {
            Vec::new()
        };
        Ok(Self {
            header,
            curve,
            ranged_second,
            editor_data,
            raw: data.to_vec(),
            dirty: false,
        })
    }

    /// A new constant scalar `value` as the shader editors create one (the
    /// grid's "add function" and Override Default): the 32-byte header alone,
    /// GPU flag set, output range `value..value`.
    pub fn new_constant(value: f32) -> Self {
        Self::constant_with(ColorGraphType::Scalar, [value.to_bits(), value.to_bits(), 0, 0])
    }

    /// A new constant one-color function of `argb`, as the shader editors
    /// create one: GPU flag set, color graph `OneColor`, the color in the
    /// first slot.
    pub fn new_constant_color(argb: u32) -> Self {
        Self::constant_with(ColorGraphType::OneColor, [argb, 0, 0, 0])
    }

    /// A GPU-flagged constant: the 32-byte header alone, with
    /// `color_graph_type` and the header's four union words (bytes 4..20)
    /// as given, everything else zero.
    fn constant_with(color_graph_type: ColorGraphType, union_words: [u32; 4]) -> Self {
        let header = TagFunctionHeader {
            function_type: FunctionType::Constant,
            flags: FunctionFlags(FunctionFlags::GPU),
            color_graph_type,
            unused: 0,
            union_words,
            exclusion_min: 0.0,
            exclusion_max: 0.0,
            compact_size: 0,
        };
        Self::from_header(header, FunctionCurve::Constant)
    }

    /// A new function of `function_type`: a zeroed header (scalar, no flags,
    /// output range 0..0) and the type's default graph, as
    /// `c_function_definition_editor::set_function_type` lays one out over a
    /// cleared definition.
    pub fn new(function_type: FunctionType) -> Self {
        let curve = FunctionCurve::default_for(function_type);
        let header = TagFunctionHeader {
            function_type,
            flags: FunctionFlags(0),
            color_graph_type: ColorGraphType::Scalar,
            unused: 0,
            union_words: [0; 4],
            exclusion_min: 0.0,
            exclusion_max: 0.0,
            compact_size: curve.compact_to_bytes().len() as i32,
        };
        Self::from_header(header, curve)
    }

    /// A clean (undirtied) function of `header` and its single `curve`,
    /// with no second graph or editor trailer; its raw bytes are what it
    /// writes.
    fn from_header(header: TagFunctionHeader, curve: FunctionCurve) -> Self {
        let mut function = Self { header, curve, ranged_second: None, editor_data: Vec::new(), raw: Vec::new(), dirty: true };
        function.raw = function.to_bytes();
        function.dirty = false;
        function
    }

    pub fn header(&self) -> &TagFunctionHeader { &self.header }

    /// The primary per-type curve (graph 0 / green). Consumers that read the raw
    /// compact (e.g. the GPU particle property compiler) match on this. For the
    /// RANGE second curve (graph 1 / red) see [`Self::ranged_second`].
    pub fn curve(&self) -> &FunctionCurve { &self.curve }

    /// The RANGE second curve — the engine's `function_array[1]` that
    /// `c_function_definition::get_gpu_data(array_index = 1)` bakes as the red
    /// graph, and that scalar `evaluate_scalar_ranged` interpolates toward.
    /// `None` for unranged or Constant functions.
    pub fn ranged_second(&self) -> Option<&FunctionCurve> {
        self.ranged_second.as_deref()
    }

    pub fn function_type(&self)    -> FunctionType    { self.header().function_type }
    pub fn flags(&self)            -> FunctionFlags   { self.header().flags }
    pub fn color_graph_type(&self) -> ColorGraphType  { self.header().color_graph_type }

    // -- Foundation editor query surface (ports `c_function_definition`
    //    getters; see `blam-tags-function-editor-requirements.md`). --

    /// Whether the RANGE flag is set (a second graph is present). Mirrors
    /// `c_function_definition::get_ranged @0x82e892d8` = the RANGE bit.
    pub fn is_ranged(&self) -> bool {
        self.header().flags.is_ranged()
    }

    /// Number of graph slots: 2 when ranged, else 1. Constant/Identity carry
    /// no compact so their "second graph" is empty even when RANGE is set.
    /// Mirrors `c_function_definition::get_graph_count @0x82e8c8a8`.
    pub fn graph_count(&self) -> usize {
        1 + self.is_ranged() as usize
    }

    /// Internal per-slot access to the decoded curve (0 = primary, 1 = ranged
    /// second). Used by [`TagFunctionEditor`] to edit both graphs uniformly.
    pub(crate) fn graph(&self, slot: usize) -> Option<&FunctionCurve> {
        match slot {
            0 => Some(&self.curve),
            1 => self.ranged_second.as_deref(),
            _ => None,
        }
    }

    pub fn is_clamped(&self) -> bool { self.header().flags.is_clamped() }
    pub fn is_cyclic(&self) -> bool { self.header().flags.is_cyclic() }
    pub fn is_exclusion(&self) -> bool { self.header().flags.has_exclusion() }
    pub fn exclusion_min(&self) -> f32 { self.header().exclusion_min }
    pub fn exclusion_max(&self) -> f32 { self.header().exclusion_max }

    /// Number of populated color slots (0 = scalar). Mirrors
    /// `c_function_definition::get_color_count @0x82e8c8e8`: the
    /// `color_graph_type` byte, except a non-ranged Constant color forces 1.
    pub fn color_count(&self) -> usize {
        let cgt = self.color_graph_type() as usize;
        if cgt == 0 {
            return 0;
        }
        if self.function_type() == FunctionType::Constant && !self.is_ranged() {
            1
        } else {
            cgt
        }
    }

    /// Raw editor-data trailer bytes preserved from parse (empty when the
    /// function is OPTIMIZED). [`TagFunctionEditor`] reads this to recover the
    /// exact multi_part control points instead of reverse-fitting compacts.
    pub(crate) fn editor_data(&self) -> &[u8] {
        &self.editor_data
    }

    /// On-disk compact bytes for graph `slot` (0 = primary, 1 = ranged
    /// second). Used by [`TagFunctionEditor`] to rebuild typed-compact edits.
    pub(crate) fn graph_compact_bytes(&self, slot: usize) -> Option<Vec<u8>> {
        self.graph(slot).map(|k| k.compact_to_bytes())
    }

    /// Evaluate the function at `(input, range)` returning a scalar.
    /// Mirrors `c_function_definition::evaluate_scalar` — calls
    /// `evaluate_legacy` to get a normalized output, then maps through
    /// `[clamp_range_min, clamp_range_max]`.
    ///
    /// A function whose compact did not parse evaluates its normalized
    /// output as 0.0, so this returns the bottom of its output range
    /// (`clamp_range_min`).
    pub fn evaluate(&self, input: f32, range: f32) -> f32 {
        // Engine animated-scalar path = `evaluate_function @0x1806864d0`
        // (→ `evaluate_legacy`) followed by `update_constants @0x180685300`
        // applying `map_to_output_range_legacy` to the result. So the full
        // value IS `map_to_output_range(evaluate_legacy)`, periodic included —
        // the periodic compact's amp_min/amp_max is the NORMALIZED curve, then
        // the header clamp_range maps it (with the CLAMPED-flag [0,1] clamp,
        // see `map_to_output_range`). For the storm self_illum_intensity
        // (amp [-8,1.5], clamp_range [1,20], CLAMPED): clamp(amp·noise) to
        // [0,1] → map to [1,20] = a bright positive flash, never negative.
        let normalized = self.evaluate_legacy(input, range);
        self.map_to_output_range(normalized)
    }

    /// The "normalized" curve output before output-range remapping.
    /// Ports `c_function_definition::evaluate_legacy`: per-type value, then
    /// the RANGE second-curve lerp, then exclusion re-expansion, then the
    /// CLAMPED pin to [0, 1].
    pub fn evaluate_legacy(&self, input: f32, range: f32) -> f32 {
        let ranged = self.header.flags.is_ranged();
        let v = self.curve.eval_legacy(ranged, input, range);
        // Engine RANGE branch: when a second compact is present, blend the
        // two curves by `range`: first + (second - first) * range.
        let v = match &self.ranged_second {
            Some(second) => {
                let s = second.eval_legacy(ranged, input, range);
                v + (s - v) * range
            }
            None => v,
        };
        // Engine `evaluate_legacy @0x1804F9390` applies `unexclude_value
        // @0x1804facd0` to the per-type result (before the output map): when the
        // EXCLUSION flag (0x08) is set, re-expand the excluded discontinuity —
        // `if v > exclusion_min { v += exclusion_max - exclusion_min }`.
        let h = self.header();
        let v = if h.flags.has_exclusion() && v > h.exclusion_min {
            v + (h.exclusion_max - h.exclusion_min)
        } else {
            v
        };
        // The engine's last step: a CLAMPED function's normalized output is
        // pinned to [0, 1] here too, so callers drawing or composing the
        // normalized curve see what the game does.
        if h.flags.is_clamped() { v.clamp(0.0, 1.0) } else { v }
    }

    /// Linearly map a normalized output through `[clamp_range_min,
    /// clamp_range_max]`. Mirrors
    /// `c_function_definition::map_to_output_range_legacy`.
    fn map_to_output_range(&self, normalized: f32) -> f32 {
        let h = self.header();
        // A color graph has no output range: its clamp-range storage holds
        // color stops, and the engine maps only scalar graphs.
        if h.color_graph_type != ColorGraphType::Scalar {
            return normalized;
        }
        // Engine `c_function_definition::map_to_output_range_legacy`
        // (@0x1804F99A0, verified vs Ares evaluate_scalar): when the CLAMPED
        // flag (0x04 = engine header-dword bit 0x400) is set, the normalized
        // output is clamped to [0,1] BEFORE the lerp. Without this, a periodic
        // compact whose own amplitude (`amp_min/max`) already pushed the value
        // outside [0,1] gets re-mapped through clamp_range and explodes — e.g.
        // the mainmenu storm `self_illum_intensity` (periodic noise, amp
        // [-8,1.5], clamp_range [1,20]) resolved to -60.75 instead of 1.0.
        let n = if h.flags.is_clamped() {
            normalized.clamp(0.0, 1.0)
        } else {
            normalized
        };
        h.clamp_range_min() + n * (h.clamp_range_max() - h.clamp_range_min())
    }

    /// Fast path for the common case: callers that just want a single
    /// scalar value for a constant material parameter. Returns `Some`
    /// for constant (and trivially-constant compact) functions, `None`
    /// for anything that genuinely depends on input.
    ///
    /// Whether it is constant is the game's own test,
    /// `c_function_definition::is_constant` (Halo 3 Sapien `0x140474A90`):
    /// each type's curve is flat by its own rule ([`FunctionCurve::flat`]),
    /// a RANGE-flagged function only when both graphs are flat at the same
    /// level, a constant only when it is not ranged, an identity or a
    /// `multi_linear_key` never. The colour outputs' own short cuts (one
    /// colour, or equal stops) are [`Self::is_constant`]'s: this is the
    /// scalar.
    pub fn as_constant(&self) -> Option<f32> {
        let constant = match &self.curve {
            FunctionCurve::Constant => !self.header.flags.is_ranged(),
            curve => match (curve.flat(), self.ranged_second.as_deref().map(FunctionCurve::flat)) {
                (Some(_), None) => !self.header.flags.is_ranged(),
                (Some(first), Some(Some(second))) => (first - second).abs() < FLAT_EPSILON,
                (None, _) | (_, Some(None)) => false,
            },
        };
        // The value comes from `evaluate`, so exclusion re-expansion and the
        // output map are applied exactly as they are for an animated read.
        // An exponent is read at 1, away from its evaluator's guard at 0,
        // which the game's test does not look at.
        let input = if matches!(self.curve, FunctionCurve::Exponent(_)) { 1.0 } else { 0.0 };
        constant.then(|| self.evaluate(input, 0.0))
    }

    /// `c_function_definition::is_constant` whole (Halo 3 Sapien
    /// `0x140474A90`): the scalar test ([`Self::as_constant`]), then the
    /// colour output's own short cuts by `color_graph_type` (0x140474C8E):
    /// one colour is constant whatever the curve does (0x140474CA8); two,
    /// three and four colours are when the scalar is, or when the stops they
    /// walk are one colour: the first and the last of two (0x140474FBC),
    /// those and the second of three (0x140474F99), all four of four
    /// (0x140474CC9). A scalar graph is the scalar test alone. Identity is
    /// never constant.
    pub fn is_constant(&self) -> bool {
        let scalar = self.as_constant().is_some();
        let [first, second, third, last] = self.header.colors();
        match self.header.color_graph_type {
            ColorGraphType::Scalar => scalar,
            ColorGraphType::OneColor => true,
            ColorGraphType::TwoColor => scalar || first == last,
            ColorGraphType::ThreeColor => scalar || (first == last && first == second),
            ColorGraphType::FourColor => scalar || (first == last && first == second && first == third),
        }
    }

    /// Color-output evaluator — interpolates the `m_colors[4]` ARGB
    /// stops (bytes 4-19) by the scalar curve output. `OneColor` returns
    /// the single stop; `TwoColor`+ walk a piecewise gradient. `Scalar`
    /// graphs carry no stops → grayscale (n,n,n). Mirrors the engine's
    /// `c_function_definition::evaluate_color` → `map_to_color_range_legacy`.
    pub fn evaluate_color(&self, input: f32, range: f32) -> RealRgbColor {
        // The color gradient is indexed by the scalar curve's normalized output.
        self.map_to_color_range_legacy(self.evaluate_legacy(input, range))
    }

    /// Engine `c_function_definition::map_to_color_range_legacy` (0x1804f9af0):
    /// map an ALREADY-evaluated normalized scalar to an RGB color through the
    /// `m_colors[4]` ARGB gradient. Unlike [`Self::evaluate_color`] this does
    /// NOT re-run the scalar curve — `normalized_output` is used directly as the
    /// gradient position.
    fn map_to_color_range_legacy(&self, normalized_output: f32) -> RealRgbColor {
        let h = self.header();
        let colors = h.colors();
        let unpack = |c: u32| RealRgbColor {
            red: ((c >> 16) & 0xff) as f32 / 255.0,
            green: ((c >> 8) & 0xff) as f32 / 255.0,
            blue: (c & 0xff) as f32 / 255.0,
        };
        // Constant short-circuit: a Constant color function returns colors[0]
        // directly when unranged, or when the graph is Scalar/OneColor (no
        // gradient to walk).
        if h.function_type == FunctionType::Constant
            && (!h.flags.is_ranged()
                || matches!(h.color_graph_type, ColorGraphType::Scalar | ColorGraphType::OneColor))
        {
            return unpack(colors[0]);
        }
        let t = normalized_output.clamp(0.0, 1.0);
        // Engine indexes the 4-slot m_colors array NON-consecutively (see
        // `COLOR_SLOTS`). A Scalar graph returns grayscale (n,n,n), NOT white.
        if h.color_graph_type == ColorGraphType::Scalar {
            return RealRgbColor { red: t, green: t, blue: t };
        }
        let stops = editor::color_slots(h.color_graph_type);
        let stop = |k: usize| unpack(stops.get(k).and_then(|&slot| colors.get(slot)).copied().unwrap_or(0));
        if stops.len() == 1 {
            return stop(0);
        }
        let pos = t * (stops.len() - 1) as f32;
        let i = (pos.floor() as usize).min(stops.len() - 2);
        let f = pos - i as f32;
        let a = stop(i);
        let b = stop(i + 1);
        RealRgbColor {
            red: a.red + (b.red - a.red) * f,
            green: a.green + (b.green - a.green) * f,
            blue: a.blue + (b.blue - a.blue) * f,
        }
    }

    // -- Editing API -------------------------------------------------------

    fn header_mut(&mut self) -> &mut TagFunctionHeader {
        &mut self.header
    }

    /// Serialize back to the raw `mapping_function` `data` blob:
    /// `header + compact(s) + editor-data trailer` (matching [`Self::parse`]).
    ///
    /// An unmodified function returns its original bytes verbatim (byte-exact
    /// round-trip), and one with only header edits those bytes under the
    /// edited header. After any other edit it rebuilds the header + compact(s) and
    /// re-appends the editor trailer. For transition/periodic/exponent the
    /// editor mirrors the compact (unless EXCLUSION is set, when the editor
    /// keeps the authored amplitudes), so the trailer is regenerated from the
    /// compacts to stay consistent; the multi_part editor trailer is
    /// maintained by [`crate::tag_function::editor::TagFunctionEditor`] and preserved verbatim here.
    pub fn to_bytes(&self) -> Vec<u8> {
        if !self.dirty && !self.raw.is_empty() {
            // A header edit (output range, colors, color graph type) is
            // written over the bytes as read, so the compacts and the
            // trailer stay exactly as they were. An unedited header is the
            // bytes it was read from.
            let mut out = self.raw.clone();
            if let Some(header) = out.get_mut(..32) {
                header.copy_from_slice(&self.header.to_bytes());
            }
            return out;
        }
        let mut out = self.header.to_bytes().to_vec();
        self.curve.write(Endian::Le, &mut out);
        if let Some(second) = &self.ranged_second {
            second.write(Endian::Le, &mut out);
        }
        // Recompute the total compact size in the serialized header so the
        // editor trailer offset stays correct after an edit changed the type.
        let compact_total = out.len() - 32;
        if let Some(size) = out.get_mut(28..32) {
            size.copy_from_slice(&(compact_total as i32).to_le_bytes());
        }
        // Re-append the editor trailer (unless OPTIMIZED, which has none).
        if !self.header().flags.is_optimized() {
            let trailer = self.editor_trailer_bytes();
            out.extend_from_slice(&trailer);
        }
        out
    }

    /// The editor-data trailer to serialize. For transition/periodic/exponent
    /// the on-disk editor struct is byte-identical to the compact, so it is
    /// regenerated from the compact(s) to remain consistent after an edit.
    /// For multi_part (and anything else) the raw `editor_data` preserved at
    /// parse — or set by [`TagFunctionEditor`] — is used verbatim.
    fn editor_trailer_bytes(&self) -> Vec<u8> {
        match self.function_type() {
            FunctionType::Transition | FunctionType::Periodic | FunctionType::Exponent => {
                // With EXCLUSION set the compact is derived from the editor
                // (`postprocess` copies it, then excludes the amplitudes), so
                // the editor holds the authored amplitudes and the compact
                // the excluded ones. Copying the compact back over the editor
                // would exclude them a second time at the next postprocess:
                // keep the editor as read while it still fits the graphs.
                let graphs = 1 + usize::from(self.ranged_second.is_some());
                let expected = editor_struct_size(self.function_type()) * graphs;
                if self.header().flags.has_exclusion() && self.editor_data.len() == expected {
                    return self.editor_data.clone();
                }
                let mut t = self.curve.compact_to_bytes();
                if let Some(second) = &self.ranged_second {
                    second.write(Endian::Le, &mut t);
                }
                t
            }
            _ => self.editor_data.clone(),
        }
    }

    /// Mark the function as edited so [`Self::to_bytes`] rebuilds rather than
    /// returning the pristine parsed bytes.
    fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Set or clear a header flag bit (`FunctionFlags::RANGE`, `CLAMPED`, ...).
    ///
    /// RANGE on a type with a compact means a second graph, which a flag bit
    /// cannot supply: setting it there is ignored (go through
    /// [`crate::tag_function::editor::TagFunctionEditor::set_ranged`]), and
    /// clearing it drops the second graph, so the header and the graphs
    /// never disagree.
    pub fn set_flag(&mut self, flag: u8, on: bool) {
        let mut flag = flag;
        if flag & FunctionFlags::RANGE != 0 && type_has_compact(self.function_type()) {
            if on {
                flag &= !FunctionFlags::RANGE;
            } else {
                self.ranged_second = None;
            }
        }
        let header = self.header_mut();
        if on {
            header.flags.0 |= flag;
        } else {
            header.flags.0 &= !flag;
        }
        self.mark_dirty();
    }

    /// Set the output range `[min, max]`. A color graph has no output range
    /// (its colors share that storage), so this leaves one unchanged, as the
    /// engine's editor does.
    ///
    /// A header edit: the compacts and the trailer are written as read.
    pub fn set_clamp_range(&mut self, min: f32, max: f32) {
        if self.header().color_graph_type != ColorGraphType::Scalar {
            return;
        }
        self.header_mut().set_clamp_range(min, max);
    }

    /// `math:functions:rescale` (tool 0x140B5DFE0): the output range and both
    /// exclusion bounds (bytes 4, 8, 20 and 24) times `by`. The tool scales
    /// those words as floats whatever the graph type, and so does this. A
    /// header edit, as [`Self::set_clamp_range`] is.
    pub(crate) fn rescale(&mut self, by: f32) {
        let header = self.header_mut();
        let min = header.clamp_range_min() * by;
        let max = header.clamp_range_max() * by;
        header.set_clamp_range(min, max);
        header.exclusion_min *= by;
        header.exclusion_max *= by;
    }

    /// Set the color-graph type. A header edit.
    pub fn set_color_graph_type(&mut self, kind: ColorGraphType) {
        self.header_mut().color_graph_type = kind;
    }

    /// Set one ARGB color slot (0..3). A header edit.
    pub fn set_color(&mut self, slot: usize, argb: u32) {
        self.header_mut().set_color(slot, argb);
    }

    /// Set the exclusion range (header bytes 20 and 24). A header edit, as
    /// [`Self::set_clamp_range`] is: the compacts and the trailer are written
    /// as read, so a later graph edit is what folds the new bounds in.
    pub fn set_exclusion_bounds(&mut self, min: f32, max: f32) {
        let header = self.header_mut();
        header.exclusion_min = min;
        header.exclusion_max = max;
    }
}

// ---------------------------------------------------------------------------
// TagFunction — a function in whichever on-disk encoding its game uses
// ---------------------------------------------------------------------------

/// The on-disk encoding of a function's `data` byte-block. The function
/// *model* (types, periodic/transition tables) is shared across the lineage;
/// only the byte layout differs, and the bytes alone don't say which layout
/// they are in — the caller knows from the game and the field's struct.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionEncoding {
    /// H3+ `function_definition_data` (Halo 3, ODST, Reach, Halo 4, H2A,
    /// Campaign Evolved): see [`BlobFunction`].
    Blob,
    /// Halo 2 classic `mapping_function` v1 byte-block: see [`H2Function`].
    H2,
}

/// A decoded `mapping_function`, in its game's encoding.
///
/// The read/evaluate surface is shared and dispatches per encoding. Editing,
/// and the blob's own structure (header, compacts), are
/// reached through [`Self::as_blob`] / [`Self::as_blob_mut`].
#[derive(Debug, Clone)]
pub enum TagFunction {
    Blob(BlobFunction),
    H2(H2Function),
}

impl From<BlobFunction> for TagFunction {
    fn from(f: BlobFunction) -> Self {
        Self::Blob(f)
    }
}

impl From<H2Function> for TagFunction {
    fn from(f: H2Function) -> Self {
        Self::H2(f)
    }
}

impl TagFunction {
    /// Parse an H3+ blob. Shorthand for
    /// `parse_encoded(FunctionEncoding::Blob, data)`.
    pub fn parse(data: &[u8]) -> Result<Self, TagFunctionError> {
        BlobFunction::parse(data).map(Self::Blob)
    }

    /// Parse `data` in the given encoding.
    pub fn parse_encoded(encoding: FunctionEncoding, data: &[u8]) -> Result<Self, TagFunctionError> {
        match encoding {
            FunctionEncoding::Blob => Self::parse(data),
            FunctionEncoding::H2 => H2Function::parse(data).map(Self::H2).map_err(TagFunctionError::H2),
        }
    }

    pub fn encoding(&self) -> FunctionEncoding {
        match self {
            Self::Blob(_) => FunctionEncoding::Blob,
            Self::H2(_) => FunctionEncoding::H2,
        }
    }

    pub fn as_blob(&self) -> Option<&BlobFunction> {
        match self {
            Self::Blob(f) => Some(f),
            Self::H2(_) => None,
        }
    }

    pub fn as_blob_mut(&mut self) -> Option<&mut BlobFunction> {
        match self {
            Self::Blob(f) => Some(f),
            Self::H2(_) => None,
        }
    }

    pub fn as_h2(&self) -> Option<&H2Function> {
        match self {
            Self::H2(f) => Some(f),
            Self::Blob(_) => None,
        }
    }

    pub fn as_h2_mut(&mut self) -> Option<&mut H2Function> {
        match self {
            Self::H2(f) => Some(f),
            Self::Blob(_) => None,
        }
    }

    /// Serialize back to the `data` byte-block in the encoding it was parsed
    /// from. Byte-identical for an unedited function.
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Self::Blob(f) => f.to_bytes(),
            Self::H2(f) => f.to_bytes(),
        }
    }

    pub fn function_type(&self) -> FunctionType {
        match self {
            Self::Blob(f) => f.function_type(),
            Self::H2(f) => f.function_type(),
        }
    }

    pub fn is_ranged(&self) -> bool {
        match self {
            Self::Blob(f) => f.is_ranged(),
            Self::H2(f) => f.is_ranged(),
        }
    }

    /// Number of graph slots: 2 when ranged, else 1.
    pub fn graph_count(&self) -> usize {
        1 + self.is_ranged() as usize
    }

    /// Number of populated color slots (0 = scalar).
    pub fn color_count(&self) -> usize {
        match self {
            Self::Blob(f) => f.color_count(),
            Self::H2(f) => editor::color_slots(f.color_graph_type()).len(),
        }
    }

    /// Scalar vs N-color.
    pub fn color_graph_type(&self) -> ColorGraphType {
        match self {
            Self::Blob(f) => f.color_graph_type(),
            Self::H2(f) => f.color_graph_type(),
        }
    }

    // Halo 2 functions have no clamped/cyclic/exclusion flags.

    pub fn is_clamped(&self) -> bool {
        self.as_blob().is_some_and(BlobFunction::is_clamped)
    }

    pub fn is_cyclic(&self) -> bool {
        self.as_blob().is_some_and(BlobFunction::is_cyclic)
    }

    pub fn is_exclusion(&self) -> bool {
        self.as_blob().is_some_and(BlobFunction::is_exclusion)
    }

    /// Evaluate at `(input, range)` to the final scalar value.
    pub fn evaluate(&self, input: f32, range: f32) -> f32 {
        match self {
            Self::Blob(f) => f.evaluate(input, range),
            Self::H2(f) => f.evaluate_scalar(input, range),
        }
    }

    /// The normalized curve before output-range remapping.
    pub fn evaluate_legacy(&self, input: f32, range: f32) -> f32 {
        match self {
            Self::Blob(f) => f.evaluate_legacy(input, range),
            Self::H2(f) => f.evaluate(input, range),
        }
    }

    /// Color output at `(input, range)`: the color gradient indexed by the
    /// normalized curve.
    pub fn evaluate_color(&self, input: f32, range: f32) -> RealRgbColor {
        match self {
            Self::Blob(f) => f.evaluate_color(input, range),
            Self::H2(f) => {
                let argb = f.evaluate_color(f.evaluate(input, range));
                let channel = |shift: u32| ((argb >> shift) & 0xFF) as f32 / 255.0;
                RealRgbColor { red: channel(16), green: channel(8), blue: channel(0) }
            }
        }
    }

    /// `Some` when the value does not depend on the inputs.
    pub fn as_constant(&self) -> Option<f32> {
        match self {
            Self::Blob(f) => f.as_constant(),
            Self::H2(f) => f.is_constant().then(|| f.evaluate_scalar(0.0, 0.0)),
        }
    }

    /// The game's whole test for a Halo 3-on function
    /// ([`BlobFunction::is_constant`]); Halo 2's has its own.
    pub fn is_constant(&self) -> bool {
        match self {
            Self::Blob(f) => f.is_constant(),
            Self::H2(f) => f.is_constant(),
        }
    }
}

/// The `data` blob a freshly-created `mapping_function` starts life with.
///
/// This is what the engine writes, not a plausible-looking blank. Reach's
/// `c_function_definition::tag_placement_new` calls
/// `initialize_from_garbage_memory`, which is four steps:
///
/// - `ensure_valid` — a blob under 32 bytes is resized to 32 and zeroed, which
///   is the engine's own verdict that a 0-byte function is not a valid one;
/// - `set_clamp_range_max(1.0)` — writes 1.0 at offset 8 (scalar graphs only);
/// - `set_function_type(0)` — `Identity`. A no-op here: it re-runs only when the
///   type byte or the blob size would change, and both already match, since
///   Identity's compact size is 0 so the total stays `2 * 0 + 32`;
/// - `set_clamped(true)` then `postprocess` — Identity has no per-type pass (the
///   switch is on `type - 2`, which underflows), so `can_be_gpu` stays set and
///   the flags end as `GPU | CLAMPED`, with `OPTIMIZED` explicitly cleared.
///
/// Gated against the shipped corpus rather than trusted: of 361,707 function
/// blobs across Reach, Halo 3 and Halo 4, exactly 70 are Identity-typed, and 69
/// of those are byte-identical to what this returns. (The odd one out differs
/// only by a stale `OPTIMIZED` bit, which `postprocess` clears.)
pub fn default_function_definition_bytes(endian: Endian) -> Vec<u8> {
    let mut bytes = [0u8; 32];
    bytes[0] = FunctionType::Identity as u8;
    bytes[1] = FunctionFlags::CLAMPED | FunctionFlags::GPU;
    // `clamp_range_max` at offset 8. The rest of the header — clamp_range_min,
    // the color union, both exclusion bounds and the trailing compact size —
    // stays zeroed: that is what `ensure_valid`'s memset leaves behind, and
    // nothing later in the sequence overwrites it.
    let max = 1.0f32;
    bytes[8..12].copy_from_slice(&match endian {
        Endian::Le => max.to_le_bytes(),
        Endian::Be => max.to_be_bytes(),
    });
    bytes.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader editors' constants: the header alone, GPU flag, min ==
    /// max == value; a color one is one-color with the color first.
    #[test]
    fn new_constants_are_the_shader_editors_shape() {
        let scalar = BlobFunction::new_constant(0.5).to_bytes();
        let mut expected = [0u8; 32];
        expected[0] = 1;
        expected[1] = FunctionFlags::GPU;
        expected[4..8].copy_from_slice(&0.5f32.to_le_bytes());
        expected[8..12].copy_from_slice(&0.5f32.to_le_bytes());
        assert_eq!(scalar, expected);
        assert_eq!(TagFunction::from(BlobFunction::new_constant(0.5)).as_constant(), Some(0.5));

        let color = BlobFunction::new_constant_color(0xff80_4020).to_bytes();
        let mut expected = [0u8; 32];
        expected[0] = 1;
        expected[1] = FunctionFlags::GPU;
        expected[2] = 1;
        expected[4..8].copy_from_slice(&0xff80_4020u32.to_le_bytes());
        assert_eq!(color, expected);
    }

    pub(super) fn linear_blob(flags: u8, compacts: &[(f32, f32)]) -> Vec<u8> {
        let mut data = vec![0u8; 32];
        data[0] = FunctionType::Linear as u8;
        data[1] = flags;
        data[2] = ColorGraphType::Scalar as u8;
        // compact_size is the total over every graph.
        data[28..32].copy_from_slice(&(8 * compacts.len() as i32).to_le_bytes());
        for (slope, offset) in compacts {
            data.extend_from_slice(&slope.to_le_bytes());
            data.extend_from_slice(&offset.to_le_bytes());
        }
        data
    }

    /// H2 byte-block: header, clamp range `[min, max]` (the union), zero
    /// padding to byte 20, then graph floats; sized as the engine sizes it.
    pub(super) fn h2_block(ty: u8, flags: u8, fn1: u8, min_max: [f32; 2], graph: &[f32]) -> Vec<u8> {
        let mut b = vec![ty, flags, fn1, 0];
        for v in min_max {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.resize(h2::HEADER_SIZE, 0);
        for v in graph {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.resize(h2::block_size(FunctionType::from_byte(ty).unwrap()).max(b.len()), 0);
        b
    }

    #[test]
    fn tag_function_dispatches_on_the_stated_encoding() {
        // Linear, points (0,0.2) (1,0.7) → slope 0.5 offset 0.2, output range [0, 10].
        let bytes = h2_block(4, 0, 0, [0.0, 10.0], &[0.0, 0.2, 1.0, 0.7, 0.5, 0.2]);
        let f = TagFunction::parse_encoded(FunctionEncoding::H2, &bytes).unwrap();
        assert_eq!(f.encoding(), FunctionEncoding::H2);
        assert!(f.as_blob().is_none());
        assert_eq!(f.function_type(), FunctionType::Linear);
        assert_eq!(f.graph_count(), 1);
        assert!((f.evaluate_legacy(0.4, 0.0) - 0.4).abs() < 1e-6);
        assert!((f.evaluate(0.4, 0.0) - 4.0).abs() < 1e-5, "mapped through the clamp range");
        assert_eq!(f.to_bytes(), bytes);

        // A 16-byte block is too short to be a blob: the encoding is the
        // caller's to state, not something parse guesses.
        assert!(matches!(
            TagFunction::parse_encoded(FunctionEncoding::Blob, &bytes[..16]),
            Err(TagFunctionError::TooShort { len: 16 })
        ));
        assert!(matches!(
            TagFunction::parse_encoded(FunctionEncoding::H2, &[99, 0, 0, 0]),
            Err(TagFunctionError::H2(H2FunctionError::BadFunctionType { byte: 99 }))
        ));

        let blob = linear_blob(0, &[(1.0, 0.0)]);
        let f = TagFunction::parse(&blob).unwrap();
        assert_eq!(f.encoding(), FunctionEncoding::Blob);
        assert!(f.as_blob().is_some());
        assert_eq!(f.to_bytes(), blob);
    }

    #[test]
    fn h2_constant_is_constant_and_color_count_maps_to_graph_type() {
        let f = TagFunction::parse_encoded(FunctionEncoding::H2, &h2_block(1, 0, 0, [0.25, 0.0], &[1.0, 1.0])).unwrap();
        assert_eq!(f.as_constant(), Some(0.25));
        assert_eq!(f.color_graph_type(), ColorGraphType::Scalar);

        // Ranged: lerps the clamp range by `range`, so not constant.
        let f = TagFunction::parse_encoded(FunctionEncoding::H2, &h2_block(1, 1, 0, [0.25, 0.75], &[1.0, 1.0])).unwrap();
        assert_eq!(f.as_constant(), None);
        assert!((f.evaluate(0.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(f.graph_count(), 2);

        // Two colors: the color graph type is the flags' high nibble.
        let f = TagFunction::parse_encoded(FunctionEncoding::H2, &h2_block(1, 2 << 4, 0, [0.0, 0.0], &[1.0, 1.0])).unwrap();
        assert_eq!(f.color_graph_type(), ColorGraphType::TwoColor);
        assert_eq!(f.color_count(), 2);
    }

    #[test]
    fn to_bytes_roundtrips_simple_linear() {
        let data = linear_blob(0, &[(2.0, 0.5)]);
        let f = BlobFunction::parse(&data).unwrap();
        let out = f.to_bytes();
        assert_eq!(out, data);
        assert_eq!(BlobFunction::parse(&out).unwrap().function_type(), FunctionType::Linear);
    }

    #[test]
    fn to_bytes_preserves_range_second_curve() {
        // RANGE-flagged Linear: two compacts back-to-back behind one header.
        let data = linear_blob(FunctionFlags::RANGE, &[(1.0, 0.0), (3.0, 1.0)]);
        let f = BlobFunction::parse(&data).unwrap();
        assert!(f.ranged_second.is_some(), "second curve not parsed");
        // The whole blob (both compacts) must survive serialization.
        assert_eq!(f.to_bytes(), data, "RANGE second compact dropped on to_bytes");
        assert!(BlobFunction::parse(&f.to_bytes()).unwrap().ranged_second.is_some());
    }

    fn hexvec(s: &str) -> Vec<u8> {
        s.split_whitespace()
            .map(|b| u8::from_str_radix(b, 16).unwrap())
            .collect()
    }

    /// Golden ranged-periodic `mapping_function` from
    /// `levels/solo/100_citadel/shaders/panel_elevator.shader`:
    /// header(32) + 2×20 periodic compacts + 2×20 periodic editors = 112B.
    fn golden_ranged_periodic() -> Vec<u8> {
        hexvec(
            "03 25 02 00 25 19 00 00 00 00 00 00 00 00 00 00 0e 0b 00 00 00 00 00 00 00 00 00 00 28 00 00 00 \
             02 cd cd cd 00 00 80 3f 00 00 00 00 00 00 00 00 00 00 80 3f \
             00 cd cd cd 00 00 80 3f 00 00 00 00 00 00 00 00 00 00 80 3f \
             02 cd cd cd 00 00 80 3f 00 00 00 00 00 00 00 00 00 00 80 3f \
             00 cd cd cd 00 00 80 3f 00 00 00 00 00 00 00 00 00 00 80 3f",
        )
    }

    #[test]
    fn golden_ranged_periodic_parses_and_roundtrips_byte_exact() {
        let data = golden_ranged_periodic();
        assert_eq!(data.len(), 112);
        let f = BlobFunction::parse(&data).unwrap();
        assert_eq!(f.function_type(), FunctionType::Periodic);
        assert!(f.is_ranged());
        assert_eq!(f.graph_count(), 2);
        assert!(f.ranged_second.is_some());
        assert_eq!(f.color_count(), 2); // TwoColor
        assert_eq!(f.header().compact_size, 40); // TOTAL over both graphs
        assert_eq!(f.editor_data().len(), 40); // 2×20 periodic editors
        // Unmodified → byte-identical round-trip (raw preserved).
        assert_eq!(f.to_bytes(), data);
    }

    #[test]
    fn edited_periodic_rebuilds_with_editor_trailer_not_truncated() {
        // The bug this guards: an edited non-trivial function must NOT drop the
        // editor trailer (old to_bytes wrote header+compact only).
        let data = golden_ranged_periodic();
        let mut f = BlobFunction::parse(&data).unwrap();
        f.set_flag(FunctionFlags::CYCLIC, true); // marks dirty → rebuild path
        let out = f.to_bytes();
        // header(32) + 2×20 compacts + 2×20 regenerated editors = 112.
        assert_eq!(out.len(), 112, "editor trailer dropped on edited save");
        // compact_size header field stays the TOTAL.
        let reparsed = BlobFunction::parse(&out).unwrap();
        assert_eq!(reparsed.header().compact_size, 40);
        assert!(reparsed.is_ranged());
        assert_eq!(reparsed.editor_data().len(), 40);
    }

    /// The bytes the layout leaves unused (here the 0xcd after each periodic
    /// index) are written back as read by a rebuild, and both byte orders
    /// carry them.
    #[test]
    fn unused_bytes_survive_a_rebuild_and_both_swaps() {
        let data = golden_ranged_periodic();
        let mut f = BlobFunction::parse(&data).unwrap();
        f.set_flag(FunctionFlags::CYCLIC, false); // already clear: only forces the rebuild
        assert_eq!(f.to_bytes(), data);
        let big = convert_function_definition(&data, Endian::Le, Endian::Be).unwrap();
        assert_eq!(&big[32..36], &[0x02, 0xcd, 0xcd, 0xcd], "an index and its padding are bytes");
        // The second graph's compact opens with its own index, which the
        // word swap reversed (the index landed in the fourth byte).
        assert_eq!(&big[52..56], &[0x00, 0xcd, 0xcd, 0xcd], "and the second graph's too");
        assert_eq!(&big[36..40], &1.0f32.to_be_bytes(), "the frequency is a word");
        assert_eq!(swap_function_definition(&big), Some(data));
    }

    /// A header edit writes the header over the bytes as read: an
    /// over-allocated trailer a rebuild would cut stays as it was.
    #[test]
    fn a_header_edit_keeps_the_bytes_after_the_header() {
        let mut data = linear_blob(0, &[(2.0, 0.5)]);
        data.extend_from_slice(&[0xcd; 8]);
        let mut f = BlobFunction::parse(&data).unwrap();
        f.set_clamp_range(1.0, 3.0);
        let written = f.to_bytes();
        assert_eq!(&written[32..], &data[32..]);
        assert_eq!(BlobFunction::parse(&written).unwrap().header().clamp_range_max(), 3.0);
    }

    #[test]
    fn a_color_graph_keeps_its_stops_and_has_no_output_range() {
        let data = golden_ranged_periodic();
        let mut f = BlobFunction::parse(&data).unwrap();
        assert_eq!(f.header().color_graph_type, ColorGraphType::TwoColor);
        let colors = f.header().colors();
        f.set_clamp_range(0.0, 2.0);
        assert_eq!(f.header().colors(), colors, "the color stops must survive");
        // The normalized value comes back unmapped, not through stop bits.
        assert_eq!(f.evaluate(0.3, 0.0), f.evaluate_legacy(0.3, 0.0));
    }

    #[test]
    fn a_clamped_function_pins_its_normalized_output() {
        let mut header = header_with(0, 0.0, 1.0);
        header[1] = FunctionFlags::CLAMPED;
        let f = BlobFunction::parse(&header).unwrap();
        assert_eq!(f.function_type(), FunctionType::Identity);
        assert_eq!(f.evaluate_legacy(2.0, 0.0), 1.0);
        assert_eq!(f.evaluate_legacy(-1.0, 0.0), 0.0);
    }

    #[test]
    fn unranged_periodic_roundtrip_is_not_truncated() {
        // 32 header + 20 compact + 20 editor = 72 (the old code truncated to 52).
        let mut data = vec![0u8; 32];
        data[0] = FunctionType::Periodic as u8;
        data[28..32].copy_from_slice(&20i32.to_le_bytes());
        data.extend_from_slice(&[2, 0xcd, 0xcd, 0xcd]); // function_index=2 + pad
        data.extend_from_slice(&1.0f32.to_le_bytes()); // frequency
        data.extend_from_slice(&0.0f32.to_le_bytes()); // phase
        data.extend_from_slice(&0.0f32.to_le_bytes()); // amp_min
        data.extend_from_slice(&1.0f32.to_le_bytes()); // amp_max
        let editor = data[32..52].to_vec();
        data.extend_from_slice(&editor); // 20-byte editor mirror
        assert_eq!(data.len(), 72);
        let mut f = BlobFunction::parse(&data).unwrap();
        assert_eq!(f.editor_data().len(), 20);
        assert_eq!(f.to_bytes(), data, "unranged periodic byte-exact");
        // Even after an edit the length holds (32+20+20).
        f.set_clamp_range(0.0, 1.0);
        assert_eq!(f.to_bytes().len(), 72);
        f.set_flag(FunctionFlags::CYCLIC, true); // and through a rebuild
        assert_eq!(f.to_bytes().len(), 72);
    }

    #[test]
    fn the_range_flag_follows_the_graphs_on_a_compact_type() {
        let mut f = BlobFunction::parse(&linear_blob(0, &[(1.0, 0.0)])).unwrap();
        f.set_flag(FunctionFlags::RANGE, true);
        assert!(!f.header().flags.is_ranged(), "a flag cannot add a second graph");

        let mut f = BlobFunction::parse(&linear_blob(FunctionFlags::RANGE, &[(1.0, 0.0), (3.0, 1.0)])).unwrap();
        f.set_flag(FunctionFlags::RANGE, false);
        assert!(f.ranged_second.is_none(), "clearing RANGE must drop the second graph");
    }

    #[test]
    fn a_default_linear_key_is_an_identity_ramp() {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::LinearKey as u8;
        FunctionCurve::default_for(FunctionType::LinearKey).write(Endian::Le, &mut blob);
        let len = blob.len() - 32;
        assert_eq!(len, 80);
        blob[28..32].copy_from_slice(&(len as i32).to_le_bytes());
        let mut f = BlobFunction::parse(&blob).unwrap();
        // The default keys are (0,0), (1,1), (1,1), (1,1): an identity ramp,
        // once the caches are laid out the way the engine reads them.
        assert!((f.evaluate_legacy(0.5, 0.0) - 0.5).abs() < 1e-4, "{}", f.evaluate_legacy(0.5, 0.0));
        assert!((f.evaluate_legacy(0.25, 0.0) - 0.25).abs() < 1e-4);
        // Coincident keys ramp over the 0.001 postprocess keeps between them,
        // so past the second key the curve holds at its y.
        assert!((f.evaluate_legacy(1.0025, 0.0) - 1.0).abs() < 1e-3, "{}", f.evaluate_legacy(1.0025, 0.0));
        // A rebuild round-trips, and what it wrote evaluates the same way.
        f.set_flag(FunctionFlags::CYCLIC, false); // already clear: only forces the rebuild
        let back = BlobFunction::parse(&f.to_bytes()).unwrap();
        assert_eq!(back.function_type(), FunctionType::LinearKey);
        assert!((back.evaluate_legacy(0.5, 0.0) - 0.5).abs() < 1e-4);
    }

    /// With EXCLUSION set, the editor holds the authored amplitudes and the
    /// compact the excluded ones; a dirty save keeps the editor as read.
    #[test]
    fn an_excluded_function_keeps_its_editor_amplitudes_on_a_dirty_save() {
        let reals = |values: [f32; 3]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Exponent as u8;
        blob[1] = FunctionFlags::EXCLUSION;
        blob[20..24].copy_from_slice(&0.2f32.to_le_bytes()); // exclusion min
        blob[24..28].copy_from_slice(&0.8f32.to_le_bytes()); // exclusion max
        blob[28..32].copy_from_slice(&12i32.to_le_bytes());
        blob.extend(reals([0.0, 0.4, 1.0])); // compact: excluded amplitude
        blob.extend(reals([0.0, 1.0, 1.0])); // editor: authored amplitude
        let mut f = BlobFunction::parse(&blob).unwrap();
        f.set_flag(FunctionFlags::CYCLIC, true); // forces the rebuild
        let written = f.to_bytes();
        assert_eq!(written.len(), blob.len());
        assert_eq!(&written[44..56], &reals([0.0, 1.0, 1.0])[..], "the editor is not overwritten by the compact");
        assert_eq!(&written[32..44], &reals([0.0, 0.4, 1.0])[..]);
    }

    /// A curve whose compact does not parse keeps just that compact: a header
    /// edit is written, and the compact follows it once.
    #[test]
    fn an_unparsed_compact_keeps_header_edits_and_is_written_once() {
        let mut blob = vec![0u8; 32];
        blob[0] = 4; // Linear, whose compact is 8 bytes
        blob[28..32].copy_from_slice(&4i32.to_le_bytes());
        blob.extend_from_slice(&[1, 2, 3, 4]);
        let mut f = BlobFunction::parse(&blob).unwrap();
        assert!(matches!(&f.curve, FunctionCurve::Unparsed(raw) if raw == &[1, 2, 3, 4]));
        assert_eq!(f.to_bytes(), blob, "untouched, it is the original bytes");

        f.set_clamp_range(2.0, 3.0);
        assert_eq!(&f.to_bytes()[32..], &[1, 2, 3, 4], "a header edit keeps the bytes after the header");
        f.set_flag(FunctionFlags::CYCLIC, true); // forces the rebuild
        let written = f.to_bytes();
        assert_eq!(&written[32..36], &[1, 2, 3, 4], "the compact follows the header");
        assert_eq!(crate::io::slice::i32_at(&written, 28, crate::io::Endian::Le).unwrap(), 4);
        let back = BlobFunction::parse(&written).unwrap();
        assert_eq!(back.evaluate(0.0, 0.0), 2.0, "the header edit was written");
    }

    /// A ranged multi_linear_key carries 32 floats per graph (256 bytes here),
    /// not linear_key's 20. Read as a linear key, a dirty save cut it to 80
    /// bytes; kept whole, every byte survives a header edit.
    #[test]
    fn a_ranged_multi_linear_key_keeps_its_whole_compact_through_a_dirty_save() {
        let compact: Vec<u8> = (0..256u32).map(|i| (i % 251) as u8).collect();
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::MultiLinearKey as u8;
        blob[1] = FunctionFlags::RANGE;
        blob[28..32].copy_from_slice(&256i32.to_le_bytes());
        blob.extend_from_slice(&compact);
        let mut f = BlobFunction::parse(&blob).unwrap();
        assert!(matches!(&f.curve, FunctionCurve::Unparsed(raw) if raw == &compact));
        assert!(f.ranged_second.is_none(), "the second graph is inside the kept bytes");

        f.set_clamp_range(2.0, 3.0);
        f.set_flag(FunctionFlags::CYCLIC, true); // forces the rebuild
        let written = f.to_bytes();
        assert_eq!(written.len(), 32 + 256);
        assert_eq!(&written[32..], &compact[..]);
        assert_eq!(crate::io::slice::i32_at(&written, 28, crate::io::Endian::Le).unwrap(), 256);
    }

    /// Switching to multi_linear_key builds one zeroed 32-float graph, not a
    /// linear key's 80 bytes.
    #[test]
    fn a_new_multi_linear_key_is_one_thirty_two_float_graph() {
        let f = BlobFunction::new(FunctionType::MultiLinearKey);
        assert_eq!(f.header().compact_size, 128);
        let written = f.to_bytes();
        assert_eq!(written.len(), 32 + 128);
        assert!(written[32..].iter().all(|&b| b == 0));
    }

    /// grunt_armor.shader parameters[3] (`diffuse_coefficient`):
    /// constant function, value 1.0.
    const DIFFUSE_COEFFICIENT: [u8; 32] = [
        0x01, 0x20, 0x00, 0x00,             // type=Constant, flags=GPU, color=Scalar
        0x00, 0x00, 0x80, 0x3f,             // clamp_range_min = 1.0
        0x00, 0x00, 0x80, 0x3f,             // clamp_range_max = 1.0
        0, 0, 0, 0, 0, 0, 0, 0,             // colors[2..3] = 0
        0, 0, 0, 0, 0, 0, 0, 0,             // exclusion_min/max = 0
        0, 0, 0, 0,                          // compact_size = 0
    ];

    /// grunt_armor.shader parameters[4] (`specular_coefficient`):
    /// unranged constant, min=1.0, max=0.318...
    /// The operative value for an unranged constant is min (1.0).
    const SPECULAR_COEFFICIENT: [u8; 32] = [
        0x01, 0x20, 0x00, 0x00,
        0x00, 0x00, 0x80, 0x3f,             // 1.0
        0x83, 0xf9, 0xa2, 0x3e,             // 0.31831 (1/π) — max field
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];

    /// grunt_armor.shader parameters[6] (`roughness`):
    /// unranged constant, min=0.2, max=1.0.
    const ROUGHNESS: [u8; 32] = [
        0x01, 0x20, 0x00, 0x00,
        0xcd, 0xcc, 0x4c, 0x3e,             // 0.2
        0x00, 0x00, 0x80, 0x3f,             // 1.0
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0,
    ];

    #[test]
    fn parses_constant_diffuse_coefficient() {
        let f = BlobFunction::parse(&DIFFUSE_COEFFICIENT).unwrap();
        assert_eq!(f.function_type(), FunctionType::Constant);
        assert!(f.flags().is_gpu());
        assert!(!f.flags().is_ranged());
        assert_eq!(f.color_graph_type(), ColorGraphType::Scalar);
        assert_eq!(f.as_constant(), Some(1.0));
        assert_eq!(f.evaluate(0.0, 0.0), 1.0);
        assert_eq!(f.evaluate(1.0, 1.0), 1.0);
    }

    #[test]
    fn unranged_constant_uses_min_not_max() {
        let f = BlobFunction::parse(&SPECULAR_COEFFICIENT).unwrap();
        // The operative value for an UNRANGED constant function is
        // clamp_range_min (bytes 4-7), NOT max (bytes 8-11).
        // evaluate_legacy returns 0.0 unranged → maps to min.
        assert_eq!(f.as_constant(), Some(1.0));
        assert_eq!(f.evaluate(0.0, 0.0), 1.0);
        assert_eq!(f.evaluate(123.4, 56.7), 1.0);
    }

    #[test]
    fn roughness_returns_min() {
        let f = BlobFunction::parse(&ROUGHNESS).unwrap();
        assert!((f.as_constant().unwrap() - 0.2).abs() < 1e-6);
        assert!((f.evaluate(0.5, 0.5) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn parses_identity() {
        let mut bytes = [0u8; 32];
        bytes[0] = 0x00; // function_type = Identity
        // clamp_range maps normalized → output
        bytes[4..8].copy_from_slice(&0.0f32.to_le_bytes());     // min
        bytes[8..12].copy_from_slice(&10.0f32.to_le_bytes());   // max
        let f = BlobFunction::parse(&bytes).unwrap();
        assert_eq!(f.function_type(), FunctionType::Identity);
        assert_eq!(f.as_constant(), None);
        // identity returns input as normalized → mapped through [0, 10]
        assert!((f.evaluate(0.5, 0.0) - 5.0).abs() < 1e-6);
        assert!((f.evaluate(1.0, 0.0) - 10.0).abs() < 1e-6);
    }

    #[test]
    fn truncated_compact_evaluates_to_min() {
        let mut bytes = [0u8; 32];
        bytes[0] = 0x03; // Periodic, with no compact after the header
        bytes[4..8].copy_from_slice(&5.0f32.to_le_bytes());
        bytes[8..12].copy_from_slice(&7.0f32.to_le_bytes());
        let f = BlobFunction::parse(&bytes).unwrap();
        assert_eq!(f.function_type(), FunctionType::Periodic);
        // Unsupported normalized = 0 → maps to min
        assert_eq!(f.evaluate(0.0, 0.0), 5.0);
        assert!(f.as_constant().is_none());
    }

    #[test]
    fn rejects_short_data() {
        assert!(matches!(
            BlobFunction::parse(&[0u8; 31]),
            Err(TagFunctionError::TooShort { len: 31 })
        ));
    }

    #[test]
    fn rejects_unknown_function_type() {
        let mut bytes = [0u8; 32];
        bytes[0] = 0xff;
        assert!(matches!(
            BlobFunction::parse(&bytes),
            Err(TagFunctionError::UnknownFunctionType { byte: 0xff })
        ));
    }

    /// Build a 32-byte header with the given function type + clamp range.
    fn header_with(func_type: u8, clamp_min: f32, clamp_max: f32) -> [u8; 32] {
        let mut bytes = [0u8; 32];
        bytes[0] = func_type;
        bytes[4..8].copy_from_slice(&clamp_min.to_le_bytes());
        bytes[8..12].copy_from_slice(&clamp_max.to_le_bytes());
        bytes
    }

    #[test]
    fn linear_evaluates() {
        // y = 2*x + 5, mapped through clamp [0, 1] (no-op)
        let mut blob = header_with(4, 0.0, 1.0).to_vec();
        blob.extend_from_slice(&2.0f32.to_le_bytes());  // slope
        blob.extend_from_slice(&5.0f32.to_le_bytes());  // offset
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Linear);
        // evaluate(x) = 2x + 5; clamp [0, 1] → linear remap from
        // normalized [0, 1] to [0, 1] is identity. So 2*0 + 5 = 5
        // would normally be the result, but the engine applies the
        // OUTPUT range, treating compact output as the [0,1] normalized
        // value. With clamp [0,1] the map is identity so we get 5.
        assert!((f.evaluate(0.0, 0.0) - 5.0).abs() < 1e-5);
        assert!((f.evaluate(1.0, 0.0) - 7.0).abs() < 1e-5);
    }

    #[test]
    fn linear_constant_recognized() {
        // slope=0, offset=3, clamp [0, 1] → constant 3.
        let mut blob = header_with(4, 0.0, 1.0).to_vec();
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&3.0f32.to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        // map_to_output_range(3) when clamp=[0,1] is 0 + 3*(1-0) = 3.
        assert_eq!(f.as_constant(), Some(3.0));
    }

    #[test]
    fn spline_evaluates_cubic() {
        // f(x) = 1*x³ + 0*x² + 0*x + 0 = x³
        let mut blob = header_with(7, 0.0, 1.0).to_vec();
        blob.extend_from_slice(&1.0f32.to_le_bytes()); // i
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // j
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // k
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // l
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Spline);
        assert!((f.evaluate(0.5, 0.0) - 0.125).abs() < 1e-5);
        assert!((f.evaluate(2.0, 0.0) - 8.0).abs() < 1e-5);
    }

    #[test]
    fn spline_constant_recognized() {
        // i=j=k=0, l=4 → constant 4 (after clamp [0, 1] identity remap).
        let mut blob = header_with(7, 0.0, 1.0).to_vec();
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&4.0f32.to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.as_constant(), Some(4.0));
    }

    #[test]
    fn a_zero_width_spline2_reads_its_constant_term() {
        let mut blob = header_with(10, 0.0, 1.0).to_vec();
        for v in [0.0f32, 0.0, 1.0, 0.25, 0.2, 0.0, 1.0] {
            blob.extend_from_slice(&v.to_le_bytes()); // i j k l left_x width bias
        }
        let f = BlobFunction::parse(&blob).unwrap();
        for x in [0.0, 0.2, 0.9] {
            assert_eq!(f.evaluate(x, 0.0), 0.25, "input {x}");
        }
    }

    #[test]
    fn spline2_evaluates_with_subrange() {
        // Inner spline f(t) = t. Sub-range [0.2, 0.7] (left_x=0.2, width=0.5).
        // Bias=0.5 → signed square root of u = (input - 0.2) / 0.5, unclamped.
        let mut blob = header_with(10, 0.0, 1.0).to_vec();
        // spline (i=j=l=0, k=1) → f(t) = t
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // i
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // j
        blob.extend_from_slice(&1.0f32.to_le_bytes()); // k
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // l
        blob.extend_from_slice(&0.2f32.to_le_bytes()); // left_x
        blob.extend_from_slice(&0.5f32.to_le_bytes()); // width
        blob.extend_from_slice(&0.5f32.to_le_bytes()); // bias = signed square root
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Spline2);
        // Engine `c_spline2_function_compact::evaluate @0x1804FBD40`:
        //   u  = (input - left_x) / width             (NOT clamped)
        //   u' = sign(u) * |u|^bias                    (bias=0.5 → signed sqrt)
        //   return inner_spline(u')                    (here f(t)=t → u')
        // input=0.45 → u=0.5 → u'=sqrt(0.5)=0.70711
        assert!((f.evaluate(0.45, 0.0) - 0.5f32.sqrt()).abs() < 1e-5);
        // input=0.0 → u=-0.4 → u'=-sqrt(0.4)=-0.63246 (no clamping)
        assert!((f.evaluate(0.0, 0.0) - (-(0.4f32.sqrt()))).abs() < 1e-5);
        // input=1.0 → u=1.6 → u'=sqrt(1.6)=1.26491 (extrapolates past 1)
        assert!((f.evaluate(1.0, 0.0) - 1.6f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn a_constant_reads_what_evaluate_returns_through_exclusion() {
        let mut header = header_with(4, 0.0, 1.0);
        header[1] = FunctionFlags::EXCLUSION;
        header[20..24].copy_from_slice(&0.2f32.to_le_bytes());
        header[24..28].copy_from_slice(&0.4f32.to_le_bytes());
        let mut blob = header.to_vec();
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // slope
        blob.extend_from_slice(&0.5f32.to_le_bytes()); // offset
        let f = BlobFunction::parse(&blob).unwrap();
        for x in [0.0, 0.3, 1.0] {
            assert_eq!(f.as_constant(), Some(f.evaluate(x, 0.0)), "input {x}");
        }
        assert!((f.as_constant().unwrap() - 0.7).abs() < 1e-6);
    }

    /// The game's test (Halo 3 Sapien `0x140474BCB`) looks at the amplitudes
    /// alone: equal ones are constant whatever the power, the evaluator's
    /// guard at 0 left aside; the value is the amplitude.
    #[test]
    fn an_exponent_with_equal_amplitudes_is_constant_whatever_its_power() {
        let mut blob = header_with(9, 0.0, 1.0).to_vec();
        blob.extend_from_slice(&0.25f32.to_le_bytes());
        blob.extend_from_slice(&0.25f32.to_le_bytes());
        blob.extend_from_slice(&(-1.0f32).to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        assert_ne!(f.evaluate(0.0, 0.0), f.evaluate(0.5, 0.0));
        assert_eq!(f.as_constant(), Some(0.25));
    }

    /// `c_function_definition::is_constant` (Halo 3 Sapien `0x140474A90`)
    /// covers every type with a compact by its own rule, within 1e-4, and a
    /// RANGE function whose two graphs are flat at one level.
    #[test]
    fn the_constant_test_covers_every_type_as_the_game_does() {
        let floats = |ftype: u8, values: &[f32]| {
            let mut blob = header_with(ftype, 0.0, 1.0).to_vec();
            for value in values {
                blob.extend_from_slice(&value.to_le_bytes());
            }
            BlobFunction::parse(&blob).unwrap()
        };
        // Transition and periodic: equal amplitudes, or a function of one or
        // zero.
        let transition = |index: u8, min: f32, max: f32| {
            let mut blob = header_with(2, 0.0, 1.0).to_vec();
            blob.extend_from_slice(&[index, 0, 0, 0]);
            blob.extend_from_slice(&min.to_le_bytes());
            blob.extend_from_slice(&max.to_le_bytes());
            BlobFunction::parse(&blob).unwrap()
        };
        assert_eq!(transition(0, 0.5, 0.5).as_constant(), Some(0.5));
        assert_eq!(transition(0, 0.2, 0.8).as_constant(), None);
        assert_eq!(transition(6, 0.2, 0.8).as_constant(), Some(0.8), "a function of one");
        let periodic = |index: u8, min: f32, max: f32| {
            let mut blob = header_with(3, 0.0, 1.0).to_vec();
            blob.extend_from_slice(&[index, 0, 0, 0]);
            for value in [1.0f32, 0.0, min, max] {
                blob.extend_from_slice(&value.to_le_bytes());
            }
            BlobFunction::parse(&blob).unwrap()
        };
        assert_eq!(periodic(2, 0.3, 0.3).as_constant(), Some(0.3));
        assert_eq!(periodic(2, 0.1, 0.9).as_constant(), None);
        assert_eq!(periodic(1, 0.1, 0.9).as_constant(), Some(0.1), "a function of zero");
        // A slope under the game's 1e-4 is none.
        assert!(floats(4, &[0.00005, 0.5]).as_constant().is_some());
        assert!(floats(4, &[0.001, 0.5]).as_constant().is_none());
        // A spline with only its constant term.
        assert!((floats(7, &[0.0, 0.0, 0.0, 0.4]).as_constant().unwrap() - 0.4).abs() < 1e-6);
        assert!(floats(7, &[0.0, 0.0, 0.1, 0.4]).as_constant().is_none());
    }

    /// The colour tail of `c_function_definition::is_constant` (Halo 3
    /// Sapien 0x140474C8E): one colour is constant over a moving curve; two,
    /// three and four colours are when the stops they walk match, slots 0
    /// and 3, then 1, then 2; a scalar graph goes by its curve alone.
    #[test]
    fn a_colour_output_is_constant_by_its_stops_as_the_game_tests_it() {
        let moving = |graph: u8, colors: [u32; 4]| {
            let mut blob = header_with(4, 0.0, 1.0).to_vec();
            blob[2] = graph;
            for (k, color) in colors.into_iter().enumerate() {
                blob[4 + 4 * k..8 + 4 * k].copy_from_slice(&color.to_le_bytes());
            }
            blob.extend_from_slice(&1.0f32.to_le_bytes());
            blob.extend_from_slice(&0.0f32.to_le_bytes());
            BlobFunction::parse(&blob).unwrap()
        };
        let (red, blue) = (0xFFFF_0000, 0xFF00_00FF);
        assert!(moving(1, [red, 0, 0, 0]).as_constant().is_none(), "the curve moves");
        assert!(moving(1, [red, 0, 0, 0]).is_constant(), "one colour");
        assert!(moving(2, [red, blue, blue, red]).is_constant(), "two: slots 0 and 3");
        assert!(!moving(2, [red, red, red, blue]).is_constant());
        assert!(moving(3, [red, red, blue, red]).is_constant(), "three: slots 0, 3 and 1");
        assert!(!moving(3, [red, blue, red, red]).is_constant());
        assert!(moving(4, [red, red, red, red]).is_constant());
        assert!(!moving(4, [red, red, blue, red]).is_constant(), "four: slot 2 too");
        assert!(!moving(0, [red, red, red, red]).is_constant(), "a scalar graph by its curve");
        let still = |graph: u8| {
            let mut blob = header_with(4, 0.0, 1.0).to_vec();
            blob[2] = graph;
            blob[4..8].copy_from_slice(&red.to_le_bytes());
            blob.extend_from_slice(&0.0f32.to_le_bytes());
            blob.extend_from_slice(&0.5f32.to_le_bytes());
            BlobFunction::parse(&blob).unwrap()
        };
        assert!(still(2).is_constant(), "a flat curve over two stops");
        assert!(TagFunction::Blob(moving(1, [red, 0, 0, 0])).is_constant());
    }

    /// A RANGE function is constant where both graphs are flat at one level
    /// (Halo 3 Sapien `0x140474B64` to `0x140474C7D`).
    #[test]
    fn a_ranged_function_is_constant_when_both_graphs_are_flat_alike() {
        let ranged = |second_offset: f32| {
            let mut blob = header_with(4, 0.0, 1.0).to_vec();
            blob[1] |= FunctionFlags::RANGE;
            blob[28..32].copy_from_slice(&16i32.to_le_bytes());
            for value in [0.0f32, 0.5, 0.0, second_offset] {
                blob.extend_from_slice(&value.to_le_bytes());
            }
            BlobFunction::parse(&blob).unwrap()
        };
        assert!((ranged(0.5).as_constant().unwrap() - 0.5).abs() < 1e-6);
        assert!(ranged(0.9).as_constant().is_none());
    }

    #[test]
    fn exponent_evaluates_pow_curve() {
        // amp_min=0, amp_max=1, exponent=2 → input^2
        let mut blob = header_with(9, 0.0, 1.0).to_vec();
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        blob.extend_from_slice(&2.0f32.to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Exponent);
        assert!((f.evaluate(0.5, 0.0) - 0.25).abs() < 1e-5);
        assert!((f.evaluate(0.7, 0.0) - 0.49).abs() < 1e-5);
    }

    #[test]
    fn transition_linear_passes_through() {
        // function_index=0 (linear), amp_min=0, amp_max=1
        let mut blob = header_with(2, 0.0, 1.0).to_vec();
        blob.push(0); blob.extend_from_slice(&[0, 0, 0]); // linear + padding
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Transition);
        // linear ramp 0..1
        assert!((f.evaluate(0.0, 0.0) - 0.0).abs() < 1e-5);
        assert!((f.evaluate(0.5, 0.0) - 0.5).abs() < 1e-5);
        assert!((f.evaluate(1.0, 0.0) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn transition_late_eases_in() {
        // function_index=3 (late = ease-in), amp_min=0, amp_max=1
        let mut blob = header_with(2, 0.0, 1.0).to_vec();
        blob.push(3); blob.extend_from_slice(&[0, 0, 0]);
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        // "late" (engine LUT row 3) eases in ≈ t² → ~0.25 at the midpoint.
        // Tolerance covers the 1024-entry byte quantization (±1/255 + interp).
        let mid = f.evaluate(0.5, 0.0);
        assert!((mid - 0.25).abs() < 0.01, "late(0.5) = {mid}");
        assert!(mid < 0.5, "late eases in");
    }

    #[test]
    fn transition_one_constant() {
        // function_index=6 (one) → constant amp_max
        let mut blob = header_with(2, 0.0, 1.0).to_vec();
        blob.push(6); blob.extend_from_slice(&[0, 0, 0]);
        blob.extend_from_slice(&0.5f32.to_le_bytes()); // amp_min
        blob.extend_from_slice(&3.0f32.to_le_bytes()); // amp_max
        let f = BlobFunction::parse(&blob).unwrap();
        // (3 - 0.5) * 1.0 + 0.5 = 3.0
        assert!((f.evaluate(0.42, 0.0) - 3.0).abs() < 1e-5);
    }

    #[test]
    fn periodic_cosine_oscillates() {
        // function_index=2 (cosine), frequency=1, phase=0, amp [-1, 1]
        let mut blob = header_with(3, -1.0, 1.0).to_vec();
        blob.push(2); blob.extend_from_slice(&[0, 0, 0]);
        blob.extend_from_slice(&1.0f32.to_le_bytes()); // frequency
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // phase
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // amp_min (compact)
        blob.extend_from_slice(&1.0f32.to_le_bytes()); // amp_max (compact)
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Periodic);
        // Engine periodic LUT (row 2): the cosine starts at the table TOP
        // (byte[0]=0xff → 1.0), unlike the old `0.5-0.5cos` approximation
        // which started at 0. At input 0: lut=1.0, compact=(1-0)*1+0=1.0,
        // outer [-1,1] → -1 + 1*2 = 1.0. (Clean grid hit, engine-exact.)
        assert!((f.evaluate(0.0, 0.0) - 1.0).abs() < 1e-2, "cosine@0");
        // The function must oscillate across the full [-1, 1] output band.
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for n in 0..400 {
            let v = f.evaluate(n as f32 * 0.05, 0.0); // input 0..20
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(hi > 0.8 && lo < -0.8, "cosine oscillates: [{lo}, {hi}]");
    }

    #[test]
    fn periodic_diagonal_wave_triangle() {
        // function_index=4 (diagonal_wave / triangle wave)
        let mut blob = header_with(3, 0.0, 1.0).to_vec();
        blob.push(4); blob.extend_from_slice(&[0, 0, 0]);
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&1.0f32.to_le_bytes());
        let f = BlobFunction::parse(&blob).unwrap();
        // Engine periodic LUT (row 4): the diagonal/triangle wave starts at
        // the table bottom (byte[0]=0x00 → 0.0) at input 0 (clean grid hit).
        assert!(f.evaluate(0.0, 0.0).abs() < 1e-2, "triangle@0");
        // Over a span of inputs it must sweep the full [0, 1] band.
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        for n in 0..400 {
            let v = f.evaluate(n as f32 * 0.05, 0.0); // input 0..20
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(hi > 0.9 && lo < 0.1, "triangle oscillates: [{lo}, {hi}]");
    }

    #[test]
    fn linear_key_4_points() {
        // Type 5 (LinearKey). 4 control points: (0, 0), (0.25, 1.0),
        // (0.75, 1.0), (1.0, 0.0) — a trapezoid pulse.
        let mut blob = header_with(5, 0.0, 1.0).to_vec();
        // graph_points
        for &(x, y) in &[(0.0_f32, 0.0_f32), (0.25, 1.0), (0.75, 1.0), (1.0, 0.0)] {
            blob.extend_from_slice(&x.to_le_bytes());
            blob.extend_from_slice(&y.to_le_bytes());
        }
        // The engine evaluator reads ONLY these postprocess-cached vectors
        // (3-ramp-sum), not graph_points. For the trapezoid: a rise ramp over
        // [0,0.25] and a fall ramp over [0.75,1.0].
        // times_vector: per-ramp start-x (k=1 rise@0, k=2 fall@0.75).
        for &v in &[0.0_f32, 0.0, 0.75, 0.0] { blob.extend_from_slice(&v.to_le_bytes()); }
        // increment_vector: 1/width per ramp (both 1/0.25 = 4).
        for &v in &[0.0_f32, 4.0, 4.0, 0.0] { blob.extend_from_slice(&v.to_le_bytes()); }
        // y_delta_vector: [base_y, +rise, -fall, unused].
        for &v in &[0.0_f32, 1.0, -1.0, 0.0] { blob.extend_from_slice(&v.to_le_bytes()); }
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::LinearKey);
        // Ramp up: at t=0.125 → halfway between (0,0) and (0.25,1) = 0.5
        assert!((f.evaluate(0.125, 0.0) - 0.5).abs() < 1e-5);
        // Plateau: at t=0.5 → between (0.25,1) and (0.75,1) = 1
        assert!((f.evaluate(0.5, 0.0) - 1.0).abs() < 1e-5);
        // Ramp down: at t=0.875 → halfway from 1 to 0 = 0.5
        assert!((f.evaluate(0.875, 0.0) - 0.5).abs() < 1e-5);
        // Clamp before / after
        assert_eq!(f.evaluate(-1.0, 0.0), 0.0);
        assert_eq!(f.evaluate(2.0, 0.0), 0.0);
    }

    #[test]
    fn multi_part_linear_segments() {
        // Type 8 (MultiSpline / multi_part). 2 linear parts:
        // Part 1: x ∈ [0, 0.5], f(x) = 2x.        slope=2, offset=0
        // Part 2: x ∈ [0.5, 1.0], f(x) = -2x+2.   slope=-2, offset=2
        // Triangle peaking at (0.5, 1).
        let mut blob = header_with(8, 0.0, 1.0).to_vec();
        // function_count = 2
        blob.extend_from_slice(&2i32.to_le_bytes());
        // Part 1: header (type=4 linear, ending_x=0.5) + linear body
        blob.push(4); blob.extend_from_slice(&[0, 0, 0]);
        blob.extend_from_slice(&0.5_f32.to_le_bytes()); // ending_x
        blob.extend_from_slice(&2.0_f32.to_le_bytes()); // slope
        blob.extend_from_slice(&0.0_f32.to_le_bytes()); // offset
        // Part 2: header (type=4 linear, ending_x=1.0) + linear body
        blob.push(4); blob.extend_from_slice(&[0, 0, 0]);
        blob.extend_from_slice(&1.0_f32.to_le_bytes()); // ending_x
        blob.extend_from_slice(&(-2.0_f32).to_le_bytes()); // slope
        blob.extend_from_slice(&2.0_f32.to_le_bytes()); // offset
        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::MultiSpline);
        // Part 1 at x=0.25 → 0.5
        assert!((f.evaluate(0.25, 0.0) - 0.5).abs() < 1e-5);
        // Part 1 at x=0.5 → 1.0
        assert!((f.evaluate(0.5, 0.0) - 1.0).abs() < 1e-5);
        // Part 2 at x=0.75 → -1.5 + 2 = 0.5
        assert!((f.evaluate(0.75, 0.0) - 0.5).abs() < 1e-5);
        // Past the last part's ending_x: engine returns 0.0 (no extrapolation).
        assert!(f.evaluate(1.5, 0.0).abs() < 1e-5);
    }

    #[test]
    fn exponent_zero_returns_one() {
        // |exponent| < epsilon → the normalized value is 1.0, which the
        // output range then maps like any other.
        let mut blob = header_with(9, 0.0, 10.0).to_vec();
        blob.extend_from_slice(&0.0f32.to_le_bytes());
        blob.extend_from_slice(&5.0f32.to_le_bytes());
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // exponent ≈ 0
        let f = BlobFunction::parse(&blob).unwrap();
        // Exponent collapses to 1.0 via compact.evaluate, then maps
        // through clamp [0, 10] → 0 + 1.0*(10-0) = 10.
        assert!((f.evaluate(0.5, 0.0) - 10.0).abs() < 1e-4);
    }

    #[test]
    fn exclusion_widens_above_min() {
        // Identity + EXCLUSION flag: evaluate_legacy applies unexclude_value —
        // input > exclusion_min → input + (exclusion_max - exclusion_min).
        // clamp_range [0,1] without the CLAMPED flag is an identity map.
        let mut hdr = header_with(0, 0.0, 1.0);
        hdr[1] = 0x08; // EXCLUSION flag
        hdr[20..24].copy_from_slice(&0.5f32.to_le_bytes()); // exclusion_min
        hdr[24..28].copy_from_slice(&1.5f32.to_le_bytes()); // exclusion_max
        let f = BlobFunction::parse(&hdr).unwrap();
        // 0.3 <= min → unchanged
        assert!((f.evaluate(0.3, 0.0) - 0.3).abs() < 1e-5);
        // 0.7 > min → 0.7 + (1.5 - 0.5) = 1.7
        assert!((f.evaluate(0.7, 0.0) - 1.7).abs() < 1e-5);
    }

    #[test]
    fn ranged_linear_lerps_two_curves() {
        // Type 4 (Linear) with the RANGE flag set. Two back-to-back 8-byte
        // linear compacts: the first (slope=0, offset=0 → always 0), the
        // second (slope=0, offset=1 → always 1). The engine blends them by
        // the `range` argument: first + (second - first) * range = range.
        let mut blob = header_with(4, 0.0, 1.0).to_vec();
        blob[1] |= FunctionFlags::RANGE; // set RANGE flag on byte 1
        // compact_size (bytes 28..32) = 16, the total over both compacts.
        blob[28..32].copy_from_slice(&16i32.to_le_bytes());
        // First compact @ offset 32: slope=0, offset=0 → f(x) = 0.
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // slope
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // offset
        // Second compact @ offset 40: slope=0, offset=1 → f(x) = 1.
        blob.extend_from_slice(&0.0f32.to_le_bytes()); // slope
        blob.extend_from_slice(&1.0f32.to_le_bytes()); // offset

        let f = BlobFunction::parse(&blob).unwrap();
        assert_eq!(f.function_type(), FunctionType::Linear);
        assert!(f.flags().is_ranged());
        // Confirm the header's compact_size field decoded as the total.
        assert_eq!(f.header().compact_size, 16);
        // Two flat graphs at two levels: not constant.
        assert!(f.as_constant().is_none());
        // clamp_range [0,1] → map is identity; result == range-lerp == range.
        // input is irrelevant (both curves are constant), so probe at 0.42.
        assert!((f.evaluate(0.42, 0.0) - 0.0).abs() < 1e-5);
        assert!((f.evaluate(0.42, 1.0) - 1.0).abs() < 1e-5);
        assert!((f.evaluate(0.42, 0.5) - 0.5).abs() < 1e-5);
    }
}

#[cfg(test)]
mod byte_order_tests {
    use super::*;

    /// The blob a real multi_part curve is, in the byte order a 360 build wrote
    /// it. Built by hand rather than from `build_identity_multipart_bytes`,
    /// which emits little-endian -- feeding that to a big-endian swap is the
    /// mistake this test exists to not make.
    fn big_endian_multipart_blob() -> Vec<u8> {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::MultiSpline as u8;
        blob[4..8].copy_from_slice(&0.0f32.to_be_bytes()); // clamp min
        blob[8..12].copy_from_slice(&1.0f32.to_be_bytes()); // clamp max
        blob[28..32].copy_from_slice(&20i32.to_be_bytes()); // compact size

        // Compact: one Linear part running to the end of the curve.
        blob.extend_from_slice(&1i32.to_be_bytes());
        blob.push(4); // part type
        blob.extend_from_slice(&[0, 0, 0]); // padding beside it
        blob.extend_from_slice(&f32::MAX.to_be_bytes()); // ending x
        blob.extend_from_slice(&1.0f32.to_be_bytes()); // slope
        blob.extend_from_slice(&0.0f32.to_be_bytes()); // offset

        // Editor: count, then four 36-byte parts of which only the first is
        // used -- a Linear from (0,0) to (1,1).
        let mut editor = vec![0u8; 148];
        editor[0..4].copy_from_slice(&1i32.to_be_bytes());
        editor[4] = 4;
        editor[16..20].copy_from_slice(&1.0f32.to_be_bytes()); // p1.x
        editor[20..24].copy_from_slice(&1.0f32.to_be_bytes()); // p1.y
        blob.extend_from_slice(&editor);
        blob
    }

    /// A big-endian blob cut at any length is refused, except where the cut
    /// leaves a whole header and compact with no trailer, which is a complete
    /// (optimized) function. None of it panics.
    #[test]
    fn a_big_endian_blob_cut_at_any_length_is_refused_or_complete() {
        let blob = big_endian_multipart_blob();
        let compact_end = 32 + 20;
        for length in 0..blob.len() {
            let swapped = swap_function_definition(&blob[..length]);
            assert_eq!(swapped.is_some(), length == compact_end, "cut at {length}");
        }
        assert!(swap_function_definition(&blob).is_some());
    }

    /// A swapped curve is one this crate's own reader accepts.
    ///
    /// The stronger claim than "some bytes moved": the reader is little-endian
    /// throughout, so parsing the result proves the header, the compact and the
    /// trailer all ended up in the destination's order together. Getting only
    /// two of the three right is exactly the failure that reaches the engine as
    /// an access violation rather than as an error.
    ///
    /// Not a byte-for-byte round trip, because the swap is one-directional by
    /// construction -- it reads the size fields *after* swapping them, which is
    /// only correct for a big-endian input.
    #[test]
    fn a_swapped_curve_parses_as_a_little_endian_curve() {
        let original = big_endian_multipart_blob();
        // Read little-endian, the untouched blob describes a curve whose
        // compact runs to 335 megabytes. That number is the crash: the engine
        // takes it as the offset of the editor trailer and reads there.
        let misread = TagFunctionHeader::parse(&original).expect("the header is 32 bytes either way");
        assert_ne!(misread.compact_size, 20, "the source is not little-endian");
        let swapped = swap_function_definition(&original).expect("a real curve swaps");
        let parsed = BlobFunction::parse(&swapped).expect("and then reads");
        let header = parsed.header();
        assert_eq!(header.function_type, FunctionType::MultiSpline);
        assert_eq!(header.compact_size, 20);
        assert_eq!(header.clamp_range_max(), 1.0);
    }

    /// A periodic function in the byte order a 360 build wrote it: one index byte
    /// and three padding, then four reals — in the compact and again in the editor
    /// trailer.
    fn big_endian_periodic_blob(index: u8) -> Vec<u8> {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Periodic as u8;
        blob[4..8].copy_from_slice(&0.0f32.to_be_bytes());
        blob[8..12].copy_from_slice(&1.0f32.to_be_bytes());
        blob[28..32].copy_from_slice(&20i32.to_be_bytes()); // compact size
        for _ in 0..2 {
            blob.push(index); // function_index
            blob.extend_from_slice(&[0, 0, 0]); // padding beside it
            blob.extend_from_slice(&2.0f32.to_be_bytes()); // frequency
            blob.extend_from_slice(&0.5f32.to_be_bytes()); // phase
            blob.extend_from_slice(&0.0f32.to_be_bytes()); // amplitude min
            blob.extend_from_slice(&1.0f32.to_be_bytes()); // amplitude max
        }
        blob
    }

    /// The index byte is not a word, so it must not be reversed with one. Before,
    /// `[3, 0, 0, 0]` became `[0, 0, 0, 3]`: the reader took the padding for the
    /// index, and the four reals beside it stayed in the right place, so nothing
    /// looked wrong until the curve itself did.
    #[test]
    fn a_swapped_periodic_function_keeps_its_index_byte() {
        let swapped =
            swap_function_definition(&big_endian_periodic_blob(3)).expect("a real function swaps");

        let parsed = BlobFunction::parse(&swapped).expect("and then reads");
        let &FunctionCurve::Periodic(compact) = parsed.curve() else {
            panic!("a periodic function did not parse as one: {:?}", parsed.curve());
        };
        assert_eq!(compact.function_index, 3, "the index byte was swapped away");
        assert_eq!(compact.frequency, 2.0);
        assert_eq!(compact.phase, 0.5);
        assert_eq!(compact.amplitude_max, 1.0);
    }

    /// The trailer mirrors the compact, so its index byte has to survive too. A
    /// converted function whose trailer index is wrong re-derives a different
    /// compact on the next dirty save, which is how a one-time conversion turns
    /// into a change every time the tag is written.
    #[test]
    fn a_swapped_periodic_function_keeps_its_trailer_index_too() {
        let swapped =
            swap_function_definition(&big_endian_periodic_blob(3)).expect("a real function swaps");

        // 32-byte header, a 20-byte compact at 32..52, a 20-byte trailer at 52..72.
        assert_eq!(swapped[32], 3, "the compact lost its index byte");
        assert_eq!(swapped[52], 3, "the editor trailer lost its index byte");
        assert_eq!(&swapped[33..36], &[0, 0, 0], "padding moved into the index");
        assert_eq!(&swapped[53..56], &[0, 0, 0], "padding moved into the trailer index");
        assert_eq!(
            crate::io::slice::f32_at(&swapped, 36, crate::io::Endian::Le).unwrap(),
            2.0,
            "the reals beside the index did not get swapped",
        );
    }

    /// Every other function type opens with a word that does have an order, so the
    /// rule must not reach them.
    #[test]
    fn a_type_with_no_index_byte_still_swaps_its_first_word() {
        // A big-endian linear function, slope 2, offset 0.5.
        let mut blob = vec![FunctionType::Linear as u8, 0, 0, 0];
        for word in [0u32, 0x3f80_0000, 0, 0, 0, 0, 8] {
            blob.extend_from_slice(&word.to_be_bytes());
        }
        blob.extend_from_slice(&2.0f32.to_be_bytes());
        blob.extend_from_slice(&0.5f32.to_be_bytes());
        let swapped = swap_function_definition(&blob).expect("a linear function swaps");
        assert_eq!(&swapped[32..36], &2.0f32.to_le_bytes(), "the slope is a word");
        let FunctionCurve::Linear(linear) = BlobFunction::parse(&swapped).unwrap().curve().clone() else {
            panic!("not a linear function");
        };
        assert_eq!((linear.slope, linear.offset), (2.0, 0.5));
        assert_eq!(convert_function_definition(&swapped, Endian::Le, Endian::Be), Some(blob), "and back");
    }

    /// The per-part type byte survives, and the floats really do move.
    #[test]
    fn a_swapped_curve_keeps_its_part_types_and_moves_its_floats() {
        let original = big_endian_multipart_blob();
        let swapped = swap_function_definition(&original).unwrap();
        // Header: the first four bytes are flags and enums, not a word.
        assert_eq!(&swapped[0..4], &original[0..4]);
        // `compact_size` is a word and must have moved.
        assert_eq!(
            crate::io::slice::i32_at(&swapped, 28, crate::io::Endian::Le).unwrap(),
            crate::io::slice::i32_at(&original, 28, crate::io::Endian::Be).unwrap(),
        );
        // The compact's part-type byte stays where it is: it is one of four
        // independent bytes sharing a word with padding.
        assert_eq!(swapped[36], original[36], "the part type moved");
        // Its `ending_x` is a float and must have moved.
        assert_eq!(
            crate::io::slice::f32_at(&swapped, 40, crate::io::Endian::Le).unwrap(),
            crate::io::slice::f32_at(&original, 40, crate::io::Endian::Be).unwrap(),
        );
        // The editor trailer after the 20-byte compact: its count is a word,
        // each part's type byte stays first in its word, and the points are
        // floats.
        assert_eq!(crate::io::slice::i32_at(&swapped, 52, crate::io::Endian::Le).unwrap(), 1, "editor count");
        assert_eq!(swapped[56], 4, "the editor part type moved");
        assert_eq!(crate::io::slice::f32_at(&swapped, 68, crate::io::Endian::Le).unwrap(), 1.0, "editor p1.x");
    }

    #[test]
    fn a_swapped_ranged_curve_keeps_both_graphs() {
        let one = big_endian_multipart_blob();
        let (compact, editor) = (&one[32..52], &one[52..]);
        let mut ranged = one[..32].to_vec();
        ranged[1] |= FunctionFlags::RANGE;
        ranged[28..32].copy_from_slice(&40i32.to_be_bytes());
        ranged.extend_from_slice(compact);
        ranged.extend_from_slice(compact);
        ranged.extend_from_slice(editor);
        ranged.extend_from_slice(editor);

        let swapped = swap_function_definition(&ranged).expect("a ranged curve is still a curve");
        assert_eq!(swapped.len(), ranged.len());
        assert_eq!(swapped[56], 4, "the second compact's part type moved");
        // Editors follow both compacts: 148 bytes each from byte 72.
        assert_eq!(swapped[72 + 4], 4, "the first editor's part type moved");
        assert_eq!(swapped[72 + 148 + 4], 4, "the second editor's part type moved");
        let parsed = BlobFunction::parse(&swapped).unwrap();
        assert!(parsed.ranged_second.is_some(), "the second graph was lost");
        assert!((parsed.evaluate(0.5, 1.0) - 0.5).abs() < 1e-5);
    }

    /// Anything that is not a curve is left alone.
    ///
    /// The conversion offers every `data` field in a tag to this, so a blob it
    /// misidentifies is a blob it corrupts. The structure has to add up: a type
    /// it knows, a compact that walks to exactly the declared size, and a
    /// trailer long enough for the editor structs that type carries.
    #[test]
    fn a_blob_that_is_not_a_curve_is_refused() {
        assert!(swap_function_definition(&[]).is_none(), "empty");
        assert!(swap_function_definition(&[0u8; 16]).is_none(), "too short");
        // A plausible length, but byte 0 names no function type.
        let mut nonsense = vec![0u8; 64];
        nonsense[0] = 200;
        assert!(swap_function_definition(&nonsense).is_none(), "unknown type");
        // A real header whose declared compact runs past the end.
        let mut lying = big_endian_multipart_blob();
        let overrun = lying.len() as i32 * 4;
        lying[28..32].copy_from_slice(&overrun.to_be_bytes());
        assert!(swap_function_definition(&lying).is_none(), "compact overruns");
        // Pixel data: large, and nothing about it walks as a curve.
        let pixels: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        assert!(swap_function_definition(&pixels).is_none(), "pixel data");
    }

    #[test]
    fn a_fixed_compact_of_the_wrong_size_is_refused() {
        // A Transition naming a zero-byte compact, then twelve bytes that a
        // trailer check alone would take for its editor struct.
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Transition as u8;
        blob.extend_from_slice(&[0u8; 12]);
        assert!(swap_function_definition(&blob).is_none(), "zero-byte transition compact");
        // A Periodic declaring four bytes of compact, then twenty more.
        let mut periodic = big_endian_periodic_blob(1);
        periodic[28..32].copy_from_slice(&4i32.to_be_bytes());
        assert!(swap_function_definition(&periodic).is_none(), "short periodic compact");
        // The right size still swaps.
        assert!(swap_function_definition(&big_endian_periodic_blob(1)).is_some());
    }

    /// A 2011-build curve arrives with its editor trailer over-allocated and
    /// tail-filled with `0xcd`; the swap cuts it to the size the type declares.
    #[test]
    fn an_over_allocated_trailer_is_cut_to_size() {
        let original = big_endian_multipart_blob();
        let mut padded = original.clone();
        padded.extend(std::iter::repeat_n(0xcd, 672));
        let swapped = swap_function_definition(&padded).expect("still a curve");
        assert_eq!(
            swapped.len(),
            original.len(),
            "the padding should not have come with it"
        );
    }
}

#[cfg(test)]
mod truncation_tests {
    use super::editor::{FoundationMasterType, TagFunctionEditor};
    use super::*;

    /// Read every way a caller reads a function, so a cut that parses is also
    /// a cut that evaluates and writes back.
    fn exercise(function: &TagFunction) {
        for input in [0.0, 0.5, 1.0] {
            let _ = function.evaluate(input, 0.5);
            let _ = function.evaluate_legacy(input, 0.5);
            let _ = function.evaluate_color(input, 0.5);
        }
        let _ = function.to_bytes();
    }

    /// A blob of every master type, plain and ranged, as the editor builds it
    /// (header, compacts and editor trailer).
    fn editor_blobs() -> Vec<Vec<u8>> {
        let mut blobs = Vec::new();
        for master in [
            FoundationMasterType::Basic,
            FoundationMasterType::Curve,
            FoundationMasterType::Periodic,
            FoundationMasterType::Exponent,
            FoundationMasterType::Transition,
        ] {
            for ranged in [false, true] {
                let mut editor = TagFunctionEditor::parse(&default_function_definition_bytes(Endian::Le)).unwrap();
                editor.set_master_type(master).unwrap();
                editor.set_ranged(ranged).unwrap();
                blobs.push(editor.to_bytes());
            }
        }
        blobs
    }

    /// The fixed-compact curve types the editor never writes: a header with
    /// `size` bytes of compact after it.
    fn fixed_compact_blob(function_type: FunctionType, size: usize) -> Vec<u8> {
        let mut blob = vec![0u8; 32];
        blob[0] = function_type as u8;
        blob[28..32].copy_from_slice(&(size as i32).to_le_bytes());
        blob.extend((0..size).map(|i| i as u8));
        blob
    }

    /// Cut inside its header, a blob is too short; cut inside its compact or
    /// trailer, it reads as whatever its bytes still hold (an unparsed compact
    /// at worst). No cut panics, in the parse or in anything read from it.
    #[test]
    fn a_blob_of_every_type_cut_at_any_length_is_short_or_reads_what_is_there() {
        let mut blobs = editor_blobs();
        for (function_type, size) in [
            (FunctionType::Linear, 8),
            (FunctionType::Spline, 16),
            (FunctionType::Spline2, 28),
            (FunctionType::LinearKey, 80),
            (FunctionType::MultiLinearKey, 128),
        ] {
            blobs.push(fixed_compact_blob(function_type, size));
        }
        for blob in &blobs {
            exercise(&TagFunction::parse(blob).expect("the whole blob parses"));
            for length in 0..blob.len() {
                match TagFunction::parse(&blob[..length]) {
                    Ok(function) => {
                        assert!(length >= 32, "type {} cut at {length} parsed", blob[0]);
                        exercise(&function);
                    }
                    Err(error) => assert!(
                        length < 32 && matches!(error, TagFunctionError::TooShort { .. }),
                        "type {} cut at {length}: {error}",
                        blob[0]
                    ),
                }
            }
        }
    }

    /// A Halo 2 block of every type, cut at any length: too short inside the
    /// 4-byte header, and otherwise read with its missing floats as zero.
    #[test]
    fn an_h2_block_of_every_type_cut_at_any_length_is_short_or_reads_zeros() {
        for byte in 0..=10 {
            let block = H2Function::new(FunctionType::from_byte(byte).unwrap()).to_bytes();
            for length in 0..=block.len() {
                match TagFunction::parse_encoded(FunctionEncoding::H2, &block[..length]) {
                    Ok(function) => {
                        assert!(length >= 4, "type {byte} cut at {length} parsed");
                        exercise(&function);
                    }
                    Err(error) => assert!(length < 4, "type {byte} cut at {length}: {error}"),
                }
            }
        }
    }

    /// A multi_part editor struct is all 148 bytes or none.
    #[test]
    fn a_curve_editor_struct_cut_at_any_length_is_refused() {
        let (_, editor) = build_identity_multipart_bytes();
        assert!(curve::CurveGraph::from_editor_bytes(&editor).is_some());
        for length in 0..editor.len() {
            assert!(curve::CurveGraph::from_editor_bytes(&editor[..length]).is_none(), "cut at {length}");
        }
    }
}

#[cfg(test)]
mod never_panics_on_data {
    /// Product code in this module reports malformed data instead of ending
    /// the process; a site data cannot reach carries a `data-invariant:` note.
    #[test]
    fn nothing_in_this_module_panics_on_data() {
        crate::panic_scan::assert_module_never_panics(env!("CARGO_MANIFEST_DIR"), "tag_function", 5);
    }
}

