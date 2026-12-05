//! Foundation-compatible editing surface for `mapping_function`
//! (`c_function_definition_editor`).
//!
//! This is the editable counterpart to the read/eval [`TagFunction`]. It
//! mirrors the native `c_function_definition_editor` (Reach `tag_debug`
//! XEX): a thin editor over the tag-data blob that keeps the compact data
//! and its editor-data trailer consistent, then serializes a complete,
//! valid blob on demand — Baboon never patches compact bytes itself.
//!
//! On-disk layout (see [`TagFunction`] and the Phase-0 findings):
//! `header[32] + compact[compact_size] + editor_trailer`, where the trailer
//! is `graph_count` fixed-size editor structs. For transition/periodic/
//! exponent the editor bytes equal the compact; only multi_part carries a
//! distinct 148-byte editor (control points + corner flags). The rich
//! curve-segment model lives in [`super::curve`]; this module delivers the
//! header/graph structure, range enable/disable, and master-type conversion
//! (including a valid identity `MultiSpline`).

use super::curve::{CurveGraph, CurvePointMode, CurveSegmentType, EDITOR_SIZE};
use super::{
    build_identity_multipart_bytes, BlobFunction, ColorGraphType, FunctionCurve, FunctionEncoding,
    FunctionFlags, FunctionType, H2Function, H2FunctionError, TagFunction, TagFunctionError,
};

/// Foundation's periodic-function option table (numeric index → label).
/// Baboon preserves any higher/unknown serialized index but only offers these.
pub const PERIODIC_FUNCTIONS: [&str; 12] = [
    "one",
    "zero",
    "cosine",
    "cosine (variable period)",
    "diagonal wave",
    "diagonal wave (variable period)",
    "slide",
    "slide (variable period)",
    "noise",
    "jitter",
    "wander",
    "spark",
];

/// Foundation's transition-function option table (numeric index → label).
pub const TRANSITION_FUNCTIONS: [&str; 4] = ["linear", "early", "very early", "late"];

/// Which of the four stored colors each color index means, per color graph
/// type: the non-contiguous layout of `byte_140CDE670` (tool's
/// `byte_141E412B0`), 1→[0], 2→[0,3], 3→[0,1,3], 4→[0,1,2,3]. Past a type's
/// color count the table holds zeros.
const COLOR_SLOTS: [[usize; 4]; 5] = [[0, 0, 0, 0], [0, 0, 0, 0], [0, 3, 0, 0], [0, 1, 3, 0], [0, 1, 2, 3]];

/// The physical header slots of a color graph type's colors, in index order
/// (none for a scalar graph).
pub fn color_slots(cgt: ColorGraphType) -> &'static [usize] {
    let count = cgt as usize;
    COLOR_SLOTS.get(count).and_then(|slots| slots.get(..count)).unwrap_or(&[])
}

/// Typed parameters of a Periodic graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicParams {
    pub function_index: u8,
    pub frequency: f32,
    pub phase: f32,
    pub amplitude_min: f32,
    pub amplitude_max: f32,
}

/// Typed parameters of an Exponent graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExponentParams {
    pub exponent: f32,
    pub amplitude_min: f32,
    pub amplitude_max: f32,
}

/// Typed parameters of a Transition graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransitionParams {
    pub function_index: u8,
    pub amplitude_min: f32,
    pub amplitude_max: f32,
}

impl PeriodicParams {
    fn to_compact(self) -> Vec<u8> {
        let mut b = vec![self.function_index, 0, 0, 0];
        b.extend_from_slice(&self.frequency.to_le_bytes());
        b.extend_from_slice(&self.phase.to_le_bytes());
        b.extend_from_slice(&self.amplitude_min.to_le_bytes());
        b.extend_from_slice(&self.amplitude_max.to_le_bytes());
        b
    }
}

impl ExponentParams {
    fn to_compact(self) -> Vec<u8> {
        let mut b = Vec::with_capacity(12);
        b.extend_from_slice(&self.amplitude_min.to_le_bytes());
        b.extend_from_slice(&self.amplitude_max.to_le_bytes());
        b.extend_from_slice(&self.exponent.to_le_bytes());
        b
    }
}

impl TransitionParams {
    fn to_compact(self) -> Vec<u8> {
        let mut b = vec![self.function_index, 0, 0, 0];
        b.extend_from_slice(&self.amplitude_min.to_le_bytes());
        b.extend_from_slice(&self.amplitude_max.to_le_bytes());
        b
    }
}

/// Foundation's five user-facing "master" function types (the top-level
/// picker). Several on-disk curve forms collapse to `Curve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FoundationMasterType {
    Basic,
    Curve,
    Periodic,
    Exponent,
    Transition,
}

impl FoundationMasterType {
    /// The Foundation master type a raw [`FunctionType`] presents as.
    pub fn from_function_type(kind: FunctionType) -> Self {
        match kind {
            FunctionType::Constant => Self::Basic,
            FunctionType::Periodic => Self::Periodic,
            FunctionType::Exponent => Self::Exponent,
            FunctionType::Transition => Self::Transition,
            _ => Self::Curve,
        }
    }

    /// The concrete [`FunctionType`] this master type serializes as.
    pub fn function_type(self) -> FunctionType {
        match self {
            Self::Basic => FunctionType::Constant,
            Self::Curve => FunctionType::MultiSpline,
            Self::Periodic => FunctionType::Periodic,
            Self::Exponent => FunctionType::Exponent,
            Self::Transition => FunctionType::Transition,
        }
    }
}

#[derive(Debug)]
pub enum FunctionEditError {
    /// A rebuilt blob failed to re-parse (should not happen; indicates a bug
    /// in the byte construction).
    Serialize(TagFunctionError),
    /// The operation isn't valid for this graph slot / function type.
    InvalidOperation(&'static str),
    /// The Halo 2 engine refuses the edit.
    H2(H2FunctionError),
}

impl std::fmt::Display for FunctionEditError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Serialize(e) => write!(f, "function editor serialize error: {e}"),
            Self::InvalidOperation(m) => write!(f, "invalid function edit: {m}"),
            Self::H2(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for FunctionEditError {}

impl From<H2FunctionError> for FunctionEditError {
    fn from(e: H2FunctionError) -> Self {
        Self::H2(e)
    }
}

const H2_NOT_EDITABLE: &str = "not available for halo 2 functions";

/// Editable `mapping_function`. Wraps a [`TagFunction`]; structural edits
/// rebuild a complete, valid blob (compact + editor trailer) and re-parse,
/// so [`Self::to_bytes`] always yields a round-trippable result.
#[derive(Debug, Clone)]
pub struct TagFunctionEditor {
    func: TagFunction,
}

impl TagFunctionEditor {
    pub fn from_function(func: TagFunction) -> Self {
        Self { func }
    }

    pub fn parse(data: &[u8]) -> Result<Self, TagFunctionError> {
        Ok(Self::from_function(TagFunction::parse(data)?))
    }

    /// Borrow the underlying function (for evaluation / read-only queries).
    pub fn function(&self) -> &TagFunction {
        &self.func
    }

    pub fn into_function(self) -> TagFunction {
        self.func
    }

    /// The blob the Foundation-shaped edits rebuild. Halo 2 functions take the
    /// edits their engine has setters for (see the `H2` branches) and refuse
    /// the rest here.
    fn blob(&self) -> Result<&BlobFunction, FunctionEditError> {
        self.func.as_blob().ok_or(FunctionEditError::InvalidOperation(H2_NOT_EDITABLE))
    }

    fn blob_mut(&mut self) -> Result<&mut BlobFunction, FunctionEditError> {
        self.func.as_blob_mut().ok_or(FunctionEditError::InvalidOperation(H2_NOT_EDITABLE))
    }

    /// The Halo 2 function when graph `slot` exists (slot 1 only when ranged)
    /// and is of type `expected`.
    fn h2_graph(&self, slot: usize, expected: FunctionType) -> Option<&H2Function> {
        let f = self.func.as_h2()?;
        (slot < self.graph_count() && f.function_type() == expected).then_some(f)
    }

    /// As [`Self::h2_graph`] for an edit: `Ok(None)` for a blob, an error for
    /// a missing slot or the wrong type.
    fn h2_graph_mut(
        &mut self,
        slot: usize,
        expected: FunctionType,
    ) -> Result<Option<&mut H2Function>, FunctionEditError> {
        let graphs = self.graph_count();
        let Some(f) = self.func.as_h2_mut() else { return Ok(None) };
        if f.function_type() != expected {
            return Err(FunctionEditError::InvalidOperation("wrong function type for params"));
        }
        if slot >= graphs {
            return Err(FunctionEditError::InvalidOperation("graph slot out of range"));
        }
        Ok(Some(f))
    }

    /// Serialize to a complete `mapping_function` `data` blob.
    pub fn to_bytes(&self) -> Vec<u8> {
        self.func.to_bytes()
    }

    // -- Queries (delegate to TagFunction / header). --

    pub fn master_type(&self) -> FoundationMasterType {
        FoundationMasterType::from_function_type(self.func.function_type())
    }

    pub fn function_type(&self) -> FunctionType {
        self.func.function_type()
    }

    pub fn color_graph_type(&self) -> ColorGraphType {
        self.func.color_graph_type()
    }

    pub fn is_ranged(&self) -> bool {
        self.func.is_ranged()
    }

    pub fn graph_count(&self) -> usize {
        self.func.graph_count()
    }

    pub fn is_clamped(&self) -> bool {
        self.func.is_clamped()
    }

    pub fn is_cyclic(&self) -> bool {
        self.func.is_cyclic()
    }

    pub fn is_exclusion(&self) -> bool {
        self.func.is_exclusion()
    }

    pub fn color_count(&self) -> usize {
        self.func.color_count()
    }

    // -- Structural edits. --

    /// Enable or disable the ranged second graph.
    ///
    /// Enabling a non-constant function creates a valid second compact that
    /// duplicates the primary graph (Foundation's `add_function`); disabling
    /// removes it. Constants only carry the RANGE flag (no second compact),
    /// matching `c_function_definition::get_ranged` behaviour.
    pub fn set_ranged(&mut self, ranged: bool) -> Result<(), FunctionEditError> {
        if self.is_ranged() == ranged {
            return Ok(());
        }
        if let Some(f) = self.func.as_h2_mut() {
            // The block always holds both graphs; the flag is the whole edit.
            f.set_ranged(ranged);
            return Ok(());
        }
        let ftype = self.func.function_type();
        if matches!(ftype, FunctionType::Constant | FunctionType::Identity) {
            // No compact/editor to duplicate — just flip the flag.
            self.blob_mut()?.set_flag(FunctionFlags::RANGE, ranged);
            return Ok(());
        }
        self.set_graph_count(ranged)
    }

    /// Keep graph 0 exactly as authored and either add graph 1 at the type's
    /// defaults or drop graph 1.
    ///
    /// Rebuilding from the type's defaults instead lost the authored primary
    /// graph (custom periodic parameters, curve points) and turned a legacy
    /// linear/spline/linear-key function into an identity multi-part one.
    /// An OPTIMIZED function (one written without its editor trailer) stays
    /// one: its graphs are kept as compacts only and no trailer is written.
    /// Only a graph whose editor data is not there to copy otherwise falls
    /// back to that rebuild.
    fn set_graph_count(&mut self, ranged: bool) -> Result<(), FunctionEditError> {
        let blob = self.blob()?;
        let ftype = blob.function_type();
        let Some(compact) = blob.graph_compact_bytes(0) else {
            return self.rebuild(self.master_type(), ranged);
        };
        if blob.header().flags.is_optimized() && blob.editor_data().is_empty() {
            let mut compacts = vec![compact.clone()];
            if ranged {
                let mut fresh = self.clone();
                fresh.rebuild(self.master_type(), true)?;
                let range_compact = fresh.blob()?.graph_compact_bytes(1).unwrap_or_else(|| compact.clone());
                compacts.push(range_compact);
            }
            let compacts: Vec<&[u8]> = compacts.iter().map(Vec::as_slice).collect();
            self.func = self.assemble(None, Some(ranged), &compacts, &[])?;
            return Ok(());
        }
        let editor_len = super::editor_struct_size(ftype);
        let read_editor = blob.editor_data().get(..editor_len).map(<[u8]>::to_vec);
        let editor: Vec<u8> = match ftype {
            // These editors mirror their compact -- except with EXCLUSION set,
            // where the compact holds the excluded amplitudes and the editor
            // the authored ones, so the editor as read is the one to copy.
            FunctionType::Transition | FunctionType::Periodic | FunctionType::Exponent => {
                match read_editor {
                    Some(editor) if blob.header().flags.has_exclusion() => editor,
                    _ => compact.clone(),
                }
            }
            _ => read_editor.unwrap_or_default(),
        };
        if editor.len() != editor_len {
            return self.rebuild(self.master_type(), ranged);
        }

        let graphs = if ranged { 2 } else { 1 };

        // The range graph starts at the type's defaults, as the editors add
        // one; only graph 0 is the authored one to keep. Taken from a default
        // rebuild of the same type, or a copy of graph 0 if that rebuild's
        // graph has another shape.
        let (range_compact, range_editor) = if ranged {
            let mut fresh = self.clone();
            fresh.rebuild(self.master_type(), true)?;
            let fresh_blob = fresh.blob()?;
            // A graph's compact can be another length than graph 0's (a curve
            // grows with its points), so it is taken at its own length.
            let default_compact = fresh_blob.graph_compact_bytes(1);
            let default_editor = fresh_blob
                .editor_data()
                .get(editor_len..editor_len * 2)
                .map(<[u8]>::to_vec);
            match (default_compact, default_editor) {
                (Some(range_compact), Some(range_editor)) => (range_compact, range_editor),
                _ => (compact.clone(), editor.clone()),
            }
        } else {
            (Vec::new(), Vec::new())
        };

        let mut compacts = vec![compact.as_slice()];
        let mut editors = vec![editor.as_slice()];
        if graphs == 2 {
            compacts.push(range_compact.as_slice());
            editors.push(range_editor.as_slice());
        }
        self.func = self.assemble(None, Some(ranged), &compacts, &editors)?;
        Ok(())
    }

    /// Convert the whole function to a Foundation master type, preserving the
    /// common header (flags, color graph type, colors, clamp range,
    /// exclusion) and the ranged state where representable. Converting to
    /// `Curve` produces a valid one-segment identity `MultiSpline`
    /// (`f(x) = x`), not the empty compact the old path produced.
    ///
    /// A Halo 2 function retypes through its engine's `set_function_type`,
    /// except to `Curve`: that serializes as `MultiSpline`, which Halo 2
    /// evaluates to 0, so it is refused rather than mapped to a guessed type.
    pub fn set_master_type(&mut self, target: FoundationMasterType) -> Result<(), FunctionEditError> {
        let master = self.master_type();
        if let Some(f) = self.func.as_h2_mut() {
            if master == target {
                return Ok(());
            }
            if target == FoundationMasterType::Curve {
                return Err(FunctionEditError::InvalidOperation("halo 2 has no single curve type"));
            }
            f.set_function_type(target.function_type());
            return Ok(());
        }
        // Compare the stored type, not the master type: Identity and the
        // legacy curve types all present as `Curve`, yet only a MultiSpline
        // can be edited as one, so they still need the rebuild.
        if self.func.function_type() == target.function_type() {
            return Ok(());
        }
        // A ranged Basic (constant) is just the RANGE flag with no compacts,
        // as shipped particle properties use it (a value, a range variable
        // and a second value), so the ranged state survives every target.
        let ranged = self.is_ranged();
        self.rebuild(target, ranged)
    }

    // -- Option tables + color slots (doc item 5 + 6). --

    /// Periodic function names this function's game offers, by index.
    pub fn periodic_functions(&self) -> &'static [&'static str] {
        match self.func.encoding() {
            FunctionEncoding::H2 => &super::h2::PERIODIC_FUNCTION_NAMES,
            FunctionEncoding::Blob => &PERIODIC_FUNCTIONS,
        }
    }

    /// Transition function names this function's game offers, by index
    /// (Halo 2 offers all eight; the H3+ tools four).
    pub fn transition_functions(&self) -> &'static [&'static str] {
        match self.func.encoding() {
            FunctionEncoding::H2 => &super::h2::TRANSITION_FUNCTION_NAMES,
            FunctionEncoding::Blob => &TRANSITION_FUNCTIONS,
        }
    }

    pub fn periodic_function_count(&self) -> usize {
        self.periodic_functions().len()
    }

    pub fn periodic_function_text(&self, index: usize) -> Option<&'static str> {
        self.periodic_functions().get(index).copied()
    }

    pub fn transition_function_count(&self) -> usize {
        self.transition_functions().len()
    }

    pub fn transition_function_text(&self, index: usize) -> Option<&'static str> {
        self.transition_functions().get(index).copied()
    }

    /// The output range `(min, max)` a scalar function maps through; `None`
    /// for a color function, whose header holds colors instead.
    pub fn clamp_range(&self) -> Option<(f32, f32)> {
        if self.color_graph_type() != ColorGraphType::Scalar {
            return None;
        }
        match &self.func {
            TagFunction::Blob(f) => Some((f.header().clamp_range_min(), f.header().clamp_range_max())),
            TagFunction::H2(f) => Some((f.clamp_range_min(), f.clamp_range_max())),
        }
    }

    /// `math:functions:rescale`: the output range and both exclusion bounds
    /// times `by` (see [`BlobFunction::rescale`]). Halo 2 functions refuse.
    pub(crate) fn rescale(&mut self, by: f32) -> Result<(), FunctionEditError> {
        self.blob_mut()?.rescale(by);
        Ok(())
    }

    pub fn set_clamp_range(&mut self, min: f32, max: f32) -> Result<(), FunctionEditError> {
        if self.color_graph_type() != ColorGraphType::Scalar {
            return Err(FunctionEditError::InvalidOperation("a color function has no output range"));
        }
        match &mut self.func {
            TagFunction::Blob(f) => f.set_clamp_range(min, max),
            TagFunction::H2(f) => f.set_clamp_range(min, max)?,
        }
        Ok(())
    }

    /// The exclusion range `(min, max)` from the header; `None` for a Halo 2
    /// function, which has none.
    pub fn exclusion_bounds(&self) -> Option<(f32, f32)> {
        let blob = self.func.as_blob()?;
        Some((blob.exclusion_min(), blob.exclusion_max()))
    }

    /// Set the exclusion range (see [`BlobFunction::set_exclusion_bounds`]).
    /// Non-finite bounds and Halo 2 functions are refused; the bounds are
    /// otherwise stored as given, so a caller that keeps them in `0..=1`
    /// with `min <= max` clamps first.
    pub fn set_exclusion_bounds(&mut self, min: f32, max: f32) -> Result<(), FunctionEditError> {
        if !min.is_finite() || !max.is_finite() {
            return Err(FunctionEditError::InvalidOperation("exclusion bounds must be finite"));
        }
        self.blob_mut()?.set_exclusion_bounds(min, max);
        Ok(())
    }

    /// Retype a Halo 2 function to any of its eleven raw types, as Guerilla's
    /// type picker does. H3+ functions change type through
    /// [`Self::set_master_type`].
    pub fn set_function_type(&mut self, function_type: FunctionType) -> Result<(), FunctionEditError> {
        let f = self
            .func
            .as_h2_mut()
            .ok_or(FunctionEditError::InvalidOperation("h3+ functions change type by master type"))?;
        f.set_function_type(function_type);
        Ok(())
    }

    /// The ARGB color at logical color index `index` (0..`color_count`),
    /// resolving the non-contiguous physical slot. Ports
    /// `c_function_definition::get_color @0x82e8c978`.
    pub fn get_color(&self, index: usize) -> Option<u32> {
        if let Some(f) = self.func.as_h2() {
            return f.color(index);
        }
        let slot = *color_slots(self.color_graph_type()).get(index)?;
        self.func.as_blob()?.header().colors().get(slot).copied()
    }

    /// Set the color at logical index `index`, preserving all untouched color
    /// slots and unrelated header bytes.
    pub fn set_color(&mut self, index: usize, argb: u32) -> Result<(), FunctionEditError> {
        if let Some(f) = self.func.as_h2_mut() {
            return Ok(f.set_color(index, argb)?);
        }
        let slot = *color_slots(self.color_graph_type())
            .get(index)
            .ok_or(FunctionEditError::InvalidOperation("color index out of range"))?;
        self.blob_mut()?.set_color(slot, argb);
        Ok(())
    }

    /// Change the color-graph type (scalar / N-color).
    pub fn set_color_graph_type(&mut self, cgt: ColorGraphType) -> Result<(), FunctionEditError> {
        if let Some(f) = self.func.as_h2_mut() {
            f.set_color_graph_type(cgt);
            return Ok(());
        }
        self.blob_mut()?.set_color_graph_type(cgt);
        Ok(())
    }

    // -- Typed compact params per graph (doc item 3). --

    /// Periodic parameters for graph `slot` (0 = primary, 1 = ranged second).
    pub fn periodic_params(&self, slot: usize) -> Option<PeriodicParams> {
        if self.func.as_h2().is_some() {
            let f = self.h2_graph(slot, FunctionType::Periodic)?;
            let (frequency, phase) = f.periodic_frequency_phase(slot)?;
            let (amplitude_min, amplitude_max) = f.amplitude_range(slot)?;
            return Some(PeriodicParams {
                function_index: f.function_index(slot),
                frequency,
                phase,
                amplitude_min,
                amplitude_max,
            });
        }
        match self.func.as_blob()?.graph(slot)? {
            FunctionCurve::Periodic(compact) => Some(PeriodicParams {
                function_index: compact.function_index,
                frequency: compact.frequency,
                phase: compact.phase,
                amplitude_min: compact.amplitude_min,
                amplitude_max: compact.amplitude_max,
            }),
            _ => None,
        }
    }

    pub fn set_periodic_params(
        &mut self,
        slot: usize,
        params: PeriodicParams,
    ) -> Result<(), FunctionEditError> {
        if let Some(f) = self.h2_graph_mut(slot, FunctionType::Periodic)? {
            // The index is the only setter that can refuse; it goes first so a
            // refusal leaves the block untouched.
            f.set_function_index(slot, params.function_index)?;
            f.set_periodic_frequency_phase(slot, params.frequency, params.phase)?;
            f.set_amplitude_range(slot, params.amplitude_min, params.amplitude_max)?;
            return Ok(());
        }
        self.set_typed_graph(slot, FunctionType::Periodic, params.to_compact())
    }

    pub fn exponent_params(&self, slot: usize) -> Option<ExponentParams> {
        if self.func.as_h2().is_some() {
            let f = self.h2_graph(slot, FunctionType::Exponent)?;
            let (amplitude_min, amplitude_max) = f.amplitude_range(slot)?;
            return Some(ExponentParams { exponent: f.exponent(slot)?, amplitude_min, amplitude_max });
        }
        match self.func.as_blob()?.graph(slot)? {
            FunctionCurve::Exponent(compact) => Some(ExponentParams {
                exponent: compact.exponent,
                amplitude_min: compact.amplitude_min,
                amplitude_max: compact.amplitude_max,
            }),
            _ => None,
        }
    }

    pub fn set_exponent_params(
        &mut self,
        slot: usize,
        params: ExponentParams,
    ) -> Result<(), FunctionEditError> {
        if let Some(f) = self.h2_graph_mut(slot, FunctionType::Exponent)? {
            f.set_exponent(slot, params.exponent)?;
            f.set_amplitude_range(slot, params.amplitude_min, params.amplitude_max)?;
            return Ok(());
        }
        self.set_typed_graph(slot, FunctionType::Exponent, params.to_compact())
    }

    pub fn transition_params(&self, slot: usize) -> Option<TransitionParams> {
        if self.func.as_h2().is_some() {
            let f = self.h2_graph(slot, FunctionType::Transition)?;
            let (amplitude_min, amplitude_max) = f.amplitude_range(slot)?;
            return Some(TransitionParams { function_index: f.function_index(slot), amplitude_min, amplitude_max });
        }
        match self.func.as_blob()?.graph(slot)? {
            FunctionCurve::Transition(compact) => Some(TransitionParams {
                function_index: compact.function_index,
                amplitude_min: compact.amplitude_min,
                amplitude_max: compact.amplitude_max,
            }),
            _ => None,
        }
    }

    pub fn set_transition_params(
        &mut self,
        slot: usize,
        params: TransitionParams,
    ) -> Result<(), FunctionEditError> {
        if let Some(f) = self.h2_graph_mut(slot, FunctionType::Transition)? {
            f.set_function_index(slot, params.function_index)?;
            f.set_amplitude_range(slot, params.amplitude_min, params.amplitude_max)?;
            return Ok(());
        }
        self.set_typed_graph(slot, FunctionType::Transition, params.to_compact())
    }

    /// Replace graph `slot`'s compact bytes (and its mirrored editor) with
    /// `new_compact`, preserving the other graph, then rebuild + re-parse.
    /// Valid only for the fixed-size mirror types (periodic/exponent/
    /// transition) where the editor trailer equals the compact.
    fn set_typed_graph(
        &mut self,
        slot: usize,
        expected: FunctionType,
        new_compact: Vec<u8>,
    ) -> Result<(), FunctionEditError> {
        if self.func.function_type() != expected {
            return Err(FunctionEditError::InvalidOperation("wrong function type for params"));
        }
        let graphs = self.graph_count();
        if slot >= graphs {
            return Err(FunctionEditError::InvalidOperation("graph slot out of range"));
        }
        let func = self.blob()?;
        let mut compacts: Vec<Vec<u8>> = (0..graphs)
            .map(|g| func.graph_compact_bytes(g).unwrap_or_default())
            .collect();
        if let Some(graph) = compacts.get_mut(slot) {
            *graph = new_compact;
        }

        let compacts: Vec<&[u8]> = compacts.iter().map(Vec::as_slice).collect();
        // Editor trailer mirrors the compacts for these types.
        self.func = self.assemble(None, None, &compacts, &compacts)?;
        Ok(())
    }

    // -- Curve (MultiSpline) segment editing (doc item 2). --

    /// Parse the per-graph curve models from the editor-data trailer. `None`
    /// unless this is a `MultiSpline`.
    fn curve_graphs(&self) -> Option<Vec<CurveGraph>> {
        if self.func.function_type() != FunctionType::MultiSpline {
            return None;
        }
        let data = self.func.as_blob()?.editor_data();
        let graphs = self.graph_count();
        let mut out = Vec::with_capacity(graphs);
        for g in 0..graphs {
            let s = g * EDITOR_SIZE;
            let slice = data.get(s..s + EDITOR_SIZE)?;
            out.push(CurveGraph::from_editor_bytes(slice)?);
        }
        Some(out)
    }

    /// Rebuild the whole blob from post-processed curve graphs (compile each to
    /// its compact + editor), preserving the header. Re-parses into `self.func`.
    fn apply_curve_graphs(&mut self, mut graphs: Vec<CurveGraph>) -> Result<(), FunctionEditError> {
        let mut compact_region = Vec::new();
        let mut editor_region = Vec::new();
        let exclusion = self.func.as_blob().map(|blob| blob.header()).filter(|header| header.flags.has_exclusion())
            .map(|header| (header.exclusion_min, header.exclusion_max));
        for g in &mut graphs {
            // postprocess mutates the graph (corner flags, clamp, monotonic x),
            // so compile the compact first, then serialize the settled editor.
            let compact = g.postprocess_to_compact(exclusion);
            compact_region.extend_from_slice(&compact);
            editor_region.extend_from_slice(&g.to_editor_bytes());
        }
        self.func = self.assemble(Some(FunctionType::MultiSpline), None, &[&compact_region], &[&editor_region])?;
        Ok(())
    }

    fn graph(&self, graph: usize) -> Result<CurveGraph, FunctionEditError> {
        self.curve_graphs()
            .and_then(|g| g.into_iter().nth(graph))
            .ok_or(FunctionEditError::InvalidOperation("not a curve graph"))
    }

    /// Number of segments in curve `graph` (1..=4), or `None` if not a curve.
    pub fn curve_segment_count(&self, graph: usize) -> Option<usize> {
        Some(self.graph(graph).ok()?.segment_count())
    }

    /// The most segments any curve graph can hold.
    pub fn curve_max_segment_count(&self) -> usize {
        4
    }

    pub fn curve_segment_type(&self, graph: usize, segment: usize) -> Option<CurveSegmentType> {
        Some(self.graph(graph).ok()?.segments.get(segment)?.seg_type)
    }

    /// Control points of curve `graph`. A Halo 2 curve (linear, linear key,
    /// spline, spline2, and the multi types) has a fixed set; `None` when the
    /// function has none or the graph slot is absent.
    pub fn curve_control_point_count(&self, graph: usize) -> Option<usize> {
        if let Some(f) = self.func.as_h2() {
            let count = (0..f.control_point_count(graph))
                .take_while(|&point| f.control_point(graph, point).is_some())
                .count();
            return (graph < self.graph_count() && count > 0).then_some(count);
        }
        Some(self.graph(graph).ok()?.control_point_count())
    }

    pub fn curve_control_point(&self, graph: usize, point: usize) -> Option<(f32, f32)> {
        if let Some(f) = self.func.as_h2() {
            return (graph < self.graph_count()).then(|| f.control_point(graph, point)).flatten();
        }
        self.graph(graph).ok()?.get_control_point(point)
    }

    /// Whether `point` is a point on the curve (as opposed to an off-curve
    /// tangent handle). Every Halo 2 control point is on the curve.
    pub fn curve_is_graph_point(&self, graph: usize, point: usize) -> Option<bool> {
        if self.func.as_h2().is_some() {
            return self.curve_control_point(graph, point).map(|_| true);
        }
        self.graph(graph).ok()?.is_graph_point(point)
    }

    /// Whether `point` can move in x. A Halo 2 end point, and every point of a
    /// linear function, is fixed in x ([`H2Function::control_point_x_range`]).
    /// On an H3+ curve the first and last points are fixed too: the compact
    /// rebuild pins them to x = 0 and x = 1, so a drag there would be undone.
    pub fn curve_point_x_movable(&self, graph: usize, point: usize) -> bool {
        match self.func.as_h2() {
            Some(f) => graph < self.graph_count() && f.control_point_x_range(graph, point).is_some(),
            None => {
                let Some(count) = self.curve_control_point_count(graph) else {
                    return false;
                };
                point > 0 && point + 1 < count && self.curve_control_point(graph, point).is_some()
            }
        }
    }

    /// Whether points can be added and removed and segments retyped (the H3+
    /// multi-part curve). Halo 2 curves have a fixed set of points.
    pub fn curve_points_are_editable_structure(&self) -> bool {
        self.func.as_h2().is_none() && self.curve_graphs().is_some()
    }

    /// Move a control point. `graph` slot, global `point` index (see
    /// [`Self::curve_control_point_count`]); shared joins stay consistent.
    pub fn set_curve_control_point(
        &mut self,
        graph: usize,
        point: usize,
        value: (f32, f32),
    ) -> Result<(), FunctionEditError> {
        if self.func.as_h2().is_some() {
            if graph >= self.graph_count() || self.curve_control_point(graph, point).is_none() {
                return Err(FunctionEditError::InvalidOperation("no such control point"));
            }
            let movable_x = self.curve_point_x_movable(graph, point);
            let Some(f) = self.func.as_h2_mut() else {
                return Err(FunctionEditError::InvalidOperation("no such control point"));
            };
            if movable_x {
                f.set_control_point_x(graph, point, value.0)?;
            }
            f.set_control_point_y(graph, point, value.1)?;
            return Ok(());
        }
        self.edit_curve(graph, |g| {
            g.get_control_point(point).ok_or("no such control point")?;
            g.set_control_point(point, value.0, value.1);
            Ok(())
        })
    }

    /// Convert a segment to Linear/Spline/Spline2.
    pub fn set_curve_segment_type(
        &mut self,
        graph: usize,
        segment: usize,
        kind: CurveSegmentType,
    ) -> Result<(), FunctionEditError> {
        self.edit_curve(graph, |g| {
            if segment >= g.segment_count() {
                return Err("no such segment");
            }
            g.set_segment_type(segment, kind);
            Ok(())
        })
    }

    /// Insert a graph point at normalized `x` (splits a segment; max 4).
    pub fn insert_curve_point(&mut self, graph: usize, x: f32) -> Result<(), FunctionEditError> {
        self.edit_curve(graph, |g| {
            g.insert_point(x).then_some(()).ok_or("cannot insert point (max segments or out of range)")
        })
    }

    /// Delete the graph point `point` (merges adjacent segments; min 1).
    pub fn delete_curve_point(&mut self, graph: usize, point: usize) -> Result<(), FunctionEditError> {
        self.edit_curve(graph, |g| {
            g.delete_point(point).then_some(()).ok_or("cannot delete point (endpoint or last segment)")
        })
    }

    /// Corner/smooth mode of the join to the left of `segment`.
    pub fn curve_join_mode(&self, graph: usize, segment: usize) -> Option<CurvePointMode> {
        self.graph(graph).ok()?.segment_left_mode(segment)
    }

    /// Set the corner/smooth mode of the join between `segment-1` and
    /// `segment`.
    pub fn set_curve_join_mode(
        &mut self,
        graph: usize,
        segment: usize,
        mode: CurvePointMode,
    ) -> Result<(), FunctionEditError> {
        self.edit_curve(graph, |g| {
            // Join `segment` sits between segments `segment - 1` and `segment`,
            // so the last valid one is the curve's right end.
            if segment > g.segment_count() {
                return Err("no such join");
            }
            g.set_join_mode(segment, mode);
            Ok(())
        })
    }

    /// Rebuild the blob for `target` with `ranged` graph count, preserving the
    /// current header fields, then re-parse into `self.func`.
    fn rebuild(
        &mut self,
        target: FoundationMasterType,
        ranged: bool,
    ) -> Result<(), FunctionEditError> {
        let ftype = target.function_type();
        let graphs = if ranged { 2 } else { 1 };

        // Per-graph compact + editor bytes for the target type.
        let (compact, editor): (Vec<u8>, Vec<u8>) = default_graph_bytes(ftype);

        let mut compact_region = Vec::new();
        let mut editor_region = Vec::new();
        for _ in 0..graphs {
            compact_region.extend_from_slice(&compact);
            editor_region.extend_from_slice(&editor);
        }

        // The header keeps everything else, the color graph type included.
        self.func = self.assemble(Some(ftype), Some(ranged), &[&compact_region], &[&editor_region])?;
        Ok(())
    }

    /// The blob an edit writes, parsed back as the edited function: this
    /// function's header, then every graph's compact, then every graph's
    /// editor struct (the engine's layout).
    ///
    /// The header keeps everything but what the edit decides: the type
    /// becomes `ftype` and RANGE follows `ranged` where they are given, the
    /// compact size is the compacts' total, and OPTIMIZED is cleared when the
    /// type changes or a trailer is written, as
    /// `c_function_definition_editor::postprocess` leaves it.
    fn assemble(
        &self,
        ftype: Option<FunctionType>,
        ranged: Option<bool>,
        compacts: &[&[u8]],
        editors: &[&[u8]],
    ) -> Result<TagFunction, FunctionEditError> {
        let mut header = self.blob()?.header().clone();
        if let Some(ftype) = ftype {
            header.function_type = ftype;
        }
        match ranged {
            Some(true) => header.flags.0 |= FunctionFlags::RANGE,
            Some(false) => header.flags.0 &= !FunctionFlags::RANGE,
            None => {}
        }
        let editor_total: usize = editors.iter().map(|editor| editor.len()).sum();
        if ftype.is_some() || editor_total > 0 {
            header.flags.0 &= !FunctionFlags::OPTIMIZED;
        }
        let compact_total: usize = compacts.iter().map(|compact| compact.len()).sum();
        header.compact_size = compact_total as i32;
        let mut blob = Vec::with_capacity(32 + compact_total + editor_total);
        blob.extend_from_slice(&header.to_bytes());
        for part in compacts.iter().chain(editors) {
            blob.extend_from_slice(part);
        }
        TagFunction::parse(&blob).map_err(FunctionEditError::Serialize)
    }

    /// Run `edit` on curve `graph` and rebuild the blob from the edited
    /// graphs. An edit that refuses (with its reason) leaves the function as
    /// it was: a rebuild re-postprocesses every graph, so even a no-op would
    /// rewrite the blob.
    fn edit_curve(
        &mut self,
        graph: usize,
        edit: impl FnOnce(&mut CurveGraph) -> Result<(), &'static str>,
    ) -> Result<(), FunctionEditError> {
        let mut graphs = self
            .curve_graphs()
            .ok_or(FunctionEditError::InvalidOperation("not a curve"))?;
        let g = graphs
            .get_mut(graph)
            .ok_or(FunctionEditError::InvalidOperation("graph slot out of range"))?;
        edit(g).map_err(FunctionEditError::InvalidOperation)?;
        self.apply_curve_graphs(graphs)
    }
}

/// Default per-graph `(compact, editor)` byte pair for a target function
/// type. For periodic/exponent/transition the editor mirrors the compact;
/// for multi_part it is the 148-byte identity editor with its derived
/// 20-byte compact; constant/identity carry neither.
///
/// The typed defaults are each compact's `Default`, the same ones a type
/// change on a parsed function builds, serialized rather than spelled out
/// again as bytes.
fn default_graph_bytes(ftype: FunctionType) -> (Vec<u8>, Vec<u8>) {
    match ftype {
        FunctionType::Periodic | FunctionType::Exponent | FunctionType::Transition => {
            let compact = FunctionCurve::default_for(ftype).compact_to_bytes();
            (compact.clone(), compact)
        }
        FunctionType::MultiSpline => build_identity_multipart_bytes(),
        // Legacy single types are not produced by the Foundation editor.
        _ => (Vec::new(), Vec::new()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{h2_block, linear_blob};
    use super::super::{h2, FunctionEncoding};

    #[test]
    fn editor_moves_h2_points_by_the_engine_rules() {
        let mut e = TagFunctionEditor::from_function(TagFunction::H2(super::super::H2Function::new(FunctionType::LinearKey)));
        assert_eq!(e.curve_control_point_count(0), Some(4));
        assert_eq!(e.curve_control_point_count(1), None, "no second graph until ranged");
        assert!(!e.curve_points_are_editable_structure(), "fixed points: no add/delete/segments");
        assert!(e.insert_curve_point(0, 0.5).is_err());
        assert!(!e.curve_point_x_movable(0, 0) && e.curve_point_x_movable(0, 1));

        // Dragging an end point moves y only; an interior point is held
        // between its neighbours.
        e.set_curve_control_point(0, 0, (0.7, 0.2)).unwrap();
        assert_eq!(e.curve_control_point(0, 0), Some((0.0, 0.2)));
        e.set_curve_control_point(0, 1, (0.95, 0.4)).unwrap();
        let (x1, y1) = e.curve_control_point(0, 1).unwrap();
        assert_eq!((x1, y1), (e.curve_control_point(0, 2).unwrap().0, 0.4));

        e.set_ranged(true).unwrap();
        assert_eq!(e.curve_control_point_count(1), Some(4));

        // Per-game option lists and output range.
        assert_eq!(e.transition_functions().len(), 8);
        assert_eq!(e.clamp_range(), Some((0.0, 0.0)));
        e.set_clamp_range(0.5, 2.0).unwrap();
        assert_eq!(e.clamp_range(), Some((0.5, 2.0)));
        e.set_function_type(FunctionType::MultiSpline).unwrap();
        assert_eq!(e.function_type(), FunctionType::MultiSpline);

        let mut blob = TagFunctionEditor::from_function(TagFunction::parse(&linear_blob(0, &[(1.0, 0.0)])).unwrap());
        assert_eq!(blob.transition_functions().len(), 4);
        assert!(blob.set_function_type(FunctionType::Spline).is_err(), "H3+ retypes by master type");
    }

    #[test]
    fn editor_edits_h2_through_the_engine_setters() {
        let bytes = h2_block(3, 0, 2, [0.0, 1.0], &[1.0, 0.0, 0.0, 1.0]);
        let mut e = TagFunctionEditor::from_function(TagFunction::parse_encoded(FunctionEncoding::H2, &bytes).unwrap());
        assert_eq!(e.function_type(), FunctionType::Periodic);
        let p = e.periodic_params(0).unwrap();
        assert_eq!((p.function_index, p.frequency, p.amplitude_max), (2, 1.0, 1.0));
        assert!(e.periodic_params(1).is_none(), "no second graph until ranged");

        let edit = PeriodicParams { function_index: 8, frequency: 3.0, phase: 0.5, amplitude_min: 0.2, amplitude_max: 0.4 };
        e.set_periodic_params(0, edit).unwrap();
        assert_eq!(e.periodic_params(0), Some(edit));
        assert_eq!(e.to_bytes().len(), bytes.len(), "edited in place");

        // A refused index leaves the block untouched.
        let before = e.to_bytes();
        assert!(e.set_periodic_params(0, PeriodicParams { function_index: 12, ..edit }).is_err());
        assert_eq!(e.to_bytes(), before);

        e.set_ranged(true).unwrap();
        assert!(e.periodic_params(1).is_some());

        e.set_color_graph_type(ColorGraphType::TwoColor).unwrap();
        e.set_color(1, 0xFF11_2233).unwrap();
        assert_eq!(e.get_color(1), Some(0xFF11_2233));
        assert!(e.set_color(2, 0).is_err());

        assert!(e.set_master_type(FoundationMasterType::Curve).is_err());
        e.set_master_type(FoundationMasterType::Exponent).unwrap();
        assert_eq!(e.to_bytes().len(), h2::block_size(FunctionType::Exponent));
        assert_eq!(e.exponent_params(0).unwrap().exponent, 5.0, "the engine seeds exponent 5");
    }


    /// The defaults a master-type change writes, pinned as bytes: index 0,
    /// frequency 1, phase 0, amplitude 0..1 for periodic; amplitude 0..1 and
    /// exponent 1 for exponent; index 0, amplitude 0..1 for transition. Each
    /// editor struct mirrors its compact.
    #[test]
    fn a_master_type_change_writes_the_engine_defaults() {
        let floats = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
        let index_then = |values: &[f32]| [vec![0u8; 4], floats(values)].concat();
        for (master, compact) in [
            (FoundationMasterType::Periodic, index_then(&[1.0, 0.0, 0.0, 1.0])),
            (FoundationMasterType::Exponent, floats(&[0.0, 1.0, 1.0])),
            (FoundationMasterType::Transition, index_then(&[0.0, 1.0])),
        ] {
            let mut editor = TagFunctionEditor::parse(&super::super::default_function_definition_bytes(crate::io::Endian::Le)).unwrap();
            editor.set_master_type(master).unwrap();
            let bytes = editor.to_bytes();
            assert_eq!(&bytes[32..], [compact.clone(), compact].concat(), "{master:?}");
        }
    }

    /// A scalar constant with output range [0, 1] and no CLAMPED flag, so a
    /// converted identity curve evaluates to `f(x) = x`.
    fn constant_0_1() -> TagFunctionEditor {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Constant as u8;
        blob[4..8].copy_from_slice(&0.0f32.to_le_bytes()); // clamp_min (value)
        blob[8..12].copy_from_slice(&1.0f32.to_le_bytes()); // clamp_max
        TagFunctionEditor::parse(&blob).unwrap()
    }

    #[test]
    fn convert_constant_to_curve_is_valid_identity_multispline() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        assert_eq!(e.function_type(), FunctionType::MultiSpline);
        assert_eq!(e.master_type(), FoundationMasterType::Curve);
        // Valid blob: 32 header + 20 compact + 148 editor.
        let bytes = e.to_bytes();
        assert_eq!(bytes.len(), 200);
        // Re-parses and evaluates as identity (not the old empty-compact 0.0).
        let f = e.function();
        for x in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
            assert!(
                (f.evaluate(x, 0.0) - x).abs() < 1e-4,
                "identity curve f({x}) = {} != {x}",
                f.evaluate(x, 0.0)
            );
        }
        // Round-trips through parse.
        assert_eq!(TagFunctionEditor::parse(&bytes).unwrap().function_type(), FunctionType::MultiSpline);
    }

    #[test]
    fn convert_to_periodic_exponent_transition_are_valid() {
        for (mt, ft, compact) in [
            (FoundationMasterType::Periodic, FunctionType::Periodic, 20usize),
            (FoundationMasterType::Exponent, FunctionType::Exponent, 12),
            (FoundationMasterType::Transition, FunctionType::Transition, 12),
        ] {
            let mut e = constant_0_1();
            e.set_master_type(mt).unwrap();
            assert_eq!(e.function_type(), ft);
            let bytes = e.to_bytes();
            // header + compact + editor(mirror) for one graph.
            assert_eq!(bytes.len(), 32 + compact + compact, "{mt:?} blob size");
            assert_eq!(TagFunctionEditor::parse(&bytes).unwrap().function_type(), ft);
        }
    }

    #[test]
    fn set_ranged_adds_and_removes_second_graph() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        assert_eq!(e.graph_count(), 1);
        assert_eq!(e.to_bytes().len(), 72); // 32 + 20 + 20

        e.set_ranged(true).unwrap();
        assert!(e.is_ranged());
        assert_eq!(e.graph_count(), 2);
        // 32 + 2×20 compact + 2×20 editor = 112.
        assert_eq!(e.to_bytes().len(), 112);
        assert!(e.function().as_blob().unwrap().ranged_second().is_some());

        e.set_ranged(false).unwrap();
        assert!(!e.is_ranged());
        assert_eq!(e.graph_count(), 1);
        assert_eq!(e.to_bytes().len(), 72);
    }

    /// Toggling range keeps the authored primary graph: its non-default
    /// parameters survive into graph 0, and graph 1 starts at the defaults.
    #[test]
    fn set_ranged_keeps_the_authored_primary_graph() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        // Author non-default periodic parameters: index 3, frequency 2.5.
        let mut bytes = e.to_bytes();
        bytes[32] = 3;
        bytes[36..40].copy_from_slice(&2.5f32.to_le_bytes());
        bytes[52] = 3;
        bytes[56..60].copy_from_slice(&2.5f32.to_le_bytes());
        let mut e = TagFunctionEditor::parse(&bytes).unwrap();
        let primary = e.function().as_blob().unwrap().graph_compact_bytes(0).unwrap();
        assert_eq!(primary[0], 3);

        e.set_ranged(true).unwrap();
        let blob = e.function().as_blob().unwrap();
        assert_eq!(blob.graph_compact_bytes(0).unwrap(), primary, "graph 0 kept");
        assert_ne!(blob.graph_compact_bytes(1).unwrap(), primary, "graph 1 starts at the defaults");

        e.set_ranged(false).unwrap();
        assert_eq!(e.function().as_blob().unwrap().graph_compact_bytes(0).unwrap(), primary);
        assert_eq!(e.to_bytes(), bytes, "back where it started");
    }

    #[test]
    fn switching_to_basic_and_back_keeps_range() {
        let mut e = constant_0_1();
        e.set_ranged(true).unwrap();
        e.set_clamp_range(0.35, 0.5).unwrap();

        e.set_master_type(FoundationMasterType::Curve).unwrap();
        assert!(e.is_ranged());
        assert_eq!(e.graph_count(), 2);

        e.set_master_type(FoundationMasterType::Basic).unwrap();
        assert_eq!(e.function_type(), FunctionType::Constant);
        assert!(e.is_ranged());
        // A ranged constant is the header alone; the two values are its range.
        assert_eq!(e.to_bytes().len(), 32);
        assert_eq!(e.clamp_range(), Some((0.35, 0.5)));
        let parsed = TagFunctionEditor::parse(&e.to_bytes()).unwrap();
        assert!(parsed.is_ranged());

        e.set_ranged(false).unwrap();
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        e.set_master_type(FoundationMasterType::Basic).unwrap();
        assert!(!e.is_ranged());
    }

    #[test]
    fn conversion_preserves_clamp_range_and_colors() {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Constant as u8;
        blob[2] = ColorGraphType::TwoColor as u8;
        blob[4..8].copy_from_slice(&0.25f32.to_le_bytes()); // colors[0] / clamp_min
        blob[8..12].copy_from_slice(&0.75f32.to_le_bytes()); // colors[1] / clamp_max
        blob[16..20].copy_from_slice(&0xAABBCCDDu32.to_le_bytes()); // colors[3]
        let mut e = TagFunctionEditor::parse(&blob).unwrap();

        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        let h = e.function().as_blob().unwrap().header();
        assert_eq!(h.clamp_range_min(), 0.25);
        assert_eq!(h.clamp_range_max(), 0.75);
        assert_eq!(h.colors()[3], 0xAABBCCDD);
        assert_eq!(h.color_graph_type, ColorGraphType::TwoColor);
    }

    #[test]
    fn an_identity_function_converts_to_an_editable_curve() {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Identity as u8;
        blob[8..12].copy_from_slice(&1.0f32.to_le_bytes()); // clamp_max
        let mut e = TagFunctionEditor::parse(&blob).unwrap();
        assert_eq!(e.master_type(), FoundationMasterType::Curve);
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        assert_eq!(e.function_type(), FunctionType::MultiSpline);
        e.insert_curve_point(0, 0.5).expect("a converted curve takes new points");
    }

    fn identity_curve() -> TagFunctionEditor {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        e
    }

    #[test]
    fn out_of_range_curve_edits_are_refused_and_leave_the_bytes_alone() {
        let mut e = identity_curve();
        let before = e.to_bytes();
        assert!(e.set_curve_control_point(0, 9, (0.5, 0.5)).is_err());
        assert!(e.set_curve_segment_type(0, 9, CurveSegmentType::Spline).is_err());
        assert!(e.set_curve_join_mode(0, 9, CurvePointMode::Smooth).is_err());
        assert_eq!(e.to_bytes(), before);
    }

    #[test]
    fn a_curves_end_points_are_fixed_in_x() {
        let e = identity_curve();
        assert_eq!(e.curve_control_point_count(0), Some(2));
        assert!(!e.curve_point_x_movable(0, 0), "the rebuild pins the first point to x = 0");
        assert!(!e.curve_point_x_movable(0, 1), "the rebuild pins the last point to x = 1");
    }

    #[test]
    fn dragging_endpoint_changes_evaluation_and_roundtrips() {
        let mut e = identity_curve();
        assert_eq!(e.curve_segment_count(0), Some(1));
        assert_eq!(e.curve_control_point_count(0), Some(2));
        // Move the end control point (index 1) down to y = 0.5.
        e.set_curve_control_point(0, 1, (1.0, 0.5)).unwrap();
        assert_eq!(e.curve_control_point(0, 1), Some((1.0, 0.5)));
        // f(1) now ≈ 0.5, f(0) ≈ 0 (clamp range [0,1], linear segment).
        let f = e.function();
        assert!((f.evaluate(1.0, 0.0) - 0.5).abs() < 1e-3, "f(1) = {}", f.evaluate(1.0, 0.0));
        assert!((f.evaluate(0.0, 0.0) - 0.0).abs() < 1e-3);
        assert!((f.evaluate(0.5, 0.0) - 0.25).abs() < 1e-3, "midpoint {}", f.evaluate(0.5, 0.0));
        // Round-trips through a full parse.
        let bytes = e.to_bytes();
        let re = TagFunctionEditor::parse(&bytes).unwrap();
        assert_eq!(re.curve_control_point(0, 1), Some((1.0, 0.5)));
    }

    #[test]
    fn changing_segment_to_spline_grows_control_points() {
        let mut e = identity_curve();
        e.set_curve_segment_type(0, 0, CurveSegmentType::Spline).unwrap();
        assert_eq!(e.curve_segment_type(0, 0), Some(CurveSegmentType::Spline));
        // Spline segment exposes 4 control points; endpoints are graph points.
        assert_eq!(e.curve_control_point_count(0), Some(4));
        assert_eq!(e.curve_is_graph_point(0, 0), Some(true));
        assert_eq!(e.curve_is_graph_point(0, 1), Some(false)); // tangent handle
        assert_eq!(e.curve_is_graph_point(0, 3), Some(true));
        // Still evaluates as (near) identity — endpoints (0,0)/(1,1) preserved.
        let f = e.function();
        assert!((f.evaluate(0.0, 0.0) - 0.0).abs() < 1e-3);
        assert!((f.evaluate(1.0, 0.0) - 1.0).abs() < 1e-3);
        assert_eq!(TagFunctionEditor::parse(&e.to_bytes()).unwrap().function_type(), FunctionType::MultiSpline);
    }

    #[test]
    fn insert_and_delete_curve_points() {
        let mut e = identity_curve();
        assert_eq!(e.curve_segment_count(0), Some(1));
        // Insert two graph points → 3 segments, 4 control points.
        e.insert_curve_point(0, 0.5).unwrap();
        assert_eq!(e.curve_segment_count(0), Some(2));
        e.insert_curve_point(0, 0.25).unwrap();
        assert_eq!(e.curve_segment_count(0), Some(3));
        assert_eq!(e.curve_control_point_count(0), Some(4));
        // Still monotonic identity along x.
        let f = e.function();
        assert!((f.evaluate(0.5, 0.0) - 0.5).abs() < 1e-2, "f(0.5)={}", f.evaluate(0.5, 0.0));
        // Delete the middle graph point (index 2 → join) → back to 2 segments.
        e.delete_curve_point(0, 2).unwrap();
        assert_eq!(e.curve_segment_count(0), Some(2));
        // Round-trips.
        assert_eq!(TagFunctionEditor::parse(&e.to_bytes()).unwrap().function_type(), FunctionType::MultiSpline);
    }

    #[test]
    fn insert_curve_point_capped_at_four_segments() {
        let mut e = identity_curve();
        e.insert_curve_point(0, 0.2).unwrap();
        e.insert_curve_point(0, 0.4).unwrap();
        e.insert_curve_point(0, 0.6).unwrap();
        assert_eq!(e.curve_segment_count(0), Some(4));
        // Fifth insert is rejected (max 4 segments).
        assert!(e.insert_curve_point(0, 0.8).is_err());
    }

    #[test]
    fn periodic_params_get_set_both_graphs_roundtrip() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        e.set_ranged(true).unwrap();
        let g0 = PeriodicParams { function_index: 8, frequency: 2.5, phase: 0.25, amplitude_min: -1.0, amplitude_max: 3.0 };
        let g1 = PeriodicParams { function_index: 2, frequency: 0.5, phase: 0.0, amplitude_min: 0.0, amplitude_max: 1.0 };
        e.set_periodic_params(0, g0).unwrap();
        e.set_periodic_params(1, g1).unwrap();
        assert_eq!(e.periodic_params(0), Some(g0));
        assert_eq!(e.periodic_params(1), Some(g1));
        // Survives a full parse round-trip, both graphs independent.
        let re = TagFunctionEditor::parse(&e.to_bytes()).unwrap();
        assert_eq!(re.periodic_params(0), Some(g0));
        assert_eq!(re.periodic_params(1), Some(g1));
        assert!(re.is_ranged());
    }

    #[test]
    fn exponent_and_transition_params_roundtrip() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Exponent).unwrap();
        let ep = ExponentParams { exponent: 2.0, amplitude_min: 0.1, amplitude_max: 0.9 };
        e.set_exponent_params(0, ep).unwrap();
        assert_eq!(e.exponent_params(0), Some(ep));
        assert_eq!(TagFunctionEditor::parse(&e.to_bytes()).unwrap().exponent_params(0), Some(ep));

        let mut t = constant_0_1();
        t.set_master_type(FoundationMasterType::Transition).unwrap();
        let tp = TransitionParams { function_index: 3, amplitude_min: 0.2, amplitude_max: 0.8 };
        t.set_transition_params(0, tp).unwrap();
        assert_eq!(t.transition_params(0), Some(tp));
        assert_eq!(TagFunctionEditor::parse(&t.to_bytes()).unwrap().transition_params(0), Some(tp));
    }

    #[test]
    fn option_tables_match_doc() {
        assert_eq!(PERIODIC_FUNCTIONS.len(), 12);
        assert_eq!(PERIODIC_FUNCTIONS[0], "one");
        assert_eq!(PERIODIC_FUNCTIONS[2], "cosine");
        assert_eq!(PERIODIC_FUNCTIONS[11], "spark");
        assert_eq!(TRANSITION_FUNCTIONS, ["linear", "early", "very early", "late"]);
        let e = constant_0_1();
        assert_eq!(e.periodic_function_count(), 12);
        assert_eq!(e.periodic_function_text(8), Some("noise"));
        assert_eq!(e.transition_function_text(3), Some("late"));
        assert_eq!(e.periodic_function_text(99), None);
    }

    #[test]
    fn color_slots_preserved_on_edit() {
        // A 2-color periodic; set color 1 (physical slot 3), color 0 (slot 0)
        // must be untouched, and slots 1/2 stay zero.
        let mut e = constant_0_1();
        e.set_color_graph_type(ColorGraphType::TwoColor).unwrap();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        assert_eq!(e.color_count(), 2);
        // Setting logical color 1 (physical slot 3) must not disturb logical
        // color 0 (physical slot 0). Slots 1/2 are unused for a 2-color graph
        // (the header union there still aliases clamp bits — not a color).
        e.set_color(0, 0x00112233).unwrap();
        e.set_color(1, 0x00AABBCC).unwrap();
        assert_eq!(e.get_color(0), Some(0x00112233));
        assert_eq!(e.get_color(1), Some(0x00AABBCC));
        let h = e.function().as_blob().unwrap().header();
        assert_eq!(h.colors()[0], 0x00112233); // physical slot 0
        assert_eq!(h.colors()[3], 0x00AABBCC); // physical slot 3
        // Round-trips, both logical colors preserved.
        let re = TagFunctionEditor::parse(&e.to_bytes()).unwrap();
        assert_eq!(re.get_color(0), Some(0x00112233));
        assert_eq!(re.get_color(1), Some(0x00AABBCC));
    }

    #[test]
    fn typed_params_reject_wrong_type() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        assert!(e.exponent_params(0).is_none());
        assert!(e.set_exponent_params(0, ExponentParams { exponent: 1.0, amplitude_min: 0.0, amplitude_max: 1.0 }).is_err());
        // slot 1 on an unranged function is out of range.
        assert!(e.set_periodic_params(1, PeriodicParams { function_index: 0, frequency: 1.0, phase: 0.0, amplitude_min: 0.0, amplitude_max: 1.0 }).is_err());
    }

    #[test]
    fn curve_ops_reject_non_curve() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        assert!(e.curve_segment_count(0).is_none());
        assert!(e.set_curve_control_point(0, 0, (0.0, 0.0)).is_err());
    }

    #[test]
    fn corner_smooth_persists_on_spline_joins() {
        // Two spline segments so the join isn't forced to a corner by
        // postprocess (Linear neighbours force corners).
        let mut e = identity_curve();
        e.set_curve_segment_type(0, 0, CurveSegmentType::Spline).unwrap();
        e.insert_curve_point(0, 0.5).unwrap(); // splits into two linears
        e.set_curve_segment_type(0, 0, CurveSegmentType::Spline).unwrap();
        e.set_curve_segment_type(0, 1, CurveSegmentType::Spline).unwrap();
        assert_eq!(e.curve_segment_count(0), Some(2));
        // Corner/Smooth is a real toggle at a spline↔spline join, and both
        // states round-trip (postprocess doesn't override the explicit choice).
        e.set_curve_join_mode(0, 1, CurvePointMode::Smooth).unwrap();
        assert_eq!(e.curve_join_mode(0, 1), Some(CurvePointMode::Smooth));
        assert_eq!(
            TagFunctionEditor::parse(&e.to_bytes()).unwrap().curve_join_mode(0, 1),
            Some(CurvePointMode::Smooth)
        );
        e.set_curve_join_mode(0, 1, CurvePointMode::Corner).unwrap();
        assert_eq!(e.curve_join_mode(0, 1), Some(CurvePointMode::Corner));
        let re = TagFunctionEditor::parse(&e.to_bytes()).unwrap();
        assert_eq!(re.curve_join_mode(0, 1), Some(CurvePointMode::Corner));
    }

    #[test]
    fn all_segment_types_produce_valid_evaluable_compacts() {
        for kind in [CurveSegmentType::Linear, CurveSegmentType::Spline, CurveSegmentType::Spline2] {
            let mut e = identity_curve();
            e.set_curve_segment_type(0, 0, kind).unwrap();
            let f = e.function();
            for x in [0.0f32, 0.3, 0.6, 1.0] {
                let v = f.evaluate(x, 0.0);
                assert!(v.is_finite(), "{kind:?} eval at {x} = {v}");
            }
            // Endpoints stay identity-ish (0→~0, 1→~1).
            assert!((f.evaluate(0.0, 0.0)).abs() < 1e-2, "{kind:?} f(0)");
            assert!((f.evaluate(1.0, 0.0) - 1.0).abs() < 1e-2, "{kind:?} f(1)");
            assert_eq!(TagFunctionEditor::parse(&e.to_bytes()).unwrap().function_type(), FunctionType::MultiSpline);
        }
    }

    #[test]
    fn three_and_four_color_slot_preservation() {
        for (cgt, count, slots) in [
            (ColorGraphType::ThreeColor, 3usize, vec![0usize, 1, 3]),
            (ColorGraphType::FourColor, 4, vec![0, 1, 2, 3]),
        ] {
            let mut e = constant_0_1();
            e.set_color_graph_type(cgt).unwrap();
            e.set_master_type(FoundationMasterType::Periodic).unwrap();
            assert_eq!(e.color_count(), count);
            let colors: Vec<u32> = (0..count).map(|i| 0x00100000 * (i as u32 + 1)).collect();
            for (i, &c) in colors.iter().enumerate() {
                e.set_color(i, c).unwrap();
            }
            let re = TagFunctionEditor::parse(&e.to_bytes()).unwrap();
            for (i, &c) in colors.iter().enumerate() {
                assert_eq!(re.get_color(i), Some(c), "{cgt:?} logical color {i}");
            }
            // Physical slots line up with the mapping.
            let h = re.function().as_blob().unwrap().header();
            for (i, &slot) in slots.iter().enumerate() {
                assert_eq!(h.colors()[slot], colors[i]);
            }
        }
    }

    #[test]
    fn conversion_preserves_exclusion_and_flag_bytes() {
        let mut blob = vec![0u8; 32];
        blob[0] = FunctionType::Constant as u8;
        blob[1] = FunctionFlags::CLAMPED | FunctionFlags::CYCLIC; // unrelated flags
        blob[8..12].copy_from_slice(&1.0f32.to_le_bytes());
        blob[20..24].copy_from_slice(&0.2f32.to_le_bytes()); // exclusion_min
        blob[24..28].copy_from_slice(&0.8f32.to_le_bytes()); // exclusion_max
        let mut e = TagFunctionEditor::parse(&blob).unwrap();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        let h = e.function().as_blob().unwrap().header();
        assert_eq!(h.exclusion_min, 0.2);
        assert_eq!(h.exclusion_max, 0.8);
        assert!(h.flags.is_clamped() && h.flags.is_cyclic());
        // Valid compact size in the serialized header.
        let bytes = e.to_bytes();
        let cs = i32::from_le_bytes(bytes[28..32].try_into().unwrap());
        assert_eq!(cs, 20); // one periodic compact
    }

    #[test]
    fn ranged_curve_conversion_makes_two_valid_graphs() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        e.set_ranged(true).unwrap();
        // Convert a ranged periodic to a curve — must produce 2 identity graphs.
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        assert_eq!(e.function_type(), FunctionType::MultiSpline);
        assert_eq!(e.graph_count(), 2);
        // 32 + 2×20 compact + 2×148 editor.
        assert_eq!(e.to_bytes().len(), 32 + 40 + 296);
        assert!(e.function().as_blob().unwrap().ranged_second().is_some());
    }

    /// Every curve variant presents as the Curve master type, which writes
    /// a MultiSpline (moved from Baboon's function editor tests).
    #[test]
    fn every_curve_variant_presents_as_the_curve_master_type() {
        use FoundationMasterType as M;
        assert_eq!(M::from_function_type(FunctionType::Constant), M::Basic);
        assert_eq!(M::from_function_type(FunctionType::Periodic), M::Periodic);
        assert_eq!(M::from_function_type(FunctionType::Exponent), M::Exponent);
        assert_eq!(M::from_function_type(FunctionType::Transition), M::Transition);
        for kind in [
            FunctionType::Identity,
            FunctionType::Linear,
            FunctionType::LinearKey,
            FunctionType::MultiLinearKey,
            FunctionType::Spline,
            FunctionType::MultiSpline,
            FunctionType::Spline2,
        ] {
            assert_eq!(M::from_function_type(kind), M::Curve, "{kind:?} presents as a curve");
        }
        assert_eq!(M::Curve.function_type(), FunctionType::MultiSpline);
    }

    /// The logical-to-physical color slots: two colors use slots 0 and 3.
    #[test]
    fn color_slots_skip_to_slot_three() {
        assert_eq!(color_slots(ColorGraphType::Scalar), &[] as &[usize]);
        assert_eq!(color_slots(ColorGraphType::OneColor), &[0]);
        assert_eq!(color_slots(ColorGraphType::TwoColor), &[0, 3]);
        assert_eq!(color_slots(ColorGraphType::ThreeColor), &[0, 1, 3]);
        assert_eq!(color_slots(ColorGraphType::FourColor), &[0, 1, 2, 3]);
    }

    /// A ranged curve with an inserted point and a spline segment survives a
    /// parse round trip (moved from Baboon's function editor tests).
    #[test]
    fn a_ranged_curve_with_edited_segments_roundtrips() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        e.set_ranged(true).unwrap();
        e.insert_curve_point(0, 0.5).unwrap();
        e.set_curve_segment_type(0, 0, CurveSegmentType::Spline).unwrap();
        let re = TagFunctionEditor::parse(&e.to_bytes()).unwrap();
        assert_eq!(re.master_type(), FoundationMasterType::Curve);
        assert_eq!(re.graph_count(), 2);
        assert_eq!(re.curve_segment_count(0), Some(2));
        assert_eq!(re.curve_segment_type(0, 0), Some(CurveSegmentType::Spline));
    }

    /// The exclusion bounds are a header edit: bytes 20 and 24 change and
    /// every other byte is written as read. Non-finite bounds and Halo 2
    /// functions are refused without touching the function.
    #[test]
    fn exclusion_bounds_are_a_header_edit() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        e.set_ranged(true).unwrap();
        let before = e.to_bytes();
        e.set_exclusion_bounds(0.25, 0.75).unwrap();
        assert_eq!(e.exclusion_bounds(), Some((0.25, 0.75)));
        let after = e.to_bytes();
        assert_eq!(&after[20..24], &0.25f32.to_le_bytes());
        assert_eq!(&after[24..28], &0.75f32.to_le_bytes());
        assert_eq!(&after[..20], &before[..20]);
        assert_eq!(&after[28..], &before[28..]);
        let re = TagFunctionEditor::parse(&after).unwrap();
        assert_eq!(re.exclusion_bounds(), Some((0.25, 0.75)));
        assert_eq!(re.periodic_params(1), e.periodic_params(1));

        assert!(e.set_exclusion_bounds(f32::NAN, 1.0).is_err());
        assert!(e.set_exclusion_bounds(0.0, f32::INFINITY).is_err());
        assert_eq!(e.to_bytes(), after, "a refused edit leaves the bytes alone");

        let mut h2 = TagFunctionEditor::from_function(TagFunction::H2(super::super::H2Function::new(FunctionType::Linear)));
        assert_eq!(h2.exclusion_bounds(), None);
        assert!(h2.set_exclusion_bounds(0.1, 0.2).is_err());
    }

    /// An OPTIMIZED function (no editor trailer) keeps its authored graph 0
    /// through a range toggle and stays optimized: compacts only, the range
    /// graph at the type's defaults, and dropping it gives the bytes back.
    #[test]
    fn set_ranged_keeps_an_optimized_function_optimized() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Periodic).unwrap();
        let mut bytes = e.to_bytes();
        bytes.truncate(32 + 20);
        bytes[1] |= FunctionFlags::OPTIMIZED;
        bytes[32] = 3;
        bytes[36..40].copy_from_slice(&2.5f32.to_le_bytes());
        let mut e = TagFunctionEditor::parse(&bytes).unwrap();
        let primary = e.periodic_params(0).unwrap();
        assert_eq!(primary.function_index, 3);

        e.set_ranged(true).unwrap();
        let ranged = e.to_bytes();
        assert_eq!(ranged.len(), 32 + 40, "two compacts, no trailer");
        assert!(ranged[1] & FunctionFlags::OPTIMIZED != 0);
        assert_eq!(e.periodic_params(0), Some(primary), "graph 0 kept");
        let defaults = PeriodicParams { function_index: 0, frequency: 1.0, phase: 0.0, amplitude_min: 0.0, amplitude_max: 1.0 };
        assert_eq!(e.periodic_params(1), Some(defaults), "graph 1 at the defaults");

        e.set_ranged(false).unwrap();
        assert_eq!(e.to_bytes(), bytes, "back where it started");
    }

    /// An OPTIMIZED multi-part curve keeps its authored compact when the
    /// range graph is added, although it has no 148-byte editor to copy.
    #[test]
    fn set_ranged_keeps_an_optimized_curves_compact() {
        let mut e = constant_0_1();
        e.set_master_type(FoundationMasterType::Curve).unwrap();
        e.insert_curve_point(0, 0.5).unwrap();
        let full = e.to_bytes();
        let compact_size = i32::from_le_bytes(full[28..32].try_into().unwrap()) as usize;
        let mut bytes = full[..32 + compact_size].to_vec();
        bytes[1] |= FunctionFlags::OPTIMIZED;
        let mut e = TagFunctionEditor::parse(&bytes).unwrap();
        let primary = e.function().as_blob().unwrap().graph_compact_bytes(0).unwrap();

        e.set_ranged(true).unwrap();
        let blob = e.function().as_blob().unwrap();
        assert_eq!(blob.graph_compact_bytes(0).unwrap(), primary, "graph 0 kept");
        assert!(blob.graph_compact_bytes(1).is_some());
        assert!(blob.editor_data().is_empty(), "still no trailer");

        e.set_ranged(false).unwrap();
        assert_eq!(e.to_bytes(), bytes);
    }
}
