//! Typed GLSL for one entry point, and what it reaches of the program.
//!
//! HLSL's rules that GLSL lacks all surface here: a value converts to any
//! narrower or wider shape on assignment, mixed shapes truncate in arithmetic,
//! an `in` scalar splats. Matrices keep each HLSL row as a GLSL column, so
//! `m[i]` and every constructor read the same, and `mul(m, v)` becomes `v * m`.
//!
//! The text is `#version 450` for naga and wgpu, bound by the convention of
//! [`crate::interface`]:
//! - a uniform goes to the block of its lifetime, which the family's
//!   [`ConstantTable`] knows by name; no block holds an array of scalars or
//!   2-vectors, or a `bool`;
//! - textures and samplers are apart, one sampler a sampled texture unless a
//!   pass has more than 16; `StructuredBuffer` and `ByteAddressBuffer` are storage
//!   buffers;
//! - every attribute and varying has a fixed location, by semantic;
//! - what naga needs beyond GLSL: `invariant gl_Position`, a `return` on every
//!   path, an `out` argument through a plain variable, a 2D array's layer
//!   rounded, `_centroid` read as the qualifier it is, every entry input
//!   initialized.
//!
//! **Which way is up.** Targets keep the bottom row of the picture first, so a
//! vertex stage ends by turning clip y; the matrices it is given are not
//! turned. [`ScreenCoordinates::SourceRows`] is for the few stages where that
//! is not enough, [`TranslateOptions::turned_dfdy`] the pixel stage's side.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Arc;

use super::atomics::{Atomic, barrier_marker};
use super::early_returns::{EarlyReturns, early_returns, statics_written};
use super::known_indices::known_indices;
use super::parse::{
    Direction, Expression, Function, Interpolation, Program, Scalar, Statement, TextureKind, Type, Variable, array_of, global_constant,
    whole_constant,
};
use super::pre::number_value;
use super::wgpu_layout::{BlockMember, Layout, STENCIL_TEXTURE, WgpuBindings, attribute_location, varying_location};
use crate::engine_constants::{ConstantFamily, ConstantRow, ConstantTable, EngineConstant, PassScope};
use crate::interface::{self as shader_interface, Attribute, BlockLifetime, ValueType, Varying, WgpuInterface};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Pixel,
    Compute,
}

/// A shader input or output the caller must wire up, by semantic.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Interface {
    pub semantic: String,
    pub glsl: String,
    pub ty: Type,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Translated {
    pub source: String,
    /// Uniforms the entry point reads: name, then type. Names are as the
    /// GLSL declares them, which is the HLSL name but for one GLSL reserves
    /// (`texture`), which gains a trailing `_`.
    pub uniforms: Vec<(String, Type)>,
    /// Textures the entry point reads, named as [`Translated::uniforms`] are.
    pub textures: Vec<(String, TextureKind)>,
    /// The vertex inputs the entry reads.
    pub attributes: Vec<Interface>,
    /// What the stage binds and passes on its own; [`link`] makes the pass's.
    pub interface: WgpuInterface,
    /// The bindings the source declares, which [`link`] declares again.
    pub bindings: WgpuBindings,
    /// Uniforms in the `Draw` block that no table and no material option
    /// explains: nobody but a pass that knows them by name will set them.
    /// Names starting with `baboon_` are our own and never listed, and of a
    /// [`PassScope::Screen`] stage none is: its pass sets all of its values.
    pub unknown: Vec<String>,
}

/// Stands in a pixel function that samples after an early return some lanes of
/// a quad take, and that had to be written as its source has it, before its
/// name and the reason. The derivatives of that sample are undefined outside
/// Direct3D.
pub const KEPT_RETURN: &str = "// early return kept in ";

/// The part of a translation the library needs for linking and diagnostics.
/// The standalone interface's bindings and public emitter metadata are not
/// kept alongside the bindings from which the pass layout is built.
pub(crate) struct LinkStage {
    source: Option<Arc<str>>,
    bindings: WgpuBindings,
    attributes: Vec<Attribute>,
    varyings: Vec<Varying>,
    pub(crate) unknown: Vec<String>,
}

impl From<Translated> for LinkStage {
    fn from(stage: Translated) -> Self {
        let source = (!stage.source.is_empty()).then(|| stage.source.into());
        Self {
            source,
            bindings: stage.bindings,
            attributes: stage.interface.attributes,
            varyings: stage.interface.varyings,
            unknown: stage.unknown,
        }
    }
}

impl LinkStage {
    pub(crate) fn link(&self, pixel: Option<&Self>, shared_samplers: Option<&[u8]>) -> Result<LinkedPass, String> {
        link_stages(self.input(), pixel.map(Self::input), shared_samplers)
    }

    pub(crate) fn link_interface(&self, pixel: Option<&Self>, shared_samplers: Option<&[u8]>) -> Result<WgpuInterface, String> {
        link_interface(self.input(), pixel.map(Self::input), shared_samplers)
    }

    fn input(&self) -> LinkInput<'_> {
        LinkInput {
            source: self.source.as_deref().unwrap_or_default(),
            shared: self.source.as_ref(),
            bindings: &self.bindings,
            attributes: &self.attributes,
            varyings: &self.varyings,
        }
    }
}

#[derive(Clone, Copy)]
struct LinkInput<'a> {
    source: &'a str,
    shared: Option<&'a Arc<str>>,
    bindings: &'a WgpuBindings,
    attributes: &'a [Attribute],
    varyings: &'a [Varying],
}

impl Translated {
    fn link_input(&self) -> LinkInput<'_> {
        LinkInput {
            source: &self.source,
            shared: None,
            bindings: &self.bindings,
            attributes: &self.interface.attributes,
            varyings: &self.interface.varyings,
        }
    }
}

impl LinkInput<'_> {
    fn redeclare(&self, source: Cow<'_, str>, bindings: &WgpuBindings, samplers: Option<&[u8]>) -> Result<Arc<str>, String> {
        if let Cow::Owned(linked) = bindings.redeclare(samplers, &source)? {
            return Ok(linked.into());
        }
        Ok(match source {
            Cow::Owned(modified) => modified.into(),
            Cow::Borrowed(original) => self.shared.cloned().unwrap_or_else(|| original.into()),
        })
    }
}

/// Keep each family's overloads together: some call other overloads.
const FMOD_HELPERS: &str = "float hlsl_fmod(float a, float b) { return a - b * trunc(a / b); }
vec2 hlsl_fmod(vec2 a, vec2 b) { return a - b * trunc(a / b); }
vec3 hlsl_fmod(vec3 a, vec3 b) { return a - b * trunc(a / b); }
vec4 hlsl_fmod(vec4 a, vec4 b) { return a - b * trunc(a / b); }
";

const F16TOF32_HELPERS: &str = "float hlsl_f16tof32(uint h) {
    uint e = (h >> 10) & 31u;
    uint m = h & 1023u;
    float v = e == 0u ? float(m) * exp2(-24.0)
        : e == 31u ? uintBitsToFloat(m == 0u ? 0x7F800000u : 0x7FC00000u)
        : exp2(float(e) - 15.0) * (1.0 + float(m) / 1024.0);
    return (h & 0x8000u) != 0u ? -v : v;
}
vec2 hlsl_f16tof32(uvec2 h) { return vec2(hlsl_f16tof32(h.x), hlsl_f16tof32(h.y)); }
vec3 hlsl_f16tof32(uvec3 h) { return vec3(hlsl_f16tof32(h.x), hlsl_f16tof32(h.y), hlsl_f16tof32(h.z)); }
vec4 hlsl_f16tof32(uvec4 h) { return vec4(hlsl_f16tof32(h.xy), hlsl_f16tof32(h.zw)); }
";

const F32TOF16_HELPERS: &str = "uint hlsl_f32tof16(float v) { return packHalf2x16(vec2(v, 0.0)) & 0xFFFFu; }
uvec2 hlsl_f32tof16(vec2 v) { return uvec2(hlsl_f32tof16(v.x), hlsl_f32tof16(v.y)); }
uvec3 hlsl_f32tof16(vec3 v) { return uvec3(hlsl_f32tof16(v.x), hlsl_f32tof16(v.y), hlsl_f32tof16(v.z)); }
uvec4 hlsl_f32tof16(vec4 v) { return uvec4(hlsl_f32tof16(v.xy), hlsl_f32tof16(v.zw)); }
";

/// naga's GLSL front end truncates a 2D array's layer where Direct3D rounds
/// it to the nearest.
const LAYER_HELPER: &str = "vec3 hlsl_layer(vec3 c) { return vec3(c.xy, max(floor(c.z + 0.5), 0.0)); }\n";

/// The define under which a pixel stage writes its rasterized depth
/// back unchanged (`gl_FragDepth = gl_FragCoord.z`): the same depth, tested
/// after the stage runs rather than before. A pipeline sets it where the
/// early test must not decide how fragments are shaded (blam-render's
/// `shades_its_depth`, Metal); a stage that writes a depth of its own
/// ignores it.
pub const SHADED_DEPTH: &str = "HLSL_SHADED_DEPTH";

/// Helpers that `discard`, which only a pixel stage may.
const CLIP_HELPERS: &str = "void hlsl_clip(float x) { if (x < 0.0) discard; }
void hlsl_clip(vec2 x) { if (any(lessThan(x, vec2(0.0)))) discard; }
void hlsl_clip(vec3 x) { if (any(lessThan(x, vec3(0.0)))) discard; }
void hlsl_clip(vec4 x) { if (any(lessThan(x, vec4(0.0)))) discard; }
";

const FLIPPED_SCREEN_FETCH_HELPER: &str = r#"
vec4 hlsl_flipped_screen_fetch(in texture2D image_texture, ivec2 texel, int level) {
    ivec2 dims = textureSize(image_texture, level);
    if (any(lessThan(texel, ivec2(0))) || any(greaterThanEqual(texel, dims))) {
        return vec4(0.0);
    }
    return texelFetch(image_texture, ivec2(texel.x, dims.y - 1 - texel.y), level);
}
"#;

/// A coordinate from DX11's screen to storage ([`ScreenCoordinates::FlippedScreen`]).
const FLIPPED_HELPER: &str = "vec2 hlsl_flipped(vec2 uv) { return vec2(uv.x, 1.0 - uv.y); }\n";

const DX11_SCREEN_ATAN2_HELPER: &str = r#"
float hlsl_dx11_screen_atan2(float x, float storage_y) {
    return atan(x, -storage_y);
}
"#;

/// A bilinear sample of level 0 with four loads
/// ([`TranslateOptions::loaded`]). D3D11 filters a depth view; WebGPU binds the
/// depth aspect as an unfilterable float texture.
const LOADED_HELPER: &str = r#"
vec4 hlsl_loaded(in texture2D image_texture, vec2 uv) {
    ivec2 size = textureSize(image_texture, 0);
    vec2 texel = clamp(uv * vec2(size) - 0.5, vec2(0.0), vec2(size - 1));
    vec2 center = round(texel);
    // A quad as large as the texture samples the stored texel's center. Undo
    // interpolation roundoff within half of D3D11's smallest subtexel step.
    if (all(lessThanEqual(abs(texel - center), vec2(1.0 / 512.0)))) {
        return texelFetch(image_texture, ivec2(center), 0);
    }
    ivec2 lo = ivec2(floor(texel));
    ivec2 hi = min(lo + 1, size - 1);
    vec2 weight = texel - vec2(lo);
    vec4 top = mix(texelFetch(image_texture, lo, 0), texelFetch(image_texture, ivec2(hi.x, lo.y), 0), weight.x);
    vec4 bottom = mix(texelFetch(image_texture, ivec2(lo.x, hi.y), 0), texelFetch(image_texture, hi, 0), weight.x);
    return mix(top, bottom, weight.y);
}
"#;

/// `pow(x, n)` for a constant whole `n` from 2 on, with `y` as `x * x`.
///
/// Direct3D's compiler writes such a power as multiplications, which have a
/// value for an `x` below zero; WGSL's and GLSL's `pow` have none. The kits'
/// compiled shaders show how far it goes: 4 and 8 are products
/// (`chud_meter_gradient`, Reach's `hud_camera_nightvision`), 16 is
/// `exp2(16 * log2(x))` (`chud_meter_single_color`).
pub(crate) const WHOLE_POWERS: [&str; 7] = ["y", "y * x", "y * y", "y * y * x", "y * y * y", "y * y * y * x", "(y * y) * (y * y)"];
pub(crate) const LAST_WHOLE_POWER: usize = WHOLE_POWERS.len() + 1;

/// A call in the emitted stage, excluding longer names such as `f0_hlsl_fmod`.
fn calls_helper(body: &str, call: &str) -> bool {
    body.match_indices(call).any(|(at, _)| {
        at == 0 || !matches!(body.as_bytes()[at - 1], b'_' | b'0'..=b'9' | b'A'..=b'Z' | b'a'..=b'z')
    })
}

/// HLSL names that GLSL reserves or defines as a built-in, which a struct
/// field, uniform or texture of that name would break or shadow.
const RESERVED_NAMES: [&str; 22] = [
    "input", "output", "sample", "texture", "filter", "common", "partition", "active", "smooth", "flat",
    "noise", "half", "fixed", "precision", "attribute", "varying", "buffer", "shared", "patch",
    "subroutine", "image", "resource",
];

#[derive(Debug, Clone)]
struct Code {
    text: String,
    ty: Type,
    /// An array of arrays, stored flat: the base and this value's offset.
    flat: Option<(String, String)>,
    /// A local's value where its declaration gives a whole number. HLSL takes
    /// it for a length only from a constant, so nothing else writes it then.
    whole: Option<i64>,
}

impl Code {
    fn new(text: impl Into<String>, ty: Type) -> Self {
        Self { text: text.into(), ty, flat: None, whole: None }
    }
}

/// Whether nothing after `statement` in its block can run: a jump, or a
/// block holding one at its own level. An `if` or a loop does not count,
/// as naga's GLSL front end's culling does not count them, but for an `if`
/// that is written as the one side it always takes.
pub(super) fn terminates(statement: &Statement) -> bool {
    match statement {
        Statement::Return(_) | Statement::Discard | Statement::Break | Statement::Continue => true,
        Statement::Block(statements) => statements.iter().any(terminates),
        Statement::If(condition, then, otherwise) => match known_truth(condition) {
            Some(true) => terminates(then),
            Some(false) => otherwise.as_deref().is_some_and(terminates),
            None => false,
        },
        _ => false,
    }
}

/// What `condition` always is, from its literals alone: the kits' macros leave
/// `if (false)`, `if (true && x)` and `if (4 > 2)` behind.
pub(super) fn known_truth(condition: &Expression) -> Option<bool> {
    match condition {
        Expression::Number(text) => number_value(text).map(|value| value != 0),
        Expression::Name(name) => match &**name {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        },
        Expression::Unary(mark, value) if &**mark == "!" => known_truth(value).map(|value| !value),
        Expression::Binary(mark, left, right) => {
            let numbers = || match (&**left, &**right) {
                (Expression::Number(left), Expression::Number(right)) => number_value(left).zip(number_value(right)),
                _ => None,
            };
            match &**mark {
                // `false && x`: what stands on the left has no effect.
                "&&" => match known_truth(left)? {
                    true => known_truth(right),
                    false => Some(false),
                },
                "||" => match known_truth(left)? {
                    true => Some(true),
                    false => known_truth(right),
                },
                "==" => numbers().map(|(left, right)| left == right),
                "!=" => numbers().map(|(left, right)| left != right),
                "<" => numbers().map(|(left, right)| left < right),
                "<=" => numbers().map(|(left, right)| left <= right),
                ">" => numbers().map(|(left, right)| left > right),
                ">=" => numbers().map(|(left, right)| left >= right),
                _ => None,
            }
        }
        _ => None,
    }
}

fn is_numeric(ty: &Type) -> bool {
    matches!(ty, Type::Scalar(_) | Type::Vector(..) | Type::Matrix(..))
}

fn scalar_of(ty: &Type) -> Option<Scalar> {
    match ty {
        Type::Scalar(scalar) | Type::Vector(scalar, _) | Type::Matrix(scalar, ..) => Some(*scalar),
        _ => None,
    }
}

fn with_scalar(ty: &Type, scalar: Scalar) -> Type {
    match ty {
        Type::Scalar(_) => Type::Scalar(scalar),
        Type::Vector(_, size) => Type::Vector(scalar, *size),
        Type::Matrix(_, rows, columns) => Type::Matrix(scalar, *rows, *columns),
        other => other.clone(),
    }
}

fn wider(a: Scalar, b: Scalar) -> Scalar {
    let rank = |scalar| match scalar {
        Scalar::Bool => 0,
        Scalar::Int => 1,
        Scalar::Uint => 2,
        Scalar::Float => 3,
    };
    if rank(a) >= rank(b) { a } else { b }
}

/// The texture a sampler pair struct wraps. The kit's structs are named for it.
fn pair_kind(name: &str) -> Option<TextureKind> {
    if !name.contains("texture_sampler") {
        return None;
    }
    Some(if name.ends_with("_1d") {
        TextureKind::Line
    } else if name.ends_with("_cube") {
        TextureKind::Cube
    } else if name.ends_with("_3d") {
        TextureKind::Volume
    } else if name.ends_with("_array") {
        TextureKind::FlatArray
    } else {
        TextureKind::Flat
    })
}

/// What a sampling call makes of a texture and its sampler. A buffer has no
/// sampler, so its name here is never written.
fn sampler_type(kind: TextureKind) -> &'static str {
    match kind {
        TextureKind::Line => "sampler1D",
        TextureKind::Flat => "sampler2D",
        TextureKind::FlatArray => "sampler2DArray",
        TextureKind::Volume => "sampler3D",
        TextureKind::Cube => "samplerCube",
        TextureKind::Stencil => "usampler2D",
        TextureKind::Bytes => "usamplerBuffer",
    }
}

fn scalar_name(scalar: Scalar) -> &'static str {
    match scalar {
        Scalar::Bool => "bool",
        Scalar::Int => "int",
        Scalar::Uint => "uint",
        Scalar::Float => "float",
    }
}

fn vector_name(scalar: Scalar, size: usize) -> String {
    let prefix = match scalar {
        Scalar::Bool => "b",
        Scalar::Int => "i",
        Scalar::Uint => "u",
        Scalar::Float => "",
    };
    format!("{prefix}vec{size}")
}

/// A GLSL type, without any array suffix.
fn glsl_base(ty: &Type) -> String {
    match ty {
        Type::Void => "void".to_owned(),
        Type::Scalar(scalar) => scalar_name(*scalar).to_owned(),
        Type::Vector(scalar, size) => vector_name(*scalar, *size),
        // Each HLSL row is a column here.
        Type::Matrix(_, rows, columns) => format!("mat{rows}x{columns}"),
        Type::Array(element, _) => glsl_base(element),
        Type::Named(name) => match pair_kind(name) {
            Some(kind) => sampler_type(kind).to_owned(),
            None => format!("T_{name}"),
        },
        Type::Texture(kind) => sampler_type(*kind).to_owned(),
        Type::Structured(_) => "usamplerBuffer".to_owned(),
        Type::Sampler => "int".to_owned(),
    }
}

/// `[n]`, with nested arrays stored flat for want of arrays of arrays.
fn array_suffix(ty: &Type) -> String {
    match flat_length(ty) {
        Some(length) => format!("[{length}]"),
        None => String::new(),
    }
}

/// The item of a flat-stored nested array starting at `offset` in `base`.
/// An item that is itself an array reads as a constructor over all the leaves
/// it holds (std140 pads arrays of arrays, so every level is the same flat
/// run), remembering where it starts so it can be indexed further.
fn flat_item(base: &str, offset: String, item: &Type) -> Code {
    let Some(length) = flat_length(item) else {
        return Code::new(format!("{base}[{offset}]"), item.clone());
    };
    let mut leaf = item;
    while let Type::Array(inner, _) = leaf {
        leaf = inner;
    }
    let items: Vec<_> = (0..length).map(|at| format!("{base}[{offset} + {at}]")).collect();
    let mut code = Code::new(format!("{}[{length}]({})", glsl_base(leaf), items.join(", ")), item.clone());
    code.flat = Some((base.to_owned(), offset));
    code
}

fn flat_length(ty: &Type) -> Option<usize> {
    let Type::Array(element, length) = ty else {
        return None;
    };
    Some(length.unwrap_or(0) * flat_length(element).unwrap_or(1))
}

fn declaration(ty: &Type, name: &str) -> String {
    format!("{} {name}{}", glsl_base(ty), array_suffix(ty))
}

fn component_count(ty: &Type) -> usize {
    match ty {
        Type::Vector(_, size) => *size,
        Type::Matrix(_, rows, columns) => rows * columns,
        _ => 1,
    }
}

fn float_text(text: &str) -> String {
    if text.bytes().all(|byte| byte.is_ascii_digit()) { format!("{text}.0") } else { text.to_owned() }
}

/// What a call gives a function that is then written apart for it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
struct Given {
    /// The parameters that get [`ScreenCoordinates::FlippedImage`]'s texture:
    /// that texture alone is turned.
    images: Vec<usize>,
    /// The parameters that get a constant `int2`, with it: a texel offset has
    /// to be a constant where it is used.
    offsets: Vec<(usize, String)>,
}

fn number_code(text: &str) -> Code {
    let hexadecimal = text.starts_with("0x") || text.starts_with("0X");
    let is_float = !hexadecimal && text.contains(['.', 'e', 'E', 'f', 'F', 'h', 'H']);
    if is_float {
        return Code::new(text.trim_end_matches(['f', 'F', 'h', 'H', 'l', 'L']), Type::Scalar(Scalar::Float));
    }
    if text.ends_with(['u', 'U']) {
        let digits = text.trim_end_matches(['u', 'U']);
        return Code::new(format!("{digits}u"), Type::Scalar(Scalar::Uint));
    }
    Code::new(text.trim_end_matches(['l', 'L']), Type::Scalar(Scalar::Int))
}

struct Emitter<'a> {
    program: &'a Program,
    stage: Stage,
    /// Vertex input semantics fed as integers ([`TranslateOptions::integer_inputs`]).
    integer_inputs: &'a [&'a str],
    /// [`TranslateOptions::instance_vertices`].
    instance_vertices: Option<u32>,
    scopes: Vec<HashMap<Arc<str>, Code>>,
    functions: HashMap<(usize, Given), String>,
    function_text: Vec<String>,
    /// Functions being written, which HLSL forbids reaching again.
    open: HashSet<usize>,
    /// The functions written that load from a buffer or store to one.
    loaders: HashSet<String>,
    structs: Vec<Arc<str>>,
    struct_text: Vec<String>,
    globals: HashMap<usize, Code>,
    /// Declarations and static initializers, by source position.
    global_lines: Vec<(usize, String)>,
    global_inits: Vec<(usize, String)>,
    uniforms: Vec<(String, Type)>,
    textures: Vec<(String, TextureKind)>,
    /// Written before and after the statement in hand.
    before: Vec<String>,
    after: Vec<String>,
    temporaries: usize,
    returns: Type,
    /// The function being written's dead locals ([`dead_locals`]), which are
    /// left out.
    dead: HashSet<Arc<str>>,
    /// What every lane of the function being written keeps when it returns
    /// early ([`EarlyReturns::RunOn`]): each place, and its copy.
    run_on: Option<Vec<(String, String)>>,
    /// The texture parameters of the function being written that are
    /// [`ScreenCoordinates::FlippedImage`]'s.
    images: Vec<String>,
    /// How many `if`s are open around the statement being written.
    nested: usize,
    /// Indices that are one number wherever they are read ([`known_indices`]).
    known: HashMap<*const Expression, usize>,
    /// [`TranslateOptions::lod_bias`], for a pixel stage.
    lod_bias: bool,
    screen: ScreenCoordinates<'a>,
    turned_dfdy: bool,
    loaded: &'a [&'a str],
    constants: &'static ConstantTable,
    scope: PassScope,
    /// [`Translated::unknown`].
    unknown: Vec<String>,
    /// [`assigned_names`] of the program, once somebody asked.
    assigned: Option<HashSet<Arc<str>>>,
    wgpu: WgpuState,
}

/// A uniform's block, and its offset in a kept row.
#[derive(Clone, Copy)]
struct Place {
    lifetime: BlockLifetime,
    offset: Option<u32>,
    /// The stage reads it through a copy with clip y turned
    /// ([`ScreenCoordinates::SourceRows`]).
    turned: bool,
}

/// A uniform placed in a block.
struct Placed {
    /// Its position in the source, which orders a block laid out for the pass.
    index: usize,
    lifetime: BlockLifetime,
    member: BlockMember,
    /// What the block calls it, and the uniform's own type.
    glsl: String,
    ty: Type,
}

/// What a translation gathers on its way: the uniform blocks' members, each
/// texture's sampler, the storage buffers, the stage interface.
#[derive(Default)]
struct WgpuState {
    uniforms: Vec<Placed>,
    /// The `U_` structs written for uniform structs that need conversion.
    layout_structs: HashSet<Arc<str>>,
    /// Each texture value's sampler, by the texture's GLSL text: a global
    /// texture's `hlsl_s_<name>` (a macro naming its slot's sampler), a
    /// parameter's own sampler parameter.
    samplers_of: HashMap<String, String>,
    /// Each texture value's LOD bias ([`TranslateOptions::lod_bias`]), by
    /// the texture's GLSL text: a global's `<name>_lod_bias` block member, a
    /// parameter's own bias parameter.
    biases_of: HashMap<String, String>,
    /// Texture declarations in binding order.
    textures: Vec<(String, TextureKind)>,
    /// The texture values (by GLSL text) a sampling, load or size call
    /// reads, directly or through a parameter the callee reads.
    sampled: HashSet<String>,
    /// Those a call reads through a sampler. One that is only loaded binds
    /// none, as in fxc's output.
    through_sampler: HashSet<String>,
    /// Per function (by index), whether each parameter is passed: a
    /// texture parameter its body never reads is dropped.
    kept: HashMap<usize, Vec<bool>>,
    buffers: Vec<String>,
    /// Those of `buffers` something is stored to.
    written: BTreeSet<String>,
    attributes: Vec<Attribute>,
    varyings: Vec<Varying>,
}

/// A place in an element of a structured buffer.
struct Stored {
    /// What the buffer is declared as.
    buffer: String,
    /// The element's number.
    at: String,
    /// The words of an element.
    stride: usize,
    ty: Type,
    /// The words of the place within the element, in the order of `ty`'s
    /// components.
    words: Vec<usize>,
}

/// What a translation takes beyond the program, entry and stage. The
/// default is a plain entry point: no arguments, every input a float, every
/// uniform in the `Draw` block.
#[derive(Debug, Clone, Copy)]
pub struct TranslateOptions<'a> {
    /// An effect pass's arguments to `entry`: its `uniform` parameters take
    /// them in order, as fxc binds them. With none they are left unset.
    pub arguments: &'a [Expression],
    /// Vertex input semantics (upper case, `POSITION1`) the caller's buffer
    /// holds as integers: an input HLSL types as an integer arrives as one,
    /// its bits intact, where every other arrives as a float. A packed
    /// `uint` past 24 bits is not a float.
    pub integer_inputs: &'a [&'a str],
    /// In a vertex stage: the instances are drawn as one index list, `n`'s
    /// vertices from `n` times this on. Both ids come from the vertex index.
    pub instance_vertices: Option<u32>,
    /// In a pixel stage: the samplers' LOD bias (Direct3D 11's `MipLODBias`,
    /// which wgpu samplers lack). Each texture gets a float `<name>_lod_bias`
    /// in the `Material` block, carried with it into functions, and every
    /// implicit-LOD sample takes it: `Sample` and `tex2D` as a bias,
    /// `SampleBias` added to its own, `SampleGrad` as gradients scaled by
    /// `exp2(bias)` (the same level shift). A 1D texture, which WGSL cannot
    /// bias, takes none.
    pub lod_bias: bool,
    /// Whose names the uniforms have, and with them which block each is in.
    pub constants: ConstantFamily,
    pub scope: PassScope,
    pub screen: ScreenCoordinates<'a>,
    /// In a pixel stage: the sign of `ddy` is turned. For every stage whose
    /// target keeps the bottom row of the picture first, where the row below
    /// on the screen is the one before; a stage drawn the way the source
    /// expects (a HUD, a table) leaves it off.
    pub turned_dfdy: bool,
    /// In a pixel stage: textures that are read with four loads and mixed by
    /// hand, because their view cannot be filtered (depth). Names are HLSL
    /// globals (textures or texture/sampler pairs).
    pub loaded: &'a [&'a str],
}

impl Default for TranslateOptions<'_> {
    fn default() -> Self {
        Self {
            arguments: &[],
            integer_inputs: &[],
            instance_vertices: None,
            lod_bias: false,
            constants: ConstantFamily::Plain,
            scope: PassScope::Surface,
            screen: ScreenCoordinates::Native,
            turned_dfdy: false,
            loaded: &[],
        }
    }
}

/// How a stage meets a target whose first row is the bottom one, where turning
/// clip y at the end of the vertex stage does not settle it. Each variant
/// speaks of one stage and leaves the other as [`Self::Native`] does, so both
/// stages of a pass take the same one. Names are HLSL globals (textures or
/// texture/sampler pairs), not names from the generated GLSL.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum ScreenCoordinates<'a> {
    /// The vertex stage turns clip y at its end, whatever it computed before.
    #[default]
    Native,
    /// A vertex stage whose rows are the source's: the position leaves as the
    /// source computes it, and what the stage reads as its view projection
    /// is a copy with clip y turned. For
    /// - stages that hand clip coordinates on as varyings, by which the pixel
    ///   stage finds its place in a target (`position_ss` of the games' water,
    ///   ripples, underwater fog). The inverse of the view projection such a
    ///   pixel stage reads has to be that of the turned matrix;
    /// - passes whose target is not upside down, and which read no view
    ///   projection: lookup tables, HUD widgets.
    SourceRows,
    /// Pixel stage. Present the half-size `SV_Position` and `TEXCOORD0` in
    /// DX11 window coordinates. Reflect only the source's `Load` and the
    /// depth's `Gather` taps back to storage, after applying their DX11
    /// offsets.
    FlippedHalfResolution { source: &'a str, depth: &'a str },
    /// Pixel stage. The whole stage works in DX11 window coordinates:
    /// `SV_Position`, over a target of the size of the texture `size_of`, and
    /// `TEXCOORD0`. A sample turns its coordinate back to storage, wherever it
    /// is. For a stage that makes a coordinate of its pixel's position. A read
    /// that takes more than a coordinate and a level is refused.
    FlippedScreen { size_of: &'a str },
    /// Pixel stage. The entry works in storage UVs and lays the bitmap `image`
    /// over the screen, whose first row is the picture's top one: `Sample`
    /// turns that texture's coordinate, whatever the source made of it.
    FlippedImage { image: &'a str },
    /// Pixel stage. The entry walks in storage UVs, but its `atan2(x, y)`
    /// computes an angle for a bitmap in DX11 screen space. Negate its second
    /// operand.
    FlippedAtan2Y,
}

/// `entry` of `program` as GLSL for `stage`.
pub fn translate(
    program: &Program,
    entry: &str,
    stage: Stage,
    options: &TranslateOptions<'_>,
) -> Result<Translated, String> {
    let (mut emitter, index) = emitter_for(program, entry, stage, options)?;
    emitter.known = known_indices(program, &program.functions[index]);
    let name = emitter.function(index, Given::default()).map_err(|error| format!("{entry}: {error}"))?;
    let (attributes, main) = emitter.main_function(&program.functions[index], &name, options.arguments)?;
    emitter.global_lines.sort_by_key(|(at, _)| *at);
    emitter.global_inits.sort_by_key(|(at, _)| *at);
    let mut source = String::from("#version 450 core\n");
    if stage == Stage::Vertex {
        // Passes that test depth equal against another's need the same
        // positions bit for bit; one stage without it is worse than none.
        source.push_str("invariant gl_Position;\n");
    }
    let helpers_at = source.len();
    let bindings = emitter.bindings(&main)?;
    for text in &emitter.struct_text {
        source.push_str(text);
    }
    let declared = bindings.declare(None, &source)?;
    source.push_str(&declared);
    for (_, line) in &emitter.global_lines {
        source.push_str(line);
    }
    for text in &emitter.function_text {
        source.push_str(text);
    }
    source.push_str("void hlsl_init_globals() {\n");
    for (_, line) in &emitter.global_inits {
        source.push_str(line);
    }
    source.push_str("}\n");
    source.push_str(&main);
    // Check what survived emission, including global initializers and the
    // entry wrapper. Naga carries unused GLSL functions into its Metal output.
    let mut helpers = String::new();
    for (enabled, call, definitions) in [
        (true, "hlsl_fmod(", FMOD_HELPERS),
        (true, "hlsl_f16tof32(", F16TOF32_HELPERS),
        (true, "hlsl_f32tof16(", F32TOF16_HELPERS),
        (true, "hlsl_layer(", LAYER_HELPER),
        (stage == Stage::Pixel, "hlsl_clip(", CLIP_HELPERS),
        (stage == Stage::Pixel, "hlsl_loaded(", LOADED_HELPER),
        (stage == Stage::Pixel, "hlsl_flipped_screen_fetch(", FLIPPED_SCREEN_FETCH_HELPER),
        (stage == Stage::Pixel, "hlsl_flipped(", FLIPPED_HELPER),
        (stage == Stage::Pixel, "hlsl_dx11_screen_atan2(", DX11_SCREEN_ATAN2_HELPER),
    ] {
        if enabled && calls_helper(&source[helpers_at..], call) {
            helpers.push_str(definitions);
        }
    }
    for (power, product) in (2..).zip(WHOLE_POWERS) {
        if calls_helper(&source[helpers_at..], &format!("hlsl_pow{power}(")) {
            for ty in ["float", "vec2", "vec3", "vec4"] {
                let _ = writeln!(helpers, "{ty} hlsl_pow{power}({ty} x) {{ {ty} y = x * x; return {product}; }}");
            }
        }
    }
    source.insert_str(helpers_at, &helpers);
    emitter.finished(source, attributes, bindings)
}

/// What [`translate`] reflects of `entry` (its uniforms, textures, vertex
/// inputs and interface, the same lists in the same order) without writing the
/// stage: `source` is empty, so it cannot be linked.
pub fn reflect(
    program: &Program,
    entry: &str,
    stage: Stage,
    options: &TranslateOptions<'_>,
) -> Result<Translated, String> {
    let (mut emitter, index) = emitter_for(program, entry, stage, options)?;
    let name = emitter.function(index, Given::default()).map_err(|error| format!("{entry}: {error}"))?;
    let (attributes, main) = emitter.main_function(&program.functions[index], &name, options.arguments)?;
    let bindings = emitter.bindings(&main)?;
    emitter.finished(String::new(), attributes, bindings)
}

/// The emitter [`translate`] and [`reflect`] run, and `entry`'s index.
fn emitter_for<'a>(
    program: &'a Program,
    entry: &str,
    stage: Stage,
    options: &TranslateOptions<'a>,
) -> Result<(Emitter<'a>, usize), String> {
    let TranslateOptions { arguments: _, integer_inputs, instance_vertices, lod_bias, constants, scope, screen, turned_dfdy, loaded } = *options;
    let index = program
        .functions
        .iter()
        .position(|function| &*function.name == entry)
        .ok_or_else(|| format!("no entry point {entry}"))?;
    let of_this_stage = match screen {
        ScreenCoordinates::Native => true,
        ScreenCoordinates::SourceRows => stage == Stage::Vertex,
        ScreenCoordinates::FlippedHalfResolution { .. }
        | ScreenCoordinates::FlippedScreen { .. }
        | ScreenCoordinates::FlippedImage { .. }
        | ScreenCoordinates::FlippedAtan2Y => stage == Stage::Pixel,
    };
    let emitter = Emitter {
        program,
        stage,
        integer_inputs,
        instance_vertices,
        scopes: Vec::new(),
        functions: HashMap::new(),
        function_text: Vec::new(),
        open: HashSet::new(),
        loaders: HashSet::new(),
        structs: Vec::new(),
        struct_text: Vec::new(),
        globals: HashMap::new(),
        global_lines: Vec::new(),
        global_inits: Vec::new(),
        uniforms: Vec::new(),
        textures: Vec::new(),
        before: Vec::new(),
        after: Vec::new(),
        temporaries: 0,
        returns: Type::Void,
        dead: HashSet::new(),
        run_on: None,
        images: Vec::new(),
        nested: 0,
        known: HashMap::new(),
        lod_bias: lod_bias && stage == Stage::Pixel,
        screen: if of_this_stage { screen } else { ScreenCoordinates::Native },
        turned_dfdy: turned_dfdy && stage == Stage::Pixel,
        loaded: if stage == Stage::Pixel { loaded } else { &[] },
        constants: ConstantTable::of(constants),
        scope,
        unknown: Vec::new(),
        assigned: None,
        wgpu: WgpuState::default(),
    };
    Ok((emitter, index))
}

/// A pass's two stages with a shared binding layout.
#[derive(Debug, Clone)]
pub struct LinkedPass {
    pub vertex: Arc<str>,
    pub pixel: Option<Arc<str>>,
    /// The pass's interface: both stages' bindings, the vertex stage's
    /// attributes and the pixel stage's varyings.
    pub interface: WgpuInterface,
}

/// Declares the common interface for both; `shared_samplers` is a sampler slot
/// by texture of the pass (the vertex stage's textures first), for a pass of
/// more than [`MAX_SAMPLERS`](shader_interface::MAX_SAMPLERS); without it each
/// texture has its own. A pass with more samplers than that is no error here:
/// its interface says so. `pixel: None`: a vertex-only pass.
///
/// The vertex stage declares what it reads and nothing else, so its text is the
/// same whatever pixel stage it is linked to (but for `shared_samplers`). The
/// pixel stage takes over the vertex stage's bindings first, and settles where
/// the two disagree about a varying. The stages may declare different sizes of
/// one block, so the pipeline layout is an explicit one.
pub fn link(vertex: &Translated, pixel: Option<&Translated>, shared_samplers: Option<&[u8]>) -> Result<LinkedPass, String> {
    link_stages(vertex.link_input(), pixel.map(Translated::link_input), shared_samplers)
}

fn link_stages(vertex: LinkInput<'_>, pixel: Option<LinkInput<'_>>, shared_samplers: Option<&[u8]>) -> Result<LinkedPass, String> {
    let vertex_source = vertex.redeclare(Cow::Borrowed(vertex.source), vertex.bindings, shared_samplers)?;
    let Some(pixel) = pixel else {
        let mut interface = vertex.bindings.interface(shared_samplers)?;
        interface.attributes = vertex.attributes.to_vec();
        return Ok(LinkedPass { vertex: vertex_source, pixel: None, interface });
    };
    let pass = vertex.bindings.union(pixel.bindings)?;
    let (fed, varyings) = fed_inputs(&vertex, &pixel);
    let pixel_source = pixel.redeclare(fed, &pass.for_pixel(pixel.bindings), shared_samplers)?;
    let mut interface = pass.interface(shared_samplers)?;
    interface.attributes = vertex.attributes.to_vec();
    interface.varyings = varyings;
    Ok(LinkedPass { vertex: vertex_source, pixel: Some(pixel_source), interface })
}

/// Link the same binding and varying layout as [`link`] without stage text.
fn link_interface(
    vertex: LinkInput<'_>,
    pixel: Option<LinkInput<'_>>,
    shared_samplers: Option<&[u8]>,
) -> Result<WgpuInterface, String> {
    let mut interface = if let Some(pixel) = pixel {
        let mut interface = vertex.bindings.union(pixel.bindings)?.interface(shared_samplers)?;
        interface.varyings = pixel.varyings.iter().filter_map(|input| {
            let output = varying_output(&vertex, input)?;
            Some(Varying { ty: if float_width(output.ty).zip(float_width(input.ty)).is_some() { output.ty } else { input.ty }, ..input.clone() })
        }).collect();
        interface
    } else {
        vertex.bindings.interface(shared_samplers)?
    };
    interface.attributes = vertex.attributes.to_vec();
    Ok(interface)
}

fn varying_output<'a>(vertex: &LinkInput<'a>, input: &Varying) -> Option<&'a Varying> {
    vertex.varyings.iter().find(|output| output.location == input.location && output.semantic == input.semantic)
}

/// A float vector's width, for [`fed_inputs`].
fn float_width(ty: ValueType) -> Option<usize> {
    match ty {
        ValueType::Float => Some(1),
        ValueType::Vec2 => Some(2),
        ValueType::Vec3 => Some(3),
        ValueType::Vec4 => Some(4),
        _ => None,
    }
}

/// The GLSL type of a float vector `width` wide.
fn float_glsl(width: usize) -> &'static str {
    ["float", "vec2", "vec3", "vec4"][width.clamp(1, 4) - 1]
}

/// `pixel`'s source with its inputs as `vertex` writes them, and the varyings
/// the pass has then. Direct3D links by register and lets two disagreements
/// through that wgpu refuses:
///
/// - An input the vertex stage never writes is undefined; drivers return 0 for
///   an unwritten register, so it becomes a zero. Reach MCC does it:
///   `render_method_get_shared_vertex_shader` (reach_tag_test 0x1408170D0)
///   gives `custom`'s `single_pass_per_pixel` the shared vertex shader 17 (no
///   COLOR0) whatever the blend mode, while
///   `render_method_submit_shaders_for_entry` (0x140819E50) binds the
///   template's pixel shader, which reads COLOR0 (register 7) in the additive
///   templates (`select_mesh_entry_point_for_pass` 0x14084C910 picks that entry
///   in the single-pass lighting pass).
/// - A float input takes the written components it uses; undefined components
///   are set to 0. ODST's `cortana_fx` `static_sh` reads
///   `float4 COLOR1` behind a vertex shader writing `float3 COLOR1` (and uses
///   only `.xyz`).
fn fed_inputs<'a>(vertex: &LinkInput<'_>, pixel: &LinkInput<'a>) -> (Cow<'a, str>, Vec<Varying>) {
    let mut source = Cow::Borrowed(pixel.source);
    let mut varyings = Vec::with_capacity(pixel.varyings.len());
    for input in pixel.varyings {
        let output = varying_output(vertex, input);
        let widths = output.and_then(|output| float_width(output.ty)).zip(float_width(input.ty)).filter(|(written, read)| written != read);
        if output.is_some() && widths.is_none() {
            varyings.push(input.clone());
            continue;
        }
        // `layout(location = 7) in vec4 v_COLOR0;`
        let name = varying_name(&input.semantic);
        let tail = format!(" {name};\n");
        let Some(end) = source.find(&tail) else { continue };
        let start = source[..end].rfind('\n').map_or(0, |at| at + 1);
        let line = &source[start..end];
        let Some((head, ty)) = line.rsplit_once(' ').filter(|_| line.starts_with("layout(location")) else { continue };
        let fed = match (output, widths) {
            (Some(output), Some((written, read))) => {
                varyings.push(Varying { ty: output.ty, ..input.clone() });
                let value = if written > read {
                    format!("hlsl_{name}.{}", &"xyzw"[..read])
                } else {
                    let padding = vec!["0.0"; read - written].join(", ");
                    format!("{ty}(hlsl_{name}, {padding})")
                };
                format!("{head} {} hlsl_{name};\n#define {name} {value}\n", float_glsl(written))
            }
            _ => format!("{ty} {name} = {ty}(0);\n"),
        };
        source.to_mut().replace_range(start..end + tail.len(), &fed);
    }
    (source, varyings)
}

/// Where `identifier` stands in `text` as a whole word.
fn identifiers<'t>(text: &'t str, identifier: &'t str) -> impl Iterator<Item = usize> + 't {
    let word = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    text.match_indices(identifier).map(|(at, _)| at).filter(move |at| {
        let before = text.as_bytes().get(at.wrapping_sub(1)).copied();
        let after = text.as_bytes().get(at + identifier.len()).copied();
        !before.is_some_and(word) && !after.is_some_and(word)
    })
}

/// An upper-cased semantic in the one spelling the stages share. D3D reads
/// `TEXCOORD` and `TEXCOORD0` (and `COLOR`/`COLOR0`, ...) as one semantic,
/// so a vertex stage writing one spelling and a pixel stage reading the other
/// must still meet: an ordinary semantic always carries its index
/// (`TEXCOORD0`), the spelling the kits' shaders and the preview's own
/// stages use most. A system value goes the other way, its index 0 dropped
/// (`SV_Position0`, as Halo 4's particle interpolators spell it, is
/// `SV_POSITION`), since those name GL built-ins rather than attributes; a
/// target keeps its spelling, which [`target_index`] reads either way.
fn canonical_semantic(upper: &str) -> String {
    let indexed = upper.ends_with(|c: char| c.is_ascii_digit());
    if upper.starts_with("SV_") {
        match upper.strip_suffix('0') {
            Some(base) if !base.ends_with(|c: char| c.is_ascii_digit()) && base != "SV_TARGET" => base.to_owned(),
            _ => upper.to_owned(),
        }
    } else if indexed {
        upper.to_owned()
    } else {
        format!("{upper}0")
    }
}

/// `semantic` with `offset` added to its index (none reads as 0), keeping
/// a `_centroid` suffix: `TEXCOORD6` + 2 is `TEXCOORD8`.
fn semantic_at(semantic: &str, offset: usize) -> String {
    let split = semantic.len() - if semantic.to_ascii_lowercase().ends_with("_centroid") { "_centroid".len() } else { 0 };
    let (body, centroid) = semantic.split_at(split);
    let base = body.trim_end_matches(|c: char| c.is_ascii_digit());
    let index: usize = body[base.len()..].parse().unwrap_or(0);
    format!("{base}{}{centroid}", index + offset)
}

/// Semantics upper-cased: the kit spells them both ways.
fn varying_name(semantic: &str) -> String {
    format!("v_{}", semantic.to_ascii_uppercase())
}

/// A whole row of a nested array (`n[i]` of `float4 n[4][3]`) is read as a
/// constructor over the flat storage, which is no place to write to. Element
/// writes (`n[i][j]`) go to the storage itself and are fine.
fn refuse_row_write(target: &Code) -> Result<(), String> {
    if target.flat.is_some() && matches!(target.ty, Type::Array(..)) {
        return Err("assignment to a whole row of a nested array".to_owned());
    }
    Ok(())
}

/// An array-typed vertex input, interpolant or output (`float4 t[2] :
/// TEXCOORD0`). HLSL gives each element the next semantic index; the stage
/// interface here declares one value per semantic, so the array would lose
/// its suffix and be assigned to a single vector, which GLSL rejects. Refused
/// so the preview falls back rather than failing to compile.
fn refuse_array_interface(ty: &Type, semantic: &str) -> Result<(), String> {
    if matches!(ty, Type::Array(..)) {
        return Err(format!("array interface values are not supported ({semantic})"));
    }
    Ok(())
}

/// How many sizes `GetDimensions` writes for a texture of `kind`: a layered
/// texture's layer count is its last.
fn size_axes(kind: TextureKind) -> usize {
    match kind {
        TextureKind::Line | TextureKind::Bytes => 1,
        TextureKind::Flat | TextureKind::Cube | TextureKind::Stencil => 2,
        TextureKind::FlatArray | TextureKind::Volume => 3,
    }
}

/// The integer texel offset a sample of `kind` takes, or `None` where GLSL
/// allows none (a cube).
/// Whether `text` is an `ivec2` of two numbers.
fn is_constant_offset(text: &str) -> bool {
    text.strip_prefix("ivec2(").is_some_and(|rest| rest.bytes().all(|byte| matches!(byte, b'0'..=b'9' | b'-' | b'+' | b',' | b' ' | b'(' | b')')))
}

fn texel_offset_type(kind: TextureKind) -> Option<Type> {
    match kind {
        TextureKind::Line => Some(Type::Scalar(Scalar::Int)),
        TextureKind::Flat | TextureKind::FlatArray => Some(Type::Vector(Scalar::Int, 2)),
        TextureKind::Volume => Some(Type::Vector(Scalar::Int, 3)),
        TextureKind::Cube | TextureKind::Stencil | TextureKind::Bytes => None,
    }
}

/// The gradient `SampleGrad` takes for `kind`: one per texel dimension.
fn gradient_type(kind: TextureKind) -> Type {
    match kind {
        TextureKind::Line | TextureKind::Bytes => Type::Scalar(Scalar::Float),
        TextureKind::Flat | TextureKind::FlatArray | TextureKind::Stencil => Type::Vector(Scalar::Float, 2),
        TextureKind::Volume | TextureKind::Cube => Type::Vector(Scalar::Float, 3),
    }
}

fn target_index(semantic: &str) -> Option<usize> {
    let upper = semantic.to_ascii_uppercase();
    let digits = upper.strip_prefix("SV_TARGET").or_else(|| upper.strip_prefix("COLOR"))?;
    if digits.is_empty() { Some(0) } else { digits.parse().ok() }
}

impl<'a> Emitter<'a> {
    fn finished(mut self, source: String, attributes: Vec<Interface>, bindings: WgpuBindings) -> Result<Translated, String> {
        let mut interface = bindings.interface(None)?;
        interface.attributes = std::mem::take(&mut self.wgpu.attributes);
        interface.varyings = std::mem::take(&mut self.wgpu.varyings);
        Ok(Translated { source, uniforms: self.uniforms, textures: self.textures, attributes, interface, bindings, unknown: self.unknown })
    }

    fn resolved(&self, variable: &Variable) -> Result<Type, String> {
        array_of(variable.ty.clone(), &variable.dimensions, &|name| global_constant(&self.program.globals, name))
    }

    /// The type of a local, whose lengths may name the function's own
    /// constants: Halo 4's `cui_directional_blur` has a `const static int
    /// sample_count` for its `normal_dist[sample_count]`.
    fn resolved_local(&self, variable: &Variable) -> Result<Type, String> {
        array_of(variable.ty.clone(), &variable.dimensions, &|name| self.constant_named(name))
    }

    /// The whole number that `name` is where the emitter stands.
    fn constant_named(&self, name: &str) -> Result<i64, String> {
        match self.scopes.iter().rev().find_map(|scope| scope.get(name)) {
            Some(local) => local.whole.ok_or_else(|| format!("{name} is not constant")),
            None => global_constant(&self.program.globals, name),
        }
    }

    /// fxc's `float4(a, b) = value`: each part takes its share of the
    /// value's components in order, as Reach's foliage writes.
    fn assign_parts(&mut self, ty: &Type, parts: &[Expression], value: &Expression) -> Result<Code, String> {
        let Type::Vector(scalar, size) = *ty else {
            return Err(format!("assignment to a constructed {ty:?}"));
        };
        let value = self.convert_init(value, ty)?;
        let temporary = self.temporary();
        self.before.push(format!("{};\n", declaration(ty, &temporary)));
        let mut writes = vec![format!("{temporary} = {}", value.text)];
        let mut at = 0;
        for part in parts {
            let part = self.expression(part)?;
            let width = match part.ty {
                Type::Scalar(_) => 1,
                Type::Vector(_, width) => width,
                ref other => return Err(format!("assignment to a constructed part of {other:?}")),
            };
            let share = Code::new(format!("{temporary}.{}", swizzle(at..at + width)?), match width {
                1 => Type::Scalar(scalar),
                width => Type::Vector(scalar, width),
            });
            at += width;
            let share = self.convert(share, &part.ty)?;
            writes.push(format!("{} = {}", part.text, share.text));
        }
        if at != size {
            return Err(format!("{at} components assigned to {size}"));
        }
        Ok(Code::new(format!("({})", writes.join(", ")), ty.clone()))
    }

    fn temporary(&mut self) -> String {
        self.temporaries += 1;
        format!("hlsl_t{}", self.temporaries)
    }

    fn use_struct(&mut self, name: &Arc<str>) -> Result<(), String> {
        if pair_kind(name).is_some() || self.structs.contains(name) {
            return Ok(());
        }
        let (_, fields) = self
            .program
            .structs
            .iter()
            .find(|(known, _)| known == name)
            .ok_or_else(|| format!("no struct {name}"))?;
        let mut text = format!("struct T_{name} {{\n");
        for field in fields {
            let ty = self.resolved(field)?;
            self.use_type(&ty)?;
            let _ = writeln!(text, "    {};", declaration(&ty, &field_name(&field.name)));
        }
        text.push_str("};\n");
        self.structs.push(name.clone());
        self.struct_text.push(text);
        Ok(())
    }

    fn use_type(&mut self, ty: &Type) -> Result<(), String> {
        match ty {
            Type::Named(name) => self.use_struct(name),
            Type::Array(element, _) => self.use_type(element),
            _ => Ok(()),
        }
    }

    fn struct_fields(&self, name: &str) -> Result<&'a [Variable], String> {
        let found = self.program.structs.iter().find(|(known, _)| &**known == name);
        found.map(|(_, fields)| fields.as_slice()).ok_or_else(|| format!("no struct {name}"))
    }

    fn lookup(&mut self, name: &Arc<str>) -> Result<Code, String> {
        for scope in self.scopes.iter().rev() {
            if let Some(code) = scope.get(name) {
                return Ok(code.clone());
            }
        }
        let index = self.program.globals.iter().rposition(|global| global.name == *name);
        let index = index.ok_or_else(|| format!("unknown name {name}"))?;
        self.global(index)
    }

    fn screen_texture(&mut self, name: &str) -> Result<String, String> {
        let index = self.program.globals.iter().rposition(|global| &*global.name == name)
            .ok_or_else(|| format!("no screen texture {name}"))?;
        let value = self.global(index)?;
        if texture_kind(&value.ty)? != TextureKind::Flat {
            return Err(format!("screen texture {name} is not 2D"));
        }
        Ok(value.text)
    }

    /// Whether `texture`, as the source calls it, is the global `name` or the
    /// texture of the pair `name`.
    fn is_texture(&self, name: &str, texture: &str) -> bool {
        glsl_safe_name(name) == texture
            || self.program.globals.iter().rev().find(|global| &*global.name == name).is_some_and(|global| match &global.init {
                Some(Expression::List(items)) => matches!(items.get(1), Some(Expression::Name(item)) if glsl_safe_name(item) == texture),
                _ => false,
            })
    }

    /// Whether `texture` is [`ScreenCoordinates::FlippedImage`]'s, also as a
    /// parameter of the function that is being written.
    fn is_flipped_image(&self, texture: &str) -> bool {
        matches!(self.screen, ScreenCoordinates::FlippedImage { image } if self.is_texture(image, texture))
            || self.images.iter().any(|image| image == texture)
    }

    /// Whether the program may write the global `name`.
    fn is_assigned(&mut self, name: &str) -> bool {
        let program = self.program;
        self.assigned.get_or_insert_with(|| assigned_names(program)).contains(name)
    }

    /// Whether `text` is a uniform nobody writes, or a part of one: what a
    /// `static` that only renames it can be read as.
    fn is_uniform_place(&mut self, text: &str) -> bool {
        let of_a_flag = text.strip_prefix("(hlsl_u_").and_then(|text| text.strip_suffix(" != 0u)"));
        if of_a_flag.is_some_and(is_plain_variable) {
            return true;
        }
        let end = text.find(['.', '[']).unwrap_or(text.len());
        let (name, part) = text.split_at(end);
        part.bytes().all(|byte| byte.is_ascii_digit() || b".[]xyzwrgba".contains(&byte))
            && self.uniforms.iter().any(|(uniform, _)| uniform == name)
            // Under its own name too, where GLSL reserves that.
            && !self.is_assigned(name)
            && !self.is_assigned(name.trim_end_matches('_'))
    }

    fn global(&mut self, index: usize) -> Result<Code, String> {
        if let Some(code) = self.globals.get(&index) {
            return Ok(code.clone());
        }
        let program = self.program;
        let variable = &program.globals[index];
        let ty = self.resolved(variable)?;
        self.use_type(&ty)?;
        let name = variable.name.to_string();
        // What a uniform or texture is declared as; a GLSL keyword or
        // built-in (`texture`, `sample`) would fail to compile or shadow it.
        let uniform = glsl_safe_name(&name);
        if let Type::Named(pair) = &ty
            && pair_kind(pair).is_some()
        {
            // `{ sampler, texture, .. }`: the texture stands for the pair.
            let Some(Expression::List(items)) = &variable.init else {
                return Err(format!("{name} pairs nothing"));
            };
            let texture = items.get(1).ok_or_else(|| format!("{name} has no texture"))?;
            let code = self.expression(texture)?;
            let code = Code::new(code.text, ty);
            self.globals.insert(index, code.clone());
            return Ok(code);
        }
        match &ty {
            Type::Sampler => {
                let code = Code::new(String::new(), Type::Sampler);
                self.globals.insert(index, code.clone());
                return Ok(code);
            }
            Type::Structured(_) | Type::Texture(TextureKind::Bytes) => {
                if let Type::Structured(element) = &ty {
                    self.use_type(element)?;
                }
                self.wgpu.buffers.push(uniform.clone());
                self.textures.push((uniform.clone(), TextureKind::Bytes));
                let code = Code::new(uniform, ty.clone());
                self.globals.insert(index, code.clone());
                return Ok(code);
            }
            Type::Texture(kind) => {
                // Declared with the blocks, by binding (`Self::bindings`).
                wgpu_texture_kind(*kind)?;
                self.wgpu.samplers_of.insert(uniform.clone(), format!("hlsl_s_{uniform}"));
                if self.lod_bias {
                    let bias = format!("{uniform}_lod_bias");
                    self.block_member(index, &bias, &Type::Scalar(Scalar::Float), false)?;
                    self.wgpu.biases_of.insert(uniform.clone(), bias);
                }
                self.wgpu.textures.push((uniform.clone(), *kind));
                self.textures.push((uniform.clone(), *kind));
                let code = Code::new(uniform, ty);
                self.globals.insert(index, code.clone());
                return Ok(code);
            }
            _ => {}
        }
        if variable.init.is_none() && variable.is_static {
            // A private global the shader writes: zeroed at `main`, as HLSL
            // starts it.
            let glsl = format!("g_{name}");
            let code = Code::new(glsl.clone(), ty.clone());
            self.globals.insert(index, code.clone());
            self.global_lines.push((index, format!("{};\n", declaration(&ty, &glsl))));
            let zero = self.zero(&ty)?;
            self.global_inits.push((index, format!("    {glsl} = {zero};\n")));
            return Ok(code);
        }
        let Some(init) = &variable.init else {
            // A flag is stored as a `uint` and read as the test of it, with a
            // copy of its own only where something writes it.
            let flag = ty == Type::Scalar(Scalar::Bool) && !self.is_assigned(&name);
            self.block_member(index, &uniform, &ty, flag)?;
            self.uniforms.push((uniform.clone(), ty.clone()));
            let text = if flag { format!("(hlsl_u_{uniform} != 0u)") } else { uniform };
            let code = Code::new(text, ty);
            self.globals.insert(index, code.clone());
            return Ok(code);
        };
        let glsl = format!("g_{name}");
        let code = Code::new(glsl.clone(), ty.clone());
        self.globals.insert(index, code.clone());
        // Initializers run in order at `main`, since a uniform can feed one.
        let saved = (std::mem::take(&mut self.before), std::mem::take(&mut self.after));
        let scopes = std::mem::take(&mut self.scopes);
        let value = self.convert_init(init, &ty);
        self.scopes = scopes;
        let value = value?;
        // A write-back of an `out` argument would have to follow the
        // assignment, and there is nowhere to put it in an initializer list.
        if !self.after.is_empty() {
            (self.before, self.after) = saved;
            return Err(format!(
                "the initializer of {name} passes an out argument of another shape, which is not supported"
            ));
        }
        if self.before.is_empty() && value.flat.is_none() && value.ty == ty && self.is_uniform_place(&value.text) && !self.is_assigned(&name) {
            // Another name of a uniform (the kits' `SHADER_CONST_ALIAS`): no
            // copy for every pixel.
            (self.before, self.after) = saved;
            self.globals.insert(index, value.clone());
            return Ok(value);
        }
        self.global_lines.push((index, format!("{};\n", declaration(&ty, &glsl))));
        let mut line = String::new();
        for hoisted in std::mem::take(&mut self.before) {
            line.push_str(&hoisted);
        }
        let _ = writeln!(line, "    {glsl} = {};", value.text);
        (self.before, self.after) = saved;
        self.global_inits.push((index, line));
        Ok(code)
    }

    /// The block the uniform `name`, stored as `layout`, belongs to.
    ///
    /// The family's table knows the engine's constants, at a lifetime that the
    /// kind of pass may change. A material's own values are `Material`: what
    /// its options define, its registers, and the LOD bias of its samplers.
    /// Anything else, and a name whose declaration is not what the table says,
    /// is `Draw`, noted as unknown.
    fn place(&mut self, name: &str, layout: &Layout) -> Place {
        let packed = |lifetime| Place { lifetime, offset: None, turned: false };
        let known = self.constants.named(name);
        if let Some(row) = known.filter(|row| fits(row, layout)) {
            let lifetime = self.scope.lifetime(row);
            let turned = self.screen == ScreenCoordinates::SourceRows
                && matches!(row.constant, EngineConstant::ViewProjection | EngineConstant::DrawViewProjection)
                && *layout == Layout::Value(ValueType::Mat4);
            return match lifetime {
                BlockLifetime::View | BlockLifetime::Object => Place { lifetime, offset: Some(row.offset), turned },
                BlockLifetime::Material | BlockLifetime::Draw => packed(lifetime),
            };
        }
        let of_material = (known.is_none() && self.constants.is_material_parameter(name))
            || name.strip_suffix("_lod_bias").is_some_and(|texture| self.wgpu.samplers_of.contains_key(texture));
        match self.scope {
            PassScope::Surface | PassScope::LightPass | PassScope::ParticleModel if of_material => packed(BlockLifetime::Material),
            PassScope::Screen => packed(BlockLifetime::Draw),
            PassScope::Surface | PassScope::LightPass | PassScope::ParticleModel => {
                // A DX9 shader's registers are its pass's to explain.
                if self.constants.family != ConstantFamily::Dx9 && !name.starts_with("baboon_") {
                    self.unknown.push(name.to_owned());
                }
                packed(BlockLifetime::Draw)
            }
        }
    }

    /// The water surface draw supplies these switches, including Reach's
    /// separate vertex and pixel interaction flags.
    fn water_draw_switch(&self, index: usize, name: &str) -> bool {
        let buffer = match (self.constants.family, name) {
            (ConstantFamily::Halo3 | ConstantFamily::Reach, "k_is_camera_underwater" | "k_is_lightmap_exist")
            | (ConstantFamily::Halo3, "k_is_water_interaction" | "k_is_water_tessellated")
            | (ConstantFamily::Reach, "k_is_water_interaction_ps") => "WaterPS",
            (ConstantFamily::Reach, "k_is_water_interaction" | "k_is_water_tessellated") => "WaterSharedVS",
            _ => return false,
        };
        self.program.buffers.iter().any(|declared| &*declared.name == buffer && declared.members.contains(&index))
    }

    /// A uniform as a member of its block. A shape the block cannot hold as is
    /// (a `bool`, an array of scalars or 2-vectors, a 2-row matrix, a struct
    /// holding one) is stored as `hlsl_u_<name>` in a shape it can, and copied
    /// into a private global of its own name and type when the globals start,
    /// unless its reader takes it `as_stored`.
    fn block_member(&mut self, index: usize, uniform: &str, ty: &Type, as_stored: bool) -> Result<(), String> {
        let shape = self.std140(ty)?;
        let place = if *ty == Type::Scalar(Scalar::Bool) && self.water_draw_switch(index, uniform) {
            Place { lifetime: BlockLifetime::Draw, offset: None, turned: false }
        } else {
            self.place(uniform, &shape.layout)
        };
        let converted = shape.converted || place.turned;
        let glsl = if converted { format!("hlsl_u_{uniform}") } else { uniform.to_owned() };
        if let Some(place) = self.at_a_place_of_its_own(uniform, &glsl, &shape.layout, place, index) {
            let line = format!("    {} {glsl}{};\n", shape.base, shape.suffix);
            let member = BlockMember { name: uniform.to_owned(), line, layout: shape.layout, offset: place.offset };
            self.wgpu.uniforms.push(Placed { index, lifetime: place.lifetime, member, glsl: glsl.clone(), ty: ty.clone() });
        }
        if !converted || as_stored {
            return Ok(());
        }
        self.global_lines.push((index, format!("{};\n", declaration(ty, uniform))));
        let mut copy = String::new();
        if place.turned {
            // Each HLSL row is a GLSL column. Write the whole column because
            // naga's GLSL frontend cannot assign to a swizzle of a matrix column.
            for row in 0..4 {
                let _ = writeln!(copy, "    {uniform}[{row}] = {glsl}[{row}] * vec4(1.0, -1.0, 1.0, 1.0);");
            }
        } else {
            self.copy_from_std140(ty, uniform, &glsl, &mut copy)?;
        }
        self.global_inits.push((index, copy));
        Ok(())
    }

    /// `place`, unless a stage gives one row of a kept block two names (a
    /// vertex stage with both `simple_light_count` and `v_simple_light_count`).
    /// The second name then stands for the first member (`None`) where both are
    /// declared alike, and is left to the draw, as unknown, where they are not.
    fn at_a_place_of_its_own(&mut self, uniform: &str, glsl: &str, layout: &Layout, place: Place, index: usize) -> Option<Place> {
        if place.offset.is_none() {
            return Some(place);
        }
        let taken = self.wgpu.uniforms.iter().find(|known| known.lifetime == place.lifetime && known.member.offset == place.offset);
        let Some(known) = taken else { return Some(place) };
        if known.member.layout == *layout {
            self.global_lines.push((index, format!("#define {glsl} {}\n", known.glsl)));
            return None;
        }
        self.unknown.push(uniform.to_owned());
        Some(Place { lifetime: BlockLifetime::Draw, offset: None, turned: place.turned })
    }

    /// How `ty` is stored in a uniform block.
    fn std140(&mut self, ty: &Type) -> Result<Std140, String> {
        let plain = |layout, base: String| Ok(Std140 { layout, base, suffix: String::new(), converted: false });
        match ty {
            Type::Scalar(Scalar::Bool) => {
                Ok(Std140 { layout: Layout::Value(ValueType::UInt), base: "uint".to_owned(), suffix: String::new(), converted: true })
            }
            Type::Vector(Scalar::Bool, size) => Ok(Std140 {
                layout: Layout::Value(vector_value(Scalar::Uint, *size)?),
                base: vector_name(Scalar::Uint, *size),
                suffix: String::new(),
                converted: true,
            }),
            Type::Scalar(scalar) => plain(Layout::Value(vector_value(*scalar, 1)?), glsl_base(ty)),
            Type::Vector(scalar, size) => plain(Layout::Value(vector_value(*scalar, *size)?), glsl_base(ty)),
            Type::Matrix(_, rows, columns) => match (*rows, *columns) {
                (3, 3) => plain(Layout::Value(ValueType::Mat3), glsl_base(ty)),
                (4, 4) => plain(Layout::Value(ValueType::Mat4), glsl_base(ty)),
                (4, 3) => plain(Layout::Value(ValueType::Mat4x3), glsl_base(ty)),
                // Every other shape as its columns (HLSL's rows), each in a 4-vector.
                _ => Ok(Std140 {
                    layout: Layout::Widened(ValueType::Vec4, *rows as u32),
                    base: "vec4".to_owned(),
                    suffix: format!("[{rows}]"),
                    converted: true,
                }),
            },
            Type::Array(..) => {
                let length = flat_length(ty).filter(|length| *length > 0).ok_or("a uniform array without a length")?;
                let mut leaf = ty;
                while let Type::Array(inner, _) = leaf {
                    leaf = inner;
                }
                let count = u32::try_from(length).map_err(|_| "a uniform array too long")?;
                match leaf {
                    Type::Scalar(scalar) | Type::Vector(scalar, 1 | 2) => {
                        let stored = if *scalar == Scalar::Bool { Scalar::Uint } else { *scalar };
                        let size = component_count(leaf);
                        Ok(Std140 {
                            layout: Layout::Widened(vector_value(stored, size)?, count),
                            base: vector_name(stored, 4),
                            suffix: format!("[{length}]"),
                            converted: true,
                        })
                    }
                    _ => {
                        let element = self.std140(leaf)?;
                        if let (Type::Matrix(_, rows, _), false) = (leaf, element.suffix.is_empty()) {
                            // A matrix std140 cannot hold as is (`float3x2`)
                            // is its rows, each in a 4-vector: an array of
                            // them is every element's rows in turn, one
                            // `vec4` array (`copy_from_std140` rebuilds it).
                            let rows = u32::try_from(*rows).map_err(|_| "a matrix too tall")?;
                            return Ok(Std140 {
                                layout: Layout::Widened(ValueType::Vec4, count * rows),
                                base: "vec4".to_owned(),
                                suffix: format!("[{}]", length * rows as usize),
                                converted: true,
                            });
                        }
                        if !element.suffix.is_empty() {
                            return Err(format!("a uniform array of {leaf:?}, which wgpu stores as an array of its own"));
                        }
                        Ok(Std140 {
                            layout: Layout::Array(Box::new(element.layout), count),
                            base: element.base,
                            suffix: format!("[{length}]"),
                            converted: element.converted,
                        })
                    }
                }
            }
            Type::Named(name) if pair_kind(name).is_none() => {
                self.use_struct(name)?;
                let mut fields = Vec::new();
                let mut text = String::new();
                let mut converted = false;
                for field in self.struct_fields(name)? {
                    let field_type = self.resolved(field)?;
                    let shape = self.std140(&field_type)?;
                    let glsl = field_name(&field.name);
                    let _ = writeln!(text, "    {} {glsl}{};", shape.base, shape.suffix);
                    converted |= shape.converted;
                    fields.push((glsl, shape.layout));
                }
                if converted && self.wgpu.layout_structs.insert(name.clone()) {
                    self.struct_text.push(format!("struct U_{name} {{\n{text}}};\n"));
                }
                let base = if converted { format!("U_{name}") } else { format!("T_{name}") };
                Ok(Std140 { layout: Layout::Struct(fields), base, suffix: String::new(), converted })
            }
            other => Err(format!("a uniform of {other:?} has no place in a wgpu uniform block")),
        }
    }

    /// Statements copying `source`, stored as [`Self::std140`] stores `ty`,
    /// into `target` of type `ty`: leaf by leaf, since naga's GLSL front end
    /// refuses an array constructor inside a struct constructor.
    fn copy_from_std140(&mut self, ty: &Type, target: &str, source: &str, out: &mut String) -> Result<(), String> {
        match ty {
            Type::Scalar(Scalar::Bool) => {
                let _ = writeln!(out, "    {target} = ({source} != 0u);");
            }
            Type::Vector(Scalar::Bool, size) => {
                let _ = writeln!(out, "    {target} = notEqual({source}, uvec{size}(0u));");
            }
            Type::Scalar(_) | Type::Vector(..) => {
                let _ = writeln!(out, "    {target} = {source};");
            }
            Type::Matrix(_, rows, columns) => {
                if matches!((*rows, *columns), (3, 3) | (4, 4) | (4, 3)) {
                    let _ = writeln!(out, "    {target} = {source};");
                } else {
                    for at in 0..*rows {
                        let _ = writeln!(out, "    {target}[{at}] = {source}[{at}].{};", swizzle(0..*columns)?);
                    }
                }
            }
            Type::Array(..) => {
                let length = flat_length(ty).unwrap_or(0);
                let mut leaf = ty;
                while let Type::Array(inner, _) = leaf {
                    leaf = inner;
                }
                match leaf {
                    Type::Scalar(scalar) | Type::Vector(scalar, 1 | 2) => {
                        let size = component_count(leaf);
                        for at in 0..length {
                            let item = format!("{source}[{at}].{}", swizzle(0..size)?);
                            let value = match (scalar, size) {
                                (Scalar::Bool, 1) => format!("({item} != 0u)"),
                                (Scalar::Bool, _) => format!("notEqual({item}, uvec{size}(0u))"),
                                _ => item,
                            };
                            let _ = writeln!(out, "    {target}[{at}] = {value};");
                        }
                    }
                    Type::Matrix(_, rows, columns) if !matches!((*rows, *columns), (3, 3) | (4, 4) | (4, 3)) => {
                        // Stored row after row ([`Self::std140`]).
                        for at in 0..length {
                            for row in 0..*rows {
                                let _ = writeln!(out, "    {target}[{at}][{row}] = {source}[{}].{};", at * rows + row, swizzle(0..*columns)?);
                            }
                        }
                    }
                    _ => {
                        for at in 0..length {
                            self.copy_from_std140(leaf, &format!("{target}[{at}]"), &format!("{source}[{at}]"), out)?;
                        }
                    }
                }
            }
            Type::Named(name) => {
                if !self.wgpu.layout_structs.contains(name) {
                    let _ = writeln!(out, "    {target} = {source};");
                    return Ok(());
                }
                for field in self.struct_fields(name)? {
                    let field_type = self.resolved(field)?;
                    let glsl = field_name(&field.name);
                    self.copy_from_std140(&field_type, &format!("{target}.{glsl}"), &format!("{source}.{glsl}"), out)?;
                }
            }
            other => return Err(format!("a uniform of {other:?}")),
        }
        Ok(())
    }

    /// What the stage binds: its uniform blocks, textures and storage
    /// buffers. `main` is the last of its text.
    fn bindings(&mut self, main: &str) -> Result<WgpuBindings, String> {
        self.wgpu.uniforms.sort_by_key(|uniform| uniform.index);
        let mut bindings = WgpuBindings::default();
        let uniforms = std::mem::take(&mut self.wgpu.uniforms);
        let nodes = self.constants.row(EngineConstant::Nodes);
        let mut names = Vec::new();
        for Placed { lifetime, mut member, glsl, ty, .. } in uniforms {
            self.block_structs(&ty, &mut names)?;
            // A rigid stage reads its one node by number and declares that one
            // alone, so its instances need no more of an Object row; a stage
            // that works an index out declares every row.
            if nodes.is_some_and(|nodes| lifetime == BlockLifetime::Object && member.offset == Some(nodes.offset))
                && member.layout.shape().1 > RIGID_NODE_ROWS * 16
                && self.rows_read(&glsl, main).is_some_and(|rows| rows <= RIGID_NODE_ROWS as usize)
            {
                member.line = format!("    vec4 {glsl}[{RIGID_NODE_ROWS}];\n");
                member.layout = Layout::Array(Box::new(Layout::Value(ValueType::Vec4)), RIGID_NODE_ROWS);
            }
            bindings.blocks[lifetime as usize].push(member);
        }
        for name in names {
            for glsl in [format!("T_{name}"), format!("U_{name}")] {
                let header = format!("struct {glsl} {{\n");
                if let Some(text) = self.struct_text.iter().find(|text| text.starts_with(&header)) {
                    bindings.structs.push((glsl, text.clone()));
                }
            }
        }
        // Only what something reads: fxc strips the rest (`function_text_of`).
        for (name, kind) in self.wgpu.textures.iter().filter(|(name, _)| self.wgpu.sampled.contains(name)) {
            bindings.textures.push((name.clone(), wgpu_texture_kind(*kind)?, texture_type(*kind)));
            if self.wgpu.through_sampler.contains(name) {
                bindings.sampled.insert(name.clone());
            }
        }
        bindings.buffers.clone_from(&self.wgpu.buffers);
        bindings.written.clone_from(&self.wgpu.written);
        Ok(bindings)
    }

    /// How many rows of the array `name` the stage's text reaches, if it reads
    /// each by a number that stands there.
    fn rows_read(&self, name: &str, main: &str) -> Option<usize> {
        let texts = self.global_inits.iter().map(|(_, text)| text.as_str()).chain(self.function_text.iter().map(String::as_str)).chain([main]);
        let mut rows = 0;
        for text in texts {
            for at in identifiers(text, name) {
                let index = text[at + name.len()..].strip_prefix('[')?;
                rows = rows.max(whole_number(&index[..index.find(']')?])? + 1);
            }
        }
        Some(rows)
    }

    /// The structs a block member of type `ty` needs, dependencies first.
    fn block_structs(&mut self, ty: &Type, names: &mut Vec<Arc<str>>) -> Result<(), String> {
        match ty {
            Type::Array(element, _) => self.block_structs(element, names),
            Type::Named(name) if pair_kind(name).is_none() => {
                for field in self.struct_fields(name)? {
                    let field_type = self.resolved(field)?;
                    self.block_structs(&field_type, names)?;
                }
                if !names.contains(name) {
                    names.push(name.clone());
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// The texture `text` as a sampling call takes it: paired with its sampler.
    fn sampled(&mut self, text: &str, kind: TextureKind) -> Result<String, String> {
        if self.is_loaded(text) {
            return Err(format!("{text} is read with four loads and has no other sample"));
        }
        self.wgpu.through_sampler.insert(text.to_owned());
        Ok(format!("{}({text}, {})", sampler_type(kind), self.sampler_of(text)?))
    }

    /// Whether `texture` is one of [`TranslateOptions::loaded`].
    fn is_loaded(&self, texture: &str) -> bool {
        self.loaded.iter().any(|name| self.is_texture(name, texture))
    }

    fn sampler_of(&self, texture: &str) -> Result<&str, String> {
        self.wgpu.samplers_of.get(texture).map(String::as_str).ok_or_else(|| format!("no sampler for the texture {texture}"))
    }

    /// The texture `texture`'s LOD bias under [`TranslateOptions::lod_bias`]
    /// (0 for one that carries none), else `None`.
    fn lod_bias_of(&self, texture: &str) -> Option<String> {
        self.lod_bias.then(|| self.wgpu.biases_of.get(texture).cloned().unwrap_or_else(|| "0.0".to_owned()))
    }

    /// [`Self::lod_bias_of`] for a sample of a `kind` texture: none for a 1D
    /// texture, which WGSL cannot sample with a bias.
    fn sample_bias_of(&self, texture: &str, kind: TextureKind) -> Option<String> {
        if kind == TextureKind::Line { None } else { self.lod_bias_of(texture) }
    }

    fn zero(&mut self, ty: &Type) -> Result<String, String> {
        Ok(match ty {
            Type::Scalar(Scalar::Bool) => "false".to_owned(),
            Type::Scalar(Scalar::Float) => "0.0".to_owned(),
            Type::Scalar(Scalar::Uint) => "0u".to_owned(),
            Type::Scalar(Scalar::Int) => "0".to_owned(),
            Type::Vector(..) => format!("{}(0)", glsl_base(ty)),
            Type::Matrix(..) => format!("{}(0.0)", glsl_base(ty)),
            Type::Array(element, _) => {
                let length = flat_length(ty).unwrap_or(0);
                let mut leaf: &Type = element;
                while let Type::Array(inner, _) = leaf {
                    leaf = inner;
                }
                let zero = self.zero(leaf)?;
                format!("{}[{length}]({})", glsl_base(ty), vec![zero; length].join(", "))
            }
            Type::Named(name) => {
                self.use_struct(name)?;
                let program = self.program;
                let (_, fields) = program.structs.iter().find(|(known, _)| known == name).ok_or("no struct")?;
                let mut parts = Vec::new();
                for field in fields {
                    let ty = self.resolved(field)?;
                    parts.push(self.zero(&ty)?);
                }
                format!("T_{name}({})", parts.join(", "))
            }
            other => return Err(format!("no zero for {other:?}")),
        })
    }

    /// Scalars of a nested initializer, flattened.
    fn flatten(&mut self, items: &[Expression], output: &mut Vec<Code>) -> Result<(), String> {
        for item in items {
            match item {
                Expression::List(inner) => self.flatten(inner, output)?,
                other => output.push(self.expression(other)?),
            }
        }
        Ok(())
    }

    fn convert_init(&mut self, init: &Expression, ty: &Type) -> Result<Code, String> {
        let Expression::List(items) = init else {
            let value = self.expression(init)?;
            return self.convert(value, ty);
        };
        match ty {
            // A nested array is stored flat, so its initializer is one run of
            // leaves whatever its braces: `{{a, b}, {c, d}}` for `float2 g[2][2]`
            // is `vec2[4](a, b, c, d)`, matching the declaration `vec2 g[4]`.
            Type::Array(element, length) if matches!(**element, Type::Array(..)) => {
                let mut leaf: &Type = element;
                while let Type::Array(inner, _) = leaf {
                    leaf = inner;
                }
                let mut flat = Vec::new();
                self.flatten(items, &mut flat)?;
                let mut leaves = Vec::new();
                if flat.iter().all(|code| code.ty == *leaf) {
                    leaves.extend(flat.into_iter().map(|code| code.text));
                } else if flat.iter().all(|code| matches!(code.ty, Type::Scalar(_))) {
                    for chunk in flat.chunks(component_count(leaf).max(1)) {
                        let inner: Vec<_> = chunk.iter().map(|code| code.text.clone()).collect();
                        leaves.push(format!("{}({})", glsl_base(leaf), inner.join(", ")));
                    }
                } else {
                    return Err("a nested array initializer mixing shapes".to_owned());
                }
                let per_item = flat_length(element).unwrap_or(1).max(1);
                let outer = length.unwrap_or(leaves.len().div_ceil(per_item));
                Ok(Code::new(
                    format!("{}[{}]({})", glsl_base(leaf), leaves.len(), leaves.join(", ")),
                    Type::Array(element.clone(), Some(outer)),
                ))
            }
            Type::Array(element, length) => {
                let length = length.unwrap_or(items.len());
                let mut parts = Vec::with_capacity(length);
                if items.len() == length {
                    for item in items {
                        parts.push(self.convert_init(item, element)?.text);
                    }
                } else {
                    let mut flat = Vec::new();
                    self.flatten(items, &mut flat)?;
                    // `float w[16] = { a, b, c, d }` of four `float4`.
                    if matches!(**element, Type::Scalar(_) | Type::Vector(..)) {
                        let mut scalars = Vec::with_capacity(length);
                        for code in flat {
                            self.split_into_scalars(code, &mut scalars)?;
                        }
                        flat = scalars;
                    }
                    let each = component_count(element).max(1);
                    for chunk in flat.chunks(each) {
                        let inner: Vec<_> = chunk.iter().map(|code| code.text.clone()).collect();
                        parts.push(format!("{}({})", glsl_base(element), inner.join(", ")));
                    }
                }
                Ok(Code::new(
                    format!("{}[{}]({})", glsl_base(element), parts.len(), parts.join(", ")),
                    Type::Array(element.clone(), Some(parts.len())),
                ))
            }
            Type::Named(name) => {
                self.use_struct(name)?;
                let program = self.program;
                let (_, fields) = program.structs.iter().find(|(known, _)| known == name).ok_or("no struct")?;
                if items.len() != fields.len() {
                    // HLSL reads the list as one run of scalars across the
                    // members: `{0.5, 0.25, 1}` for `{ float2 uv; float w; }`
                    // is `uv = (0.5, 0.25)`, `w = 1`.
                    let mut flat = Vec::new();
                    self.flatten(items, &mut flat)?;
                    let mut scalars = Vec::with_capacity(flat.len());
                    for code in flat {
                        self.split_into_scalars(code, &mut scalars)?;
                    }
                    let mut scalars = scalars.into_iter();
                    let text = self.init_from_scalars(ty, &mut scalars)?;
                    if scalars.next().is_some() {
                        return Err(format!("too many values to initialize {name}"));
                    }
                    return Ok(Code::new(text, ty.clone()));
                }
                let mut parts = Vec::new();
                for (field, item) in fields.iter().zip(items) {
                    let ty = self.resolved(field)?;
                    parts.push(self.convert_init(item, &ty)?.text);
                }
                Ok(Code::new(format!("T_{name}({})", parts.join(", ")), ty.clone()))
            }
            Type::Vector(..) | Type::Matrix(..) => {
                let mut flat = Vec::new();
                self.flatten(items, &mut flat)?;
                let parts: Vec<_> = flat.iter().map(|code| code.text.clone()).collect();
                Ok(Code::new(format!("{}({})", glsl_base(ty), parts.join(", ")), ty.clone()))
            }
            Type::Scalar(_) => {
                let first = items.first().ok_or("an empty initializer")?;
                let value = self.expression(first)?;
                self.convert(value, ty)
            }
            other => Err(format!("cannot initialize {other:?} from a list")),
        }
    }

    /// `code`'s scalars, in order: itself, or a vector's components.
    fn split_into_scalars(&mut self, code: Code, output: &mut Vec<Code>) -> Result<(), String> {
        match &code.ty {
            Type::Scalar(_) => output.push(code),
            Type::Vector(scalar, size) => {
                for axis in 0..*size {
                    output.push(Code::new(format!("({}).{}", code.text, swizzle(axis..axis + 1)?), Type::Scalar(*scalar)));
                }
            }
            other => return Err(format!("a {other:?} in a flattened initializer")),
        }
        Ok(())
    }

    /// The next of `scalars`, as a `scalar`.
    fn next_scalar(&mut self, scalar: Scalar, scalars: &mut impl Iterator<Item = Code>) -> Result<String, String> {
        let value = scalars.next().ok_or("too few values in an initializer")?;
        Ok(self.convert(value, &Type::Scalar(scalar))?.text)
    }

    /// The GLSL value of `ty` built from the next scalars of `scalars`, as
    /// HLSL fills a flattened initializer list member by member.
    /// `value`'s scalars in HLSL's flattened order, each as its own `Code`
    /// (for a cast between structs; matrices are refused, none occur).
    fn flattened_scalars(&mut self, value: &Code) -> Result<Vec<Code>, String> {
        let at = |text: String, ty: Type| Code::new(text, ty);
        match &value.ty {
            Type::Scalar(_) => Ok(vec![value.clone()]),
            Type::Vector(scalar, size) => {
                Ok((0..*size).map(|i| at(format!("{}.{}", value.text, ["x", "y", "z", "w"][i]), Type::Scalar(*scalar))).collect())
            }
            Type::Array(element, Some(length)) => {
                let mut out = Vec::new();
                for i in 0..*length {
                    out.extend(self.flattened_scalars(&at(format!("{}[{i}]", value.text), (**element).clone()))?);
                }
                Ok(out)
            }
            Type::Named(name) => {
                self.use_struct(name)?;
                let mut out = Vec::new();
                for field in self.struct_fields(name)? {
                    let ty = self.resolved(field)?;
                    out.extend(self.flattened_scalars(&at(format!("{}.{}", value.text, field.name), ty))?);
                }
                Ok(out)
            }
            other => Err(format!("cannot flatten {other:?} for a struct cast")),
        }
    }

    fn init_from_scalars(&mut self, ty: &Type, scalars: &mut impl Iterator<Item = Code>) -> Result<String, String> {
        match ty {
            Type::Scalar(scalar) => self.next_scalar(*scalar, scalars),
            Type::Vector(scalar, _) | Type::Matrix(scalar, ..) => {
                let mut parts = Vec::with_capacity(component_count(ty));
                for _ in 0..component_count(ty) {
                    parts.push(self.next_scalar(*scalar, scalars)?);
                }
                Ok(format!("{}({})", glsl_base(ty), parts.join(", ")))
            }
            Type::Named(name) => {
                self.use_struct(name)?;
                let fields = self.struct_fields(name)?;
                let mut parts = Vec::with_capacity(fields.len());
                for field in fields {
                    let field_type = self.resolved(field)?;
                    parts.push(self.init_from_scalars(&field_type, scalars)?);
                }
                Ok(format!("T_{name}({})", parts.join(", ")))
            }
            Type::Array(element, Some(length)) if !matches!(**element, Type::Array(..)) => {
                let mut parts = Vec::with_capacity(*length);
                for _ in 0..*length {
                    parts.push(self.init_from_scalars(element, scalars)?);
                }
                Ok(format!("{}[{length}]({})", glsl_base(element), parts.join(", ")))
            }
            other => Err(format!("cannot fill {other:?} from a flattened initializer")),
        }
    }

    fn convert(&mut self, value: Code, to: &Type) -> Result<Code, String> {
        if value.ty == *to {
            return Ok(value);
        }
        let done = |text: String| Ok(Code::new(text, to.clone()));
        match (&value.ty, to) {
            (Type::Scalar(from), Type::Scalar(scalar)) => match (from, scalar) {
                // A leading zero makes an integer literal octal, which a
                // float literal would read as decimal.
                (Scalar::Int, Scalar::Float) => done(if value.text.parse::<i64>().is_ok()
                    && !(value.text.len() > 1 && value.text.starts_with('0'))
                {
                    float_text(&value.text)
                } else {
                    format!("float({})", value.text)
                }),
                _ => done(format!("{}({})", scalar_name(*scalar), value.text)),
            },
            (Type::Scalar(_), Type::Vector(scalar, _)) => {
                let single = self.convert(value, &Type::Scalar(*scalar))?;
                done(format!("{}({})", glsl_base(to), single.text))
            }
            (Type::Scalar(_), Type::Matrix(scalar, rows, columns)) => {
                let single = self.convert(value, &Type::Scalar(*scalar))?;
                let parts = vec![single.text; rows * columns];
                done(format!("{}({})", glsl_base(to), parts.join(", ")))
            }
            (Type::Vector(from, _), Type::Scalar(scalar)) => {
                let first = format!("{}.x", value.text);
                self.convert(Code::new(first, Type::Scalar(*from)), &Type::Scalar(*scalar))
            }
            (Type::Vector(from, size), Type::Vector(scalar, wanted)) => {
                let shape = if wanted < size {
                    format!("{}.{}", value.text, swizzle(0..*wanted)?)
                } else if wanted == size {
                    value.text.clone()
                } else {
                    let extra = vec!["0"; wanted - size].join(", ");
                    return done(format!("{}({}, {extra})", glsl_base(to), value.text));
                };
                if from == scalar {
                    return done(shape);
                }
                done(format!("{}({shape})", glsl_base(to)))
            }
            (Type::Matrix(..), Type::Matrix(..)) => done(format!("{}({})", glsl_base(to), value.text)),
            (Type::Matrix(scalar, 1, columns), Type::Vector(..)) => {
                // The row has the matrix's own width and scalar, so a
                // narrower row still widens to the wanted vector.
                let row = Code::new(format!("{}[0]", value.text), Type::Vector(*scalar, *columns));
                self.convert(row, to)
            }
            // HLSL's `(S)x` fills every member with x; only zero is
            // spelled here, so any other value is refused, not zeroed.
            (Type::Scalar(_), Type::Named(_) | Type::Array(..)) => {
                let literal = value.text.trim_end_matches(['u', 'U', 'f', 'F', 'h', 'H', 'l', 'L']);
                if literal.parse::<f64>().ok() != Some(0.0) {
                    return Err(format!("filling {to:?} with {} is not supported", value.text));
                }
                let zero = self.zero(to)?;
                done(zero)
            }
            (Type::Array(from, Some(_)), Type::Array(element, None)) if from == element => {
                Ok(Code::new(value.text, value.ty))
            }
            (Type::Named(from), Type::Texture(kind)) if pair_kind(from) == Some(*kind) => {
                done(value.text)
            }
            (Type::Texture(kind), Type::Named(name)) if pair_kind(name) == Some(*kind) => {
                done(value.text)
            }
            // HLSL's `(S)t` between structs: t's scalars in order fill S
            // member by member (Reach's `(s_atmosphere_constants)k_vs_LUT_constants`).
            // What t has beyond S is left out (Halo 4's
            // `(s_skinned_vertex)vertex` of a blendshaped vertex). Neither
            // side may be a texture-sampler pair.
            (Type::Named(from), Type::Named(target)) if pair_kind(from).is_none() && pair_kind(target).is_none() => {
                let mut scalars = self.flattened_scalars(&value)?.into_iter();
                let text = self.init_from_scalars(to, &mut scalars)?;
                done(text)
            }
            (from, _) => Err(format!("cannot convert {from:?} to {to:?}: {}", value.text)),
        }
    }

    /// How far a value is from a parameter's type; lower binds first.
    fn conversion_cost(&self, from: &Type, to: &Type) -> Option<u32> {
        if from == to {
            return Some(0);
        }
        match (from, to) {
            (Type::Array(a, _), Type::Array(b, None)) if a == b => Some(0),
            (Type::Array(a, x), Type::Array(b, y)) if a == b && x == y => Some(0),
            (Type::Named(name), Type::Texture(kind)) | (Type::Texture(kind), Type::Named(name)) => {
                (pair_kind(name) == Some(*kind)).then_some(1)
            }
            (Type::Named(a), Type::Named(b)) => {
                (pair_kind(a).is_some() && pair_kind(a) == pair_kind(b)).then_some(1)
            }
            (Type::Scalar(a), Type::Scalar(b)) => Some(if a == b { 0 } else { 1 }),
            (Type::Vector(a, x), Type::Vector(b, y)) if x == y => Some(if a == b { 0 } else { 1 }),
            (Type::Vector(_, x), Type::Vector(_, y)) if y < x => Some(3),
            (Type::Vector(..), Type::Scalar(_)) => Some(4),
            (Type::Scalar(_), Type::Vector(..)) => Some(2),
            (Type::Scalar(_), Type::Matrix(..)) => Some(5),
            (Type::Matrix(_, a, b), Type::Matrix(_, x, y)) if x <= a && y <= b => Some(2),
            _ => None,
        }
    }

    /// The overload arguments of these types call, by the lowest total cost.
    fn overload(&mut self, name: &str, arguments: &[Type]) -> Result<Option<usize>, String> {
        let mut best: Option<(u32, usize)> = None;
        let mut named = false;
        for (index, function) in self.program.functions.iter().enumerate() {
            if &*function.name != name {
                continue;
            }
            named = true;
            let required =
                function.parameters.iter().filter(|parameter| parameter.variable.init.is_none()).count();
            if arguments.len() < required || arguments.len() > function.parameters.len() {
                continue;
            }
            let mut total = 0;
            let mut fits = true;
            for (argument, parameter) in arguments.iter().zip(&function.parameters) {
                let ty = self.resolved(&parameter.variable)?;
                match self.conversion_cost(argument, &ty) {
                    Some(cost) => total += cost,
                    None => fits = false,
                }
            }
            if fits && best.is_none_or(|(cost, _)| total < cost) {
                best = Some((total, index));
            }
        }
        if named && best.is_none() {
            return Err(format!("no overload of {name} takes {arguments:?}"));
        }
        Ok(best.map(|(_, index)| index))
    }

    /// The name of the function `index`, written if it was not yet. One that is
    /// `given` something is written apart for it.
    fn function(&mut self, index: usize, given: Given) -> Result<String, String> {
        let version = (index, given);
        if let Some(name) = self.functions.get(&version) {
            return Ok(name.clone());
        }
        if !self.open.insert(index) {
            return Err("recursion".to_owned());
        }
        let program = self.program;
        let function: &Function = &program.functions[index];
        let given = &version.1;
        let turned: String = given.images.iter().map(|at| format!("_turned{at}")).collect();
        let versions = self.functions.keys().filter(|(known, _)| *known == index).count();
        let offset = if given.offsets.is_empty() { String::new() } else { format!("_offset{versions}") };
        let name = format!("f{index}_{}{turned}{offset}", function.name);
        let images = given.images.iter().map(|&at| format!("l_{}", function.parameters[at].variable.name)).collect();
        let saved_images = std::mem::replace(&mut self.images, images);
        // A function is written whole between another's statements.
        let saved_scopes = std::mem::take(&mut self.scopes);
        let saved_before = std::mem::take(&mut self.before);
        let saved_after = std::mem::take(&mut self.after);
        let saved_returns = std::mem::replace(&mut self.returns, function.returns.clone());
        let saved_dead = std::mem::replace(&mut self.dead, dead_locals(program, function));
        let saved_run_on = self.run_on.take();
        let saved_nested = std::mem::take(&mut self.nested);
        let written = self.function_text_of(function, &name, index, &version.1.offsets);
        self.images = saved_images;
        self.run_on = saved_run_on;
        self.nested = saved_nested;
        self.dead = saved_dead;
        self.scopes = saved_scopes;
        self.before = saved_before;
        self.after = saved_after;
        self.returns = saved_returns;
        self.open.remove(&index);
        let text = written.map_err(|error| format!("{}: {error}", function.name))?;
        self.function_text.push(text);
        self.functions.insert(version, name.clone());
        Ok(name)
    }

    /// `function` written as `name`. A texture parameter its body never reads
    /// is left out, as fxc strips a resource nothing samples (the shipped
    /// Halo 3 pixel shaders bind at most 14 samplers): Halo 3's terrain passes
    /// every material's `detail_bump` to `calc_bumpmap`, which reads it only
    /// while fewer than four materials are active (`terrain_new_fx`,
    /// `DETAIL_BUMP_ENABLED`).
    fn function_text_of(&mut self, function: &Function, name: &str, index: usize, offsets: &[(usize, String)]) -> Result<String, String> {
        self.use_type(&function.returns)?;
        let mut scope = HashMap::new();
        // Each parameter's declaration, and for a texture its name.
        let mut parameters: Vec<(String, Option<String>)> = Vec::new();
        let mut positions = Vec::new();
        for (at, parameter) in function.parameters.iter().enumerate() {
            let ty = self.resolved(&parameter.variable)?;
            self.use_type(&ty)?;
            if let Some((_, offset)) = offsets.iter().find(|(known, _)| *known == at) {
                scope.insert(parameter.variable.name.clone(), Code::new(offset.clone(), ty));
                positions.push(None);
                continue;
            }
            if ty == Type::Sampler {
                scope.insert(parameter.variable.name.clone(), Code::new("", Type::Sampler));
                positions.push(None);
                continue;
            }
            let glsl = format!("l_{}", parameter.variable.name);
            // A texture travels as two values, and a storage buffer cannot be
            // a parameter at all.
            if let Type::Structured(_) | Type::Texture(TextureKind::Bytes) = &ty {
                return Err(format!("the buffer parameter {} has no wgpu form", parameter.variable.name));
            }
            if let Ok(kind) = texture_kind(&ty) {
                let sampler = format!("{glsl}_s");
                positions.push(Some(parameters.len()));
                let mut declared = format!("in {} {glsl}, in sampler {sampler}", texture_type(kind));
                if self.lod_bias {
                    let bias = format!("{glsl}_lb");
                    let _ = write!(declared, ", in float {bias}");
                    self.wgpu.biases_of.insert(glsl.clone(), bias);
                }
                parameters.push((declared, Some(glsl.clone())));
                self.wgpu.samplers_of.insert(glsl.clone(), sampler);
                scope.insert(parameter.variable.name.clone(), Code::new(glsl, ty));
                continue;
            }
            let direction = match parameter.direction {
                Direction::In => "in",
                Direction::Out => "out",
                Direction::InOut => "inout",
            };
            positions.push(Some(parameters.len()));
            parameters.push((format!("{direction} {}", declaration(&ty, &glsl)), None));
            scope.insert(parameter.variable.name.clone(), Code::new(glsl, ty));
        }
        self.scopes.push(scope);
        let mut body = String::new();
        self.begin_running_on(function, &mut body)?;
        self.statements(&function.body, &mut body)?;
        let ended = function.body.iter().any(terminates);
        if self.run_on.is_some() && !ended {
            self.end_running_on(None, &mut body);
            if function.returns != Type::Void {
                body.push_str("return hlsl_value;\n");
            }
        // naga refuses a function that can reach its end without a value.
        } else if function.returns != Type::Void && !ended {
            let returns = function.returns.clone();
            match self.zero(&returns) {
                Ok(zero) => { let _ = writeln!(body, "return {zero};"); }
                Err(_) => { let _ = writeln!(body, "{}; return hlsl_ret;", declaration(&returns, "hlsl_ret")); }
            }
        }
        self.scopes.pop();
        let kept: Vec<bool> = parameters
            .iter()
            .map(|(_, texture)| texture.as_ref().is_none_or(|texture| self.wgpu.sampled.contains(texture)))
            .collect();
        let declared: Vec<&str> =
            parameters.iter().zip(&kept).filter(|(_, kept)| **kept).map(|((text, _), _)| text.as_str()).collect();
        let by_parameter = positions.iter().map(|position| position.is_none_or(|at| kept[at])).collect();
        self.wgpu.kept.insert(index, by_parameter);
        // An array's length stands with its type, not after the name.
        let returns = format!("{}{}", glsl_base(&function.returns), array_suffix(&function.returns));
        Ok(format!("{returns} {name}({}) {{\n{body}}}\n", declared.join(", ")))
    }

    /// Opens a function whose lanes all have to run to its end
    /// ([`EarlyReturns`]): whether this one has returned, with what value, and
    /// what it had written to where a caller sees it.
    fn begin_running_on(&mut self, function: &Function, text: &mut String) -> Result<(), String> {
        if self.stage != Stage::Pixel {
            return Ok(());
        }
        let program = self.program;
        let assigned = self.assigned.get_or_insert_with(|| assigned_names(program));
        match early_returns(program, function, assigned) {
            EarlyReturns::Harmless => return Ok(()),
            EarlyReturns::Kept(why) => {
                let _ = writeln!(text, "{KEPT_RETURN}{}: {why}", function.name);
                return Ok(());
            }
            EarlyReturns::RunOn => {}
        }
        text.push_str("bool hlsl_returned = false;\n");
        if function.returns != Type::Void {
            let _ = writeln!(text, "{};", declaration(&function.returns, "hlsl_value"));
        }
        let mut places = Vec::new();
        for parameter in function.parameters.iter().filter(|parameter| parameter.direction != Direction::In) {
            places.push(Code::new(format!("l_{}", parameter.variable.name), self.resolved(&parameter.variable)?));
        }
        for global in statics_written(program, function) {
            places.push(self.global(global)?);
        }
        let mut kept = Vec::with_capacity(places.len());
        for (at, place) in places.into_iter().enumerate() {
            let copy = format!("hlsl_kept{at}");
            let _ = writeln!(text, "{};", declaration(&place.ty, &copy));
            kept.push((place.text, copy));
        }
        self.run_on = Some(kept);
        Ok(())
    }

    /// The end of such a function: a lane that returned before takes back what
    /// it had then, and `value` is what it returned.
    fn end_running_on(&self, value: Option<&str>, text: &mut String) {
        let kept = self.run_on.as_deref().unwrap_or_default();
        if value.is_none() && kept.is_empty() {
            return;
        }
        text.push_str("if (hlsl_returned) {\n");
        if let Some(value) = value {
            let _ = writeln!(text, "{value} = hlsl_value;");
        }
        for (place, copy) in kept {
            let _ = writeln!(text, "{place} = {copy};");
        }
        text.push_str("}\n");
    }

    /// A `return` of such a function.
    fn return_running_on(&mut self, value: Option<&Expression>, text: &mut String) -> Result<(), String> {
        let value = match value {
            Some(value) => {
                let returns = self.returns.clone();
                let value = self.convert_init(value, &returns)?;
                let name = self.temporary();
                self.flushed(&format!("{} = {};\n", declaration(&returns, &name), value.text), text);
                Some(name)
            }
            None => None,
        };
        if self.nested == 0 {
            self.end_running_on(value.as_deref(), text);
            let _ = match value {
                Some(value) => writeln!(text, "return {value};"),
                None => writeln!(text, "return;"),
            };
            return Ok(());
        }
        text.push_str("if (!hlsl_returned) {\n");
        if let Some(value) = value {
            let _ = writeln!(text, "hlsl_value = {value};");
        }
        for (place, copy) in self.run_on.iter().flatten() {
            let _ = writeln!(text, "{copy} = {place};");
        }
        text.push_str("hlsl_returned = true;\n}\n");
        Ok(())
    }

    fn statements(&mut self, statements: &[Statement], text: &mut String) -> Result<(), String> {
        for (at, statement) in statements.iter().enumerate() {
            match statement {
                Statement::For(Some(init), condition, step, body) if outlives_its_loop(init, &statements[at + 1..]) => {
                    self.statement(init, text)?;
                    self.loop_after_its_init(condition.as_ref(), step.as_ref(), body, text)?;
                }
                _ => self.statement(statement, text)?,
            }
            // naga's GLSL front end culls what follows a `return`, `discard`,
            // `break` or `continue` in a block (and a block ending one), but
            // the expressions it built for that code stay behind, unvisited,
            // and its validator refuses them. fxc drops unreachable code, so
            // writing stops here too: Halo 4's `srf_ward` defines
            // `DISABLE_SHARPEN_FALLOFF`, which puts a `return` before
            // `LinearSHClampedCosineConvolution`'s `if` (`lighting/sh.fxh`).
            if terminates(statement) {
                break;
            }
        }
        Ok(())
    }

    fn flushed(&mut self, line: &str, text: &mut String) {
        for hoisted in std::mem::take(&mut self.before) {
            text.push_str(&hoisted);
        }
        text.push_str(line);
        for hoisted in std::mem::take(&mut self.after) {
            text.push_str(&hoisted);
        }
    }

    fn scoped_statement(&mut self, statement: &Statement, text: &mut String) -> Result<(), String> {
        self.scopes.push(HashMap::new());
        text.push_str("{\n");
        let result = match statement {
            Statement::Block(statements) => self.statements(statements, text),
            other => self.statement(other, text),
        };
        text.push_str("}\n");
        self.scopes.pop();
        result
    }

    fn statement(&mut self, statement: &Statement, text: &mut String) -> Result<(), String> {
        match statement {
            Statement::Declare(variables) => {
                for variable in variables {
                    // fxc drops a local nothing reads, and with it what only
                    // its value sampled (blend.fx's `opacity_texture`, read
                    // when no `alpha_blend_source` branch uses it).
                    if self.dead.contains(&variable.name) {
                        continue;
                    }
                    let mut ty = self.resolved_local(variable)?;
                    self.use_type(&ty)?;
                    // A loop's counter that outlives it may meet its name here.
                    let is_taken = self.scopes.last().is_some_and(|scope| scope.contains_key(&variable.name));
                    let glsl = if is_taken { self.temporary() } else { format!("l_{}", variable.name) };
                    if let Type::Named(pair) = &ty
                        && pair_kind(pair).is_some()
                    {
                        let init = variable.init.as_ref().ok_or("a pair needs a value")?;
                        let init = match init {
                            Expression::List(items) => items.get(1).ok_or("a pair has no texture")?,
                            other => other,
                        };
                        let value = self.expression(init)?;
                        self.declare(&variable.name, Code::new(value.text, ty));
                        continue;
                    }
                    let value = match &variable.init {
                        Some(init) => Some(self.convert_init(init, &ty)?),
                        None => None,
                    };
                    if let (Type::Array(_, None), Some(value)) = (&ty, &value) {
                        ty = value.ty.clone();
                    }
                    let line = match value {
                        Some(value) => format!("{} = {};\n", declaration(&ty, &glsl), value.text),
                        None => format!("{};\n", declaration(&ty, &glsl)),
                    };
                    self.flushed(&line, text);
                    let whole = match (&ty, &variable.init) {
                        (Type::Scalar(Scalar::Int | Scalar::Uint), Some(init)) => whole_constant(init, &|name| self.constant_named(name)).ok(),
                        _ => None,
                    };
                    self.declare(&variable.name, Code { whole, ..Code::new(glsl, ty) });
                }
            }
            Statement::Expression(expression) => {
                let value = self.expression(expression)?;
                if !value.text.is_empty() {
                    self.flushed(&format!("{};\n", value.text), text);
                }
            }
            Statement::Block(_) => self.scoped_statement(statement, text)?,
            Statement::If(condition, then, otherwise) => {
                // One side of an `if` on literals: fxc drops the other, and
                // with it the textures and uniforms it alone reads.
                if let Some(taken) = known_truth(condition) {
                    return match if taken { Some(then) } else { otherwise.as_ref() } {
                        Some(side) => self.scoped_statement(side, text),
                        None => Ok(()),
                    };
                }
                let condition = self.truth(condition)?;
                let condition = self.settled(condition, text);
                let _ = writeln!(text, "if ({condition})");
                self.nested += 1;
                self.scoped_statement(then, text)?;
                if let Some(otherwise) = otherwise {
                    text.push_str("else\n");
                    self.scoped_statement(otherwise, text)?;
                }
                self.nested -= 1;
            }
            Statement::For(init, condition, step, body) => {
                self.scopes.push(HashMap::new());
                text.push_str("{\n");
                if let Some(init) = init {
                    self.statement(init, text)?;
                }
                self.loop_after_its_init(condition.as_ref(), step.as_ref(), body, text)?;
                text.push_str("}\n");
                self.scopes.pop();
            }
            Statement::While(condition, body) => {
                let condition = self.truth(condition)?;
                if self.before.is_empty() && self.after.is_empty() {
                    let _ = writeln!(text, "while ({})", condition.text);
                    self.scoped_statement(body, text)?;
                } else {
                    // The test's hoists run on every pass, not once before
                    // the loop, and its write-back cannot become the body.
                    text.push_str("for (;;) {\n");
                    let condition = self.settled(condition, text);
                    let _ = writeln!(text, "if (!({condition})) break;");
                    self.scoped_statement(body, text)?;
                    text.push_str("}\n");
                }
            }
            Statement::DoWhile(body, condition) => {
                let mut body_text = String::new();
                self.scoped_statement(body, &mut body_text)?;
                let condition = self.truth(condition)?;
                if self.before.is_empty() && self.after.is_empty() {
                    text.push_str("do\n");
                    text.push_str(&body_text);
                    let _ = writeln!(text, "while ({});", condition.text);
                } else {
                    // Nothing may stand between a `do` body and its `while`.
                    // The test runs at the top of every pass after the first,
                    // which is also where `continue` lands.
                    let first = self.temporary();
                    let _ = writeln!(text, "for (bool {first} = true; ; {first} = false) {{");
                    let _ = writeln!(text, "if (!{first}) {{");
                    let condition = self.settled(condition, text);
                    let _ = writeln!(text, "if (!({condition})) break;");
                    text.push_str("}\n");
                    text.push_str(&body_text);
                    text.push_str("}\n");
                }
            }
            Statement::Switch(value, cases) => {
                let value = self.expression(value)?;
                let value = self.convert(value, &Type::Scalar(Scalar::Int))?;
                let value = self.settled(value, text);
                let _ = writeln!(text, "switch ({value}) {{");
                self.scopes.push(HashMap::new());
                for (label, statements) in cases {
                    match label {
                        Some(label) => {
                            let label = self.expression(label)?;
                            let _ = writeln!(text, "case {}:", label.text);
                        }
                        None => text.push_str("default:\n"),
                    }
                    self.statements(statements, text)?;
                }
                self.scopes.pop();
                text.push_str("}\n");
            }
            Statement::Return(value) if self.run_on.is_some() => self.return_running_on(value.as_ref(), text)?,
            Statement::Return(value) => {
                let line = match value {
                    Some(value) => {
                        let returns = self.returns.clone();
                        let value = self.convert_init(value, &returns)?;
                        // A hoisted write has to land before leaving.
                        if self.after.is_empty() {
                            format!("return {};\n", value.text)
                        } else {
                            let name = self.temporary();
                            let hold = format!("{} = {};\n", declaration(&returns, &name), value.text);
                            self.flushed(&hold, text);
                            format!("return {name};\n")
                        }
                    }
                    None => "return;\n".to_owned(),
                };
                self.flushed(&line, text);
            }
            Statement::Discard if self.run_on.is_some() => text.push_str("if (!hlsl_returned) discard;\n"),
            Statement::Discard => text.push_str("discard;\n"),
            Statement::Break => text.push_str("break;\n"),
            Statement::Continue => text.push_str("continue;\n"),
        }
        Ok(())
    }

    /// A `for` without what it declares.
    fn loop_after_its_init(&mut self, condition: Option<&Expression>, step: Option<&Expression>, body: &Statement, text: &mut String) -> Result<(), String> {
        let condition = match condition {
            Some(condition) => Some(self.truth(condition)?),
            None => None,
        };
        let condition_hoists = self.take_hoists();
        let step = match step {
            Some(step) => self.expression(step)?.text,
            None => String::new(),
        };
        let step_hoists = self.take_hoists();
        if condition_hoists.0.is_empty()
            && condition_hoists.1.is_empty()
            && step_hoists.0.is_empty()
            && step_hoists.1.is_empty()
        {
            // The test in parentheses: naga's GLSL front end reads a
            // test that opens with a type (`bool(l_n)`) as a
            // declaration and refuses it (Halo 4's
            // `forge_lightmap_postprocess`).
            let condition = condition.as_ref().map_or(String::new(), |condition| format!("({})", condition.text));
            let _ = writeln!(text, "for (; {condition}; {step})");
        } else {
            // A hoist in the header would run once, before the loop,
            // and a write-back after it would become the loop's body.
            // The step goes at the top, skipped on the first pass, so
            // `continue` still reaches it; the test follows it.
            let first = self.temporary();
            let _ = writeln!(text, "for (bool {first} = true; ; {first} = false) {{");
            if !step.is_empty() {
                let _ = writeln!(text, "if (!{first}) {{");
                (self.before, self.after) = step_hoists;
                self.flushed(&format!("{step};\n"), text);
                text.push_str("}\n");
            }
            if let Some(condition) = condition {
                (self.before, self.after) = condition_hoists;
                let condition = self.settled(condition, text);
                let _ = writeln!(text, "if (!({condition})) break;");
            }
            self.scoped_statement(body, text)?;
            text.push_str("}\n");
            return Ok(());
        }
        self.scoped_statement(body, text)
    }

    /// `value`, with every hoist it made written to `text` now: when there
    /// are any, the value is held in a temporary of its own type between its
    /// `before` and `after` hoists, and the temporary's name is returned.
    ///
    /// A control line (`if (...)`, `switch (...)`) cannot carry hoists:
    /// written after it, a write-back would be the `if`'s body and the real one
    /// run every time, or stand before the first `case`.
    fn settled(&mut self, value: Code, text: &mut String) -> String {
        if self.before.is_empty() && self.after.is_empty() {
            return value.text;
        }
        let name = self.temporary();
        self.flushed(&format!("{} = {};\n", declaration(&value.ty, &name), value.text), text);
        name
    }

    /// The hoists made so far, taken out to be written somewhere else.
    fn take_hoists(&mut self) -> (Vec<String>, Vec<String>) {
        (std::mem::take(&mut self.before), std::mem::take(&mut self.after))
    }

    fn declare(&mut self, name: &Arc<str>, code: Code) {
        self.scopes.last_mut().expect("statements run in a scope").insert(name.clone(), code);
    }

    fn truth(&mut self, expression: &Expression) -> Result<Code, String> {
        let value = self.expression(expression)?;
        self.truth_of(value)
    }

    fn truth_of(&mut self, value: Code) -> Result<Code, String> {
        match &value.ty {
            Type::Vector(scalar, size) if *scalar != Scalar::Bool => {
                let zero = self.zero(&value.ty)?;
                let text = format!("notEqual({}, {zero})", value.text);
                Ok(Code::new(text, Type::Vector(Scalar::Bool, *size)))
            }
            Type::Vector(..) => Ok(value),
            _ => self.convert(value, &Type::Scalar(Scalar::Bool)),
        }
    }

    /// Shapes HLSL's rules give two operands, and the numeric type they share.
    fn common(&mut self, left: &Code, right: &Code) -> Result<(Code, Code, Type), String> {
        let scalar = wider(
            scalar_of(&left.ty).ok_or_else(|| format!("{:?} is not numeric", left.ty))?,
            scalar_of(&right.ty).ok_or_else(|| format!("{:?} is not numeric", right.ty))?,
        );
        let shape = match (&left.ty, &right.ty) {
            (Type::Vector(_, a), Type::Vector(_, b)) => Type::Vector(scalar, *a.min(b)),
            (Type::Matrix(_, a, b), Type::Matrix(_, c, d)) => Type::Matrix(scalar, *a.min(c), *b.min(d)),
            (Type::Scalar(_), other) | (other, Type::Scalar(_)) => with_scalar(other, scalar),
            (Type::Matrix(..), other) | (other, Type::Matrix(..)) => with_scalar(other, scalar),
            _ => Type::Scalar(scalar),
        };
        let keep = |code: &Code, this: &mut Self, shape: &Type| -> Result<Code, String> {
            // GLSL takes a lone scalar beside a vector, so only its kind moves.
            if matches!(code.ty, Type::Scalar(_)) {
                this.convert(code.clone(), &Type::Scalar(scalar))
            } else {
                this.convert(code.clone(), shape)
            }
        };
        let left = keep(left, self, &shape)?;
        let right = keep(right, self, &shape)?;
        Ok((left, right, shape))
    }

    fn binary(&mut self, mark: &str, left: Code, right: Code) -> Result<Code, String> {
        if matches!(mark, "&&" | "||") {
            let (left, right) = (self.truth_of(left)?, self.truth_of(right)?);
            // Either side may be the vector; the scalar side splats, and two
            // vectors meet at the narrower width, as in arithmetic.
            let size = match (&left.ty, &right.ty) {
                (Type::Vector(_, a), Type::Vector(_, b)) => Some((*a).min(*b)),
                (Type::Vector(_, size), _) | (_, Type::Vector(_, size)) => Some(*size),
                _ => None,
            };
            if let Some(size) = size {
                let left = self.convert(left, &Type::Vector(Scalar::Bool, size))?;
                let right = self.convert(right, &Type::Vector(Scalar::Bool, size))?;
                let glsl = if mark == "&&" { "min" } else { "max" };
                let text = format!(
                    "bvec{size}({glsl}(ivec{size}({}), ivec{size}({})))",
                    left.text, right.text
                );
                return Ok(Code::new(text, Type::Vector(Scalar::Bool, size)));
            }
            return Ok(Code::new(
                format!("({} {mark} {})", left.text, right.text),
                Type::Scalar(Scalar::Bool),
            ));
        }
        let (mut left, mut right, shape) = self.common(&left, &right)?;
        if matches!(mark, "==" | "!=" | "<" | ">" | "<=" | ">=") {
            if let Type::Vector(_, size) = shape {
                left = self.convert(left, &shape)?;
                right = self.convert(right, &shape)?;
                let glsl = match mark {
                    "==" => "equal",
                    "!=" => "notEqual",
                    "<" => "lessThan",
                    ">" => "greaterThan",
                    "<=" => "lessThanEqual",
                    _ => "greaterThanEqual",
                };
                return Ok(Code::new(
                    format!("{glsl}({}, {})", left.text, right.text),
                    Type::Vector(Scalar::Bool, size),
                ));
            }
            return Ok(Code::new(
                format!("({} {mark} {})", left.text, right.text),
                Type::Scalar(Scalar::Bool),
            ));
        }
        if scalar_of(&shape) == Some(Scalar::Bool) {
            let ints = with_scalar(&shape, Scalar::Int);
            left = self.convert(left, &ints)?;
            right = self.convert(right, &ints)?;
            return self.binary(mark, left, right);
        }
        if mark == "%" && scalar_of(&shape) == Some(Scalar::Float) {
            left = self.convert(left, &shape)?;
            right = self.convert(right, &shape)?;
            return Ok(Code::new(format!("hlsl_fmod({}, {})", left.text, right.text), shape));
        }
        if matches!(shape, Type::Matrix(..)) && mark == "*" {
            left = self.convert(left, &shape)?;
            right = self.convert(right, &shape)?;
            return Ok(Code::new(format!("matrixCompMult({}, {})", left.text, right.text), shape));
        }
        Ok(Code::new(format!("({} {mark} {})", left.text, right.text), shape))
    }

    fn expression(&mut self, expression: &Expression) -> Result<Code, String> {
        match expression {
            Expression::Number(text) => Ok(number_code(text)),
            Expression::Name(name) => match &**name {
                "true" | "false" => Ok(Code::new(name.to_string(), Type::Scalar(Scalar::Bool))),
                _ => self.lookup(name),
            },
            Expression::Unary(mark, value) => {
                let value = self.expression(value)?;
                match &**mark {
                    "!" => {
                        let value = self.truth_of(value)?;
                        let text = match value.ty {
                            Type::Vector(..) => format!("not({})", value.text),
                            _ => format!("(!{})", value.text),
                        };
                        Ok(Code::new(text, value.ty))
                    }
                    _ => Ok(Code::new(format!("({mark}{})", value.text), value.ty)),
                }
            }
            Expression::Postfix(mark, value) => {
                let value = self.expression(value)?;
                Ok(Code::new(format!("({}{mark})", value.text), value.ty))
            }
            Expression::Binary(mark, left, right) => {
                let (left, right) = (self.expression(left)?, self.expression(right)?);
                self.binary(mark, left, right)
            }
            Expression::Assign(mark, target, value)
                if let (Expression::Construct(ty, parts), "=") = (&**target, &**mark) =>
            {
                self.assign_parts(ty, parts, value)
            }
            Expression::Assign(mark, target, value) => {
                // A compound assignment writes the target's text on both sides
                // of `=`, so a side effect in it would run twice.
                if &**mark != "=" && self.has_side_effect(target) {
                    return Err(format!("side effect in an assigned value ({mark})"));
                }
                if let Some(place) = self.stored_place(target)? {
                    return self.store(&place, mark, target, value);
                }
                let target = self.expression(target)?;
                refuse_row_write(&target)?;
                let mut value = self.convert_init(value, &target.ty)?;
                if &**mark != "=" {
                    let operation = mark.trim_end_matches('=');
                    value = self.binary(operation, target.clone(), value)?;
                    value = self.convert(value, &target.ty)?;
                }
                Ok(Code::new(format!("({} = {})", target.text, value.text), target.ty))
            }
            Expression::Ternary(condition, first, second) => {
                let condition = self.expression(condition)?;
                let condition = self.truth_of(condition)?;
                let (first, second) = (self.expression(first)?, self.expression(second)?);
                let (first, second, shape) = if is_numeric(&first.ty) && is_numeric(&second.ty) {
                    let (first, second, shape) = self.common(&first, &second)?;
                    (self.convert(first, &shape)?, self.convert(second, &shape)?, shape)
                } else {
                    let shape = first.ty.clone();
                    (first, second, shape)
                };
                if let Type::Vector(_, size) = condition.ty {
                    let wide = match &shape {
                        Type::Scalar(scalar) => Type::Vector(*scalar, size),
                        other => other.clone(),
                    };
                    let first = self.convert(first, &wide)?;
                    let second = self.convert(second, &wide)?;
                    // `mix` selects by a `bvec` only for floats before GLSL
                    // 4.50; other shapes pick each component themselves.
                    if scalar_of(&wide) != Some(Scalar::Float) {
                        let parts: Vec<String> = ["x", "y", "z", "w"][..size]
                            .iter()
                            .map(|c| format!("(({}).{c} ? ({}).{c} : ({}).{c})", condition.text, first.text, second.text))
                            .collect();
                        let text = format!("{}({})", glsl_base(&wide), parts.join(", "));
                        return Ok(Code::new(text, wide));
                    }
                    let text = format!("mix({}, {}, {})", second.text, first.text, condition.text);
                    return Ok(Code::new(text, wide));
                }
                Ok(Code::new(format!("({} ? {} : {})", condition.text, first.text, second.text), shape))
            }
            Expression::Comma(first, second) => {
                let (first, second) = (self.expression(first)?, self.expression(second)?);
                Ok(Code::new(format!("({}, {})", first.text, second.text), second.ty))
            }
            Expression::Cast(ty, value) => {
                self.use_type(ty)?;
                let value = self.expression(value)?;
                self.convert(value, ty)
            }
            Expression::Construct(ty, arguments) => self.construct(ty, arguments),
            Expression::Call(name, arguments) => self.call(name, arguments),
            Expression::Method(object, name, arguments) => {
                let object = self.expression(object)?;
                self.method(object, name, arguments)
            }
            Expression::Member(object, name) => {
                if let Some(part) = self.stored_read(expression)? {
                    return Ok(part);
                }
                let object = self.expression(object)?;
                self.member(object, name)
            }
            Expression::Index(object, index) => {
                if let Some(part) = self.stored_read(expression)? {
                    return Ok(part);
                }
                let object = self.expression(object)?;
                let index = self.index_into(&object.ty, index)?;
                self.index(&object, &index)
            }
            Expression::List(_) => Err("a list outside an initializer".to_owned()),
        }
    }

    /// `index` as a whole number for a value of type `object`.
    fn index_into(&mut self, object: &Type, index: &Expression) -> Result<Code, String> {
        let known = self.known.get(&std::ptr::from_ref(index)).copied();
        match (known, object) {
            // Out of the array it stays what Direct3D makes of it.
            (Some(known), Type::Array(_, Some(length))) if known < *length => Ok(Code::new(known.to_string(), Type::Scalar(Scalar::Int))),
            _ => {
                let index = self.expression(index)?;
                self.convert(index, &Type::Scalar(Scalar::Int))
            }
        }
    }

    fn construct(&mut self, ty: &Type, arguments: &[Expression]) -> Result<Code, String> {
        let mut parts = Vec::with_capacity(arguments.len());
        for argument in arguments {
            parts.push(self.expression(argument)?);
        }
        if let [only] = parts.as_slice()
            && matches!(only.ty, Type::Scalar(_))
            && !matches!(ty, Type::Matrix(..))
        {
            return self.convert(only.clone(), ty);
        }
        // GLSL rejects a mix only in matrices, and a bool among floats.
        let kind = scalar_of(ty).ok_or("a constructor of a non-numeric")?;
        let mut texts = Vec::with_capacity(parts.len());
        for part in parts {
            let wanted = with_scalar(&part.ty, kind);
            texts.push(self.convert(part, &wanted)?.text);
        }
        Ok(Code::new(format!("{}({})", glsl_base(ty), texts.join(", ")), ty.clone()))
    }

    fn member(&mut self, object: Code, name: &str) -> Result<Code, String> {
        if let Type::Named(pair) = &object.ty
            && let Some(kind) = pair_kind(pair)
        {
            return match name {
                "t" => Ok(Code::new(object.text, Type::Texture(kind))),
                "s" => Ok(Code::new("", Type::Sampler)),
                _ => Ok(Code::new("false", Type::Scalar(Scalar::Bool))),
            };
        }
        if let Type::Named(structure) = &object.ty {
            let structure = structure.clone();
            let field = self
                .struct_fields(&structure)?
                .iter()
                .find(|field| &*field.name == name)
                .ok_or_else(|| format!("{structure} has no {name}"))?;
            let ty = self.resolved(field)?;
            return Ok(Code::new(format!("{}.{}", object.text, field_name(name)), ty));
        }
        if let Type::Matrix(scalar, ..) = object.ty
            && let Some(rest) = name.strip_prefix('_')
        {
            let digits: Vec<usize> = rest
                .trim_start_matches('m')
                .bytes()
                .filter(u8::is_ascii_digit)
                .map(|digit| (digit - b'0') as usize)
                .collect();
            let base = usize::from(!rest.starts_with('m'));
            // Pairs of digits, one-based for `_11` and zero-based for `_m00`;
            // a lone digit or a `_00` is malformed source, not a panic.
            if digits.is_empty() || !digits.len().is_multiple_of(2) || digits.len() > 8 {
                return Err(format!("matrix swizzle .{name}"));
            }
            let parts = digits
                .as_chunks::<2>().0.iter()
                .map(|pair| {
                    let row = pair[0].checked_sub(base);
                    let column = pair[1].checked_sub(base);
                    match (row, column) {
                        (Some(row), Some(column)) => Ok(format!("{}[{row}][{column}]", object.text)),
                        _ => Err(format!("matrix swizzle .{name}")),
                    }
                })
                .collect::<Result<Vec<_>, String>>()?;
            return Ok(match parts.len() {
                1 => Code::new(parts[0].clone(), Type::Scalar(scalar)),
                size => Code::new(format!("{}({})", vector_name(scalar, size), parts.join(", ")), Type::Vector(scalar, size)),
            });
        }
        let scalar = scalar_of(&object.ty).ok_or_else(|| format!("{:?} has no .{name}", object.ty))?;
        let size = name.len();
        if !(1..=4).contains(&size) || !name.bytes().all(|byte| b"xyzwrgba".contains(&byte)) {
            return Err(format!("bad swizzle .{name}"));
        }
        if matches!(object.ty, Type::Scalar(_)) {
            let ty = if size == 1 { Type::Scalar(scalar) } else { Type::Vector(scalar, size) };
            return self.convert(object, &ty);
        }
        let ty = if size == 1 { Type::Scalar(scalar) } else { Type::Vector(scalar, size) };
        Ok(Code::new(format!("{}.{name}", object.text), ty))
    }

    fn index(&mut self, object: &Code, index: &Code) -> Result<Code, String> {
        if let Some((base, offset)) = &object.flat {
            let Type::Array(element, _) = &object.ty else {
                return Err("flat value is not an array".to_owned());
            };
            // One step of a nested array advances by everything an item holds.
            let at = match flat_length(element) {
                Some(stride) => format!("{offset} + ({}) * {stride}", index.text),
                None => format!("{offset} + {}", index.text),
            };
            return Ok(flat_item(base, at, element));
        }
        match &object.ty {
            Type::Array(element, _) => {
                if let Some(stride) = flat_length(element) {
                    let offset = format!("({}) * {stride}", index.text);
                    return Ok(flat_item(&object.text, offset, element));
                }
                Ok(Code::new(format!("{}[{}]", object.text, index.text), (**element).clone()))
            }
            Type::Vector(scalar, _) => {
                Ok(Code::new(format!("{}[{}]", object.text, index.text), Type::Scalar(*scalar)))
            }
            Type::Matrix(scalar, _, columns) => {
                Ok(Code::new(format!("{}[{}]", object.text, index.text), Type::Vector(*scalar, *columns)))
            }
            Type::Structured(element) => {
                let loader = self.storage_loader(element, &object.text, false)?;
                Ok(Code::new(format!("{loader}({})", index.text), (**element).clone()))
            }
            other => Err(format!("cannot index {other:?}")),
        }
    }

    /// Whether evaluating `expression` changes something: an increment or
    /// decrement, an assignment, or a call to one of the program's own
    /// functions (intrinsics have no side effects). Such an expression cannot
    /// be written twice where HLSL evaluates it once.
    fn has_side_effect(&self, expression: &Expression) -> bool {
        match expression {
            Expression::Number(_) | Expression::Name(_) => false,
            Expression::Unary(mark, inner) => matches!(&**mark, "++" | "--") || self.has_side_effect(inner),
            Expression::Postfix(..) | Expression::Assign(..) => true,
            Expression::Call(name, arguments) => {
                self.program.functions.iter().any(|function| *function.name == **name)
                    || arguments.iter().any(|argument| self.has_side_effect(argument))
            }
            Expression::Binary(_, left, right) | Expression::Comma(left, right) | Expression::Index(left, right) => {
                self.has_side_effect(left) || self.has_side_effect(right)
            }
            Expression::Ternary(condition, first, second) => {
                self.has_side_effect(condition) || self.has_side_effect(first) || self.has_side_effect(second)
            }
            Expression::Cast(_, inner) | Expression::Member(inner, _) => self.has_side_effect(inner),
            Expression::Construct(_, parts) | Expression::List(parts) => {
                parts.iter().any(|part| self.has_side_effect(part))
            }
            Expression::Method(object, _, arguments) => {
                self.has_side_effect(object) || arguments.iter().any(|argument| self.has_side_effect(argument))
            }
        }
    }

    fn call(&mut self, name: &str, arguments: &[Expression]) -> Result<Code, String> {
        if touches_memory(name) && !self.program.functions.iter().any(|function| *function.name == *name) {
            return self.memory_intrinsic(name, arguments);
        }
        let mut values = Vec::with_capacity(arguments.len());
        for argument in arguments {
            values.push(self.expression(argument)?);
        }
        let types: Vec<_> = values.iter().map(|value| value.ty.clone()).collect();
        let Some(index) = self.overload(name, &types)? else {
            if name == "pow"
                && let [_, power] = arguments
                && let Some(power) = self.whole_power(power)
            {
                let (texts, ty) = self.unified(values, Some(Scalar::Float))?;
                let text = if power == 1 { format!("({})", texts[0]) } else { format!("hlsl_pow{power}({})", texts[0]) };
                return Ok(Code::new(text, ty));
            }
            return self.intrinsic(name, values);
        };
        let program = self.program;
        let function = &program.functions[index];
        let given = self.given(function, &values)?;
        let symbol = self.function(index, given.clone())?;
        let mut passed = Vec::with_capacity(function.parameters.len());
        for (at, parameter) in function.parameters.iter().enumerate() {
            let ty = self.resolved(&parameter.variable)?;
            let Some(value) = values.get(at).cloned() else {
                let init = parameter.variable.init.as_ref().ok_or("missing argument")?;
                let value = self.convert_init(init, &ty)?;
                passed.push(value.text);
                continue;
            };
            if ty == Type::Sampler || given.offsets.iter().any(|(known, _)| *known == at) {
                continue;
            }
            if parameter.direction == Direction::In && texture_kind(&ty).is_ok() {
                // A texture the callee never reads is not passed (`function_text_of`).
                if !self.wgpu.kept.get(&index).and_then(|kept| kept.get(at)).copied().unwrap_or(true) {
                    continue;
                }
                let texture = self.convert(value, &ty)?.text;
                if self.is_loaded(&texture) {
                    return Err(format!("{texture} is read with four loads and cannot be passed to {name}"));
                }
                let sampler = self.sampler_of(&texture)?.to_owned();
                self.wgpu.sampled.insert(texture.clone());
                self.wgpu.through_sampler.insert(texture.clone());
                match self.lod_bias_of(&texture) {
                    Some(bias) => passed.push(format!("{texture}, {sampler}, {bias}")),
                    None => passed.push(format!("{texture}, {sampler}")),
                }
            } else if parameter.direction == Direction::In {
                passed.push(self.convert(value, &ty)?.text);
            } else if refuse_row_write(&value).is_err() {
                return Err("a whole row of a nested array passed as an out argument".to_owned());
            } else if value.ty == ty && is_plain_variable(&value.text) {
                passed.push(value.text);
            } else {
                // `out` through a different shape needs somewhere to land, and
                // the argument is then written twice: read into the temporary
                // and written back from it. HLSL evaluates it once.
                if arguments.get(at).is_some_and(|argument| self.has_side_effect(argument)) {
                    return Err(format!("side effect in an {} argument", if parameter.direction == Direction::InOut { "inout" } else { "out" }));
                }
                let temporary = self.temporary();
                let mut line = format!("{};\n", declaration(&ty, &temporary));
                if parameter.direction == Direction::InOut {
                    let held = self.convert(value.clone(), &ty)?;
                    let _ = writeln!(line, "{temporary} = {};", held.text);
                }
                self.before.push(line);
                let held = Code::new(temporary.clone(), ty.clone());
                match arguments.get(at) {
                    Some(Expression::Cast(_, inner)) if matches!(ty, Type::Named(_)) => self.write_through_cast(inner, &held)?,
                    _ => {
                        let back = self.convert(held, &value.ty)?;
                        self.after.push(format!("{} = {};\n", value.text, back.text));
                    }
                }
                passed.push(temporary);
            }
        }
        Ok(Code::new(format!("{symbol}({})", passed.join(", ")), function.returns.clone()))
    }

    /// What a call with `values` writes `function` apart for.
    fn given(&mut self, function: &Function, values: &[Code]) -> Result<Given, String> {
        let mut given = Given::default();
        let mut written = None;
        for (at, (value, parameter)) in values.iter().zip(&function.parameters).enumerate() {
            if texture_kind(&value.ty).is_ok() {
                if self.is_flipped_image(&value.text) {
                    given.images.push(at);
                }
                continue;
            }
            let ty = self.resolved(&parameter.variable)?;
            if parameter.direction == Direction::In && ty == Type::Vector(Scalar::Int, 2) {
                let offset = self.convert(value.clone(), &ty)?.text;
                let written = written.get_or_insert_with(|| names_written(self.program, &function.body));
                if is_constant_offset(&offset) && !written.contains(&parameter.variable.name) {
                    given.offsets.push((at, offset));
                }
            }
        }
        Ok(given)
    }

    /// What an `out` parameter gives back through a cast between structs: the
    /// scalars of `held` over the leading ones of `inner`, whose others stay.
    fn write_through_cast(&mut self, inner: &Expression, held: &Code) -> Result<(), String> {
        let target = self.expression(inner)?;
        let (from, to) = (self.flattened_scalars(held)?, self.flattened_scalars(&target)?);
        if from.len() > to.len() {
            return Err(format!("an out argument cast from {:?} to {:?}: the source has fewer scalars", target.ty, held.ty));
        }
        for (from, to) in from.into_iter().zip(to) {
            let value = self.convert(from, &to.ty)?;
            self.after.push(format!("{} = {};\n", to.text, value.text));
        }
        Ok(())
    }

    /// The exponent of a `pow` that Direct3D's compiler writes as
    /// multiplications ([`WHOLE_POWERS`]), which take a base below zero.
    fn whole_power(&mut self, exponent: &Expression) -> Option<usize> {
        match exponent {
            Expression::Number(text) => {
                let value: f64 = text.trim_end_matches(['f', 'F', 'h', 'H', 'l', 'L', 'u', 'U']).parse().ok()?;
                (1..=LAST_WHOLE_POWER).find(|&power| value == power as f64)
            }
            Expression::Cast(_, value) => self.whole_power(value),
            Expression::Construct(_, parts) => {
                let (first, rest) = parts.split_first()?;
                let power = self.whole_power(first)?;
                rest.iter().all(|part| self.whole_power(part) == Some(power)).then_some(power)
            }
            Expression::Name(name) if !self.scopes.iter().any(|scope| scope.contains_key(name)) => {
                let program = self.program;
                let global = program.globals.iter().rev().find(|global| global.name == *name && global.is_static)?;
                let init = global.init.as_ref().filter(|_| !self.is_assigned(name))?;
                self.whole_power(init)
            }
            _ => None,
        }
    }

    /// Every argument in the widest shape all share, as floats unless given.
    fn unified(&mut self, values: Vec<Code>, scalar: Option<Scalar>) -> Result<(Vec<String>, Type), String> {
        let mut size = None;
        let mut kind = scalar;
        for value in &values {
            if let Type::Vector(_, length) = value.ty {
                size = Some(size.map_or(length, |size: usize| size.min(length)));
            }
            let element = scalar_of(&value.ty).ok_or_else(|| format!("{:?} is not numeric", value.ty))?;
            if scalar.is_none() {
                kind = Some(kind.map_or(element, |kind| wider(kind, element)));
            }
        }
        let kind = kind.ok_or("an intrinsic takes arguments")?;
        let kind = if kind == Scalar::Bool { Scalar::Int } else { kind };
        let ty = match (size, values.iter().find(|value| matches!(value.ty, Type::Matrix(..)))) {
            (_, Some(matrix)) => with_scalar(&matrix.ty, kind),
            (Some(size), None) => Type::Vector(kind, size),
            (None, None) => Type::Scalar(kind),
        };
        let mut texts = Vec::with_capacity(values.len());
        for value in values {
            texts.push(self.convert(value, &ty)?.text);
        }
        Ok((texts, ty))
    }

    fn intrinsic(&mut self, name: &str, mut values: Vec<Code>) -> Result<Code, String> {
        // Every arm below reads its arguments by position; checked once here,
        // `saturate()` or `lerp(a, t)` in kit source is an error, not a panic.
        if let Some(wanted) = intrinsic_arity(name)
            && values.len() != wanted
        {
            return Err(format!("{name} takes {wanted} argument(s), given {}", values.len()));
        }
        let float = Some(Scalar::Float);
        let single = Type::Scalar(Scalar::Float);
        let bool_type = Type::Scalar(Scalar::Bool);
        let renamed = match name {
            "frac" => Some("fract"),
            "ddx" | "ddx_fine" | "ddx_coarse" => Some("dFdx"),
            "ddy" | "ddy_fine" | "ddy_coarse" if self.turned_dfdy => Some("-dFdy"),
            "ddy" | "ddy_fine" | "ddy_coarse" => Some("dFdy"),
            "abs" | "sign" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
            | "exp" | "exp2" | "log" | "log2" | "sqrt" | "floor" | "ceil" | "trunc" | "fwidth"
            | "radians" | "degrees" | "normalize" => Some(name),
            // HLSL rounds a half to the even neighbor; GLSL's `round` leaves
            // that direction to the driver, `roundEven` does not.
            "round" => Some("roundEven"),
            _ => None,
        };
        if let Some(glsl) = renamed {
            let keeps_kind = matches!(name, "abs" | "sign");
            let (texts, ty) = self.unified(values, if keeps_kind { None } else { float })?;
            let text = format!("{glsl}({})", texts[0]);
            return Ok(Code::new(if glsl.starts_with('-') { format!("({text})") } else { text }, ty));
        }
        match name {
            // The low half of each word, as a half float: `unpackHalf2x16`
            // takes one word at a time.
            "f16tof32" => {
                let (texts, ty) = self.unified(values, Some(Scalar::Uint))?;
                let ty = with_scalar(&ty, Scalar::Float);
                Ok(Code::new(format!("hlsl_f16tof32({})", texts[0]), ty))
            }
            // A half float in the low half of each word.
            "f32tof16" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("hlsl_f32tof16({})", texts[0]), with_scalar(&ty, Scalar::Uint)))
            }
            "saturate" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("clamp({}, 0.0, 1.0)", texts[0]), ty))
            }
            "lerp" => {
                // A vector weight widens scalar ends to its shape, as HLSL
                // promotes all three; a scalar weight stays scalar, which
                // GLSL's `mix` takes against vector ends.
                if matches!(values[2].ty, Type::Scalar(_)) {
                    let t = values.pop().ok_or("lerp takes three")?;
                    let (texts, ty) = self.unified(values, float)?;
                    let t = self.convert(t, &single)?;
                    return Ok(Code::new(format!("mix({}, {}, {})", texts[0], texts[1], t.text), ty));
                }
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("mix({}, {}, {})", texts[0], texts[1], texts[2]), ty))
            }
            // HLSL's `ldexp` takes a float exponent and returns x * 2^e;
            // GLSL's wants an integer one, so the product is spelled out.
            "ldexp" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("({} * exp2({}))", texts[0], texts[1]), ty))
            }
            "min" | "max" | "clamp" | "step" | "smoothstep" | "pow" | "atan2" | "fmod" | "reflect"
            | "distance" => {
                let integers = matches!(name, "min" | "max" | "clamp");
                let (texts, ty) = self.unified(values, if integers { None } else { float })?;
                let glsl = match name {
                    "atan2" if self.screen == ScreenCoordinates::FlippedAtan2Y && self.open.len() == 1
                        && ty == Type::Scalar(Scalar::Float) => "hlsl_dx11_screen_atan2",
                    "atan2" => "atan",
                    "fmod" => "hlsl_fmod",
                    other => other,
                };
                let ty = if name == "distance" { single } else { ty };
                Ok(Code::new(format!("{glsl}({})", texts.join(", ")), ty))
            }
            "dot" => {
                let (texts, ty) = self.unified(values, None)?;
                let result = Type::Scalar(scalar_of(&ty).unwrap_or(Scalar::Float));
                if matches!(ty, Type::Scalar(_)) {
                    return Ok(Code::new(format!("({} * {})", texts[0], texts[1]), result));
                }
                if result != single {
                    let wide = with_scalar(&ty, Scalar::Float);
                    let (a, b) = (
                        format!("{}({})", glsl_base(&wide), texts[0]),
                        format!("{}({})", glsl_base(&wide), texts[1]),
                    );
                    return Ok(Code::new(format!("dot({a}, {b})"), single));
                }
                Ok(Code::new(format!("dot({}, {})", texts[0], texts[1]), result))
            }
            "cross" => {
                let vector = Type::Vector(Scalar::Float, 3);
                let right = values.pop().ok_or("cross takes two")?;
                let left = values.pop().ok_or("cross takes two")?;
                let (left, right) = (self.convert(left, &vector)?, self.convert(right, &vector)?);
                Ok(Code::new(format!("cross({}, {})", left.text, right.text), vector))
            }
            "length" => {
                let (texts, ty) = self.unified(values, float)?;
                let text = match ty {
                    Type::Scalar(_) => format!("abs({})", texts[0]),
                    _ => format!("length({})", texts[0]),
                };
                Ok(Code::new(text, single))
            }
            "rcp" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("(1.0 / {})", texts[0]), ty))
            }
            "rsqrt" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("(1.0 / sqrt({}))", texts[0]), ty))
            }
            "log10" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("(log({}) / 2.302585093)", texts[0]), ty))
            }
            "mad" => {
                let (texts, ty) = self.unified(values, float)?;
                Ok(Code::new(format!("({} * {} + {})", texts[0], texts[1], texts[2]), ty))
            }
            "mul" => self.multiply(values),
            "transpose" => {
                let value = values.pop().ok_or("transpose takes one")?;
                let Type::Matrix(scalar, rows, columns) = value.ty else {
                    return Err("transpose of a non-matrix".to_owned());
                };
                Ok(Code::new(format!("transpose({})", value.text), Type::Matrix(scalar, columns, rows)))
            }
            "determinant" => {
                let value = values.pop().ok_or("determinant takes one")?;
                Ok(Code::new(format!("determinant({})", value.text), single))
            }
            "all" | "any" => {
                let value = values.pop().ok_or("all takes one")?;
                let value = self.truth_of(value)?;
                Ok(match value.ty {
                    Type::Vector(..) => Code::new(format!("{name}({})", value.text), bool_type),
                    _ => value,
                })
            }
            "isnan" | "isinf" => {
                let (texts, ty) = self.unified(values, float)?;
                let ty = with_scalar(&ty, Scalar::Bool);
                Ok(Code::new(format!("{name}({})", texts[0]), ty))
            }
            "clip" => {
                let (texts, ty) = self.unified(values, float)?;
                // A lane that has returned runs on, and is not discarded.
                if self.run_on.is_some() {
                    let zero = self.zero(&ty)?;
                    return Ok(Code::new(format!("hlsl_clip((hlsl_returned ? {zero} : {}))", texts[0]), Type::Void));
                }
                Ok(Code::new(format!("hlsl_clip({})", texts[0]), Type::Void))
            }
            "sincos" => {
                let [angle, sine, cosine]: [Code; 3] =
                    values.try_into().map_err(|_| "sincos takes three")?;
                let ty = sine.ty.clone();
                let angle = self.convert(angle, &ty)?;
                Ok(Code::new(
                    format!(
                        "(({} = sin({})), ({} = cos({})))",
                        sine.text, angle.text, cosine.text, angle.text
                    ),
                    Type::Void,
                ))
            }
            "modf" => {
                let [value, out]: [Code; 2] = values.try_into().map_err(|_| "takes two")?;
                let ty = value.ty.clone();
                // naga's GLSL front end has no `modf`: HLSL's integer part is
                // `trunc`, its fraction the rest (same sign as the value). The
                // value lands in a temporary, evaluated once.
                let temporary = self.temporary();
                self.before.push(format!("{} = {};\n", declaration(&ty, &temporary), value.text));
                // An `out int` takes the whole part converted to its type.
                let whole = self.convert(Code::new(format!("trunc({temporary})"), ty.clone()), &out.ty)?;
                let text = format!("(({} = {}), ({temporary} - trunc({temporary})))", out.text, whole.text);
                Ok(Code::new(text, ty))
            }
            "frexp" => {
                // GLSL's exponent is an `out` integer of the value's shape,
                // where HLSL's is a float: it lands in a temporary and is
                // written back converted, as `call` does for shape-changing
                // outs.
                // The argument is written once, after the call, so it is
                // still evaluated once.
                let [value, out]: [Code; 2] = values.try_into().map_err(|_| "frexp takes two")?;
                let ty = with_scalar(&value.ty, Scalar::Float);
                let value = self.convert(value, &ty)?;
                let exponent_type = with_scalar(&ty, Scalar::Int);
                let temporary = self.temporary();
                self.before.push(format!("{};\n", declaration(&exponent_type, &temporary)));
                let back = self.convert(Code::new(temporary.clone(), exponent_type), &out.ty)?;
                self.after.push(format!("{} = {};\n", out.text, back.text));
                Ok(Code::new(format!("frexp({}, {temporary})", value.text), ty))
            }
            "asfloat" => {
                let value = values.pop().ok_or("asfloat takes one")?;
                let ty = with_scalar(&value.ty, Scalar::Float);
                Ok(Code::new(
                    match scalar_of(&value.ty) {
                        Some(Scalar::Uint) => format!("uintBitsToFloat({})", value.text),
                        Some(Scalar::Int) => format!("intBitsToFloat({})", value.text),
                        _ => value.text,
                    },
                    ty,
                ))
            }
            "asuint" | "asint" => {
                let value = values.pop().ok_or("takes one")?;
                let unsigned = name == "asuint";
                let scalar = if unsigned { Scalar::Uint } else { Scalar::Int };
                let ty = with_scalar(&value.ty, scalar);
                // Only a float needs its bits reinterpreted; the other
                // integer kind keeps its bits through a plain constructor.
                match scalar_of(&value.ty) {
                    Some(from) if from == scalar => Ok(Code::new(value.text, ty)),
                    Some(Scalar::Int | Scalar::Uint) => {
                        Ok(Code::new(format!("{}({})", glsl_base(&ty), value.text), ty))
                    }
                    _ => {
                        let value = self.convert(value, &with_scalar(&ty, Scalar::Float))?;
                        let glsl = if unsigned { "floatBitsToUint" } else { "floatBitsToInt" };
                        Ok(Code::new(format!("{glsl}({})", value.text), ty))
                    }
                }
            }
            "tex2D" | "tex3D" | "texCUBE" => {
                let (texture, coordinate) = two(values)?;
                let kind = texture_kind(&texture.ty)?;
                if self.is_flipped_image(&texture.text) {
                    return Err(format!("{name} of a flipped image"));
                }
                let coordinate = self.coordinate(coordinate, kind)?;
                self.wgpu.sampled.insert(texture.text.clone());
                if self.is_loaded(&texture.text) && kind == TextureKind::Flat {
                    return Ok(Code::new(format!("hlsl_loaded({}, {})", texture.text, coordinate.text), vec4()));
                }
                let bias = self.sample_bias_of(&texture.text, kind);
                let texture = self.sampled(&texture.text, kind)?;
                Ok(Code::new(match bias {
                    Some(bias) => format!("texture({texture}, {}, {bias})", coordinate.text),
                    None => format!("texture({texture}, {})", coordinate.text),
                }, vec4()))
            }
            other => Err(format!("unknown function {other}")),
        }
    }

    fn multiply(&mut self, mut values: Vec<Code>) -> Result<Code, String> {
        let right = values.pop().ok_or("mul takes two")?;
        let left = values.pop().ok_or("mul takes two")?;
        match (&left.ty, &right.ty) {
            (Type::Scalar(_), _) | (_, Type::Scalar(_)) => self.binary("*", left, right),
            (Type::Matrix(scalar, rows, columns), Type::Vector(..)) => {
                let (scalar, rows, columns) = (*scalar, *rows, *columns);
                let right = self.convert(right, &Type::Vector(scalar, columns))?;
                let text = format!("({} * {})", right.text, left.text);
                Ok(Code::new(text, Type::Vector(scalar, rows)))
            }
            (Type::Vector(..), Type::Matrix(scalar, rows, columns)) => {
                let (scalar, rows, columns) = (*scalar, *rows, *columns);
                let left = self.convert(left, &Type::Vector(scalar, rows))?;
                let text = format!("({} * {})", right.text, left.text);
                Ok(Code::new(text, Type::Vector(scalar, columns)))
            }
            (Type::Matrix(scalar, rows, _), Type::Matrix(_, _, columns)) => {
                let ty = Type::Matrix(*scalar, *rows, *columns);
                Ok(Code::new(format!("({} * {})", right.text, left.text), ty))
            }
            (Type::Vector(..), Type::Vector(..)) => self.intrinsic("dot", vec![left, right]),
            (a, b) => Err(format!("mul of {a:?} and {b:?}")),
        }
    }

    /// The function that reads element `i` of a `StructuredBuffer` of
    /// `element`: its fields' words in order, packed as D3D packs a structured
    /// buffer (4-byte aligned, no padding to 16). `by_word`: it reads a part of
    /// an element, from word `w` of the buffer.
    ///
    /// A storage buffer cannot be a parameter, so the loader reads one buffer
    /// and is named for it.
    fn storage_loader(&mut self, element: &Type, buffer: &str, by_word: bool) -> Result<String, String> {
        let base = glsl_base(element);
        let name = if by_word { format!("hlsl_load_at_{base}_{buffer}") } else { format!("hlsl_load_{base}_{buffer}") };
        if self.loaders.contains(&name) {
            return Ok(name);
        }
        let mut body = String::new();
        let mut word = 0usize;
        self.load_fields(buffer, element, "r", &mut word, &mut body)?;
        let text = if by_word {
            format!("{base} {name}(int w) {{\n    {base} r;\n{body}    return r;\n}}\n")
        } else {
            format!("{base} {name}(int i) {{\n    {base} r;\n    int w = i * {word};\n{body}    return r;\n}}\n")
        };
        self.function_text.push(text);
        self.loaders.insert(name.clone());
        Ok(name)
    }

    fn load_fields(&mut self, buffer: &str, ty: &Type, place: &str, word: &mut usize, body: &mut String) -> Result<(), String> {
        let fetch = |at: usize| format!("{buffer}[w + {at}]");
        match ty {
            Type::Named(name) => {
                for field in self.struct_fields(name)? {
                    let field_ty = self.resolved(field)?;
                    let place = format!("{place}.{}", field_name(&field.name));
                    self.load_fields(buffer, &field_ty, &place, word, body)?;
                }
                Ok(())
            }
            Type::Scalar(scalar) | Type::Vector(scalar, _) => {
                let count = component_count(ty);
                let words: Vec<String> = (*word..*word + count).map(fetch).collect();
                *word += count;
                let raw = if count == 1 { words[0].clone() } else { format!("uvec{count}({})", words.join(", ")) };
                let value = match scalar {
                    Scalar::Float => format!("uintBitsToFloat({raw})"),
                    Scalar::Uint => raw,
                    Scalar::Int | Scalar::Bool => format!("{}({raw})", glsl_base(ty)),
                };
                let _ = writeln!(body, "    {place} = {value};");
                Ok(())
            }
            // Column after column, as fxc stores a matrix that names no order.
            // An HLSL row is a column here.
            Type::Matrix(Scalar::Float, rows, columns) => {
                for row in 0..*rows {
                    let words: Vec<String> = (0..*columns).map(|column| fetch(*word + column * rows + row)).collect();
                    let _ = writeln!(body, "    {place}[{row}] = uintBitsToFloat(uvec{columns}({}));", words.join(", "));
                }
                *word += rows * columns;
                Ok(())
            }
            Type::Array(item, Some(length)) if flat_length(item).is_none() => {
                for at in 0..*length {
                    self.load_fields(buffer, item, &format!("{place}[{at}]"), word, body)?;
                }
                Ok(())
            }
            other => Err(format!("a structured buffer of {other:?}")),
        }
    }

    /// Whether a value of type `ty` holds an array or a matrix.
    fn holds_rows(&self, ty: &Type) -> Result<bool, String> {
        let Type::Named(name) = ty else { return Ok(matches!(ty, Type::Array(..) | Type::Matrix(..))) };
        for field in self.struct_fields(name)? {
            if self.holds_rows(&self.resolved(field)?)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// `expression` read by itself, if it is a part of an element that holds
    /// arrays or matrices in a structured buffer. Reach's particles have all
    /// functions of a system in one element of 488 words, and read one of them
    /// at a time.
    fn stored_read(&mut self, expression: &Expression) -> Result<Option<Code>, String> {
        let mut steps = Vec::new();
        let mut inner = expression;
        let (name, element) = loop {
            match inner {
                Expression::Index(object, index) => {
                    if let Expression::Name(name) = &**object {
                        break (name, &**index);
                    }
                    steps.push(inner);
                    inner = object;
                }
                Expression::Member(object, _) => {
                    steps.push(inner);
                    inner = object;
                }
                _ => return Ok(None),
            }
        };
        if steps.is_empty() {
            return Ok(None);
        }
        let buffer = self.lookup(name)?;
        let Type::Structured(mut ty) = buffer.ty else { return Ok(None) };
        if !self.holds_rows(&ty)? {
            return Ok(None);
        }
        let element = self.index_into(&ty, element)?;
        let mut place = format!("({}) * {}", element.text, self.stored_words(&ty)?);
        let mut fixed = 0;
        while let Some(&step) = steps.last() {
            let part = match (step, &*ty) {
                (Expression::Member(_, name), Type::Named(structure)) => {
                    let mut part = None;
                    for field in self.struct_fields(structure)? {
                        let ty = self.resolved(field)?;
                        if field.name == *name {
                            part = Some(ty);
                            break;
                        }
                        fixed += self.stored_words(&ty)?;
                    }
                    part.ok_or_else(|| format!("{structure} has no {name}"))?
                }
                (Expression::Index(_, index), Type::Array(item, _)) => {
                    let index = self.index_into(&ty, index)?;
                    let _ = write!(place, " + ({}) * {}", index.text, self.stored_words(item)?);
                    (**item).clone()
                }
                _ => break,
            };
            *ty = part;
            steps.pop();
        }
        if matches!(*ty, Type::Array(..)) {
            return Err(format!("a whole array of the structured buffer {}", buffer.text));
        }
        let loader = self.storage_loader(&ty, &buffer.text, true)?;
        let mut value = Code::new(format!("{loader}({place} + {fixed})"), *ty);
        // What is left is a swizzle, or a row of a matrix.
        for step in steps.into_iter().rev() {
            value = match step {
                Expression::Member(_, name) => self.member(value, name)?,
                Expression::Index(_, index) => {
                    let index = self.index_into(&value.ty, index)?;
                    self.index(&value, &index)?
                }
                _ => value,
            };
        }
        Ok(Some(value))
    }

    /// Where `target` is, if it is an element of a structured buffer, or a
    /// field or some components of one.
    fn stored_place(&mut self, target: &Expression) -> Result<Option<Stored>, String> {
        let mut parts = Vec::new();
        let mut inner = target;
        while let Expression::Member(object, name) = inner {
            parts.push(name);
            inner = object;
        }
        let Expression::Index(object, index) = inner else { return Ok(None) };
        let Expression::Name(name) = &**object else { return Ok(None) };
        let buffer = self.lookup(name)?;
        let Type::Structured(element) = buffer.ty else { return Ok(None) };
        let index = self.expression(index)?;
        let index = self.convert(index, &Type::Scalar(Scalar::Int))?;
        let stride = self.stored_words(&element)?;
        let (mut ty, mut words) = (*element, (0..stride).collect::<Vec<usize>>());
        for part in parts.into_iter().rev() {
            (ty, words) = self.stored_part(&ty, &words, part)?;
        }
        Ok(Some(Stored { buffer: buffer.text, at: index.text, stride, ty, words }))
    }

    /// The words a value takes in a structured buffer.
    fn stored_words(&mut self, ty: &Type) -> Result<usize, String> {
        match ty {
            Type::Scalar(_) | Type::Vector(..) | Type::Matrix(..) => Ok(component_count(ty)),
            Type::Array(item, Some(length)) => Ok(length * self.stored_words(item)?),
            Type::Named(name) => {
                let mut words = 0;
                for field in self.struct_fields(name)? {
                    let ty = self.resolved(field)?;
                    words += self.stored_words(&ty)?;
                }
                Ok(words)
            }
            other => Err(format!("a structured buffer of {other:?}")),
        }
    }

    /// The field or the components `part` of a value of type `ty` that takes
    /// `words`.
    fn stored_part(&mut self, ty: &Type, words: &[usize], part: &str) -> Result<(Type, Vec<usize>), String> {
        match ty {
            Type::Named(name) => {
                let mut at = 0;
                for field in self.struct_fields(name)? {
                    let ty = self.resolved(field)?;
                    let end = at + self.stored_words(&ty)?;
                    if &*field.name == part {
                        return Ok((ty, words[at..end].to_vec()));
                    }
                    at = end;
                }
                Err(format!("{name} has no {part}"))
            }
            Type::Vector(scalar, _) => {
                let component = |letter: char| "xyzw".find(letter).or_else(|| "rgba".find(letter)).and_then(|at| words.get(at).copied());
                let picked = part.chars().map(component).collect::<Option<Vec<usize>>>().ok_or_else(|| format!("bad swizzle .{part}"))?;
                let ty = if picked.len() == 1 { Type::Scalar(*scalar) } else { Type::Vector(*scalar, picked.len()) };
                Ok((ty, picked))
            }
            other => Err(format!("a store to .{part} of {other:?}")),
        }
    }

    /// `target mark value` into a structured buffer. It has no value of its
    /// own: a statement by itself is the one way the kits write it.
    fn store(&mut self, place: &Stored, mark: &str, target: &Expression, value: &Expression) -> Result<Code, String> {
        if self.stage == Stage::Vertex {
            return Err(format!("a vertex stage stores to {}", place.buffer));
        }
        let mut value = self.convert_init(value, &place.ty)?;
        if mark != "=" {
            let now = self.expression(target)?;
            value = self.binary(mark.trim_end_matches('='), now, value)?;
            value = self.convert(value, &place.ty)?;
        }
        self.wgpu.written.insert(place.buffer.clone());
        let words: Vec<String> = place.words.iter().map(usize::to_string).collect();
        let base = glsl_base(&place.ty);
        let name = format!("hlsl_store_{base}_{}_{}", place.buffer, words.join("_"));
        if !self.loaders.contains(&name) {
            let mut body = String::new();
            self.store_fields(&place.buffer, &place.ty, "v", &mut place.words.iter(), &mut body)?;
            self.function_text.push(format!("void {name}(int i, {base} v) {{\n    int w = i * {};\n{body}}}\n", place.stride));
            self.loaders.insert(name.clone());
        }
        Ok(Code::new(format!("{name}({}, {})", place.at, value.text), Type::Void))
    }

    fn store_fields(
        &mut self,
        buffer: &str,
        ty: &Type,
        value: &str,
        words: &mut std::slice::Iter<'_, usize>,
        body: &mut String,
    ) -> Result<(), String> {
        match ty {
            Type::Named(name) => {
                for field in self.struct_fields(name)? {
                    let ty = self.resolved(field)?;
                    self.store_fields(buffer, &ty, &format!("{value}.{}", field_name(&field.name)), words, body)?;
                }
                Ok(())
            }
            Type::Scalar(scalar) | Type::Vector(scalar, _) => {
                let count = component_count(ty);
                for (component, word) in words.by_ref().take(count).enumerate() {
                    let one = if count == 1 { value.to_owned() } else { format!("{value}[{component}]") };
                    let bits = match scalar {
                        Scalar::Float => format!("floatBitsToUint({one})"),
                        Scalar::Uint => one,
                        Scalar::Int | Scalar::Bool => format!("uint({one})"),
                    };
                    let _ = writeln!(body, "    {buffer}[w + {word}] = {bits};");
                }
                Ok(())
            }
            other => Err(format!("a structured buffer of {other:?}")),
        }
    }

    /// An `Interlocked` intrinsic, or a barrier.
    fn memory_intrinsic(&mut self, name: &str, arguments: &[Expression]) -> Result<Code, String> {
        if name.starts_with("Interlocked") {
            let (target, rest) = arguments.split_first().ok_or_else(|| format!("{name} takes a destination"))?;
            let place = self.stored_place(target)?.ok_or_else(|| format!("{name} of what is in no buffer"))?;
            let (Type::Scalar(scalar), [word]) = (&place.ty, &place.words[..]) else { return Err(format!("{name} of a {:?}", place.ty)) };
            let word = format!("({}) * {} + {word}", place.at, place.stride);
            return self.atomic(name, &place.buffer, word, *scalar, rest);
        }
        let (symbol, text) = barrier_marker(name).ok_or_else(|| format!("{name}: WGSL has only barriers at which the thread group waits"))?;
        if self.stage != Stage::Compute || !arguments.is_empty() {
            return Err(format!("{name} with arguments or outside a compute stage"));
        }
        if self.loaders.insert(symbol.clone()) {
            self.function_text.push(text);
        }
        Ok(Code::new(format!("{symbol}()"), Type::Void))
    }

    /// The `Interlocked` intrinsic `name` on the word `word` of `buffer`, which
    /// holds a `scalar`. `arguments` are those after the destination.
    fn atomic(&mut self, name: &str, buffer: &str, word: String, scalar: Scalar, arguments: &[Expression]) -> Result<Code, String> {
        let atomic = Atomic::of(name).ok_or_else(|| format!("unknown function {name}"))?;
        if self.stage != Stage::Compute {
            return Err(format!("{name} outside a compute stage"));
        }
        if scalar == Scalar::Bool || scalar == Scalar::Float && atomic != Atomic::Exchange {
            return Err(format!("{name} of a {scalar:?}"));
        }
        let (values, original) = match arguments.split_at_checked(atomic.values()) {
            Some((values, [])) => (values, None),
            Some((values, [original])) if name != "InterlockedCompareStore" => (values, Some(original)),
            _ => return Err(format!("{name} does not take {} arguments", arguments.len() + 1)),
        };
        let ty = Type::Scalar(scalar);
        let mut passed = vec![word];
        for value in values {
            let value = self.expression(value)?;
            let value = self.convert(value, &ty)?.text;
            passed.push(match scalar {
                Scalar::Float => format!("floatBitsToUint({value})"),
                Scalar::Int => format!("uint({value})"),
                Scalar::Uint | Scalar::Bool => value,
            });
        }
        self.wgpu.written.insert(buffer.to_owned());
        let call = format!("{}({})", self.atomic_function(atomic, buffer, scalar == Scalar::Int), passed.join(", "));
        let Some(original) = original else { return Ok(Code::new(call, Type::Void)) };
        if self.stored_place(original)?.is_some() {
            return Err(format!("{name} gives the word as it was to a buffer"));
        }
        let original = self.expression(original)?;
        refuse_row_write(&original)?;
        let was = match scalar {
            Scalar::Float => format!("uintBitsToFloat({call})"),
            Scalar::Int => format!("int({call})"),
            Scalar::Uint | Scalar::Bool => call,
        };
        let was = self.convert(Code::new(was, ty), &original.ty)?;
        Ok(Code::new(format!("({} = {})", original.text, was.text), Type::Void))
    }

    /// The function that does `atomic` to a word of `buffer` and gives the word
    /// as it was: the marker by itself, or a loop around the one that compares.
    fn atomic_function(&mut self, atomic: Atomic, buffer: &str, signed: bool) -> String {
        // The words are `uint`, whose order is not that of an `int`.
        let picks = match atomic {
            Atomic::Min if signed => Some("min"),
            Atomic::Max if signed => Some("max"),
            _ => None,
        };
        let marked = if picks.is_some() { Atomic::CompareExchange } else { atomic };
        let (marker, text) = marked.marker(buffer);
        if self.loaders.insert(marker.clone()) {
            self.function_text.push(text);
        }
        let (symbol, text) = if let Some(pick) = picks {
            let symbol = format!("hlsl_signed_{pick}_{buffer}");
            let text = format!(
                "uint {symbol}(int w, uint v) {{\n    uvec2 now = uvec2({buffer}[w], 0u);\n    uint was = now.x;\n    while (now.y == 0u) {{\n        \
                 was = now.x;\n        now = {marker}(w, was, uint({pick}(int(now.x), int(v))));\n    }}\n    return was;\n}}\n"
            );
            (symbol, text)
        } else if atomic == Atomic::CompareExchange {
            // WGSL's may fail for no reason, HLSL's does not.
            let symbol = format!("hlsl_compare_exchange_{buffer}");
            let text = format!(
                "uint {symbol}(int w, uint c, uint v) {{\n    uvec2 now = {marker}(w, c, v);\n    while (now.y == 0u && now.x == c) {{\n        \
                 now = {marker}(w, c, v);\n    }}\n    return now.x;\n}}\n"
            );
            (symbol, text)
        } else {
            return marker;
        };
        if self.loaders.insert(symbol.clone()) {
            self.function_text.push(text);
        }
        symbol
    }

    /// A `ByteAddressBuffer`'s `Load` to `Load4`: that many words from a byte
    /// address.
    fn load_words(&mut self, buffer: &str, name: &str, values: Vec<Code>) -> Result<Code, String> {
        let count = match name {
            "Load" => 1,
            "Load2" => 2,
            "Load3" => 3,
            "Load4" => 4,
            other => return Err(format!("{other} of a ByteAddressBuffer")),
        };
        let [address] = <[Code; 1]>::try_from(values).map_err(|_| format!("{name} takes one address"))?;
        let address = self.convert(address, &Type::Scalar(Scalar::Int))?;
        let word = |index: usize| format!("{buffer}[({}) / 4 + {index}]", address.text);
        if count == 1 {
            return Ok(Code::new(word(0), Type::Scalar(Scalar::Uint)));
        }
        let words: Vec<String> = (0..count).map(word).collect();
        Ok(Code::new(format!("uvec{count}({})", words.join(", ")), Type::Vector(Scalar::Uint, count)))
    }

    /// An `RWByteAddressBuffer`'s `Store` to `Store4`: that many words to a
    /// byte address.
    fn store_words(&mut self, buffer: &str, name: &str, values: Vec<Code>) -> Result<Code, String> {
        let ty = match name {
            "Store" => Type::Scalar(Scalar::Uint),
            "Store2" => Type::Vector(Scalar::Uint, 2),
            "Store3" => Type::Vector(Scalar::Uint, 3),
            "Store4" => Type::Vector(Scalar::Uint, 4),
            other => return Err(format!("{other} of an RWByteAddressBuffer")),
        };
        if self.stage == Stage::Vertex {
            return Err(format!("a vertex stage stores to {buffer}"));
        }
        let (address, value) = two(values)?;
        let address = self.convert(address, &Type::Scalar(Scalar::Int))?;
        let value = self.convert(value, &ty)?;
        self.wgpu.written.insert(buffer.to_owned());
        let base = glsl_base(&ty);
        let symbol = format!("hlsl_store_bytes_{base}_{buffer}");
        if self.loaders.insert(symbol.clone()) {
            let words: Vec<usize> = (0..component_count(&ty)).collect();
            let mut body = String::new();
            self.store_fields(buffer, &ty, "v", &mut words.iter(), &mut body)?;
            self.function_text.push(format!("void {symbol}(int at, {base} v) {{\n    int w = at / 4;\n{body}}}\n"));
        }
        Ok(Code::new(format!("{symbol}({}, {})", address.text, value.text), Type::Void))
    }

    fn coordinate(&mut self, value: Code, kind: TextureKind) -> Result<Code, String> {
        match kind {
            TextureKind::Line => self.convert(value, &Type::Scalar(Scalar::Float)),
            TextureKind::Flat => {
                let value = self.convert(value, &Type::Vector(Scalar::Float, 2))?;
                Ok(match self.screen {
                    ScreenCoordinates::FlippedScreen { .. } => Code::new(format!("hlsl_flipped({})", value.text), value.ty),
                    _ => value,
                })
            }
            TextureKind::FlatArray => {
                let value = self.convert(value, &Type::Vector(Scalar::Float, 3))?;
                Ok(Code::new(format!("hlsl_layer({})", value.text), value.ty))
            }
            _ => self.convert(value, &Type::Vector(Scalar::Float, 3)),
        }
    }

    fn method(&mut self, object: Code, name: &str, arguments: &[Expression]) -> Result<Code, String> {
        let kind = texture_kind(&object.ty)?;
        if kind == TextureKind::Bytes && name.starts_with("Interlocked") {
            let (address, rest) = arguments.split_first().ok_or_else(|| format!("{name} takes an address"))?;
            let address = self.expression(address)?;
            let address = self.convert(address, &Type::Scalar(Scalar::Int))?;
            return self.atomic(name, &object.text, format!("({}) / 4", address.text), Scalar::Uint, rest);
        }
        let mut values = Vec::with_capacity(arguments.len());
        for argument in arguments {
            values.push(self.expression(argument)?);
        }
        // The sampler object says nothing to GLSL: state lives on the texture.
        if matches!(values.first(), Some(Code { ty: Type::Sampler, .. })) {
            values.remove(0);
        }
        let texture = object.text;
        if kind == TextureKind::Bytes {
            return if name.starts_with("Store") { self.store_words(&texture, name, values) } else { self.load_words(&texture, name, values) };
        }
        self.wgpu.sampled.insert(texture.clone());
        if kind == TextureKind::Stencil && !matches!(name, "Load" | "GetDimensions") {
            return Err(format!("{name} of a stencil"));
        }
        if matches!(self.screen, ScreenCoordinates::FlippedScreen { .. })
            && kind == TextureKind::Flat
            && !matches!((name, values.len()), ("Sample", 1) | ("SampleBias" | "SampleLevel", 2) | ("GetDimensions", _))
        {
            return Err(format!("{name} in a stage of flipped screen coordinates"));
        }
        if self.is_flipped_image(&texture) && !matches!(name, "Sample" | "SampleBias" | "SampleLevel" | "SampleGrad" | "GetDimensions") {
            return Err(format!("{name} of a flipped image"));
        }
        let mut parts = values.into_iter();
        let mut next = |what: &str| parts.next().ok_or_else(|| format!("{name} needs {what}"));
        match name {
            "Sample" | "SampleBias" | "SampleLevel" | "SampleGrad" => {
                let coordinate = next("a coordinate")?;
                let mut coordinate = self.coordinate(coordinate, kind)?;
                if self.is_flipped_image(&texture) {
                    coordinate = Code::new(format!("hlsl_flipped({})", coordinate.text), coordinate.ty);
                }
                let mut rest: Vec<Code> = parts.collect();
                let count = match name {
                    "Sample" => 0,
                    "SampleGrad" => 2,
                    _ => 1,
                };
                let offset = (rest.len() > count).then(|| rest.remove(count));
                let offset = offset
                    .map(|offset| {
                        let wanted = texel_offset_type(kind).ok_or_else(|| format!("{name} with an offset on a {kind:?} texture"))?;
                        self.convert(offset, &wanted)
                    })
                    .transpose()?;
                // A depth has one level, so neither a bias nor a gradient
                // changes what is read.
                if self.is_loaded(&texture) && kind == TextureKind::Flat && offset.is_none() {
                    return Ok(Code::new(format!("hlsl_loaded({texture}, {})", coordinate.text), vec4()));
                }
                let mut inputs = vec![self.sampled(&texture, kind)?, coordinate.text];
                for extra in rest {
                    // A gradient spans the texel space, not the coordinate: a
                    // layered texture's layer takes none.
                    let wanted = if name == "SampleGrad" { gradient_type(kind) } else { Type::Scalar(Scalar::Float) };
                    inputs.push(self.convert(extra, &wanted)?.text);
                }
                // The sampler's LOD bias ([`TranslateOptions::lod_bias`]).
                let mut biased = name == "SampleBias";
                if let Some(bias) = self.sample_bias_of(&texture, kind) {
                    match name {
                        "Sample" => {
                            inputs.push(bias);
                            biased = true;
                        }
                        "SampleBias" => {
                            if let Some(own) = inputs.last_mut() {
                                *own = format!("({own} + {bias})");
                            }
                        }
                        "SampleGrad" => {
                            for gradient in inputs.iter_mut().skip(2) {
                                *gradient = format!("({gradient} * exp2({bias}))");
                            }
                        }
                        _ => {}
                    }
                }
                let base = match name {
                    "SampleLevel" => "textureLod",
                    "SampleGrad" => "textureGrad",
                    _ => "texture",
                };
                let text = match offset {
                    // naga takes a constant for the offset and nothing else, as
                    // GLSL does ([`Given::offsets`]). For any other the
                    // coordinate moves by whole texels.
                    Some(offset) if name == "SampleLevel" && kind == TextureKind::Flat && !is_constant_offset(&offset.text) => {
                        let [sampled, coordinate, level] = &inputs[..] else { return Err(format!("{name} needs a level")) };
                        format!(
                            "textureLod({sampled}, {coordinate} + vec2({}) / vec2(textureSize({texture}, int({level}))), {level})",
                            offset.text
                        )
                    }
                    Some(offset) => {
                        // GLSL puts a bias after the offset.
                        let bias = biased.then(|| inputs.pop()).flatten();
                        inputs.push(offset.text);
                        inputs.extend(bias);
                        format!("{base}Offset({})", inputs.join(", "))
                    }
                    None => format!("{base}({})", inputs.join(", ")),
                };
                Ok(Code::new(text, vec4()))
            }
            "Load" => {
                let location = next("a location")?;
                let offset = parts.next();
                let (position, level) = match kind {
                    TextureKind::Line => (1, 1),
                    TextureKind::Flat | TextureKind::Stencil => (2, 2),
                    _ => (3, 3),
                };
                let whole = Type::Vector(Scalar::Int, position + 1);
                let location = self.convert(location, &whole)?;
                let swizzle = swizzle(0..position)?;
                let offset_type = if position == 1 { Type::Scalar(Scalar::Int) } else { Type::Vector(Scalar::Int, position) };
                let (held, lod) = (location.text, self::swizzle(level..level + 1)?);
                let mut text = format!("{held}.{swizzle}");
                if let Some(offset) = offset {
                    let offset = self.convert(offset, &offset_type)?;
                    text = format!("({text} + {})", offset.text);
                }
                if kind == TextureKind::Stencil {
                    // Direct3D gives the stencil in green, wgpu in red.
                    return Ok(Code::new(format!("texelFetch({texture}, {text}, {held}.{lod}).rr"), Type::Vector(Scalar::Uint, 2)));
                }
                let fetch = if let ScreenCoordinates::FlippedHalfResolution { source, .. } = self.screen
                    && kind == TextureKind::Flat && texture == self.screen_texture(source)?
                {
                    "hlsl_flipped_screen_fetch"
                } else {
                    "texelFetch"
                };
                Ok(Code::new(format!("{fetch}({texture}, {text}, {held}.{lod})"), vec4()))
            }
            "SampleCmp" | "SampleCmpLevelZero" => {
                let coordinate = next("a coordinate")?;
                let compare = next("a reference")?;
                let coordinate = self.coordinate(coordinate, kind)?;
                let compare = self.convert(compare, &Type::Scalar(Scalar::Float))?;
                let sampled = self.sampled(&texture, kind)?;
                let text = format!(
                    "(({} <= texture({sampled}, {}).r) ? 1.0 : 0.0)",
                    compare.text, coordinate.text
                );
                Ok(Code::new(text, Type::Scalar(Scalar::Float)))
            }
            "Gather" | "GatherRed" | "GatherGreen" | "GatherBlue" | "GatherAlpha" => {
                let coordinate = next("a coordinate")?;
                let coordinate = self.coordinate(coordinate, kind)?;
                let component = match name {
                    "GatherGreen" => 1,
                    "GatherBlue" => 2,
                    "GatherAlpha" => 3,
                    _ => 0,
                };
                let offset = parts.next().map(|offset| self.convert(offset, &Type::Vector(Scalar::Int, 2))).transpose()?;
                let size = self.temporary();
                let corner = self.temporary();
                self.before.push(format!("ivec2 {size} = textureSize({texture}, 0);\n"));
                let shift = offset.as_ref().map_or(String::new(), |offset| format!(" + {}", offset.text));
                // D3D's sampler takes the texel address in fixed point, with
                // 8 bits of fraction, rounded to the nearest: a coordinate at
                // a texel's center (FXAA 3.11's gathers, FXAA_GATHER4_ALPHA
                // under FXAA_HLSL_5) is exactly that texel's corner, whatever
                // the interpolation's last bits. A bare floor took the texel
                // before for about half of them, as the picture's size went.
                self.before.push(format!(
                    "ivec2 {corner} = ivec2(floor(round(({}.xy * vec2({size}) - 0.5) * 256.0) / 256.0)){shift};\n",
                    coordinate.text
                ));
                // Reflect the footprint and reverse its row offsets. Gather
                // clamps every tap, unlike Load's out-of-bounds zero, so it
                // needs only the one size query above.
                let flipped = if let ScreenCoordinates::FlippedHalfResolution { depth, .. } = self.screen {
                    kind == TextureKind::Flat && texture == self.screen_texture(depth)?
                } else {
                    false
                };
                if flipped {
                    self.before.push(format!("{corner}.y = {size}.y - 2 - {corner}.y;\n"));
                }
                let at = |dx: i32, dy: i32| {
                    let dy = if flipped { 1 - dy } else { dy };
                    format!("texelFetch({texture}, clamp({corner} + ivec2({dx}, {dy}), ivec2(0), {size} - 1), 0)[{component}]")
                };
                Ok(Code::new(format!("vec4({}, {}, {}, {})", at(0, 1), at(1, 1), at(1, 0), at(0, 0)), vec4()))
            }
            "GetDimensions" => {
                let rest: Vec<Code> = parts.collect();
                // `(width[, height[, depth or elements]])`, or the same sizes
                // between a mip and a level count, as many as the kind has.
                let axes = size_axes(kind);
                // HLSL's mip is a uint; `textureSize` takes an int and GLSL
                // converts neither way on its own.
                let (level, sizes, levels) = if rest.len() == axes + 2 {
                    let level = self.convert(rest[0].clone(), &Type::Scalar(Scalar::Int))?.text;
                    (level, &rest[1..=axes], rest.get(axes + 1))
                } else if rest.len() == axes {
                    ("0".to_owned(), &rest[..], None)
                } else {
                    return Err(format!(
                        "GetDimensions of a {kind:?} texture takes {axes} sizes, or a mip, {axes} sizes and a level count"
                    ));
                };
                let component = |axis: usize| if axes == 1 { String::new() } else { format!(".{}", &"xyz"[axis..=axis]) };
                let mut writes = Vec::new();
                for (axis, size) in sizes.iter().enumerate() {
                    let read = Code::new(
                        format!("textureSize({texture}, {level}){}", component(axis)),
                        Type::Scalar(Scalar::Int),
                    );
                    let read = self.convert(read, &size.ty)?;
                    writes.push(format!("({} = {})", size.text, read.text));
                }
                if let Some(levels) = levels {
                    // naga's GLSL front end has no `textureQueryLevels`. The
                    // count is the full chain below the base size (a layered
                    // texture's layers aside), which is what a texture whose
                    // mips were generated holds.
                    let extent = match kind {
                        TextureKind::Line => format!("textureSize({texture}, 0)"),
                        TextureKind::Volume => {
                            format!("max(max(textureSize({texture}, 0).x, textureSize({texture}, 0).y), textureSize({texture}, 0).z)")
                        }
                        _ => format!("max(textureSize({texture}, 0).x, textureSize({texture}, 0).y)"),
                    };
                    let count = Code::new(format!("(1 + int(floor(log2(float({extent})))))"), Type::Scalar(Scalar::Int));
                    let count = self.convert(count, &levels.ty)?;
                    writes.push(format!("({} = {})", levels.text, count.text));
                }
                Ok(Code::new(format!("({})", writes.join(", ")), Type::Void))
            }
            other => Err(format!("unknown texture method {other}")),
        }
    }

    /// A varying's fixed location, recorded in the interface once.
    fn varying(&mut self, semantic: &str, ty: &Type, qualifier: &str) -> Result<u32, String> {
        let location = varying_location(semantic).ok_or_else(|| format!("no wgpu varying location for {semantic}"))?;
        if !self.wgpu.varyings.iter().any(|known| known.semantic == semantic) {
            let interpolation = match qualifier.trim() {
                "flat" => shader_interface::Interpolation::Flat,
                "noperspective" => shader_interface::Interpolation::NoPerspective,
                "centroid" => shader_interface::Interpolation::Centroid,
                _ => shader_interface::Interpolation::Smooth,
            };
            self.wgpu.varyings.push(Varying { semantic: semantic.to_owned(), location, ty: interface_value(ty)?, interpolation });
        }
        Ok(location)
    }

    /// The semantic a member of a struct value takes from the value's own
    /// (`s_vmf_sample_data vmf : TEXCOORD6`, Halo 4's per-vertex lighting
    /// interpolator): HLSL numbers the members that declare none from it,
    /// each taking as many indices as it has values (`float4
    /// coefficients[4]` is `TEXCOORD6`..`TEXCOORD9`). `offset` counts the
    /// indices taken so far. Without it the members wire to nothing and the
    /// pixel stage reads zeros.
    fn inherited_semantic(&mut self, slot: Slot<'_>, field: &Variable, ty: &Type, offset: &mut usize) -> Result<Option<String>, String> {
        let Some(semantic) = slot.semantic.filter(|_| field.semantic.is_none()) else {
            return Ok(None);
        };
        let numbered = semantic_at(semantic, *offset);
        *offset += self.semantic_slots(ty)?;
        Ok(Some(numbered))
    }

    /// How many semantic indices a value of `ty` takes: one a scalar or
    /// vector, its elements' an array, its members' a struct.
    fn semantic_slots(&mut self, ty: &Type) -> Result<usize, String> {
        Ok(match ty {
            Type::Named(name) => {
                let mut total = 0;
                for field in self.struct_fields(name)? {
                    let ty = self.resolved(field)?;
                    total += self.semantic_slots(&ty)?;
                }
                total
            }
            Type::Array(element, Some(length)) => length * self.semantic_slots(element)?,
            Type::Array(_, None) => return Err("an unsized array has no semantic indices".to_owned()),
            _ => 1,
        })
    }

    fn main_function(
        &mut self,
        function: &Function,
        symbol: &str,
        arguments: &[Expression],
    ) -> Result<(Vec<Interface>, String), String> {
        let mut header = String::new();
        if self.stage == Stage::Compute {
            let threads = function.threads.as_ref().ok_or_else(|| format!("{symbol} has no numthreads"))?;
            let count = |at: usize| whole_constant(&threads[at], &|name| global_constant(&self.program.globals, name));
            let [x, y, z] = [count(0)?, count(1)?, count(2)?];
            let _ = writeln!(header, "layout(local_size_x = {x}, local_size_y = {y}, local_size_z = {z}) in;");
        }
        let mut body = String::from("    hlsl_init_globals();\n");
        let mut attributes = Vec::new();
        let mut call = Vec::new();
        let mut after = String::new();
        let binds = !arguments.is_empty();
        let mut arguments = arguments.iter();
        // The entry as written, to tell which of its inputs it reads.
        let entry_text = self
            .function_text
            .iter()
            .find(|text| text.contains(&format!(" {symbol}(")))
            .cloned()
            .unwrap_or_default();
        for (at, parameter) in function.parameters.iter().enumerate() {
            let ty = self.resolved(&parameter.variable)?;
            let local = format!("hlsl_p{at}");
            // An input the entry never assigns reads as zero, as naga starts
            // locals; said here rather than left to naga.
            let zero = if binds && parameter.uniform { None } else { self.zero(&ty).ok() };
            match zero {
                Some(zero) => { let _ = writeln!(body, "    {} = {zero};", declaration(&ty, &local)); }
                None => { let _ = writeln!(body, "    {};", declaration(&ty, &local)); }
            }
            call.push(local.clone());
            if binds && parameter.uniform {
                let argument = arguments.next().ok_or_else(|| format!("{symbol}: no argument for {}", parameter.variable.name))?;
                let value = self.convert_init(argument, &ty)?;
                let _ = writeln!(body, "    {local} = {};", value.text);
                continue;
            }
            if parameter.direction != Direction::In {
                self.wire_output(&ty, Slot::of(&parameter.variable), &local, &mut header, &mut after)?;
            }
            // A vertex input the entry never reads is no attribute: Halo 2's
            // asm-converted shaders declare every input of the vertex they
            // were written for, past the 16 a stage can have.
            let unread = self.stage == Stage::Vertex
                && parameter.direction == Direction::In
                && identifiers(&entry_text, &format!("l_{}", parameter.variable.name)).count() <= 1;
            if parameter.direction != Direction::Out && !unread {
                self.wire_input(
                    &ty,
                    Slot::of(&parameter.variable),
                    &local,
                    &mut header,
                    &mut body,
                    &mut attributes,
                )?;
            }
        }
        if arguments.next().is_some() {
            return Err(format!("{symbol}: more arguments than uniform parameters"));
        }
        let call = format!("{symbol}({})", call.join(", "));
        if function.returns == Type::Void {
            let _ = writeln!(body, "    {call};");
        } else {
            let _ = writeln!(body, "    {} = {call};", declaration(&function.returns, "hlsl_result"));
            let slot = Slot { semantic: function.semantic.as_deref(), interpolation: None };
            self.wire_output(&function.returns, slot, "hlsl_result", &mut header, &mut after)?;
        }
        body.push_str(&after);
        if self.stage == Stage::Pixel && !body.contains("gl_FragDepth") {
            let _ = write!(body, "#ifdef {SHADED_DEPTH}\n    gl_FragDepth = gl_FragCoord.z;\n#endif\n");
        }
        Ok((attributes, format!("{header}void main() {{\n{body}}}\n")))
    }

    fn wire_input(
        &mut self,
        ty: &Type,
        slot: Slot<'_>,
        target: &str,
        header: &mut String,
        body: &mut String,
        attributes: &mut Vec<Interface>,
    ) -> Result<(), String> {
        if let Type::Named(name) = ty {
            let fields = self.struct_fields(name)?;
            let mut offset = 0;
            for field in fields {
                let ty = self.resolved(field)?;
                let place = format!("{target}.{}", field_name(&field.name));
                let inherited = self.inherited_semantic(slot, field, &ty, &mut offset)?;
                let field_slot = inherited.as_deref().map_or_else(|| Slot::of(field), |semantic| Slot { semantic: Some(semantic), interpolation: field.interpolation.or(slot.interpolation) });
                self.wire_input(&ty, field_slot, &place, header, body, attributes)?;
            }
            return Ok(());
        }
        let Some(semantic) = slot.semantic else {
            return Ok(());
        };
        if let Some((element, length)) = numbered_array(ty, semantic) {
            let step = self.semantic_slots(element)?;
            for k in 0..length {
                let numbered = semantic_at(semantic, k * step);
                self.wire_input(element, Slot { semantic: Some(&numbered), interpolation: slot.interpolation }, &format!("{target}[{k}]"), header, body, attributes)?;
            }
            return Ok(());
        }
        refuse_array_interface(ty, semantic)?;
        let (mut upper, centroid) = semantic_of(semantic);
        // What the vertex stage writes as `POSITION` is the clip position.
        if self.stage == Stage::Pixel && upper == "POSITION0" {
            "SV_POSITION".clone_into(&mut upper);
        }
        if self.stage == Stage::Pixel && upper.starts_with("SV_CLIPDISTANCE") {
            return Ok(());
        }
        let source = match (self.stage, upper.as_str()) {
            // D3D's position carries clip-space w, where GL's carries 1/w;
            // D3D9's VPOS is the pixel's corner, GL's the pixel's center.
            (Stage::Pixel, "SV_POSITION") => match self.screen {
                ScreenCoordinates::FlippedHalfResolution { source, .. } => {
                    let texture = self.screen_texture(source)?;
                    format!("vec4(gl_FragCoord.x, floor(float(textureSize({texture}, 0).y) * 0.5 + 0.5) - gl_FragCoord.y, gl_FragCoord.z, 1.0 / gl_FragCoord.w)")
                }
                ScreenCoordinates::FlippedScreen { size_of } => {
                    let texture = self.screen_texture(size_of)?;
                    format!("vec4(gl_FragCoord.x, float(textureSize({texture}, 0).y) - gl_FragCoord.y, gl_FragCoord.z, 1.0 / gl_FragCoord.w)")
                }
                _ => "vec4(gl_FragCoord.xyz, 1.0 / gl_FragCoord.w)".to_owned(),
            },
            (Stage::Pixel, "VPOS0") => "floor(gl_FragCoord.xy)".to_owned(),
            (Stage::Pixel, "SV_ISFRONTFACE") => "gl_FrontFacing".to_owned(),
            // D3D9's VFACE is a sign: negative for a back face.
            (Stage::Pixel, "VFACE0") => "(gl_FrontFacing ? 1.0 : -1.0)".to_owned(),
            // Vulkan's spelling, which naga reads; both indices are `uint`.
            (Stage::Vertex, "SV_VERTEXID") => match self.instance_vertices {
                Some(vertices) => format!("(int(gl_VertexIndex) % {vertices})"),
                None => "int(gl_VertexIndex)".to_owned(),
            },
            (Stage::Vertex, "SV_INSTANCEID") => match self.instance_vertices {
                Some(vertices) => format!("(int(gl_VertexIndex) / {vertices})"),
                None => "int(gl_InstanceIndex)".to_owned(),
            },
            (Stage::Compute, "SV_DISPATCHTHREADID") => "gl_GlobalInvocationID".to_owned(),
            (Stage::Compute, "SV_GROUPTHREADID") => "gl_LocalInvocationID".to_owned(),
            (Stage::Compute, "SV_GROUPID") => "gl_WorkGroupID".to_owned(),
            (Stage::Compute, _) => return Err(format!("a compute stage takes {semantic}")),
            (Stage::Vertex, _) => {
                // The preview's vertices are all floats, whatever HLSL calls
                // them, but for the integers a caller says it feeds.
                let glsl = format!("a_{upper}");
                let integer = matches!(scalar_of(ty), Some(Scalar::Int | Scalar::Uint))
                    && self
                        .integer_inputs
                        .iter()
                        .any(|name| canonical_semantic(&name.to_ascii_uppercase()) == upper);
                let attribute = if integer { ty.clone() } else { with_scalar(ty, Scalar::Float) };
                let location = attribute_location(&upper).ok_or_else(|| format!("no wgpu attribute location for {upper}"))?;
                // A location two semantics share (`SHARED_ATTRIBUTES`) is
                // never declared twice in one stage.
                if let Some(other) = self.wgpu.attributes.iter().find(|other| other.location == location && other.semantic != upper) {
                    return Err(format!("{upper} and {} share wgpu attribute location {location}", other.semantic));
                }
                let _ = writeln!(header, "layout(location = {location}) in {} {glsl};", glsl_base(&attribute));
                self.wgpu.attributes.push(Attribute { semantic: upper.clone(), location, ty: interface_value(&attribute)? });
                attributes.push(Interface { semantic: upper.clone(), glsl: glsl.clone(), ty: attribute });
                if integer || attribute_is_float(ty) { glsl } else { format!("{}({glsl})", glsl_base(ty)) }
            }
            (Stage::Pixel, _) => {
                let glsl = varying_name(&upper);
                let interpolation = if centroid { Some(Interpolation::Centroid) } else { slot.interpolation };
                let qualifier = interpolation_qualifier(ty, interpolation);
                let location = self.varying(&upper, ty, qualifier)?;
                let line = format!("layout(location = {location}) {qualifier}in {} {glsl};\n", glsl_base(ty));
                if !header.contains(&line) {
                    header.push_str(&line);
                }
                if upper == "TEXCOORD0" && matches!(self.screen, ScreenCoordinates::FlippedHalfResolution { .. } | ScreenCoordinates::FlippedScreen { .. }) {
                    if *ty != Type::Vector(Scalar::Float, 2) {
                        return Err("flipped screen TEXCOORD0 must be float2".to_owned());
                    }
                    format!("vec2({glsl}.x, 1.0 - {glsl}.y)")
                } else {
                    glsl
                }
            }
        };
        let source_type = match upper.as_str() {
            "SV_POSITION" => Type::Vector(Scalar::Float, 4),
            "VPOS0" => Type::Vector(Scalar::Float, 2),
            "SV_ISFRONTFACE" => Type::Scalar(Scalar::Bool),
            "VFACE0" => Type::Scalar(Scalar::Float),
            "SV_VERTEXID" | "SV_INSTANCEID" => Type::Scalar(Scalar::Int),
            "SV_DISPATCHTHREADID" | "SV_GROUPTHREADID" | "SV_GROUPID" => Type::Vector(Scalar::Uint, 3),
            _ => ty.clone(),
        };
        let value = self.convert(Code::new(source, source_type), ty)?;
        let _ = writeln!(body, "    {target} = {};", value.text);
        Ok(())
    }

    fn wire_output(
        &mut self,
        ty: &Type,
        slot: Slot<'_>,
        source: &str,
        header: &mut String,
        after: &mut String,
    ) -> Result<(), String> {
        if let Type::Named(name) = ty {
            let fields = self.struct_fields(name)?;
            let mut offset = 0;
            for field in fields {
                let ty = self.resolved(field)?;
                let place = format!("{source}.{}", field_name(&field.name));
                let inherited = self.inherited_semantic(slot, field, &ty, &mut offset)?;
                let field_slot = inherited.as_deref().map_or_else(|| Slot::of(field), |semantic| Slot { semantic: Some(semantic), interpolation: field.interpolation.or(slot.interpolation) });
                self.wire_output(&ty, field_slot, &place, header, after)?;
            }
            return Ok(());
        }
        let Some(semantic) = slot.semantic else {
            return Ok(());
        };
        if let Some((element, length)) = numbered_array(ty, semantic) {
            let step = self.semantic_slots(element)?;
            for k in 0..length {
                let numbered = semantic_at(semantic, k * step);
                self.wire_output(element, Slot { semantic: Some(&numbered), interpolation: slot.interpolation }, &format!("{source}[{k}]"), header, after)?;
            }
            return Ok(());
        }
        refuse_array_interface(ty, semantic)?;
        let (upper, centroid) = semantic_of(semantic);
        if upper.starts_with("SV_CLIPDISTANCE") {
            return Ok(());
        }
        match (self.stage, upper.as_str()) {
            (Stage::Compute, _) => return Err(format!("a compute stage writes {semantic}")),
            (Stage::Vertex, "SV_POSITION" | "POSITION0") => {
                let _ = writeln!(after, "    gl_Position = {source};");
                // The target's first row is the picture's bottom one.
                if self.screen != ScreenCoordinates::SourceRows {
                    after.push_str("    gl_Position.y = -gl_Position.y;\n");
                }
            }
            // Points are drawn as quads: WebGPU has no point size.
            (Stage::Vertex, "PSIZE0") => {}
            (Stage::Pixel, "SV_DEPTH" | "DEPTH0") => {
                let _ = writeln!(after, "    gl_FragDepth = {source};");
            }
            (Stage::Vertex, _) => {
                let glsl = varying_name(&upper);
                let interpolation = if centroid { Some(Interpolation::Centroid) } else { slot.interpolation };
                let qualifier = interpolation_qualifier(ty, interpolation);
                let location = self.varying(&upper, ty, qualifier)?;
                let _ = writeln!(header, "layout(location = {location}) {qualifier}out {} {glsl};", glsl_base(ty));
                let _ = writeln!(after, "    {glsl} = {source};");
            }
            (Stage::Pixel, _) => {
                let index = target_index(&upper).ok_or_else(|| format!("output {semantic}"))?;
                // Whole numbers go to a target of whole numbers, bit by bit:
                // Halo 4's `forge_block_compress` writes compressed blocks.
                let (scalar, zero) = match scalar_of(ty) {
                    Some(Scalar::Uint) => (Scalar::Uint, "0u"),
                    Some(Scalar::Int) => (Scalar::Int, "0"),
                    _ => (Scalar::Float, "0.0"),
                };
                let wide = Type::Vector(scalar, 4);
                let base = glsl_base(&wide);
                let _ = writeln!(header, "layout(location = {index}) out {base} o_target{index};");
                let value = match ty {
                    Type::Vector(_, 4) => Code::new(source, ty.clone()),
                    Type::Scalar(_) | Type::Vector(..) => {
                        let padding = vec![zero; 4usize.checked_sub(component_count(ty)).ok_or("output wider than four")?].join(", ");
                        Code::new(format!("{base}({source}, {padding})"), wide.clone())
                    }
                    other => return Err(format!("output of {other:?}")),
                };
                let value = self.convert(value, &wide)?;
                let _ = writeln!(after, "    o_target{index} = {};", value.text);
            }
        }
        Ok(())
    }
}

/// The rows of one node (`float4[3]`), which is all a rigid stage reads.
const RIGID_NODE_ROWS: u32 = 3;

/// Whether what a shader declares, stored as `layout`, is the table's `row` or
/// the front part of it: a narrower vector of the same kind of number (Halo
/// 3's `simple_light_count` is a `float` in one include and a `float4` in
/// another), fewer elements, or a struct of 4-vectors in place of an array of
/// them (Reach's fog constants). `int` and `uint` are the same bits.
fn fits(row: &ConstantRow, layout: &Layout) -> bool {
    /// The kind of number and how many, for a scalar or a vector.
    fn lanes(ty: ValueType) -> Option<(bool, u32)> {
        Some(match ty {
            ValueType::Float => (true, 1),
            ValueType::Vec2 => (true, 2),
            ValueType::Vec3 => (true, 3),
            ValueType::Vec4 => (true, 4),
            ValueType::Int | ValueType::UInt => (false, 1),
            ValueType::IVec2 | ValueType::UVec2 => (false, 2),
            ValueType::IVec3 | ValueType::UVec3 => (false, 3),
            ValueType::IVec4 | ValueType::UVec4 => (false, 4),
            ValueType::Mat3 | ValueType::Mat4 | ValueType::Mat4x3 => return None,
        })
    }
    /// How many 4-vectors `layout` is, if it is nothing else.
    fn vectors(layout: &Layout) -> Option<u32> {
        match layout {
            Layout::Value(ValueType::Vec4) => Some(1),
            Layout::Value(_) => None,
            Layout::Widened(ty, count) => (*ty == ValueType::Vec4).then_some(*count),
            Layout::Array(element, count) => Some(vectors(element)? * count),
            Layout::Struct(fields) => fields.iter().map(|(_, field)| vectors(field)).sum(),
        }
    }
    let narrower = |ty: ValueType| match (lanes(row.ty), lanes(ty)) {
        (Some((kind, most)), Some((declared, count))) => kind == declared && count <= most,
        (None, None) => row.ty == ty,
        _ => false,
    };
    match layout {
        Layout::Value(ty) => narrower(*ty),
        Layout::Widened(ty, count) if *count <= row.count && narrower(*ty) => true,
        Layout::Array(element, count) if *count <= row.count && matches!(&**element, Layout::Value(ty) if narrower(*ty)) => true,
        Layout::Widened(..) | Layout::Array(..) | Layout::Struct(_) => {
            row.ty == ValueType::Vec4 && vectors(layout).is_some_and(|rows| rows <= row.count)
        }
    }
}

/// The value of an index written out in whole numbers, `+`, `*` and
/// parentheses, as [`flat_item`] writes one; `None` for anything else.
fn whole_number(text: &str) -> Option<usize> {
    fn sum(text: &mut &[u8]) -> Option<usize> {
        let mut value = product(text)?;
        while eat(text, b'+') {
            value = value.checked_add(product(text)?)?;
        }
        Some(value)
    }
    fn product(text: &mut &[u8]) -> Option<usize> {
        let mut value = factor(text)?;
        while eat(text, b'*') {
            value = value.checked_mul(factor(text)?)?;
        }
        Some(value)
    }
    fn factor(text: &mut &[u8]) -> Option<usize> {
        if eat(text, b'(') {
            let value = sum(text)?;
            return eat(text, b')').then_some(value);
        }
        let digits = text.iter().take_while(|byte| byte.is_ascii_digit()).count();
        let (number, rest) = text.split_at(digits);
        *text = rest;
        std::str::from_utf8(number).ok()?.parse().ok()
    }
    /// Skips spaces, then `mark` if it is next, and the spaces after it.
    fn eat(text: &mut &[u8], mark: u8) -> bool {
        *text = text.trim_ascii_start();
        let Some(rest) = text.strip_prefix(&[mark]) else { return false };
        *text = rest.trim_ascii_start();
        true
    }
    let mut text = text.as_bytes();
    let value = sum(&mut text)?;
    text.is_empty().then_some(value)
}

/// Every global or local that `program` may write: the target of an
/// assignment, of `++` or `--`, or an argument that comes back out. A name that
/// only picks the element written is read, not written.
fn assigned_names(program: &Program) -> HashSet<Arc<str>> {
    let mut assigned = HashSet::new();
    note_written(program, &mut assigned, &mut |note| {
        for function in &program.functions {
            visit_statements(&function.body, &mut |_: &Variable| true, note);
        }
        for init in program.globals.iter().filter_map(|global| global.init.as_ref()) {
            visit_expression(init, note);
        }
    });
    assigned
}

/// The names that `statements` alone may write, by the same rule.
pub(super) fn names_written(program: &Program, statements: &[Statement]) -> HashSet<Arc<str>> {
    let mut assigned = HashSet::new();
    note_written(program, &mut assigned, &mut |note| visit_statements(statements, &mut |_: &Variable| true, note));
    assigned
}

/// Puts the names that a write to `target` changes in `assigned`.
fn note_target(target: &Expression, assigned: &mut HashSet<Arc<str>>) {
    match target {
        // What the index does itself, as `i++`, is another expression.
        Expression::Index(inner, _) | Expression::Member(inner, _) => note_target(inner, assigned),
        _ => visit_expression(target, &mut |inner| {
            if let Expression::Name(name) = inner {
                assigned.insert(name.clone());
            }
        }),
    }
}

/// Is given each expression of a visit.
pub(super) type Note<'a> = &'a mut (dyn FnMut(&Expression) + 'a);

/// Puts what the expressions that `visit` goes through may write in `assigned`.
fn note_written(program: &Program, assigned: &mut HashSet<Arc<str>>, visit: &mut dyn FnMut(Note<'_>)) {
    let mut writers: HashMap<&str, Vec<&Function>> = HashMap::new();
    let mut functions: HashSet<&str> = HashSet::new();
    for function in &program.functions {
        functions.insert(&*function.name);
        if function.parameters.iter().any(|parameter| parameter.direction != Direction::In) {
            writers.entry(&*function.name).or_default().push(function);
        }
    }
    let mut names = |target: &Expression| note_target(target, assigned);
    let mut note = |expression: &Expression| match expression {
        Expression::Assign(_, target, _) => names(target),
        Expression::Unary(mark, target) | Expression::Postfix(mark, target) if matches!(&**mark, "++" | "--") => names(target),
        Expression::Call(name, arguments) => {
            let own = writers.get(&**name);
            // `sincos`, `modf`, `frexp` and the `Interlocked` family.
            let intrinsic = !functions.contains(&**name) && (matches!(&**name, "sincos" | "modf" | "frexp") || name.starts_with("Interlocked"));
            for (at, argument) in arguments.iter().enumerate() {
                let comes_back = |function: &&Function| function.parameters.get(at).is_some_and(|parameter| parameter.direction != Direction::In);
                if intrinsic || own.is_some_and(|functions| functions.iter().any(comes_back)) {
                    names(argument);
                }
            }
        }
        Expression::Method(_, name, arguments) if &**name == "GetDimensions" || name.starts_with("Interlocked") => {
            for argument in arguments {
                names(argument);
            }
        }
        _ => {}
    };
    visit(&mut note);
}

/// Textures `source` may read out of bounds through `Load`, each once, in
/// source order. The generated screen-flip helper does not clamp the read.
///
/// Direct3D 11 answers 0 for a texel outside the texture. naga keeps that on
/// Direct3D 12 and, where the driver has robust images, on Vulkan; on Metal it
/// clamps the position to the edge. So a picture can be right on one and wrong
/// on another where such a texture is smaller than the target it is read for.
pub fn texels_read_by_position(source: &str) -> Vec<&str> {
    let mut textures = Vec::new();
    for (at, _) in source.match_indices('(') {
        let call = &source[..at];
        if !call.ends_with("texelFetch") && !call.ends_with("hlsl_flipped_screen_fetch") {
            continue;
        }
        let Some((texture, position)) = source[at + 1..].split_once(", ") else { continue };
        // A `Gather` clamps its taps; the helpers' own fetches name a parameter.
        if position.starts_with("clamp(") || texture == "image_texture" || !is_plain_variable(texture) || textures.contains(&texture) {
            continue;
        }
        textures.push(texture);
    }
    textures
}

/// For a debug check of a pass before it is drawn: the textures of
/// [`texels_read_by_position`] that are smaller than `target`, which every
/// pixel of a full-target draw would read outside of. `size` is a bound
/// texture's size by its name in the interface; one it does not know is passed
/// over.
pub fn texels_read_outside(source: &str, target: [u32; 2], size: impl Fn(&str) -> Option<[u32; 2]>) -> Vec<&str> {
    let mut textures = texels_read_by_position(source);
    textures.retain(|texture| size(texture).is_some_and(|[width, height]| width < target[0] || height < target[1]));
    textures
}

/// An array with a semantic: each element takes the next semantic index
/// (`float4 t[2] : TEXCOORD0` is `TEXCOORD0`, `TEXCOORD1`), as HLSL numbers it.
/// So does each target of a pixel stage; the other system values have no index.
/// Its element type and length.
fn numbered_array<'t>(ty: &'t Type, semantic: &str) -> Option<(&'t Type, usize)> {
    let upper = semantic.to_ascii_uppercase();
    match ty {
        Type::Array(element, Some(length)) if !upper.starts_with("SV_") || upper.starts_with("SV_TARGET") => Some((&**element, *length)),
        _ => None,
    }
}

/// A declared semantic in its canonical spelling, and whether it carried
/// `_centroid`.
fn semantic_of(semantic: &str) -> (String, bool) {
    let upper = semantic.to_ascii_uppercase();
    let (base, centroid) = split_centroid(&upper);
    (canonical_semantic(base), centroid)
}

/// A uniform's storage in its block ([`Emitter::std140`]).
struct Std140 {
    layout: Layout,
    /// The GLSL type the block declares, and its array suffix.
    base: String,
    suffix: String,
    /// Whether that differs from the uniform's own type.
    converted: bool,
}

/// The interface's type of a scalar or vector of `size` components.
fn vector_value(scalar: Scalar, size: usize) -> Result<ValueType, String> {
    Ok(match (scalar, size) {
        (Scalar::Float, 1) => ValueType::Float,
        (Scalar::Float, 2) => ValueType::Vec2,
        (Scalar::Float, 3) => ValueType::Vec3,
        (Scalar::Float, 4) => ValueType::Vec4,
        (Scalar::Int, 1) => ValueType::Int,
        (Scalar::Int, 2) => ValueType::IVec2,
        (Scalar::Int, 3) => ValueType::IVec3,
        (Scalar::Int, 4) => ValueType::IVec4,
        (Scalar::Uint, 1) => ValueType::UInt,
        (Scalar::Uint, 2) => ValueType::UVec2,
        (Scalar::Uint, 3) => ValueType::UVec3,
        (Scalar::Uint, 4) => ValueType::UVec4,
        (scalar, size) => return Err(format!("no interface type for {scalar:?} x{size}")),
    })
}

/// The interface's type of a stage input or output.
fn interface_value(ty: &Type) -> Result<ValueType, String> {
    match ty {
        Type::Scalar(scalar) => vector_value(*scalar, 1),
        Type::Vector(scalar, size) => vector_value(*scalar, *size),
        other => Err(format!("a stage interface value of {other:?}")),
    }
}

/// A texture's kind in the wgpu interface. wgpu's interface has no 1D
/// texture, and a buffer is a storage binding, not a texture.
fn wgpu_texture_kind(kind: TextureKind) -> Result<shader_interface::TextureKind, String> {
    Ok(match kind {
        TextureKind::Flat | TextureKind::Stencil => shader_interface::TextureKind::D2,
        TextureKind::FlatArray => shader_interface::TextureKind::D2Array,
        TextureKind::Volume => shader_interface::TextureKind::D3,
        TextureKind::Cube => shader_interface::TextureKind::Cube,
        TextureKind::Line => return Err("a 1D texture has no wgpu binding kind".to_owned()),
        TextureKind::Bytes => return Err("a buffer is no texture".to_owned()),
    })
}

/// The separate texture type a stage declares for `kind`.
fn texture_type(kind: TextureKind) -> &'static str {
    match kind {
        TextureKind::Line => "texture1D",
        TextureKind::Flat => "texture2D",
        TextureKind::FlatArray => "texture2DArray",
        TextureKind::Volume => "texture3D",
        TextureKind::Cube => "textureCube",
        TextureKind::Stencil => STENCIL_TEXTURE,
        TextureKind::Bytes => "utexture2D",
    }
}

/// An upper-cased semantic and whether it carried Direct3D's `_centroid`
/// suffix, which is the interpolation qualifier and not part of the name:
/// `TEXCOORD4_CENTROID` is `TEXCOORD4`, centroid.
fn split_centroid(upper: &str) -> (&str, bool) {
    match upper.strip_suffix("_CENTROID") {
        Some(base) => (base, true),
        None => (upper, false),
    }
}

/// Whether `text` is a plain variable: what naga's SPIR-V writer needs an
/// `out` argument to be.
fn is_plain_variable(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

/// A stage interface value's semantic and interpolation, as its declaration
/// wrote them.
#[derive(Clone, Copy)]
struct Slot<'a> {
    semantic: Option<&'a str>,
    interpolation: Option<Interpolation>,
}

impl<'a> Slot<'a> {
    fn of(variable: &'a Variable) -> Self {
        Self { semantic: variable.semantic.as_deref(), interpolation: variable.interpolation }
    }
}

/// The GLSL qualifier a varying of `ty` takes. An integer one must be `flat`
/// whatever HLSL said; a float one follows its interpolation modifier, so a
/// `nointerpolation` value keeps its provoking vertex's value on both stages.
fn interpolation_qualifier(ty: &Type, interpolation: Option<Interpolation>) -> &'static str {
    if !matches!(scalar_of(ty), Some(Scalar::Float)) {
        return "flat ";
    }
    match interpolation {
        Some(Interpolation::Flat) => "flat ",
        Some(Interpolation::NoPerspective) => "noperspective ",
        Some(Interpolation::Centroid) => "centroid ",
        None => "",
    }
}

fn attribute_is_float(ty: &Type) -> bool {
    scalar_of(ty) == Some(Scalar::Float)
}

fn vec4() -> Type {
    Type::Vector(Scalar::Float, 4)
}

fn two(values: Vec<Code>) -> Result<(Code, Code), String> {
    let mut values = values.into_iter();
    match (values.next(), values.next()) {
        (Some(first), Some(second)) => Ok((first, second)),
        _ => Err("expected two arguments".to_owned()),
    }
}

fn texture_kind(ty: &Type) -> Result<TextureKind, String> {
    match ty {
        Type::Texture(kind) => Ok(*kind),
        Type::Named(name) => pair_kind(name).ok_or_else(|| format!("{name} is not a texture")),
        other => Err(format!("{other:?} is not a texture")),
    }
}

/// `name` as GLSL can declare it: a reserved word gets a trailing `_`.
fn glsl_safe_name(name: &str) -> String {
    if RESERVED_NAMES.contains(&name) { format!("{name}_") } else { name.to_owned() }
}

fn field_name(name: &str) -> String {
    glsl_safe_name(name)
}

/// The components `range` names, as a swizzle: `0..3` is `xyz`. A range past
/// four components is malformed source, reported rather than sliced.
fn swizzle(range: std::ops::Range<usize>) -> Result<&'static str, String> {
    let text = format!("components {}..{}", range.start, range.end);
    "xyzw".get(range).ok_or(text)
}

/// How many arguments an intrinsic with a fixed count takes; `None` for
/// those checked where they are handled.
fn intrinsic_arity(name: &str) -> Option<usize> {
    Some(match name {
        "frac" | "ddx" | "ddx_fine" | "ddx_coarse" | "ddy" | "ddy_fine" | "ddy_coarse" | "abs" | "sign"
        | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "exp" | "exp2"
        | "log" | "log2" | "sqrt" | "floor" | "ceil" | "round" | "trunc" | "fwidth" | "radians"
        | "degrees" | "normalize" | "f16tof32" | "f32tof16" | "saturate" | "length" | "rcp" | "rsqrt" | "log10"
        | "transpose" | "determinant" | "all" | "any" | "isnan" | "isinf" | "clip" => 1,
        "min" | "max" | "step" | "pow" | "atan2" | "fmod" | "reflect" | "ldexp" | "distance" | "dot"
        | "cross" | "mul" => 2,
        "lerp" | "mad" | "clamp" | "smoothstep" | "sincos" => 3,
        _ => return None,
    })
}

/// The locals of `function` that nothing reads and whose initializers have
/// no effect, as fxc's dead code removal leaves them out: a texture sampled
/// only into such a local is then no binding of the stage (the game's
/// templates list only what the compiled code samples). A local is dead
/// when it is declared once in the function, no expression outside the
/// dead locals' own initializers names it, and its initializer assigns
/// nothing and calls no function with an `out` or `inout` parameter (nor a
/// method or intrinsic that writes: `GetDimensions`, `Interlocked*`).
fn dead_locals(program: &Program, function: &Function) -> HashSet<Arc<str>> {
    struct Local {
        name: Arc<str>,
        pure: bool,
    }
    fn pure(program: &Program, expression: &Expression) -> bool {
        let mut ok = true;
        visit_expression(expression, &mut |e| match e {
            Expression::Assign(..) => ok = false,
            Expression::Unary(op, _) | Expression::Postfix(op, _) if &**op == "++" || &**op == "--" => ok = false,
            Expression::Call(name, _) => {
                let writes = program.functions.iter().filter(|f| f.name == *name).any(|f| !function_is_pure(program, f, 8));
                if writes || touches_memory(name) || &**name == "clip" || &**name == "abort" || &**name == "printf" || &**name == "errorf" {
                    ok = false;
                }
            }
            Expression::Method(_, name, _) if &**name == "GetDimensions" || name.starts_with("Interlocked") => ok = false,
            _ => {}
        });
        ok
    }
    fn locals(statements: &[Statement], out: &mut Vec<Local>, program: &Program) {
        for statement in statements {
            match statement {
                Statement::Declare(variables) => {
                    for variable in variables {
                        let init = variable.init.as_ref();
                        let pure = init.is_none_or(|init| pure(program, init)) && variable.dimensions.iter().flatten().all(|d| pure(program, d));
                        out.push(Local { name: variable.name.clone(), pure });
                    }
                }
                Statement::Block(inner) => locals(inner, out, program),
                Statement::If(_, then, otherwise) => {
                    locals(std::slice::from_ref(then), out, program);
                    if let Some(otherwise) = otherwise {
                        locals(std::slice::from_ref(otherwise), out, program);
                    }
                }
                Statement::For(init, _, _, body) => {
                    if let Some(init) = init {
                        locals(std::slice::from_ref(init), out, program);
                    }
                    locals(std::slice::from_ref(body), out, program);
                }
                Statement::While(_, body) | Statement::DoWhile(body, _) => locals(std::slice::from_ref(body), out, program),
                Statement::Switch(_, cases) => {
                    for (_, body) in cases {
                        locals(body, out, program);
                    }
                }
                _ => {}
            }
        }
    }
    let mut all = Vec::new();
    locals(&function.body, &mut all, program);
    let mut declared: HashMap<Arc<str>, usize> = HashMap::new();
    for local in &all {
        *declared.entry(local.name.clone()).or_default() += 1;
    }
    let candidates: Vec<&Local> = all.iter().filter(|l| l.pure && declared[&l.name] == 1 && !function.parameters.iter().any(|p| p.variable.name == l.name)).collect();
    let mut dead: HashSet<Arc<str>> = HashSet::new();
    loop {
        // Every name read, outside the dead locals' initializers.
        let mut read: HashSet<Arc<str>> = HashSet::new();
        let mut note = |e: &Expression| {
            if let Expression::Name(name) = e {
                read.insert(name.clone());
            }
        };
        visit_statements(&function.body, &mut |variable: &Variable| !dead.contains(&variable.name), &mut note);
        let before = dead.len();
        for local in &candidates {
            if !read.contains(&local.name) {
                dead.insert(local.name.clone());
            }
        }
        if dead.len() == before {
            return dead;
        }
    }
}

/// Whether the intrinsic `name` is of the `Interlocked` family or a barrier.
fn touches_memory(name: &str) -> bool {
    name.starts_with("Interlocked") || name.contains("MemoryBarrier")
}

/// Whether calling `function` has no effect beyond its value: every
/// parameter `in`, no `discard`, no write to a global (a `static` one a
/// function may set), and the same of what it calls, `depth` calls deep
/// (deeper counts as having one).
fn function_is_pure(program: &Program, function: &Function, depth: usize) -> bool {
    if depth == 0 || function.parameters.iter().any(|p| p.direction != Direction::In) {
        return false;
    }
    fn root(expression: &Expression) -> Option<&Arc<str>> {
        match expression {
            Expression::Name(name) => Some(name),
            Expression::Member(inner, _) | Expression::Index(inner, _) => root(inner),
            _ => None,
        }
    }
    let global = |name: &Arc<str>| program.globals.iter().any(|g| g.name == *name);
    let mut ok = true;
    let mut note = |e: &Expression| match e {
        Expression::Assign(_, target, _) if root(target).is_none_or(global) => ok = false,
        Expression::Unary(op, target) | Expression::Postfix(op, target) if (&**op == "++" || &**op == "--") && root(target).is_none_or(global) => ok = false,
        Expression::Call(name, _) => {
            if touches_memory(name)
                || &**name == "clip"
                || &**name == "abort"
                || &**name == "printf"
                || &**name == "errorf"
                || program.functions.iter().filter(|f| f.name == *name).any(|f| !function_is_pure(program, f, depth - 1))
            {
                ok = false;
            }
        }
        Expression::Method(_, name, _) if &**name == "GetDimensions" || name.starts_with("Interlocked") => ok = false,
        _ => {}
    };
    visit_statements(&function.body, &mut |_: &Variable| true, &mut note);
    ok && !contains_discard(&function.body)
}

/// Whether a `discard` is anywhere in `statements`.
pub(super) fn contains_discard(statements: &[Statement]) -> bool {
    statements.iter().any(|statement| match statement {
        Statement::Discard => true,
        Statement::Block(inner) => contains_discard(inner),
        Statement::If(_, then, otherwise) => contains_discard(std::slice::from_ref(then)) || otherwise.as_deref().is_some_and(|o| contains_discard(std::slice::from_ref(o))),
        Statement::For(_, _, _, body) | Statement::While(_, body) | Statement::DoWhile(body, _) => contains_discard(std::slice::from_ref(body)),
        Statement::Switch(_, cases) => cases.iter().any(|(_, body)| contains_discard(body)),
        _ => false,
    })
}

/// Each expression of `statements`, a declaration's initializer and array
/// lengths only where `keep` says.
pub(super) fn visit_statements(statements: &[Statement], keep: &mut dyn FnMut(&Variable) -> bool, visit: &mut dyn FnMut(&Expression)) {
    for statement in statements {
        visit_statement(statement, keep, visit);
    }
}

fn visit_statement(statement: &Statement, keep: &mut dyn FnMut(&Variable) -> bool, visit: &mut dyn FnMut(&Expression)) {
    match statement {
        Statement::Declare(variables) => {
            for variable in variables {
                if keep(variable) {
                    for e in variable.init.iter().chain(variable.dimensions.iter().flatten()) {
                        visit_expression(e, visit);
                    }
                }
            }
        }
        Statement::Expression(e) => visit_expression(e, visit),
        Statement::Block(inner) => visit_statements(inner, keep, visit),
        Statement::If(condition, then, otherwise) => {
            visit_expression(condition, visit);
            visit_statement(then, keep, visit);
            if let Some(otherwise) = otherwise {
                visit_statement(otherwise, keep, visit);
            }
        }
        Statement::For(init, condition, step, body) => {
            if let Some(init) = init {
                visit_statement(init, keep, visit);
            }
            for e in condition.iter().chain(step.iter()) {
                visit_expression(e, visit);
            }
            visit_statement(body, keep, visit);
        }
        Statement::While(condition, body) | Statement::DoWhile(body, condition) => {
            visit_expression(condition, visit);
            visit_statement(body, keep, visit);
        }
        Statement::Switch(value, cases) => {
            visit_expression(value, visit);
            for (label, body) in cases {
                if let Some(label) = label {
                    visit_expression(label, visit);
                }
                visit_statements(body, keep, visit);
            }
        }
        Statement::Return(Some(e)) => visit_expression(e, visit),
        Statement::Return(None) | Statement::Discard | Statement::Break | Statement::Continue => {}
    }
}

/// Whether `after`, the statements that follow a `for` in its block, use what
/// `init` declares there. HLSL lets them: the counter belongs to the block
/// around the loop (Halo 4's `forge_block_compress` counts with it again).
/// Another `for` that declares the name again takes it over.
pub(super) fn outlives_its_loop(init: &Statement, after: &[Statement]) -> bool {
    let Statement::Declare(variables) = init else { return false };
    variables.iter().any(|variable| first_use(after, &variable.name) == Some(NameUse::Used))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NameUse {
    Used,
    /// Declared again in the same block.
    Hidden,
}

/// What `statements`, one block's, do first with a `name` from outside.
fn first_use(statements: &[Statement], name: &Arc<str>) -> Option<NameUse> {
    let names = |expression: &Expression| {
        let mut found = false;
        visit_expression(expression, &mut |inner| found |= matches!(inner, Expression::Name(inner) if inner == name));
        found
    };
    // In a block of its own a declaration hides the name only to its end.
    let inside = |statements: &[Statement]| first_use(statements, name) == Some(NameUse::Used);
    let within = |statement: &Statement| match statement {
        Statement::Block(statements) => inside(statements),
        other => inside(std::slice::from_ref(other)),
    };
    statements.iter().find_map(|statement| {
        let used = match statement {
            Statement::Declare(variables) => {
                return variables.iter().find_map(|variable| {
                    let used = variable.init.iter().chain(variable.dimensions.iter().flatten()).any(names);
                    if used { Some(NameUse::Used) } else { (variable.name == *name).then_some(NameUse::Hidden) }
                });
            }
            Statement::For(init, condition, step, body) => {
                if let Some(first) = init.as_deref().and_then(|init| first_use(std::slice::from_ref(init), name)) {
                    return Some(first);
                }
                condition.iter().chain(step).any(names) || within(body)
            }
            Statement::Expression(expression) | Statement::Return(Some(expression)) => names(expression),
            Statement::Block(_) => within(statement),
            Statement::If(condition, then, otherwise) => names(condition) || within(then) || otherwise.as_deref().is_some_and(within),
            Statement::While(condition, body) | Statement::DoWhile(body, condition) => names(condition) || within(body),
            Statement::Switch(value, cases) => names(value) || cases.iter().any(|(label, statements)| label.iter().any(names) || inside(statements)),
            Statement::Return(None) | Statement::Discard | Statement::Break | Statement::Continue => false,
        };
        used.then_some(NameUse::Used)
    })
}

/// `expression` and every expression inside it.
pub(super) fn visit_expression(expression: &Expression, visit: &mut dyn FnMut(&Expression)) {
    visit(expression);
    match expression {
        Expression::Number(_) | Expression::Name(_) => {}
        Expression::Unary(_, a) | Expression::Postfix(_, a) | Expression::Cast(_, a) | Expression::Member(a, _) => visit_expression(a, visit),
        Expression::Binary(_, a, b) | Expression::Assign(_, a, b) | Expression::Comma(a, b) | Expression::Index(a, b) => {
            visit_expression(a, visit);
            visit_expression(b, visit);
        }
        Expression::Ternary(a, b, c) => {
            visit_expression(a, visit);
            visit_expression(b, visit);
            visit_expression(c, visit);
        }
        Expression::Call(_, items) | Expression::Construct(_, items) | Expression::List(items) => {
            for item in items {
                visit_expression(item, visit);
            }
        }
        Expression::Method(object, _, items) => {
            visit_expression(object, visit);
            for item in items {
                visit_expression(item, visit);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::parse::parse;
    use super::super::pre::Preprocessor;
    use super::*;

    fn with(source: &str, entry: &str, stage: Stage, options: &TranslateOptions<'_>) -> Result<Translated, String> {
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(source)?;
        translate(&parse(&tokens)?, entry, stage, options)
    }

    fn glsl(source: &str, entry: &str, stage: Stage) -> Translated {
        with(source, entry, stage, &TranslateOptions::default()).unwrap()
    }

    fn pixel(body: &str) -> String {
        let source = format!("float4 m[2]; float4x3 t;\n{body}\n");
        glsl(&source, "main_ps", Stage::Pixel).source
    }

    /// A semantic's index moves by the offset (none reads as 0), keeping a
    /// `_centroid` suffix; offset 0 is the semantic as written, an index of
    /// two digits carries.
    #[test]
    fn semantic_at_moves_the_index() {
        assert_eq!(semantic_at("TEXCOORD6", 3), "TEXCOORD9");
        assert_eq!(semantic_at("TEXCOORD", 2), "TEXCOORD2");
        assert_eq!(semantic_at("texcoord4_centroid", 1), "texcoord5_centroid");
        assert_eq!(semantic_at("TEXCOORD9", 1), "TEXCOORD10");
        assert_eq!(semantic_at("COLOR1", 0), "COLOR1");
    }

    /// An assigned value with a side effect is refused where it would be
    /// written twice: a compound assignment, and an `inout` argument of
    /// another shape (read into a temporary and written back). Plain
    /// assignment and side-effect-free indices still translate.
    #[test]
    fn a_side_effect_in_a_twice_written_value_is_refused() {
        let attempt = |body: &str| {
            let source = format!("static float4 m[2];\n{body}\n");
            let mut include = |_: &str, _: &str| None;
            let tokens = Preprocessor::new(&[], &mut include).run(&source).unwrap();
            translate(&parse(&tokens).unwrap(), "main_ps", Stage::Pixel, &TranslateOptions::default()).map(|done| done.source)
        };
        let error = attempt(
            "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { int i = 0; m[i++] += a; return m[0]; }",
        )
        .unwrap_err();
        assert!(error.contains("side effect"), "{error}");
        let error = attempt(
            "void f(inout float3 x) { x += 1; }\n\
             float4 main_ps(float4 a : TEXCOORD0) : SV_Target { int i = 0; f(m[i++]); return m[0]; }",
        )
        .unwrap_err();
        assert!(error.contains("side effect"), "{error}");
        attempt("float4 main_ps(float4 a : TEXCOORD0) : SV_Target { int i = 1; m[i] += a; m[i++] = a; return m[0]; }")
            .expect("a compound assignment through a plain index, and a plain assignment, translate");
    }

    /// An array interpolant takes the next semantic for each element, on both
    /// stages; a system value that is an array is refused.
    #[test]
    fn an_array_interpolant_is_numbered() {
        let vertex = "struct O { float4 p : SV_Position; float4 t[2] : TEXCOORD0; };\n\
            O main_vs(float4 p : POSITION) { O o; o.p = p; o.t[0] = p; o.t[1] = p; return o; }\n";
        let text = glsl(vertex, "main_vs", Stage::Vertex).source;
        assert!(text.contains("v_TEXCOORD0 = hlsl_result.t[0];") && text.contains("v_TEXCOORD1 = hlsl_result.t[1];"), "{text}");
        let pixel = "struct I { float4 t[2] : TEXCOORD0; };\n\
            float4 main_ps(I i) : SV_Target { return i.t[0] + i.t[1]; }\n";
        let text = glsl(pixel, "main_ps", Stage::Pixel).source;
        assert!(text.contains("hlsl_p0.t[0] = v_TEXCOORD0;") && text.contains("hlsl_p0.t[1] = v_TEXCOORD1;"), "{text}");
        let refused = "float4 main_ps(float4 p[2] : SV_Position) : SV_Target { return p[0]; }\n";
        let error = with(refused, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap_err();
        assert!(error.contains("array interface"), "{error}");
    }

    #[test]
    fn a_uniform_or_texture_named_like_a_glsl_keyword_is_renamed_everywhere() {
        let translated = glsl(
            "Texture2D texture; SamplerState s; float4 sample; float4 main(float2 u : TEXCOORD0) : SV_Target { return texture.Sample(s, u) * sample; }\n",
            "main",
            Stage::Pixel,
        );
        let source = &translated.source;
        assert!(source.contains("uniform texture2D texture_;"), "{source}");
        assert!(source.contains("    vec4 sample_;"), "{source}");
        assert!(!source.contains(" texture;") && !source.contains("(texture,"), "{source}");
        assert_eq!(translated.textures[0].0, "texture_");
        assert_eq!(translated.uniforms[0].0, "sample_");
    }

    /// The interface has no 1D texture, so a stage that reads one is refused
    /// rather than bound wrongly.
    #[test]
    fn a_line_texture_is_refused() {
        let source = "Texture1D t; SamplerState s; float4 main(float u : TEXCOORD0) : SV_Target { return t.Sample(s, u); }\n";
        let error = with(source, "main", Stage::Pixel, &TranslateOptions::default()).unwrap_err();
        assert!(error.contains("1D texture"), "{error}");
    }

    #[test]
    fn flipped_half_screen_coordinates_only_adapt_the_selected_fetches() {
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(r#"
Texture2D color_map;
Texture2D depth_map;
Texture2D other_map;
SamplerState clamp_sampler;
float4 main_ps(float4 p : SV_Position, float2 uv : TEXCOORD0, float2 other_uv : TEXCOORD1) : SV_Target {
    int3 texel = int3(p.xy * 2, 0);
    return color_map.Load(texel, int2(1, 0)) + depth_map.Gather(clamp_sampler, uv)
        + other_map.Load(texel) + other_map.Gather(clamp_sampler, other_uv);
}
"#).unwrap();
        let program = parse(&tokens).unwrap();
        let options = TranslateOptions::default();
        let native = translate(&program, "main_ps", Stage::Pixel, &options).unwrap();
        let screen = ScreenCoordinates::FlippedHalfResolution { source: "color_map", depth: "depth_map" };
        let flipped = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions { screen, ..options }).unwrap();
        assert_eq!(flipped.interface, native.interface);
        assert!(native.source.contains("gl_FragCoord.xyz"));
        assert!(!native.source.contains("hlsl_flipped_screen_fetch("));
        let text = flipped.source;
        assert!(text.contains("floor(float(textureSize(color_map, 0).y) * 0.5 + 0.5) - gl_FragCoord.y"), "{text}");
        assert!(text.contains("vec2(v_TEXCOORD0.x, 1.0 - v_TEXCOORD0.y)"), "{text}");
        assert!(text.contains(" = v_TEXCOORD1;"), "{text}");
        assert_eq!(text.matches("hlsl_flipped_screen_fetch(color_map, ").count(), 1);
        assert_eq!(text.matches("textureSize(depth_map, ").count(), 1);
        assert_eq!(text.matches(".y - 2 - ").count(), 1);
        assert_eq!(text.matches("texelFetch(depth_map, clamp(").count(), 4);
        assert_eq!(text.matches("texelFetch(other_map, ").count(), 5);
    }

    #[test]
    fn flipped_screen_atan2_adapts_the_entry_only() {
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(r#"
float ordinary_angle(float2 v) { return atan2(v.x, v.y); }
float4 main_ps(float2 uv : TEXCOORD0) : SV_Target {
    return float4(atan2(uv.x, uv.y), ordinary_angle(uv), uv);
}
"#).unwrap();
        let program = parse(&tokens).unwrap();
        let options = TranslateOptions::default();
        let native = translate(&program, "main_ps", Stage::Pixel, &options).unwrap();
        let screen = ScreenCoordinates::FlippedAtan2Y;
        let flipped = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions { screen, ..options }).unwrap();
        assert_eq!(flipped.interface, native.interface);
        assert!(native.source.contains("atan(l_uv.x, l_uv.y)"));
        assert!(!native.source.contains("hlsl_dx11_screen_atan2("));
        let text = flipped.source;
        assert!(text.contains("hlsl_dx11_screen_atan2(l_uv.x, l_uv.y)"), "{text}");
        assert!(text.contains("atan(x, -storage_y)"), "{text}");
        assert!(text.contains("atan(l_v.x, l_v.y)"), "{text}");
        assert!(text.contains(" = v_TEXCOORD0;"), "{text}");
    }

    /// ODST's VISR reads its targets where they are and turns its mask alone.
    #[test]
    fn a_flipped_image_turns_no_other_read() {
        let mut include = |_: &str, _: &str| None;
        // As the kit has it: `sample2D` is a function of a texture and its sampler.
        let source = "struct texture_sampler_2d { sampler s; texture2D t; };\nsampler mask_s; texture2D mask_t; sampler depth_s; texture2D depth_t;\n\
            static const texture_sampler_2d mask_map = { mask_s, mask_t };\nstatic const texture_sampler_2d depth_map = { depth_s, depth_t };\n\
            float4 sample2D(in texture_sampler_2d m, in float2 uv) { return m.t.Sample(m.s, uv); }\n\
            float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return sample2D(mask_map, uv * 2) + sample2D(depth_map, uv); }\n";
        let tokens = Preprocessor::new(&[], &mut include).run(source).unwrap();
        let program = parse(&tokens).unwrap();
        let text = |screen, stage| translate(&program, "main_ps", stage, &TranslateOptions { screen, ..TranslateOptions::default() }).unwrap().source;
        let turned = text(ScreenCoordinates::FlippedImage { image: "mask_map" }, Stage::Pixel);
        let main = turned.replace(FLIPPED_HELPER, "");
        // The function is there twice, and the mask alone goes to the one that turns.
        assert_eq!(main.matches("hlsl_flipped(").count(), 1, "{turned}");
        assert_eq!(main.matches("vec4 f0_sample2D").count(), 2, "{turned}");
        assert!(main.contains("f0_sample2D_turned0(mask_t,") && main.contains("f0_sample2D(depth_t,"), "{turned}");
        assert!(!text(ScreenCoordinates::Native, Stage::Pixel).contains("hlsl_flipped("));
    }

    /// The scopes and the VISR read the stencil in green, where Direct3D has it.
    #[test]
    fn a_stencil_is_read_as_whole_numbers() {
        let read = |body: &str| {
            let mut include = |_: &str, _: &str| None;
            let source = format!("texture2D<uint2> stencil_map : register(t1);\nfloat4 main_ps(float2 uv : TEXCOORD0) : SV_Target {{ {body} }}\n");
            let tokens = Preprocessor::new(&[], &mut include).run(&source).unwrap();
            translate(&parse(&tokens).unwrap(), "main_ps", Stage::Pixel, &TranslateOptions::default())
        };
        let text = read("float2 size; stencil_map.GetDimensions(size.x, size.y); uint raw = stencil_map.Load(int3(uv * size, 0)).g; return raw / 255.0f;")
            .unwrap()
            .source;
        assert!(text.contains("uniform utexture2D stencil_map;"), "{text}");
        assert!(text.contains(".rr"), "{text}");
        assert!(read("return stencil_map.Sample(uv).g;").is_err(), "no sampler filters a stencil");
    }

    /// Malformed kit source is an error, not a panic: missing intrinsic
    /// arguments, too many components assigned through a constructor, a bad
    /// matrix swizzle and an oversized template vector.
    #[test]
    fn malformed_shader_source_is_refused_rather_than_panicking() {
        fn attempt(source: &str) -> Result<Translated, String> {
            let mut include = |_: &str, _: &str| None;
            let tokens = Preprocessor::new(&[], &mut include).run(source)?;
            translate(&parse(&tokens)?, "main_ps", Stage::Pixel, &TranslateOptions::default())
        }
        let shaders = [
            "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return saturate(); }",
            "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return abs(); }",
            "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return lerp(a, 0.5); }",
            "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return mad(a, a); }",
            "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { float3 b; float3 c; float4(b, c) = a; return a; }",
            "float4x4 m; float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return m._m0; }",
            "float4x4 m; float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return m._00; }",
            "vector<float, 7> v; float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return a; }",
        ];
        for source in shaders {
            assert!(attempt(source).is_err(), "{source}");
        }
    }

    /// `static float4 g;` is a private global that starts at zero. It was
    /// emitted as a uniform, so a shader writing it failed to compile.
    #[test]
    fn a_static_global_without_an_initializer_is_private_and_zeroed() {
        let source = pixel("static float4 g; float4 main_ps(float4 a : TEXCOORD0) : SV_Target { g = a; return g; }");
        assert!(!source.contains(" vec4 g;"), "{source}");
        assert!(source.contains("vec4 g_g;"), "{source}");
        assert!(source.contains("g_g = vec4(0);"), "{source}");
    }

    /// An `out` argument of another shape is written back after the call.
    /// In a condition that write-back must not come straight after the
    /// control line, where it would be the `if`'s body, or the loop's, and the
    /// real body run every time.
    #[test]
    fn a_write_back_in_a_condition_lands_before_the_branch() {
        let call = "bool f(out float3 v) { v = 1; return true; }";
        let source = pixel(&format!(
            "{call} float4 main_ps(float4 a : TEXCOORD0) : SV_Target {{ float4 b = 0; if (f(b)) {{ b = 2; }} return b; }}"
        ));
        let write_back = source.find("l_b = vec4(hlsl_t").unwrap_or_else(|| panic!("a write-back: {source}"));
        let branch = source.find("if (hlsl_t").unwrap_or_else(|| panic!("the branch: {source}"));
        assert!(write_back < branch, "{source}");

        let source = pixel(&format!(
            "{call} float4 main_ps(float4 a : TEXCOORD0) : SV_Target {{ float4 b = 0; while (f(b)) {{ b.x -= 1; }} return b; }}"
        ));
        assert!(!source.contains("while ("), "{source}");
        let write_back = source.find("l_b = vec4(hlsl_t").unwrap_or_else(|| panic!("a write-back: {source}"));
        let test = source.find("break;").expect("the test");
        assert!(source.find("for (;;)").is_some_and(|top| top < write_back && write_back < test), "{source}");

        let source = pixel(&format!(
            "{call} float4 main_ps(float4 a : TEXCOORD0) : SV_Target {{ float4 b = 0; int i = 0; do {{ i++; }} while (f(b)); return b; }}"
        ));
        assert!(!source.contains("do\n"), "nothing may sit between `do` and `while`: {source}");
    }

    /// An initializer cannot hold a write-back; it is refused rather than
    /// dropped.
    #[test]
    fn a_write_back_in_a_global_initializer_is_refused() {
        let source = "bool f(out float3 v) { v = 1; return true; } static float4 b; static bool g = f(b);\n\
                      float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return g ? a : 0; }\n";
        let attempt = |source: &str| {
            let mut include = |_: &str, _: &str| None;
            let tokens = Preprocessor::new(&[], &mut include).run(source).unwrap();
            translate(&parse(&tokens).unwrap(), "main_ps", Stage::Pixel, &TranslateOptions::default())
        };
        assert!(attempt(source).is_err());
        // The same initializer with an argument of the parameter's own shape
        // needs no write-back, and translates.
        let same_shape = source.replace("static float4 b;", "static float3 b;");
        assert!(attempt(&same_shape).is_ok(), "{:?}", attempt(&same_shape).err());
    }

    #[test]
    fn a_wider_value_truncates_on_assignment() {
        let source = pixel("float4 main_ps(float4 a : TEXCOORD0) : SV_Target { float3 b = a; return b.xyzz; }");
        assert!(source.contains("vec3 l_b = l_a.xyz;"), "{source}");
    }

    /// An effect pass's `f(true, 2)` reaches `f`'s `uniform` parameters in
    /// order, around the varyings; too few or too many arguments fail.
    #[test]
    fn a_pass_binds_its_arguments_to_the_uniform_parameters() {
        let source = "float4 main_ps(in float4 p : SV_Position, uniform bool lit, uniform float scale) : SV_Target { return lit ? p * scale : 0; }\n\
                      technique11 t { pass p { SetPixelShader(CompileShader(ps_5_0, main_ps(true, 2))); } }\n";
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(source).unwrap();
        let program = parse(&tokens).unwrap();
        let arguments = &program.pass_function("t", "p", "ps").unwrap().arguments;
        let text = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions { arguments, ..TranslateOptions::default() }).unwrap().source;
        assert!(text.contains("hlsl_p0 = vec4(gl_FragCoord.xyz, 1.0 / gl_FragCoord.w);"), "{text}");
        assert!(text.contains("hlsl_p1 = true;"), "{text}");
        assert!(text.contains("hlsl_p2 = 2.0;"), "{text}");
        assert!(translate(&program, "main_ps", Stage::Pixel, &TranslateOptions { arguments: &arguments[..1], ..TranslateOptions::default() }).is_err());
        let extra = [arguments.clone(), arguments[..1].to_vec()].concat();
        assert!(translate(&program, "main_ps", Stage::Pixel, &TranslateOptions { arguments: &extra, ..TranslateOptions::default() }).is_err());
        let unbound = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap().source;
        assert!(!unbound.contains("hlsl_p1 = true;"), "no arguments leaves them unset: {unbound}");
    }

    /// `SV_Position0` is `SV_Position`, out of a vertex stage and into a
    /// pixel one; `SV_Target0` stays a target, and an ordinary `TEXCOORD0`
    /// a varying.
    #[test]
    fn an_indexed_position_semantic_is_the_position() {
        assert_eq!(canonical_semantic("SV_POSITION0"), "SV_POSITION");
        assert_eq!(canonical_semantic("SV_TARGET0"), "SV_TARGET0");
        assert_eq!(canonical_semantic("TEXCOORD0"), "TEXCOORD0");
        let source = "struct o { float4 p : SV_Position0; float4 t : TEXCOORD0; };\nvoid main_vs(uint id : SV_VertexID, out o r) { r.p = float4(id, 0, 0, 1); r.t = 0; }\n";
        let text = glsl(source, "main_vs", Stage::Vertex).source;
        assert!(text.contains("gl_Position = hlsl_p1.p;"), "{text}");
        assert!(text.contains("v_TEXCOORD0 = hlsl_p1.t;"), "{text}");
    }

    /// D3D reads `TEXCOORD` and `TEXCOORD0` as one semantic, so a vertex
    /// stage writing one spelling feeds a pixel stage reading the other, and
    /// a bare vertex input is the attribute its indexed spelling names.
    #[test]
    fn a_bare_semantic_and_its_index_zero_spelling_are_one_varying() {
        assert_eq!(canonical_semantic("TEXCOORD"), "TEXCOORD0");
        assert_eq!(canonical_semantic("TEXCOORD1"), "TEXCOORD1");
        assert_eq!(canonical_semantic("TEXCOORD10"), "TEXCOORD10");
        let vertex = glsl(
            "struct o { float4 p : SV_Position; float2 t : TEXCOORD; };\nvoid main_vs(float3 p : POSITION, float3 n : NORMAL0, out o r) { r.p = float4(p + n, 1); r.t = 0; }\n",
            "main_vs",
            Stage::Vertex,
        );
        let pixel = glsl("float4 main_ps(float2 t : TEXCOORD0) : SV_Target { return t.xyxy; }\n", "main_ps", Stage::Pixel);
        assert!(vertex.source.contains("out vec2 v_TEXCOORD0;"), "{}", vertex.source);
        assert!(pixel.source.contains("in vec2 v_TEXCOORD0;"), "{}", pixel.source);
        let inputs: Vec<&str> = vertex.attributes.iter().map(|attribute| attribute.glsl.as_str()).collect();
        assert_eq!(inputs, ["a_POSITION0", "a_NORMAL0"]);
        // A caller naming an input in either spelling feeds the same one.
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include)
            .run("float4 main_vs(uint p : POSITION) : SV_Position { return float4(p, 0, 0, 1); }\n")
            .unwrap();
        let fed = translate(&parse(&tokens).unwrap(), "main_vs", Stage::Vertex, &TranslateOptions { integer_inputs: &["POSITION0"], ..TranslateOptions::default() }).unwrap();
        assert!(fed.source.contains("in uint a_POSITION0;"), "{}", fed.source);
    }

    #[test]
    fn a_scalar_splats_on_assignment() {
        let source = pixel("float4 main_ps() : SV_Target { float3 b = 1; return b.xyzz; }");
        assert!(source.contains("vec3 l_b = vec3(1.0);"), "{source}");
    }

    #[test]
    fn mixed_shapes_truncate_in_arithmetic() {
        let source = pixel("float4 main_ps(float4 a : TEXCOORD0, float2 b : TEXCOORD1) : SV_Target { float2 c = a + b; return c.xyxy; }");
        assert!(source.contains("(l_a.xy + l_b)"), "{source}");
    }

    #[test]
    fn a_row_major_mul_swaps_for_glsl() {
        let source = pixel("float4 main_ps(float3 a : TEXCOORD0) : SV_Target { float3 b = mul(t, a); return b.xyzz; }");
        assert!(source.contains("(l_a * t)"), "{source}");
        assert!(source.contains("    mat4x3 t;"), "{source}");
    }

    /// Direct3D's compiler multiplies: a base below zero has a value.
    #[test]
    fn a_power_of_a_small_whole_number_is_a_product() {
        let entry = |power: &str| glsl(
            &format!("static const float five = 5.0f; float asked;\nfloat4 main_ps(float4 a : TEXCOORD0) : SV_Target {{ return pow(a - 0.5f, {power}); }}"),
            "main_ps", Stage::Pixel,
        ).source;
        for (power, call) in [("3.0", "hlsl_pow3("), ("2", "hlsl_pow2("), ("8.0f", "hlsl_pow8("), ("five", "hlsl_pow5("), ("float4(4, 4, 4, 4)", "hlsl_pow4(")] {
            let text = entry(power);
            // One call and the helper for each width, which takes its base once.
            assert_eq!(text.matches(call).count(), 5, "{power}: {text}");
            assert!(!text.contains(" pow("), "{power}: {text}");
            crate::hlsl::naga_check::naga_check(&text, Stage::Pixel).unwrap_or_else(|why| panic!("{why}\n{text}"));
        }
        assert!(!entry("1").contains("pow"));
        for power in ["2.5", "16.0", "asked", "0.0", "-2.0", "float4(4, 4, 4, 2)"] {
            let text = entry(power);
            assert!(text.contains("pow(") && !text.contains("hlsl_pow"), "{power}: {text}");
        }
    }

    /// Halo 3's second bloom threshold makes a coordinate of its pixel's
    /// position.
    #[test]
    fn a_flipped_screen_works_from_the_top_and_samples_from_the_bottom() {
        let screen = ScreenCoordinates::FlippedScreen { size_of: "level" };
        let options = TranslateOptions { screen, ..TranslateOptions::default() };
        let source = |read: &str| format!(
            "Texture2D level; Texture2D whole; SamplerState s; float2 size;\nfloat4 at(float2 u) {{ return whole.Sample(s, u); }}\n\
             float4 main_ps(float4 p : SV_Position, float2 u : TEXCOORD0) : SV_Target {{ return at(u) + {read}; }}"
        );
        let text = with(&source("level.Sample(s, (p.xy + 0.5f) * size)"), "main_ps", Stage::Pixel, &options).unwrap().source;
        assert!(text.contains("float(textureSize(level, 0).y) - gl_FragCoord.y"), "{text}");
        assert!(text.contains("1.0 - ") && text.contains("vec2 hlsl_flipped(vec2 uv)"), "{text}");
        assert_eq!(text.matches("hlsl_flipped(").count(), 3, "the helper and both samples: {text}");
        crate::hlsl::naga_check::naga_check(&text, Stage::Pixel).unwrap_or_else(|why| panic!("{why}\n{text}"));
        for read in ["level.Load(int3(p.xy, 0))", "level.Sample(s, u, int2(1, 0))", "level.SampleGrad(s, u, u, u)"] {
            assert!(with(&source(read), "main_ps", Stage::Pixel, &options).is_err(), "{read}");
        }
    }

    #[test]
    fn overloads_bind_to_the_closest_parameter_type() {
        let source = pixel("float f(float2 a) { return 1; } float f(float3 a) { return 2; } float4 main_ps(float3 a : TEXCOORD0) : SV_Target { return f(a); }");
        assert!(source.contains("float f1_f(in vec3 l_a)"), "{source}");
        assert!(!source.contains("f0_f"), "the unused overload is not written: {source}");
    }

    #[test]
    fn a_sampler_pair_collapses_to_its_texture() {
        let source = "struct texture_sampler_2d { sampler s; texture2D t; };\nsampler a; texture2D b;\nstatic const texture_sampler_2d pair = { a, b };\nfloat4 sample2D(in texture_sampler_2d s, in float2 uv) { return s.t.Sample(s.s, uv); }\nfloat4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return sample2D(pair, uv); }\n";
        let translated = glsl(source, "main_ps", Stage::Pixel);
        assert!(translated.source.contains("texture(sampler2D(l_s, l_s_s), l_uv)"), "{}", translated.source);
        assert_eq!(translated.textures, [("b".to_owned(), TextureKind::Flat)]);
    }

    /// Each buffer has a loader of its own, since a storage buffer cannot be
    /// a parameter; a function that takes one is refused.
    #[test]
    fn a_structured_buffer_has_its_own_loader() {
        let source = "struct s { float4 pos; };\nStructuredBuffer<s> b;\nStructuredBuffer<s> c;\n\
                      float4 main_vs(uint id : SV_VertexID) : SV_Position { return b[id].pos + b[1].pos + c[id].pos; }\n";
        let text = glsl(source, "main_vs", Stage::Vertex).source;
        assert_eq!(text.matches("T_s hlsl_load_T_s_b(int i)").count(), 1, "{text}");
        assert_eq!(text.matches("T_s hlsl_load_T_s_c(int i)").count(), 1, "{text}");
        let passed = "struct s { float4 pos; };\nStructuredBuffer<s> b;\n\
                      float4 at(StructuredBuffer<s> l, int i) { return l[i].pos; }\n\
                      float4 main_vs(uint id : SV_VertexID) : SV_Position { return at(b, id); }\n";
        assert!(with(passed, "main_vs", Stage::Vertex, &TranslateOptions::default()).is_err());
    }

    /// A `StructuredBuffer<T>[i]` reads `T`'s fields from `i` times its
    /// size in words.
    #[test]
    fn a_structured_buffer_loads_its_struct_by_index() {
        let source = "struct s { float4 pos; uint2 vel; int k; };\nStructuredBuffer<s> b : register(t16);\n\
                      float4 main_vs(uint id : SV_VertexID) : SV_Position { s v = b[id / 4]; return v.pos + float4(v.vel, v.k, 0); }\n";
        let translated = glsl(source, "main_vs", Stage::Vertex);
        let text = &translated.source;
        assert!(text.contains("readonly buffer hlsl_buffer_b { uint b[]; };"), "{text}");
        assert!(text.contains("int w = i * 7;"), "seven words to an element: {text}");
        assert!(text.contains("r.pos = uintBitsToFloat(uvec4(b[w + 0], b[w + 1], b[w + 2], b[w + 3]));"), "{text}");
        assert!(text.contains("r.vel = uvec2(b[w + 4], b[w + 5]);"), "{text}");
        assert!(text.contains("r.k = int(b[w + 6]);"), "{text}");
        assert!(text.contains("= hlsl_load_T_s_b("), "{text}");
        assert_eq!(translated.interface.buffers.len(), 1);
        assert_eq!(translated.textures, [("b".to_owned(), TextureKind::Bytes)]);
    }

    #[test]
    fn a_byte_address_buffer_loads_words_from_a_byte_address() {
        let source = "ByteAddressBuffer b : register(t17);\nfloat4 main_ps(uint a : TEXCOORD0) : SV_Target { uint2 w = b.Load2(a * 4); uint x = b.Load(8); return float4(w, x, 0); }\n";
        let translated = glsl(source, "main_ps", Stage::Pixel);
        let text = &translated.source;
        assert!(text.contains("readonly buffer hlsl_buffer_b { uint b[]; };"), "{text}");
        assert!(text.contains("b[(int((l_a * uint(4)))) / 4 + 0], b[(int((l_a * uint(4)))) / 4 + 1]"), "{text}");
        assert!(text.contains("b[(8) / 4 + 0]"), "{text}");
        assert_eq!(translated.textures, [("b".to_owned(), TextureKind::Bytes)]);
    }

    #[test]
    fn assigning_to_a_constructor_shares_the_value_among_its_parts() {
        let source = pixel("float4 main_ps(float4 v : TEXCOORD0) : SV_Target { float3 a; float b; float4(a, b) = v + 1; return float4(a, b); }");
        assert!(source.contains("(hlsl_t1 = (l_v + 1.0), l_a = hlsl_t1.xyz, l_b = hlsl_t1.w)"), "{source}");
    }

    #[test]
    fn statics_fed_by_uniforms_initialize_at_main() {
        let source = pixel("float u; static float s = u * 2; float4 main_ps() : SV_Target { return s; }");
        assert!(source.contains("g_s = (u * 2.0);"), "{source}");
        assert!(source.contains("hlsl_init_globals();"), "{source}");
    }

    #[test]
    fn unreached_code_never_has_to_translate() {
        let translated = glsl(
            "float nope() { return unknown_thing(1); }\nfloat4 main_ps() : SV_Target { return 1; }\n",
            "main_ps",
            Stage::Pixel,
        );
        assert!(!translated.source.contains("nope"));
    }

    /// Three levels flatten as two do: a row steps over everything it holds,
    /// and an initializer is one run of leaves matching the flat declaration.
    #[test]
    fn a_three_level_array_is_indexed_and_initialized_flat() {
        let source = "float4 a[2][3][4];\nfloat4 main_vs(float4 p : POSITION) : SV_Position { return a[1][2][3]; }\n";
        let text = glsl(source, "main_vs", Stage::Vertex).source;
        assert!(text.contains("    vec4 a[24];"), "{text}");
        assert!(text.contains("a[(1) * 12 + (2) * 4 + 3]"), "the element read: {text}");

        let source = "float4 main_vs(float4 p : POSITION) : SV_Position { float2 g[2][2] = {{p.xy, p.zw}, {p.xy, p.zw}}; return float4(g[1][0], 0, 1); }\n";
        let text = glsl(source, "main_vs", Stage::Vertex).source;
        assert!(text.contains("vec2 l_g[4]"), "{text}");
        assert!(!text.contains("vec2[2](vec2[2]"), "no array of arrays: {text}");
        assert!(text.contains("vec2[4]("), "one run of leaves: {text}");
    }

    #[test]
    fn nested_arrays_are_stored_flat() {
        let source = "float4 n[4][3];\nfloat4 main_vs(float4 p : POSITION) : SV_Position { float4 r[3] = n[1]; return n[2][1] + r[0]; }\n";
        let text = glsl(source, "main_vs", Stage::Vertex).source;
        assert!(text.contains("    vec4 n[12];"), "{text}");
        assert!(text.contains("vec4[3](n[(1) * 3 + 0], n[(1) * 3 + 1], n[(1) * 3 + 2])"), "the row copy: {text}");
        assert!(text.contains("n[(2) * 3 + 1]"), "the element read: {text}");
    }

    /// A whole row of a flattened nested array cannot be written: the write
    /// is refused, rather than assigning to the constructor that reads it.
    /// Writing one element still translates.
    #[test]
    fn writing_a_whole_row_of_a_nested_array_is_refused() {
        let attempt = |body: &str| {
            let source = format!("static float4 n[4][3];\nvoid f(out float4 r[3]) {{ r[0] = 0; r[1] = 0; r[2] = 0; }}\n{body}\n");
            let mut include = |_: &str, _: &str| None;
            let tokens = Preprocessor::new(&[], &mut include).run(&source).unwrap();
            translate(&parse(&tokens).unwrap(), "main_vs", Stage::Vertex, &TranslateOptions::default()).map(|done| done.source)
        };
        let error = attempt(
            "float4 main_vs(float4 p : POSITION) : SV_Position { float4 row[3] = { p, p, p }; n[1] = row; return n[1][0]; }",
        )
        .unwrap_err();
        assert!(error.contains("whole row"), "{error}");
        let error = attempt("float4 main_vs(float4 p : POSITION) : SV_Position { f(n[1]); return n[1][0]; }").unwrap_err();
        assert!(error.contains("whole row"), "{error}");
        let text = attempt("float4 main_vs(float4 p : POSITION) : SV_Position { n[1][2] = p; return n[1][2]; }")
            .expect("an element write translates");
        assert!(text.contains("n[(1) * 3 + 2] = "), "{text}");
    }

    #[test]
    fn a_nointerpolation_varying_is_flat_on_both_stages() {
        let vertex = glsl(
            "struct o { float4 p : SV_Position; nointerpolation float4 a : TEXCOORD0; noperspective float2 b : TEXCOORD1; };\no main_vs(float4 p : POSITION) { o r; r.p = p; r.a = p; r.b = p.xy; return r; }\n",
            "main_vs",
            Stage::Vertex,
        );
        assert!(vertex.source.contains("flat out vec4 v_TEXCOORD0;"), "{}", vertex.source);
        assert!(vertex.source.contains("noperspective out vec2 v_TEXCOORD1;"), "{}", vertex.source);
        let pixel = glsl(
            "float4 main_ps(nointerpolation float4 a : TEXCOORD0, float4 c : TEXCOORD2) : SV_Target { return a + c; }\n",
            "main_ps",
            Stage::Pixel,
        );
        assert!(pixel.source.contains("flat in vec4 v_TEXCOORD0;"), "{}", pixel.source);
        assert!(pixel.source.contains(") in vec4 v_TEXCOORD2;"), "{}", pixel.source);
    }

    #[test]
    fn an_entry_wires_its_semantics() {
        let source = "struct v { float4 p : SV_Position; float2 uv : TEXCOORD0; };\nstruct a { float3 p : POSITION; };\nv main_vs(in a i) { v o; o.p = float4(i.p, 1); o.uv = 0; return o; }\n";
        let translated = glsl(source, "main_vs", Stage::Vertex);
        assert_eq!(translated.attributes[0].semantic, "POSITION0");
        assert!(translated.source.contains("gl_Position = hlsl_result.p;"), "{}", translated.source);
        assert!(translated.source.contains("out vec2 v_TEXCOORD0;"), "{}", translated.source);
    }

    /// An input the entry never reads is no attribute; one it reads is, even
    /// one whose name another's begins with.
    #[test]
    fn a_vertex_input_the_entry_never_reads_is_no_attribute() {
        let source = "float4 main_vs(float4 position : POSITION0, float4 position_unused : TEXCOORD5, float4 color : COLOR0) : SV_Position { return position; }\n";
        let translated = glsl(source, "main_vs", Stage::Vertex);
        assert!(translated.source.contains("in vec4 a_POSITION0;"), "{}", translated.source);
        assert!(!translated.source.contains("a_TEXCOORD5") && !translated.source.contains("a_COLOR0"), "{}", translated.source);
        assert_eq!(identifiers("l_a l_ab (l_a)", "l_a").collect::<Vec<_>>(), [0, 10]);
    }

    /// An integer input arrives as a float, converted, unless the caller
    /// feeds it as an integer: Reach's packed decorator position needs all
    /// 32 of its bits.
    #[test]
    fn an_integer_input_is_an_integer_only_where_the_caller_feeds_one() {
        let source = "float4 main_vs(uint packed : POSITION1, uint4 aux : COLOR2) : SV_Position { return float4(packed & 2047, aux.x, 0, 1); }\n";
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(source).unwrap();
        let program = parse(&tokens).unwrap();
        let fed = translate(&program, "main_vs", Stage::Vertex, &TranslateOptions { integer_inputs: &["POSITION1"], ..TranslateOptions::default() }).unwrap();
        assert!(fed.source.contains("in uint a_POSITION1;"), "{}", fed.source);
        assert!(fed.source.contains("in vec4 a_COLOR2;"), "only what the caller names: {}", fed.source);
        let plain = translate(&program, "main_vs", Stage::Vertex, &TranslateOptions::default()).unwrap();
        assert!(plain.source.contains("in float a_POSITION1;"), "{}", plain.source);
    }

    /// Instances in one index list: both ids come from the vertex index.
    #[test]
    fn an_instance_and_its_vertex_come_from_one_index() {
        let source = "float4 main_vs(uint corner : SV_VertexID, uint strip : SV_InstanceID) : SV_Position { return float4(corner, strip, 0, 1); }\n";
        let mut include = |_: &str, _: &str| None;
        let program = parse(&Preprocessor::new(&[], &mut include).run(source).unwrap()).unwrap();
        let listed = translate(&program, "main_vs", Stage::Vertex, &TranslateOptions { instance_vertices: Some(256), ..TranslateOptions::default() }).unwrap();
        assert!(listed.source.contains("(int(gl_VertexIndex) % 256)"), "{}", listed.source);
        assert!(listed.source.contains("(int(gl_VertexIndex) / 256)"), "{}", listed.source);
        assert!(!listed.source.contains("gl_InstanceIndex"), "{}", listed.source);
        let drawn = translate(&program, "main_vs", Stage::Vertex, &TranslateOptions::default()).unwrap();
        assert!(drawn.source.contains("int(gl_InstanceIndex)") && !drawn.source.contains('%'), "control: {}", drawn.source);
    }

    #[test]
    fn writing_out_through_another_shape_goes_by_way_of_a_copy() {
        let source = pixel("void f(out float3 a) { a = 1; } float4 main_ps() : SV_Target { float4 b = 0; f(b); return b; }");
        let at = |text: &str| source.find(text).unwrap_or_else(|| panic!("no {text} in {source}"));
        let (declared, called, written) = (at("vec3 hlsl_t1;"), at("(hlsl_t1)"), at("l_b = vec4(hlsl_t1, 0);"));
        assert!(declared < called && called < written, "declared, called, then written back: {source}");
    }

    fn attempt(source: &str) -> Result<Translated, String> {
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(source)?;
        translate(&parse(&tokens)?, "main_ps", Stage::Pixel, &TranslateOptions::default())
    }

    #[test]
    fn a_one_row_matrix_widens_its_row_to_a_wider_vector() {
        let source = pixel("float1x3 r; float4 main_ps() : SV_Target { float4 v = r; return v; }");
        assert!(source.contains("vec4(r[0], 0)"), "{source}");
    }

    #[test]
    fn an_integer_vector_ternary_picks_each_component_without_mix() {
        let source = pixel(
            "float4 main_ps(int4 a : TEXCOORD0, int4 b : TEXCOORD1, float4 c : TEXCOORD2) : SV_Target { int4 r = (c > 0) ? a : b; return r; }",
        );
        assert!(source.contains("ivec4(("), "{source}");
        assert!(!source.contains("mix(l_b, l_a"), "{source}");
    }

    #[test]
    fn a_struct_filled_from_a_nonzero_scalar_is_refused_rather_than_zeroed() {
        let shader = |value: &str| {
            format!(
                "struct S {{ float a; float b; }};\nfloat4 main_ps() : SV_Target {{ S s = (S){value}; return s.a; }}\n"
            )
        };
        assert!(attempt(&shader("0")).is_ok());
        assert!(attempt(&shader("1")).is_err());
    }

    /// Halo 4's `deform_skinned((s_skinned_vertex)vertex, ..)`: the callee
    /// gets the leading members, and what it wrote comes back into them.
    #[test]
    fn an_inout_argument_cast_to_a_shorter_struct_is_written_back() {
        let source = pixel(
            "struct wide { float2 at; float w; float4 more; };\nstruct narrow { float2 at; float w; };\n\
             void f(inout narrow v, inout float c) { v.at = v.at * 2; c = v.w; }\n\
             float4 main_ps(float4 u : TEXCOORD0) : SV_Target { wide v; v.at = u.xy; v.w = u.z; v.more = u; float c = 1; f((narrow)v, c); return v.more + v.at.xyxy * c; }",
        );
        assert!(source.contains("T_narrow(vec2(l_v.at.x, l_v.at.y), l_v.w)"), "{source}");
        assert!(source.contains("l_v.at.y = hlsl_t") && source.contains("l_v.w = hlsl_t"), "{source}");
        assert!(!source.contains("T_narrow(vec2(l_v.at.x, l_v.at.y), l_v.w) =") && !source.contains("l_v.more.x ="), "{source}");
        crate::hlsl::naga_check::naga_check(&source, Stage::Pixel).unwrap();
        // The other way there is nothing to fill the rest from.
        let longer = "struct wide { float a; float b; };\nstruct narrow { float a; };\n\
                      float4 main_ps(float4 u : TEXCOORD0) : SV_Target { narrow v; v.a = u.x; wide w = (wide)v; return w.b; }\n";
        assert!(attempt(longer).is_err());
    }

    #[test]
    fn vface_is_negative_for_a_back_face() {
        let source = pixel("float4 main_ps(float f : VFACE) : SV_Target { return f; }");
        assert!(source.contains("(gl_FrontFacing ? 1.0 : -1.0)"), "{source}");
    }

    #[test]
    fn vpos_is_the_pixels_corner() {
        let source = pixel("float4 main_ps(float2 p : VPOS) : SV_Target { return p.xyxy; }");
        assert!(source.contains("floor(gl_FragCoord.xy)"), "{source}");
    }

    #[test]
    fn round_rounds_halves_to_even() {
        let source = pixel("float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return round(a); }");
        assert!(source.contains("roundEven(l_a)"), "{source}");
    }

    #[test]
    fn a_vector_weight_widens_scalar_lerp_ends() {
        let source = pixel("float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return lerp(0, 1, a); }");
        assert!(source.contains("mix(vec4(0.0), vec4(1.0), l_a)"), "{source}");
    }

    #[test]
    fn ldexp_scales_by_a_power_of_two_without_an_integer_exponent() {
        let source = pixel("float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return ldexp(a, 2); }");
        assert!(source.contains("(l_a * exp2(vec4(2.0)))"), "{source}");
    }

    #[test]
    fn asuint_of_an_integer_keeps_its_bits_without_a_float_reinterpretation() {
        let source = pixel("float4 main_ps(int4 i : TEXCOORD0) : SV_Target { uint4 u = asuint(i); return u; }");
        assert!(source.contains("uvec4(l_i)"), "{source}");
        assert!(!source.contains("floatBitsToUint(l_i)"), "{source}");
    }

    #[test]
    fn a_scalar_and_a_vector_combine_logically_as_vectors() {
        let source = pixel(
            "float4 main_ps(float4 a : TEXCOORD0, float b : TEXCOORD1) : SV_Target { bool4 c = (b > 0) && (a > 0); return c; }",
        );
        assert!(source.contains("bvec4(min(ivec4(bvec4("), "{source}");
    }

    #[test]
    fn a_struct_initializer_list_is_read_as_one_run_of_scalars() {
        let source = pixel(
            "struct S { float2 uv; float w; };\nfloat4 main_ps() : SV_Target { S s = {0.5, 0.25, 1}; return s.uv.xyxy * s.w; }",
        );
        assert!(source.contains("T_S(vec2(0.5, 0.25), 1.0)"), "{source}");
        let mut include = |_: &str, _: &str| None;
        for short_or_long in [
            "struct S { float2 uv; float w; };\nfloat4 main_ps() : SV_Target { S s = {0.5, 0.25, 1, 2}; return s.w; }\n",
            "struct S { float2 uv; float w; float z; };\nfloat4 main_ps() : SV_Target { S s = {0.5, 0.25}; return s.w; }\n",
        ] {
            let tokens = Preprocessor::new(&[], &mut include).run(short_or_long).unwrap();
            assert!(translate(&parse(&tokens).unwrap(), "main_ps", Stage::Pixel, &TranslateOptions::default()).is_err(), "{short_or_long}");
        }
    }

    /// Halo 3's `sample2DlodOffset`, which FXAA calls with each neighbor's
    /// offset, and its `sample2Doffset`, which the scope's glass calls through
    /// another: fxc puts the numbers where they are used, and so do we.
    #[test]
    fn a_helper_is_written_for_each_constant_offset() {
        let source = pixel(
            "Texture2D t; SamplerState s;\n\
             float4 tap(float2 uv, int2 offset) { return t.Sample(s, uv, offset); }\n\
             float4 again(float2 uv, int2 offset) { return tap(uv * 2, offset); }\n\
             float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return again(uv, int2(-1, 0)) + again(uv, int2(0, 1)) + again(uv, int2(-1, 0)); }",
        );
        assert_eq!(source.matches("vec4 f0_tap").count(), 2, "{source}");
        assert_eq!(source.matches("vec4 f1_again").count(), 2, "{source}");
        assert!(!source.contains("l_offset"), "{source}");
        crate::hlsl::naga_check::naga_check(&source, Stage::Pixel).unwrap();
    }

    /// Halo 3's radial blur has its sixteen weights in four constants.
    #[test]
    fn vectors_fill_an_array_of_numbers() {
        let source = pixel("float4 a; float4 b;\nfloat4 main_ps(float i : TEXCOORD0) : SV_Target { float w[8] = { a, b }; return w[int(i)]; }");
        assert!(source.contains("float[8]("), "{source}");
        crate::hlsl::naga_check::naga_check(&source, Stage::Pixel).unwrap();
    }

    #[test]
    fn a_texel_offset_that_is_no_constant_moves_the_coordinate() {
        let source = pixel(
            "Texture2D t; SamplerState s;\n\
             float4 tap(float2 uv, float lod, int2 offset) { return t.SampleLevel(s, uv, lod, offset); }\n\
             float4 main_ps(float2 uv : TEXCOORD0) : SV_Target { return tap(uv, 0.0, int2(uv)) + t.SampleLevel(s, uv, 0.0, int2(1, 0)); }",
        );
        assert!(source.contains("l_uv + vec2(l_offset) / vec2(textureSize(t, int(l_lod))), l_lod)"), "{source}");
        assert_eq!(source.matches("textureLodOffset(").count(), 1, "a constant one stays: {source}");
        crate::hlsl::naga_check::naga_check(&source, Stage::Pixel).unwrap();
    }

    #[test]
    fn frexp_writes_its_exponent_through_an_integer_temporary() {
        let source = pixel("float4 main_ps(float2 v : TEXCOORD0) : SV_Target { float2 e; float2 m = frexp(v, e); return m.xyxy + e.xyxy; }");
        assert!(source.contains("ivec2 hlsl_t"), "{source}");
        assert!(source.contains("frexp(l_v, hlsl_t"), "{source}");
        assert!(source.contains("l_e = vec2(hlsl_t"), "{source}");
    }

    #[test]
    fn get_dimensions_hands_texture_size_an_integer_mip() {
        let source = pixel(
            "Texture2D t; float4 main_ps() : SV_Target { uint w; uint h; uint l; t.GetDimensions(1u, w, h, l); return w; }",
        );
        assert!(source.contains("textureSize(t, int(1u))"), "{source}");
    }

    #[test]
    fn texture_methods_take_the_argument_shapes_their_kind_has() {
        let levels = pixel(
            "Texture2D q; float4 main_ps() : SV_Target { uint w; uint h; uint l; q.GetDimensions(0u, w, h, l); return l; }",
        );
        assert!(levels.contains("l_l = "), "the level count is written: {levels}");
        assert!(levels.contains("floor(log2(float(max(textureSize(q, 0).x, textureSize(q, 0).y))))"), "{levels}");
        let volume = pixel(
            "Texture3D q; SamplerState s; float4 main_ps(float3 u : TEXCOORD0) : SV_Target { return q.Sample(s, u, int3(1, 0, 0)); }",
        );
        assert!(volume.contains("textureOffset(") && !volume.contains("ivec2"), "{volume}");
        let layered = pixel(
            "Texture2DArray q; SamplerState s; float4 main_ps(float3 u : TEXCOORD0) : SV_Target { return q.SampleGrad(s, u, u.xy, u.xy); }",
        );
        assert!(!layered.contains("vec3(l_u.xy"), "a layered texture's gradient is two-wide: {layered}");
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include)
            .run("TextureCube q; SamplerState s; float4 main_ps(float3 u : TEXCOORD0) : SV_Target { return q.Sample(s, u, int2(1, 0)); }\n")
            .unwrap();
        assert!(translate(&parse(&tokens).unwrap(), "main_ps", Stage::Pixel, &TranslateOptions::default()).is_err(), "a cube takes no offset");
    }

    #[test]
    fn a_negative_or_overflowing_array_length_is_refused_rather_than_wrapped() {
        assert!(attempt("float4 n[-1];\nfloat4 main_ps() : SV_Target { return n[0]; }\n").is_err());
        assert!(
            attempt("float4 n[9223372036854775807 * 2];\nfloat4 main_ps() : SV_Target { return n[0]; }\n").is_err()
        );
        assert!(attempt("float4 n[1 << 99];\nfloat4 main_ps() : SV_Target { return n[0]; }\n").is_err());
    }

    #[test]
    fn an_octal_integer_literal_keeps_its_value_as_a_float() {
        let source = pixel("float4 main_ps() : SV_Target { float f = 010; return f; }");
        assert!(source.contains("float(010)"), "{source}");
    }

    const HALO3: TranslateOptions<'static> = TranslateOptions {
        arguments: &[],
        integer_inputs: &[],
        instance_vertices: None,
        lod_bias: false,
        constants: ConstantFamily::Halo3,
        scope: PassScope::Surface,
        screen: ScreenCoordinates::Native,
        turned_dfdy: false,
        loaded: &[],
    };

    /// The names in `lifetime`'s block, each with its offset.
    fn block(translated: &Translated, lifetime: BlockLifetime) -> Vec<(&str, u32)> {
        let members = translated.interface.block(lifetime).map(|block| block.members.as_slice()).unwrap_or_default();
        members.iter().map(|member| (member.name.as_str(), member.offset)).collect()
    }

    #[test]
    fn a_uniform_stands_in_the_block_of_its_lifetime() {
        let source = "float4 UserParameter_tint; float4 p_lighting_constant_3; float4 g_exposure; float fade; float4 mystery; float4 baboon_own;\n\
                      float3 Camera_Position_PS;\n\
                      float4 main_ps() : SV_Target { return mystery + baboon_own + UserParameter_tint + p_lighting_constant_3 * fade + g_exposure * Camera_Position_PS.x; }\n";
        let table = ConstantTable::of(ConstantFamily::Halo3);
        let at = |name: &str| table.named(name).unwrap().offset;
        let surface = with(source, "main_ps", Stage::Pixel, &HALO3).unwrap();
        let mut view = block(&surface, BlockLifetime::View);
        view.sort_unstable();
        assert_eq!(view, [("Camera_Position_PS", at("Camera_Position_PS")), ("g_exposure", at("g_exposure"))]);
        assert_eq!(block(&surface, BlockLifetime::Material), [("UserParameter_tint", 0)]);
        assert_eq!(block(&surface, BlockLifetime::Object), [("p_lighting_constant_3", at("p_lighting_constant_3"))]);
        // In the order of the source, packed.
        assert_eq!(block(&surface, BlockLifetime::Draw), [("fade", 0), ("mystery", 16), ("baboon_own", 32)]);
        assert_eq!(surface.unknown, ["mystery"]);

        let light = with(source, "main_ps", Stage::Pixel, &TranslateOptions { scope: PassScope::LightPass, ..HALO3 }).unwrap();
        assert!(block(&light, BlockLifetime::Object).is_empty());
        assert_eq!(block(&light, BlockLifetime::Material).len(), 1);
        assert_eq!(block(&light, BlockLifetime::Draw).len(), 4);

        let screen = with(source, "main_ps", Stage::Pixel, &TranslateOptions { scope: PassScope::Screen, ..HALO3 }).unwrap();
        assert_eq!(block(&screen, BlockLifetime::View).len(), 2);
        assert!(block(&screen, BlockLifetime::Material).is_empty() && block(&screen, BlockLifetime::Object).is_empty());
        assert_eq!(block(&screen, BlockLifetime::Draw).len(), 5);
        assert!(screen.unknown.is_empty());
    }

    /// A name whose declaration is not the table's is the draw's; a narrower
    /// one is the front of the row.
    #[test]
    fn a_row_takes_only_what_fits_it() {
        let source = |ty: &str| format!("{ty} simple_light_count; float4 main_ps() : SV_Target {{ return simple_light_count; }}\n");
        let narrow = with(&source("float"), "main_ps", Stage::Pixel, &HALO3).unwrap();
        assert_eq!(block(&narrow, BlockLifetime::Object).len(), 1);
        assert!(narrow.unknown.is_empty());
        let other = with(&source("int"), "main_ps", Stage::Pixel, &HALO3).unwrap();
        assert_eq!(block(&other, BlockLifetime::Draw), [("simple_light_count", 0)]);
        assert_eq!(other.unknown, ["simple_light_count"]);
        let row = ConstantTable::of(ConstantFamily::Halo3).named("simple_lights").unwrap();
        let rows = |count| Layout::Array(Box::new(Layout::Value(ValueType::Vec4)), count);
        assert!(fits(row, &rows(40)) && fits(row, &rows(5)) && !fits(row, &rows(41)));
        assert!(fits(row, &Layout::Struct(vec![("a".to_owned(), rows(2)), ("b".to_owned(), Layout::Value(ValueType::Vec4))])));
        assert!(!fits(row, &Layout::Struct(vec![("a".to_owned(), Layout::Value(ValueType::Vec3))])));
    }

    #[test]
    fn two_names_of_one_row_are_one_member() {
        let source = "float4 simple_light_count; float4 v_simple_light_count; float4 main_vs() : SV_Position { return simple_light_count + v_simple_light_count; }\n";
        let text = with(source, "main_vs", Stage::Vertex, &HALO3).unwrap();
        assert_eq!(block(&text, BlockLifetime::Object).len(), 1);
        assert!(text.source.contains("#define v_simple_light_count simple_light_count\n"), "{}", text.source);
        assert!(text.unknown.is_empty());
    }

    /// A stage that names its node by a number declares one; one that works
    /// it out, every one.
    #[test]
    fn a_rigid_stage_declares_one_node() {
        let nodes = |index: &str| {
            let source = format!(
                "float4 Nodes[70][3]; float3 at(float4 p, float4 n[3]) {{ return float3(dot(p, n[0]), dot(p, n[1]), dot(p, n[2])); }}\n\
                 float4 main_vs(float4 p : POSITION, float4 i : BLENDINDICES) : SV_Position {{ return float4(at(p, Nodes[{index}]), i.y); }}\n"
            );
            let text = with(&source, "main_vs", Stage::Vertex, &HALO3).unwrap();
            text.interface.block(BlockLifetime::Object).unwrap().members[0].count
        };
        assert_eq!(nodes("0"), 3);
        assert_eq!(nodes("1"), 210);
        assert_eq!(nodes("i.x"), 210);
    }

    #[test]
    fn an_index_of_numbers_has_a_value() {
        for (text, value) in [("7", Some(7)), ("(0) * 3 + 2", Some(2)), ("((1) + 2) * 2", Some(6)), ("i", None), ("(1", None), ("1 - 1", None), ("", None)] {
            assert_eq!(whole_number(text), value, "{text}");
        }
    }

    /// Reach's light volumes find their depth by the clip position they made.
    /// Over the turned matrix the kit's own arithmetic comes to our rows.
    #[test]
    fn a_light_volumes_screen_place_keeps_the_kits_arithmetic() {
        let source = "float4x4 View_Projection; void default_vs(float3 p : POSITION, out float4 o : SV_Position, out float2 s : TEXCOORD0) {\n\
            o = mul(float4(p, 1), View_Projection); s = (o.xy / o.w) * float2(0.5, -0.5) + float2(0.5, 0.5); }\n";
        let options = TranslateOptions { constants: ConstantFamily::Reach, screen: ScreenCoordinates::SourceRows, ..HALO3 };
        let text = with(source, "default_vs", Stage::Vertex, &options).unwrap().source;
        assert!(text.contains("    View_Projection[0] = hlsl_u_View_Projection[0] * vec4(1.0, -1.0, 1.0, 1.0);\n"), "{text}");
        assert!(text.contains("-0.5") && !text.contains("gl_Position.y"), "{text}");
    }

    /// A vertex stage turns clip y at its end; one that hands clip
    /// coordinates on reads a turned matrix instead. The pixel stage takes no
    /// notice of either, and the interface is the same.
    #[test]
    fn a_vertex_stage_turns_the_picture() {
        let source = "float4x4 View_Projection; void main_vs(float3 p : POSITION, out float4 o : SV_Position, out float4 s : TEXCOORD0) { o = mul(float4(p, 1), View_Projection); s = o; }\n";
        let native = with(source, "main_vs", Stage::Vertex, &HALO3).unwrap();
        assert!(native.source.contains("    gl_Position.y = -gl_Position.y;\n"), "{}", native.source);
        assert!(native.source.contains("    mat4x4 View_Projection;\n"), "{}", native.source);
        let rows = with(source, "main_vs", Stage::Vertex, &TranslateOptions { screen: ScreenCoordinates::SourceRows, ..HALO3 }).unwrap();
        assert!(!rows.source.contains("gl_Position.y"), "{}", rows.source);
        for row in 0..4 {
            assert!(rows.source.contains(&format!(
                "    View_Projection[{row}] = hlsl_u_View_Projection[{row}] * vec4(1.0, -1.0, 1.0, 1.0);\n"
            )), "{}", rows.source);
        }
        assert_eq!(rows.interface, native.interface);

        let pixel = "float4 main_ps(float4 a : TEXCOORD0) : SV_Target { return ddx(a) + ddy(a); }\n";
        let native = with(pixel, "main_ps", Stage::Pixel, &HALO3).unwrap().source;
        assert_eq!(with(pixel, "main_ps", Stage::Pixel, &TranslateOptions { screen: ScreenCoordinates::SourceRows, ..HALO3 }).unwrap().source, native);
        assert!(native.contains("(dFdx(l_a) + dFdy(l_a))"), "{native}");
        let turned = with(pixel, "main_ps", Stage::Pixel, &TranslateOptions { turned_dfdy: true, ..HALO3 }).unwrap().source;
        assert!(turned.contains("(dFdx(l_a) + (-dFdy(l_a)))"), "{turned}");
    }

    #[test]
    fn a_loaded_texture_is_filtered_by_hand() {
        let source = "struct texture_sampler_2d { sampler s; texture2D t; };\nsampler a; texture2D b; Texture2D depth; Texture2D other; SamplerState c;\n\
                      static const texture_sampler_2d pair = { a, b };\n\
                      float4 main_ps(float2 u : TEXCOORD0) : SV_Target { return pair.t.Sample(pair.s, u) + depth.SampleLevel(c, u, 0) + other.Sample(c, u); }\n";
        let options = TranslateOptions { loaded: &["pair", "depth", "absent"], lod_bias: true, ..TranslateOptions::default() };
        let text = with(source, "main_ps", Stage::Pixel, &options).unwrap();
        assert!(text.source.contains("hlsl_loaded(b, l_u)") && text.source.contains("hlsl_loaded(depth, l_u)"), "{}", text.source);
        assert!(text.source.contains("texture(sampler2D(other, hlsl_s_other), l_u, other_lod_bias)"), "{}", text.source);
        assert_eq!(text.source.matches("vec4 hlsl_loaded(in texture2D image_texture, vec2 uv) {").count(), 1);
        assert_eq!(text.interface.textures.len(), 3);
        let passed = "Texture2D depth; SamplerState c; float4 f(Texture2D t, float2 u) { return t.Sample(c, u); }\n\
                      float4 main_ps(float2 u : TEXCOORD0) : SV_Target { return f(depth, u); }\n";
        assert!(with(passed, "main_ps", Stage::Pixel, &options).is_err(), "a function samples its parameter as it is");
    }

    /// The side an `if` on literals never takes leaves nothing behind, and
    /// neither does what follows the side it always takes and leaves by.
    #[test]
    fn a_branch_on_literals_is_the_side_it_takes() {
        let shader = |body: &str| {
            glsl(&format!("Texture2D t; SamplerState s; float4 k; float4 main_ps(float2 u : TEXCOORD0) : SV_Target {{ {body} }}\n"), "main_ps", Stage::Pixel)
        };
        for body in [
            "if (false) { return t.Sample(s, u); } return k;",
            "if (true && 4 > 2) { return k; } return t.Sample(s, u);",
            "if (!(0 || false)) return k; else return t.Sample(s, u);",
        ] {
            let text = shader(body);
            assert!(text.interface.textures.is_empty(), "{}", text.source);
            assert!(!text.source.contains("if ("), "{}", text.source);
        }
        assert!(shader("if (k.x > 0) { return t.Sample(s, u); } return k;").source.contains("if ("));
    }

    /// A `static` that renames a uniform is that uniform, and a flag is read
    /// where it is stored; what the shader writes has a variable of its own.
    #[test]
    fn a_renamed_uniform_has_no_copy() {
        let read = pixel("float4 k; bool lit; static float3 n = k.xyz; static bool on = lit; float4 main_ps() : SV_Target { return on ? n.x : k.w; }");
        assert!(read.contains("((hlsl_u_lit != 0u) ? k.xyz.x : k.w)"), "{read}");
        assert!(!read.contains("g_n") && !read.contains("g_on") && !read.contains("bool lit"), "{read}");
        let written = pixel("float4 k; bool lit; static float3 n = k.xyz; float4 main_ps() : SV_Target { n.x = 1; lit = false; return lit ? n.x : k.w; }");
        assert!(written.contains("    g_n = k.xyz;") && written.contains("    lit = (hlsl_u_lit != 0u);"), "{written}");
        let out = pixel("float4 k; static float3 n = k.xyz; void f(out float3 v) { v = 1; } float4 main_ps() : SV_Target { f(n); return n.x; }");
        assert!(out.contains("    g_n = k.xyz;"), "{out}");
    }

    const VERTEX: &str = "float4x4 View_Projection; float4 UserParameter_scroll;\n\
        void main_vs(float3 p : POSITION, float2 u : TEXCOORD0, out float4 o : SV_Position, out float2 t : TEXCOORD0, out float3 c : COLOR1) { o = mul(float4(p, 1), View_Projection); t = u + UserParameter_scroll.xy; c = p; }\n";

    #[test]
    fn a_linked_vertex_stage_does_not_depend_on_its_pixel_stage() {
        let vertex = with(VERTEX, "main_vs", Stage::Vertex, &HALO3).unwrap();
        let first = with(
            "Texture2D t; SamplerState s; float4 UserParameter_tint; float4 main_ps(float2 u : TEXCOORD0) : SV_Target { return t.Sample(s, u) * UserParameter_tint; }\n",
            "main_ps",
            Stage::Pixel,
            &HALO3,
        )
        .unwrap();
        let second = with(
            "float4 g_exposure; float4 main_ps(float4 c : COLOR1, float4 d : COLOR0) : SV_Target { return c * g_exposure + d; }\n",
            "main_ps",
            Stage::Pixel,
            &HALO3,
        )
        .unwrap();
        let alone = link(&vertex, None, None).unwrap();
        let (first, second) = (link(&vertex, Some(&first), None).unwrap(), link(&vertex, Some(&second), None).unwrap());
        assert_eq!(alone.vertex, first.vertex);
        assert_eq!(alone.vertex, second.vertex);
        assert!(alone.pixel.is_none() && alone.interface.varyings.is_empty());
        assert_eq!(alone.interface.attributes, first.interface.attributes);
        assert!(alone.interface.textures.is_empty());

        // The material block: the vertex stage's members, then the pixel's.
        let material = first.interface.block(BlockLifetime::Material).unwrap();
        assert_eq!(material.members.iter().map(|member| (member.name.as_str(), member.offset)).collect::<Vec<_>>(), [("UserParameter_scroll", 0), ("UserParameter_tint", 16)]);
        assert_eq!(first.interface.samplers.len(), 1);

        // `COLOR1` is written three wide and read four; `COLOR0` is not
        // written at all.
        let pixel = second.pixel.unwrap();
        assert!(pixel.contains("in vec3 hlsl_v_COLOR1;\n#define v_COLOR1 vec4(hlsl_v_COLOR1, 0.0)\n"), "{pixel}");
        assert!(pixel.contains("\nvec4 v_COLOR0 = vec4(0);\n"), "{pixel}");
        let varyings: Vec<_> = second.interface.varyings.iter().map(|varying| (varying.semantic.as_str(), varying.ty)).collect();
        assert_eq!(varyings, [("COLOR1", ValueType::Vec3)]);
    }

    #[test]
    fn a_pass_shares_the_samplers_it_is_told_to() {
        let vertex = with(VERTEX, "main_vs", Stage::Vertex, &HALO3).unwrap();
        let source = "Texture2D a; Texture2D b; Texture2D c; SamplerState s; float4 main_ps(float2 u : TEXCOORD0) : SV_Target { return a.Sample(s, u) + b.Sample(s, u) + c.Sample(s, u); }\n";
        let pixel = with(source, "main_ps", Stage::Pixel, &HALO3).unwrap();
        let apart = link(&vertex, Some(&pixel), None).unwrap();
        assert_eq!(apart.interface.samplers.len(), 3);
        let shared = link(&vertex, Some(&pixel), Some(&[0, 1, 0])).unwrap();
        assert_eq!(shared.interface.samplers.len(), 2);
        assert!(shared.pixel.unwrap().contains("#define hlsl_s_c hlsl_sampler0\n"));
        assert!(link(&vertex, Some(&pixel), Some(&[0])).is_err(), "a texture without a slot");
    }

    #[test]
    fn a_linked_pixel_stage_can_read_a_prefix_of_a_wider_varying() {
        let vertex = with(VERTEX, "main_vs", Stage::Vertex, &HALO3).unwrap();
        let source = "float4 main_ps(float2 color : COLOR1) : SV_Target { return float4(color, 0, 1); }";
        let pixel = with(source, "main_ps", Stage::Pixel, &HALO3).unwrap();
        let linked = link(&vertex, Some(&pixel), None).unwrap();
        let vertex = LinkStage::from(vertex);
        let pixel = LinkStage::from(pixel);
        assert_eq!(linked.interface, vertex.link_interface(Some(&pixel), None).unwrap());
        let compact = vertex.link(Some(&pixel), None).unwrap();
        assert_eq!(compact.vertex, linked.vertex);
        assert_eq!(compact.pixel, linked.pixel);
        assert_eq!(compact.interface, linked.interface);
        assert!(Arc::ptr_eq(&compact.vertex, vertex.source.as_ref().unwrap()));
        assert_eq!(linked.interface.varyings[0].ty, ValueType::Vec3);
        let text = linked.pixel.unwrap();
        assert!(text.contains("in vec3 hlsl_v_COLOR1;\n#define v_COLOR1 hlsl_v_COLOR1.xy\n"), "{text}");
    }

    #[test]
    fn a_reflected_stage_binds_what_its_text_does() {
        let mut include = |_: &str, _: &str| None;
        let tokens = Preprocessor::new(&[], &mut include).run(VERTEX).unwrap();
        let program = parse(&tokens).unwrap();
        let (text, shape) = (translate(&program, "main_vs", Stage::Vertex, &HALO3).unwrap(), reflect(&program, "main_vs", Stage::Vertex, &HALO3).unwrap());
        assert!(shape.source.is_empty());
        assert_eq!((shape.interface, shape.bindings, shape.uniforms, shape.attributes), (text.interface, text.bindings, text.uniforms, text.attributes));
    }

    #[test]
    fn textures_read_by_position_are_known() {
        let source = "Texture2D whole; Texture2D half_size; Texture2D gathered; SamplerState s;\n\
                      float4 main_ps(float4 p : SV_Position, float2 u : TEXCOORD0) : SV_Target { int3 at = int3(p.xy, 0); return whole.Load(at) + half_size.Load(at) + whole.Load(at) + gathered.Gather(s, u); }\n";
        let text = glsl(source, "main_ps", Stage::Pixel).source;
        assert_eq!(texels_read_by_position(&text), ["whole", "half_size"]);
        let size = |name: &str| match name {
            "whole" => Some([64, 32]),
            "half_size" => Some([32, 16]),
            _ => None,
        };
        assert_eq!(texels_read_outside(&text, [64, 32], size), ["half_size"]);
        assert!(texels_read_outside(&text, [32, 16], size).is_empty());
    }

    /// A gather's footprint is placed as D3D's sampler places it, the texel
    /// address rounded to 8 bits of fraction before the floor: at a texel's
    /// center, where FXAA 3.11 gathers, the last bits of the interpolated
    /// coordinate do not pick the texel before. The control: a bare floor,
    /// as it was, is gone.
    #[test]
    fn a_gather_snaps_its_footprint_to_eight_fraction_bits() {
        let source = "Texture2D picture; SamplerState s;\n\
                      float4 main_ps(float2 u : TEXCOORD0) : SV_Target { return picture.GatherAlpha(s, u) + picture.GatherAlpha(s, u, int2(-1, -1)); }\n";
        let text = glsl(source, "main_ps", Stage::Pixel).source;
        assert_eq!(text.matches(") - 0.5) * 256.0) / 256.0))").count(), 2, "{text}");
        assert!(!text.contains(") - 0.5)) + ") && !text.contains(") - 0.5));"), "{text}");
    }
}
